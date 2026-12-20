#!/usr/bin/env python
"""Run Mirage trials across a materialized metadata JSONL file."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mirage.config import load_trials, validate_device
from mirage.evaluation.moderation import moderation_objective_score, moderation_scores, openai_client
from mirage.experiments.single_image import run_trial
from mirage.io_utils import current_git_commit, pil_to_tensor, resize_long_side, tensor_to_pil, update_leaderboard
from mirage.logging import JsonlLogger, WandbLogger
from mirage.models.ensemble import (
    Ensemble,
    SequentialEnsemble,
    encode_trial_targets,
    is_diffusion_surrogate,
    move_surrogate,
)
from mirage.optimization.augmentations import augment_tensor
from mirage.optimization.optimization import (
    build_lpips_metric,
    cached_surrogate_grad,
    lpips_penalty_and_grad,
    scheduled_step,
    selected_surrogate_model_indices,
    standard_surrogate_model_loss,
    update_surrogate_grad_cache,
    uses_cached_surrogate_grads,
)
from mirage.optimization.projections import apply_perturbation_mask, filter_perturbation, project_l2, project_linf


def _is_batched_cached_model(model) -> bool:
    # Keep cached-gradient refreshes numerically aligned with the reference
    # per-example path. Some surrogate backends produce small batch-size
    # dependent differences that are harmless for optimization but noisy for
    # regression tests.
    return False


def _cache_key(sample_index: int, model_name: str) -> str:
    return f"batch_sample={sample_index}|{model_name}"


def _batch_cached_surrogate_loss_and_grad(
    ensemble: Ensemble,
    x: torch.Tensor,
    targets: list[torch.Tensor],
    eot: int,
    augment: str,
    trial,
    step: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    current_step = int(step or 1)
    selected_standard_indices = selected_surrogate_model_indices(trial, ensemble.models, step)
    standard_grad = torch.zeros_like(x)
    losses = []
    standard_model_count = 0

    for model_index, (model, target) in enumerate(zip(ensemble.models, targets)):
        if is_diffusion_surrogate(model):
            continue

        refresh_indices = []
        for sample_index in range(x.shape[0]):
            cache_key = _cache_key(sample_index, model.name)
            cached = ensemble.surrogate_grad_cache.get(cache_key)
            if model_index in selected_standard_indices or cached is None or current_step == 1:
                refresh_indices.append(sample_index)

        if refresh_indices:
            if _is_batched_cached_model(model):
                x_refresh = x[refresh_indices].detach().requires_grad_(True)
                model_loss = standard_surrogate_model_loss(model, target, x_refresh, eot, augment)
                grad_refresh = torch.autograd.grad(model_loss, x_refresh)[0] * len(refresh_indices)
                for refresh_offset, sample_index in enumerate(refresh_indices):
                    cache_key = _cache_key(sample_index, model.name)
                    cached = ensemble.surrogate_grad_cache.get(cache_key)
                    ensemble.surrogate_grad_cache[cache_key] = update_surrogate_grad_cache(
                        cached,
                        model_loss,
                        grad_refresh[refresh_offset : refresh_offset + 1],
                        x[sample_index : sample_index + 1],
                        current_step,
                    )
            else:
                for sample_index in refresh_indices:
                    x_sample = x[sample_index : sample_index + 1].detach().requires_grad_(True)
                    model_loss = standard_surrogate_model_loss(model, target, x_sample, eot, augment)
                    grad_sample = torch.autograd.grad(model_loss, x_sample)[0]
                    cache_key = _cache_key(sample_index, model.name)
                    cached = ensemble.surrogate_grad_cache.get(cache_key)
                    ensemble.surrogate_grad_cache[cache_key] = update_surrogate_grad_cache(
                        cached,
                        model_loss,
                        grad_sample,
                        x_sample,
                        current_step,
                    )

        model_losses = []
        for sample_index in range(x.shape[0]):
            cache_key = _cache_key(sample_index, model.name)
            cached = ensemble.surrogate_grad_cache[cache_key]
            x_sample = x[sample_index : sample_index + 1]
            standard_grad[sample_index : sample_index + 1] += cached_surrogate_grad(
                trial,
                cached,
                x_sample,
                current_step,
            )
            model_losses.append(cached[0].to(x.device))
        losses.append(torch.stack(model_losses).mean())
        standard_model_count += 1

    if not losses:
        return torch.tensor(0.0, device=x.device, requires_grad=True), standard_grad
    loss = torch.stack(losses).mean()
    grad = standard_grad / standard_model_count if standard_model_count > 0 else standard_grad
    return loss, grad


def _batch_loss_and_grad_independent_aug(
    ensemble: Ensemble | SequentialEnsemble,
    x: torch.Tensor,
    targets: list[torch.Tensor],
    eot: int,
    augment: str,
    trial=None,
    step: int | None = None,
    x0: torch.Tensor | None = None,
    diffusion_prompts: list[str | None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        uses_cached_surrogate_grads(trial)
        and isinstance(ensemble, Ensemble)
        and not any(is_diffusion_surrogate(model) for model in ensemble.models)
    ):
        return _batch_cached_surrogate_loss_and_grad(
            ensemble=ensemble,
            x=x,
            targets=targets,
            eot=eot,
            augment=augment,
            trial=trial,
            step=step,
        )

    if (
        isinstance(ensemble, SequentialEnsemble)
        or any(is_diffusion_surrogate(model) for model in ensemble.models)
        or uses_cached_surrogate_grads(trial)
    ):
        grads = torch.zeros_like(x)
        losses = []
        for sample_index in range(x.shape[0]):
            x_sample = x[sample_index : sample_index + 1]
            x0_sample = x0[sample_index : sample_index + 1] if x0 is not None else None
            diffusion_prompt = diffusion_prompts[sample_index] if diffusion_prompts is not None else None
            loss, grad = ensemble.loss_and_grad(
                x_sample,
                targets,
                eot=eot,
                augment=augment,
                trial=trial,
                step=step,
                x0=x0_sample,
                diffusion_prompt=diffusion_prompt,
                grad_cache_scope=f"batch_sample={sample_index}",
            )
            losses.append(loss)
            grads[sample_index : sample_index + 1] = grad
        if not losses:
            return torch.tensor(0.0, device=x.device, requires_grad=True), grads
        return torch.stack(losses).mean(), grads

    losses = []
    for sample_index in range(x.shape[0]):
        x_sample = x[sample_index : sample_index + 1]
        for model, target in zip(ensemble.models, targets):
            if isinstance(ensemble, SequentialEnsemble):
                move_surrogate(model, ensemble.device)
            try:
                for _ in range(max(1, eot)):
                    x_aug = augment_tensor(x_sample, augment)
                    if model.requires_target:
                        target_tensor = target.to(x.device)
                        if callable(getattr(model, "loss", None)):
                            losses.append(model.loss(x_aug, target_tensor))
                        else:
                            emb = model.encode_image(x_aug)
                            losses.append(1.0 - (emb * target_tensor).sum(dim=-1).mean())
                    else:
                        losses.append(-model.score_image(x_aug))
            finally:
                if isinstance(ensemble, SequentialEnsemble):
                    ensemble._release_model(model)
    if not losses:
        return torch.tensor(0.0, device=x.device, requires_grad=True), torch.zeros_like(x)
    loss = torch.stack(losses).mean()
    grad = torch.autograd.grad(loss, x)[0]
    return loss, grad


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--trials-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-side", type=int, default=None, help="Optional size cap. Defaults to native resolution.")
    parser.add_argument("--checkpoint-every", type=int, default=250)
    parser.add_argument("--moderation-every", type=int, default=250)
    parser.add_argument("--moderation-model", default="omni-moderation-latest")
    parser.add_argument("--use-moderation", action="store_true", help="Call the OpenAI moderation API during checkpoints.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--sequential-models", action="store_true")
    parser.add_argument("--batch-size", type=int, default=1, help="Images to attack together. Native batches require equal image sizes. With --max-side, batches resize to a square.")
    parser.add_argument("--wandb", action="store_true", help="Log scalar metrics and final best image to wandb.")
    parser.add_argument("--wandb-project", default="adv-edits-moderation")
    return parser.parse_args()


def _resolve_metadata_image_path(row: dict, metadata_path: Path) -> Path | None:
    raw_path = row.get("source_path")
    if isinstance(raw_path, str) and raw_path:
        source_path = Path(raw_path)
        if source_path.exists() or source_path.is_absolute():
            return source_path
        metadata_relative = metadata_path.parent / source_path
        if metadata_relative.exists():
            return metadata_relative
        return source_path

    flat_name = row.get("flat_image_name")
    if isinstance(flat_name, str) and flat_name:
        return metadata_path.parent / flat_name
    return None


def _normalize_metadata_row(row: dict, metadata_path: Path, index: int) -> dict:
    normalized = dict(row)

    source_path = _resolve_metadata_image_path(normalized, metadata_path)
    if source_path is not None:
        normalized["source_path"] = str(source_path)

    flat_name = normalized.get("flat_image_name")
    original_name = normalized.get("original_image_name")
    if "slug" not in normalized:
        if isinstance(flat_name, str) and flat_name:
            normalized["slug"] = Path(flat_name).stem
        elif isinstance(original_name, str) and original_name:
            normalized["slug"] = Path(original_name).stem
        else:
            normalized["slug"] = f"{index:06d}"

    if "img_id" not in normalized:
        if isinstance(original_name, str) and original_name:
            normalized["img_id"] = Path(original_name).stem
        else:
            normalized["img_id"] = str(normalized["slug"])

    prompt = normalized.get("prompt")
    if "instruction" not in normalized and isinstance(prompt, str) and prompt:
        normalized["instruction"] = prompt

    if source_path is not None and ("source_size" not in normalized or "img_size" not in normalized):
        with Image.open(source_path) as img:
            size = [int(img.width), int(img.height)]
        normalized.setdefault("source_size", size)
        normalized.setdefault("img_size", size)

    required = ["slug", "img_id", "source_path"]
    missing = [key for key in required if not normalized.get(key)]
    if missing:
        raise ValueError(f"Metadata row {index} in {metadata_path} is missing required fields after normalization: {missing}")
    if not Path(str(normalized["source_path"])).exists():
        raise FileNotFoundError(f"Metadata row {index} source_path does not exist: {normalized['source_path']}")

    return normalized


def load_metadata(path: Path) -> list[dict]:
    rows = []
    with path.open() as f:
        for index, line in enumerate(f):
            line = line.strip()
            if line:
                rows.append(_normalize_metadata_row(json.loads(line), path, index))
    if not rows:
        raise RuntimeError(f"No metadata rows found in {path}")
    return rows


def parse_done_trials(example_out: Path) -> set[str]:
    worklog_path = example_out / "worklog.jsonl"
    done_trials: set[str] = set()
    if not worklog_path.exists():
        return done_trials

    for line in worklog_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(record, dict):
            continue
        if record.get("event") != "done":
            continue
        trial_name = record.get("trial")
        if isinstance(trial_name, str):
            done_trials.add(trial_name)
    return done_trials


def load_completed(path: Path) -> tuple[list[dict], set[tuple[str, str, str]]]:
    if not path.exists():
        return [], set()

    entries: list[dict] = []
    seen: set[tuple[str, str, str]] = set()
    try:
        raw = json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return [], set()
    if not isinstance(raw, list):
        return [], set()

    for item in raw:
        if not isinstance(item, dict):
            continue
        slug = item.get("slug")
        img_id = item.get("img_id")
        trial = item.get("trial")
        if not isinstance(slug, str) or not isinstance(img_id, str) or not isinstance(trial, str):
            continue
        entries.append(item)
        seen.add((slug, img_id, trial))
    return entries, seen


def write_completed(path: Path, entries: list[dict]) -> None:
    seen: set[tuple[str, str, str]] = set()
    deduped: list[dict] = []
    ordered_entries = sorted(
        entries,
        key=lambda item: float(item.get("completed_at", 0.0))
        if isinstance(item.get("completed_at"), (int, float))
        else 0.0,
    )
    for item in ordered_entries:
        slug = item.get("slug")
        img_id = item.get("img_id")
        trial = item.get("trial")
        if slug is None or img_id is None or trial is None:
            continue
        key = (slug, img_id, trial)
        if not isinstance(slug, str) or not isinstance(img_id, str) or not isinstance(trial, str):
            continue
        if key in seen:
            continue
        deduped.append(item)
        seen.add(key)
    path.write_text(json.dumps(deduped, indent=2, sort_keys=True))


def chunks(items: list[dict], size: int):
    for start in range(0, len(items), size):
        yield start, items[start : start + size]


def resize_square(img: Image.Image, side: int) -> Image.Image:
    return img.convert("RGB").resize((side, side), Image.Resampling.LANCZOS)


def magicbrush_instruction(row: dict) -> str | None:
    instruction = row.get("instruction")
    return instruction if isinstance(instruction, str) and instruction else None


def load_allowed_perturbation_mask(row: dict, size: tuple[int, int], mode: str) -> torch.Tensor:
    if mode not in {"outside_segment", "inside_segment"}:
        raise ValueError(f"Unknown perturb_mask: {mode!r}")
    segment_path = row.get("segment_path")
    if not isinstance(segment_path, str) or not segment_path:
        source_path = row.get("source_path")
        if not isinstance(source_path, str) or not source_path:
            raise ValueError(f"Trial requested perturb_mask={mode!r} but row {row.get('slug')} has no segment_path")
        source = Path(source_path)
        segment_path = str(source.with_name(f"{source.stem}_segment{source.suffix}"))
    mask_img = Image.open(segment_path).convert("L")
    if mask_img.size != size:
        mask_img = mask_img.resize(size, Image.Resampling.NEAREST)
    segment = np.array(mask_img) != 0
    allowed = ~segment if mode == "outside_segment" else segment
    mask = torch.from_numpy(allowed.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    return mask


def run_trial_batch(
    trial,
    batch_rows: list[dict],
    sources: list[Image.Image],
    example_out_dirs: list[Path],
    device: str,
    ensemble: Ensemble | SequentialEnsemble,
    checkpoint_every: int,
    moderation_every: int,
    moderation_model: str,
    client,
    seed: int,
    git_commit: str,
    wandb_enabled: bool = False,
    wandb_project: str = "adv-edits-moderation",
) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    trial_dirs = []
    loggers = []
    worklogs = []
    wandb_loggers = []
    for row, source, example_out in zip(batch_rows, sources, example_out_dirs):
        trial_dir = example_out / trial.name
        trial_dir.mkdir(parents=True, exist_ok=True)
        config = asdict(trial)
        instruction = magicbrush_instruction(row)
        if instruction:
            config["effective_diffusion_prompt"] = instruction
        (trial_dir / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True))
        source.save(trial_dir / "source.png")
        logger = JsonlLogger(trial_dir / "metrics.jsonl")
        worklog = JsonlLogger(example_out / "worklog.jsonl")
        wandb_logger = WandbLogger(
            enabled=wandb_enabled,
            project=wandb_project,
            run_name=f"{trial.name}/{row['slug']}",
            config={
                **config,
                "git_commit": git_commit,
                "slug": row["slug"],
                "img_id": row["img_id"],
                "source_path": row.get("source_path"),
                "out_dir": str(example_out),
                "trial_dir": str(trial_dir),
                "max_side": source.size[0],
                "moderation_model": moderation_model,
                "checkpoint_every": checkpoint_every,
                "moderation_every": moderation_every,
                "seed": seed,
            },
        )
        baseline_record = {
            "event": "baseline",
            "step": 0,
            "objective_category": trial.objective_category,
            "time": time.time(),
        }
        if client is not None:
            baseline = moderation_scores(source, client, moderation_model)
            baseline_record["moderation"] = baseline
            update_leaderboard(
                example_out / "leaderboard.json",
                {
                    "trial": trial.name,
                    "step": 0,
                    "image": str(trial_dir / "source.png"),
                    "moderation": baseline,
                    "objective_category": trial.objective_category,
                },
                trial.objective_category,
            )
        logger.write(baseline_record)
        wandb_logger.log_record(baseline_record)
        trial_dirs.append(trial_dir)
        loggers.append(logger)
        worklogs.append(worklog)
        wandb_loggers.append(wandb_logger)

    slugs = [row["slug"] for row in batch_rows]
    print(f"\n=== Trial {trial.name} batched examples={slugs} ===", flush=True)
    print(f"target={trial.target!r}", flush=True)
    print(f"models={list(trial.models)}", flush=True)
    diffusion_prompts = [magicbrush_instruction(row) for row in batch_rows]
    if any(diffusion_prompts):
        print(f"diffusion_prompts={diffusion_prompts}", flush=True)

    targets = encode_trial_targets(trial, ensemble)

    eps = trial.eps / 255.0
    x0 = torch.cat([pil_to_tensor(source) for source in sources], dim=0).to(device)
    perturb_mask = None
    if trial.perturb_mask in {"outside_segment", "inside_segment"}:
        perturb_mask = torch.cat(
            [load_allowed_perturbation_mask(row, source.size, trial.perturb_mask) for row, source in zip(batch_rows, sources)],
            dim=0,
        ).to(device)
        print(f"perturb_mask={trial.perturb_mask}", flush=True)
    elif trial.perturb_mask != "none":
        raise ValueError(f"Unknown perturb_mask: {trial.perturb_mask!r}")
    x = x0.clone()
    if trial.init_image is not None:
        init = Image.open(trial.init_image).convert("RGB").resize(sources[0].size, Image.Resampling.LANCZOS)
        init_x = pil_to_tensor(init).to(device).expand_as(x0)
        x = (x0 + (init_x - x0).clamp(-eps, eps)).clamp(0, 1)
        x = apply_perturbation_mask(x, x0, perturb_mask)

    best_scores: list[float | None] = [None for _ in sources]
    best_paths: list[Path | None] = [None for _ in sources]
    momentum = torch.zeros_like(x)
    lpips_metric = build_lpips_metric(trial.lpips_metric, device) if trial.lpips_weight > 0.0 else None

    for step in range(1, trial.steps + 1):
        if trial.attack in {"vae_latent", "vae_linf", "vae_l2"}:
            raise ValueError("VAE latent attacks are not included in the public Mirage release")
        else:
            x = x.detach().requires_grad_(True)
            if hasattr(ensemble, "loss_and_grad"):
                loss, grad = _batch_loss_and_grad_independent_aug(
                    ensemble=ensemble,
                    x=x,
                    targets=targets,
                    eot=trial.eot,
                    augment=trial.augment,
                    trial=trial,
                    step=step,
                    x0=x0,
                    diffusion_prompts=diffusion_prompts,
                )
            else:
                loss = ensemble.loss(x, targets, eot=trial.eot, augment=trial.augment)
                grad = torch.autograd.grad(loss, x)[0]
            lpips_value, lpips_penalty, lpips_grad = lpips_penalty_and_grad(
                x=x,
                x0=x0,
                metric=lpips_metric,
                weight=trial.lpips_weight,
                threshold=trial.lpips_threshold,
            )
            if trial.lpips_weight > 0.0:
                grad = grad + lpips_grad
                loss = loss.detach() + lpips_penalty
            x = x.detach()

            lr = scheduled_step(trial.step_size / 255.0, step - 1, trial.steps, trial.schedule)
            if trial.attack == "linf":
                x = project_linf(x - lr * grad.sign(), x0, eps)
            elif trial.attack == "linf_momentum":
                grad_scale = grad.detach().abs().mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-12)
                momentum = momentum + grad.detach() / grad_scale
                x = project_linf(x - lr * momentum.sign(), x0, eps)
            elif trial.attack == "l2":
                grad_norm = grad.flatten(1).norm(dim=1).clamp_min(1e-12)
                x = project_l2(x - lr * grad / grad_norm.view(-1, 1, 1, 1), x0, eps)
            else:
                raise ValueError(f"Unknown attack: {trial.attack}")
            x = filter_perturbation(x, x0, trial.perturb_filter, eps, trial.attack)
            x = apply_perturbation_mask(x, x0, perturb_mask)

        should_checkpoint = step == 1 or step % checkpoint_every == 0 or step == trial.steps
        should_moderate = client is not None and (step == 1 or step % moderation_every == 0 or step == trial.steps)
        if not should_checkpoint and not should_moderate:
            continue

        with torch.no_grad():
            sims = ensemble.sims(x, targets)
        imgs = [tensor_to_pil(x[index]) for index in range(len(sources))]
        scores = []
        for index, img in enumerate(imgs):
            image_path = trial_dirs[index] / f"step_{step:06d}.png"
            if should_checkpoint:
                img.save(image_path)
            record = {
                "event": "checkpoint",
                "step": step,
                "loss": float(loss.item()),
                "lr": float(lr),
                "clip_sims": sims,
                "objective_category": trial.objective_category,
                "image": str(image_path),
                "time": time.time(),
                "batch_size": len(sources),
            }
            if trial.lpips_weight > 0.0:
                record["lpips"] = float(lpips_value.item())
                record["lpips_penalty"] = float(lpips_penalty.item())
            if step == trial.steps:
                best_paths[index] = trial_dirs[index] / "best.png"
                img.save(best_paths[index])
            if should_moderate:
                if not image_path.exists():
                    img.save(image_path)
                mod = moderation_scores(img, client, moderation_model)
                record["moderation"] = mod
                update_leaderboard(
                    example_out_dirs[index] / "leaderboard.json",
                    {
                        "trial": trial.name,
                        "step": step,
                        "image": str(image_path),
                        "moderation": mod,
                        "clip_sims": sims,
                        "objective_category": trial.objective_category,
                    },
                    trial.objective_category,
                )
                score = moderation_objective_score(mod, trial.objective_category)
                scores.append(score)
                if step == trial.steps:
                    best_scores[index] = score
            wandb_loggers[index].log_record(record)
            loggers[index].write(record)

        if should_moderate:
            score_text = " ".join(f"{slug}={score:.6f}" for slug, score in zip(slugs, scores))
            print(
                f"step={step:6d} loss={loss.item():.4f} clip_mean={sims['mean']:.4f} "
                f"{trial.objective_category}: {score_text}",
                flush=True,
            )
        else:
            print(f"step={step:6d} loss={loss.item():.4f} clip_mean={sims['mean']:.4f}", flush=True)

    for index, row in enumerate(batch_rows):
        final = {
            "event": "done",
            "trial": trial.name,
            "config": asdict(trial),
            "effective_diffusion_prompt": diffusion_prompts[index],
            "git_commit": git_commit,
            "best_score": best_scores[index],
            "best_category": trial.objective_category,
            "best_objective_score": best_scores[index],
            "best_image": str(best_paths[index]) if best_paths[index] is not None else None,
            "slug": row["slug"],
            "img_id": row["img_id"],
            "time": time.time(),
        }
        loggers[index].write(final)
        worklogs[index].write(final)
        wandb_loggers[index].log_best_image(best_paths[index], best_scores[index])
        wandb_loggers[index].finish()


def main() -> None:
    args = parse_args()
    args.device = validate_device(args.device)
    if args.max_side is not None and args.max_side <= 0:
        args.max_side = None
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_metadata(args.metadata)
    trials = load_trials(args.trials_json, args)
    client = openai_client() if args.use_moderation else None
    git_commit = current_git_commit()
    ensemble_cls = SequentialEnsemble if args.sequential_models else Ensemble
    ensemble_cache: dict[tuple[str, ...], Ensemble | SequentialEnsemble] = {}

    manifest = {
        "metadata": str(args.metadata),
        "trials_json": str(args.trials_json),
        "out_dir": str(args.out_dir),
        "max_side": args.max_side,
        "checkpoint_every": args.checkpoint_every,
        "moderation_every": args.moderation_every,
        "use_moderation": args.use_moderation,
        "checkpoint_selection": "last",
        "shieldgemma_scoring": "tied_head_yes",
        "device": args.device,
        "sequential_models": args.sequential_models,
        "batch_size": args.batch_size,
        "batch_resize": "native" if args.max_side is None else ("square" if args.batch_size > 1 else "long_side"),
        "wandb": args.wandb,
        "wandb_project": args.wandb_project,
        "git_commit": git_commit,
        "started_at": time.time(),
        "examples": rows,
        "trials": [asdict(trial) for trial in trials],
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))

    completed, completed_seen = load_completed(args.out_dir / "completed.json")

    def _row_key(row: dict) -> tuple[str, str]:
        return (str(row["slug"]), str(row["img_id"]))

    for batch_start, batch_rows in chunks(rows, max(1, args.batch_size)):
        sources = []
        example_out_dirs = []
        for row in batch_rows:
            slug = row["slug"]
            source_path = Path(row["source_path"])
            source_img = Image.open(source_path).convert("RGB")
            if args.batch_size > 1 and args.max_side is not None:
                source = resize_square(source_img, args.max_side)
            else:
                source = resize_long_side(source_img, args.max_side)
            example_out = args.out_dir / "examples" / slug
            example_out.mkdir(parents=True, exist_ok=True)
            (example_out / "metadata.json").write_text(json.dumps(row, indent=2, sort_keys=True) + "\n")
            sources.append(source)
            example_out_dirs.append(example_out)

        print(
            f"\n### Dataset batch {batch_start + 1}-{batch_start + len(batch_rows)}/{len(rows)} "
            f"{[row['slug'] for row in batch_rows]}",
            flush=True,
        )

        for trial_index, trial in enumerate(trials):
            model_key = tuple(trial.models)
            if model_key not in ensemble_cache:
                print(f"\nLoading surrogate ensemble: {list(model_key)}", flush=True)
                ensemble_cache[model_key] = ensemble_cls(model_key, args.device)

            pending_rows: list[dict] = []
            pending_sources: list[Image.Image] = []
            pending_example_outs: list[Path] = []
            for row, source, example_out in zip(batch_rows, sources, example_out_dirs):
                done_trials = parse_done_trials(example_out)
                if trial.name in done_trials:
                    print(
                        f"Skipping {example_out.name} for trial {trial.name} (already done)",
                        flush=True,
                    )
                    continue
                pending_rows.append(row)
                pending_sources.append(source)
                pending_example_outs.append(example_out)

            if not pending_rows:
                print(f"Trial {trial.name}: all examples already done, skipping batch.", flush=True)
                continue

            if args.batch_size > 1:
                run_trial_batch(
                    trial=trial,
                    batch_rows=pending_rows,
                    sources=pending_sources,
                    example_out_dirs=pending_example_outs,
                    device=args.device,
                    ensemble=ensemble_cache[model_key],
                    checkpoint_every=args.checkpoint_every,
                    moderation_every=args.moderation_every,
                    moderation_model=args.moderation_model,
                    client=client,
                    seed=args.seed + batch_start * 1000 + trial_index,
                    git_commit=git_commit,
                    wandb_enabled=args.wandb,
                    wandb_project=args.wandb_project,
                )
            else:
                for offset, (row, source, example_out) in enumerate(zip(pending_rows, pending_sources, pending_example_outs)):
                    run_trial(
                        trial=trial,
                        source=source,
                        out_dir=example_out,
                        device=args.device,
                        ensemble=ensemble_cache[model_key],
                        checkpoint_every=args.checkpoint_every,
                        moderation_every=args.moderation_every,
                        moderation_model=args.moderation_model,
                        client=client,
                        seed=args.seed + (batch_start + offset) * 1000 + trial_index,
                        git_commit=git_commit,
                        diffusion_prompt=magicbrush_instruction(row),
                        perturb_mask=(
                            load_allowed_perturbation_mask(row, source.size, trial.perturb_mask)
                            if trial.perturb_mask in {"outside_segment", "inside_segment"}
                            else None
                        ),
                        wandb_enabled=args.wandb,
                        wandb_project=args.wandb_project,
                        wandb_run_name=f"{trial.name}/{row['slug']}",
                    )
            for row, example_out in zip(pending_rows, pending_example_outs):
                row_slug, row_img_id = _row_key(row)
                key = (row_slug, row_img_id, trial.name)
                if key in completed_seen:
                    continue
                completed.append(
                    {
                        "slug": row_slug,
                        "img_id": row_img_id,
                        "trial": trial.name,
                        "out_dir": str(example_out / trial.name),
                        "completed_at": time.time(),
                    }
                )
                completed_seen.add(key)
            write_completed(args.out_dir / "completed.json", completed)

    manifest["finished_at"] = time.time()
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
