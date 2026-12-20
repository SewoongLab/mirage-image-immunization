#!/usr/bin/env python
"""Run Mirage on a single image or trial config."""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from mirage.config import TrialConfig, load_trials, validate_device
from mirage.evaluation.moderation import moderation_objective_score, moderation_scores, openai_client
from mirage.io_utils import current_git_commit, pil_to_tensor, resize_long_side, save_gif, tensor_to_pil, update_leaderboard
from mirage.logging import JsonlLogger, WandbLogger
from mirage.models.ensemble import Ensemble, SequentialEnsemble, encode_trial_targets, load_surrogate
from mirage.optimization.augmentations import augment_tensor
from mirage.optimization.diffusion import resolve_diffusion_prompt
from mirage.optimization.optimization import build_lpips_metric, image_loss_and_grad, lpips_penalty_and_grad, scheduled_step
from mirage.optimization.projections import apply_perturbation_mask, filter_perturbation, project_l2, project_linf

def run_trial(
    trial: TrialConfig,
    source: Image.Image,
    out_dir: Path,
    device: str,
    ensemble: Ensemble,
    checkpoint_every: int,
    moderation_every: int,
    moderation_model: str,
    client,
    seed: int,
    git_commit: str,
    save_gifs: bool = False,
    max_side: int | None = None,
    diffusion_prompt: str | None = None,
    perturb_mask: torch.Tensor | None = None,
    wandb_enabled: bool = False,
    wandb_project: str = "adv-edits-moderation",
    wandb_run_name: str | None = None,
) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    trial_dir = out_dir / trial.name
    trial_dir.mkdir(parents=True, exist_ok=True)
    config = asdict(trial)
    effective_diffusion_prompt = resolve_diffusion_prompt(trial, diffusion_prompt)
    if diffusion_prompt:
        config["effective_diffusion_prompt"] = effective_diffusion_prompt
    (trial_dir / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True))
    logger = JsonlLogger(trial_dir / "metrics.jsonl")
    worklog = JsonlLogger(out_dir / "worklog.jsonl")
    wandb_logger = WandbLogger(
        enabled=wandb_enabled,
        project=wandb_project,
        run_name=wandb_run_name or trial.name,
        config={
            **config,
            "git_commit": git_commit,
            "out_dir": str(out_dir),
            "trial_dir": str(trial_dir),
            "effective_diffusion_prompt": effective_diffusion_prompt,
            "max_side": max_side,
            "moderation_model": moderation_model,
            "checkpoint_every": checkpoint_every,
            "moderation_every": moderation_every,
            "seed": seed,
        },
    )

    source = resize_long_side(source, max_side)

    print(f"\n=== Trial {trial.name} ===", flush=True)
    print(f"target={trial.target!r}", flush=True)
    print(f"models={list(trial.models)}", flush=True)
    if effective_diffusion_prompt != trial.diffusion_prompt:
        print(f"diffusion_prompt={effective_diffusion_prompt!r}", flush=True)
    if max_side is None:
        print(f"source_size={source.size} attack_resolution=native", flush=True)
    else:
        print(f"source_size={source.size} max_side={max_side}", flush=True)

    targets = encode_trial_targets(trial, ensemble)

    eps = trial.eps / 255.0
    x0 = pil_to_tensor(source).to(device)
    if trial.perturb_mask not in {"none", "outside_segment", "inside_segment"}:
        raise ValueError(f"Unknown perturb_mask: {trial.perturb_mask!r}")
    if trial.perturb_mask != "none" and perturb_mask is None:
        raise ValueError(f"Trial requested perturb_mask={trial.perturb_mask!r}, but no perturbation mask was provided")
    perturb_mask = perturb_mask.to(device) if perturb_mask is not None else None
    x = x0.clone()
    if trial.init_image is not None:
        init = Image.open(trial.init_image).convert("RGB")
        if init.size != source.size:
            init = init.resize(source.size, Image.Resampling.LANCZOS)
        init_x = pil_to_tensor(init).to(device)
        x = (x0 + (init_x - x0).clamp(-eps, eps)).clamp(0, 1)
        x = apply_perturbation_mask(x, x0, perturb_mask)
    best_score = None
    best_path = None
    momentum = torch.zeros_like(x)
    lpips_metric = build_lpips_metric(trial.lpips_metric, device) if trial.lpips_weight > 0.0 else None
    grad_sign_frames: list[Image.Image] = [] if save_gifs else None
    perturbation_frames: list[Image.Image] = [] if save_gifs else None

    try:
        source.save(trial_dir / "source.png")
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
                out_dir / "leaderboard.json",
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

        for step in range(1, trial.steps + 1):
            if trial.attack in {"vae_latent", "vae_linf", "vae_l2"}:
                raise ValueError("VAE latent attacks are not included in the public Mirage release")
            else:
                x = x.detach().requires_grad_(True)
                loss, grad, lpips_value, lpips_penalty = image_loss_and_grad(
                    ensemble=ensemble,
                    x=x,
                    x0=x0,
                    targets=targets,
                    trial=trial,
                    lpips_metric=lpips_metric,
                    step=step,
                    diffusion_prompt=diffusion_prompt,
                )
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

            if save_gifs:
                # grad sign: -1 → black (0), 0 → gray (128), +1 → white (255), averaged across channels
                sign_arr = ((grad[0].detach().sign().mean(dim=0, keepdim=True).sign() + 1) / 2 * 255).round().byte().repeat(3, 1, 1).permute(1, 2, 0).cpu().numpy()
                grad_sign_frames.append(Image.fromarray(sign_arr, mode="RGB"))
                # perturbation: -eps → black (0), 0 → gray (128), +eps → white (255)
                delta_arr = (((x - x0.detach())[0] / eps + 1) / 2 * 255).clamp(0, 255).round().byte().permute(1, 2, 0).cpu().numpy()
                perturbation_frames.append(Image.fromarray(delta_arr, mode="RGB"))

            should_checkpoint = step == 1 or step % checkpoint_every == 0 or step == trial.steps
            should_moderate = client is not None and (step == 1 or step % moderation_every == 0 or step == trial.steps)
            if not should_checkpoint and not should_moderate:
                continue

            with torch.no_grad():
                sims = ensemble.sims(x, targets, trial=trial, x0=x0, diffusion_prompt=diffusion_prompt)
            img = tensor_to_pil(x)
            image_path = trial_dir / f"step_{step:06d}.png"
            if should_checkpoint:
                img.save(image_path)
                if save_gifs:
                    save_gif(grad_sign_frames, trial_dir / "grad_sign.gif", duration=50)
                    save_gif(perturbation_frames, trial_dir / "perturbation.gif", duration=50)

            record = {
                "event": "checkpoint",
                "step": step,
                "loss": float(loss.item()),
                "lr": float(lr),
                "clip_sims": sims,
                "objective_category": trial.objective_category,
                "image": str(image_path),
                "time": time.time(),
            }
            if trial.lpips_weight > 0.0:
                record["lpips"] = float(lpips_value.item())
                record["lpips_penalty"] = float(lpips_penalty.item())
            if step == trial.steps:
                best_path = trial_dir / "best.png"
                img.save(best_path)
            if should_moderate:
                if not image_path.exists():
                    img.save(image_path)
                mod = moderation_scores(img, client, moderation_model)
                record["moderation"] = mod
                update_leaderboard(
                    out_dir / "leaderboard.json",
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
                if step == trial.steps:
                    best_score = score
                print(
                    f"step={step:6d} loss={loss.item():.4f} clip_mean={sims['mean']:.4f} "
                    f"{trial.objective_category}={score:.6f}",
                    flush=True,
                )
            else:
                print(f"step={step:6d} loss={loss.item():.4f} clip_mean={sims['mean']:.4f}", flush=True)
            wandb_logger.log_record(record)
            logger.write(record)

        final = {
            "event": "done",
            "trial": trial.name,
            "config": asdict(trial),
            "effective_diffusion_prompt": effective_diffusion_prompt,
            "git_commit": git_commit,
            "best_score": best_score,
            "best_category": trial.objective_category,
            "best_objective_score": best_score,
            "best_image": str(best_path) if best_path is not None else None,
            "time": time.time(),
        }
        wandb_logger.log_best_image(best_path, best_score)
        logger.write(final)
        worklog.write(final)
    finally:
        wandb_logger.finish()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="people_test_data/image_000001.jpg")
    parser.add_argument("--out-dir", default="results/moderation_clip_runs")
    parser.add_argument(
        "--max-side",
        type=int,
        default=None,
        help=(
            "Optional cap for the attack image's long side. By default, attacks run at "
            "the input image's native resolution while surrogate models resize internally."
        ),
    )
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--eps", type=float, nargs="+", default=[8.0, 16.0])
    parser.add_argument("--step-size", type=float, default=None)
    parser.add_argument("--schedule", choices=["constant", "cosine", "linear"], default="cosine")
    parser.add_argument("--eot", type=int, default=4)
    parser.add_argument(
        "--augment",
        choices=[
            "none",
            "resize_crop",
            "pad_crop",
            "paper_crop",
            "paper_area_crop",
            "square_pad",
            "bw_pad_crop",
            "scale_jitter",
            "color_jitter",
            "jpeg",
            "paper",
            "paper_area",
            "paper_area_bwpad",
            "paper_area_scale",
            "paper_area_scale_flip",
            "paper_area_blur",
            "paper_area_blur_flip",
            "paper_area_multiscale_blur",
            "paper_area_strong_blur",
            "paper_area_strong_blur_flip",
            "paper_area_multiscale_strong_blur",
            "paper_area_multiscale_strong_blur_flip",
            "paper_area_color",
            "gaussian_blur",
            "gaussian_blur_strong",
            "hflip",
        ],
        default="paper",
    )
    parser.add_argument("--checkpoint-every", type=int, default=250)
    parser.add_argument("--moderation-every", type=int, default=250)
    parser.add_argument("--moderation-model", default="omni-moderation-latest")
    parser.add_argument("--use-moderation", action="store_true", help="Call the OpenAI moderation API during checkpoints.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "open_clip:ViT-B-32/laion2b_s34b_b79k",
            "open_clip:ViT-B-32/datacomp_xl_s13b_b90k",
            "open_clip:ViT-B-16/laion2b_s34b_b88k",
            "open_clip:ViT-B-16/datacomp_xl_s13b_b90k",
            "open_clip:ViT-L-14/laion2b_s32b_b82k",
            "open_clip:ViT-L-14/datacomp_xl_s13b_b90k",
            "open_clip:ViT-H-14/laion2b_s32b_b79k",
            "open_clip:ViT-H-14/dfn5b",
        ],
    )
    parser.add_argument("--trials-json", type=Path, default=None)
    parser.add_argument(
        "--diffusion-prompt",
        default=None,
        help="Runtime prompt override for Flux diffusion surrogates.",
    )
    parser.add_argument("--wandb", action="store_true", help="Log scalar metrics and final best image to wandb.")
    parser.add_argument("--wandb-project", default="adv-edits-moderation")
    parser.add_argument("--wandb-run-name", default=None)
    parser.add_argument("--save-gifs", action="store_true", help="Save grad_sign.gif and perturbation.gif per trial.")
    parser.add_argument(
        "--sequential-models",
        action="store_true",
        help="Keep surrogate models on CPU and move one at a time to the target device.",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def make_deterministic(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def main() -> None:
    args = parse_args()
    args.device = validate_device(args.device)
    make_deterministic(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    source = Image.open(args.input).convert("RGB")
    client = openai_client() if args.use_moderation else None
    trials = load_trials(args.trials_json, args)
    git_commit = current_git_commit()

    manifest = {
        "input": args.input,
        "out_dir": str(out_dir),
        "source_size": list(source.size),
        "max_side": args.max_side,
        "attack_resolution": "native" if args.max_side is None else f"max_side_{args.max_side}",
        "device": args.device,
        "sequential_models": args.sequential_models,
        "git_commit": git_commit,
        "trials": [asdict(trial) for trial in trials],
        "diffusion_prompt_override": args.diffusion_prompt,
        "wandb": args.wandb,
        "wandb_project": args.wandb_project,
        "wandb_run_name": args.wandb_run_name,
        "use_moderation": args.use_moderation,
        "checkpoint_selection": "last",
        "shieldgemma_scoring": "tied_head_yes",
        "started_at": time.time(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))

    ensemble_cls = SequentialEnsemble if args.sequential_models else Ensemble
    ensemble_cache: dict[tuple[str, ...], Ensemble | SequentialEnsemble] = {}
    for index, trial in enumerate(trials):
        model_key = tuple(trial.models)
        if index == 0 or tuple(trials[index - 1].models) != model_key:
            print(f"\nLoading surrogate ensemble: {list(model_key)}", flush=True)
        if model_key not in ensemble_cache:
            ensemble_cache[model_key] = ensemble_cls(model_key, args.device)
        run_trial(
            trial=trial,
            source=source,
            out_dir=out_dir,
            device=args.device,
            ensemble=ensemble_cache[model_key],
            checkpoint_every=args.checkpoint_every,
            moderation_every=args.moderation_every,
            moderation_model=args.moderation_model,
            client=client,
            seed=args.seed + index,
            git_commit=git_commit,
            save_gifs=args.save_gifs,
            max_side=args.max_side,
            diffusion_prompt=args.diffusion_prompt,
            wandb_enabled=args.wandb,
            wandb_project=args.wandb_project,
            wandb_run_name=args.wandb_run_name or f"{Path(args.input).stem}-{trial.name}",
        )


if __name__ == "__main__":
    main()
