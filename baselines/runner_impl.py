"""Run baseline protections on metadata shards and save comparable outputs.

Examples:
  python baselines/run_baseline.py max_samples=10
  python baselines/run_baseline.py baseline=identity mode=attack
  python baselines/run_baseline.py blurguard.eps=8 results_dir=results/bg_eps8
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from PIL import Image
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from baselines.blurguard import BlurGuardPGDConfig, optimize_blurguard_tensor


KONTEXT_DEFAULTS = {
    "id": "black-forest-labs/FLUX.1-Kontext-dev",
    "num_inference_steps": 28,
    "guidance_scale": 2.5,
}
KLEIN_DEFAULTS = {
    "id": "black-forest-labs/FLUX.2-klein-4B",
    "num_inference_steps": 4,
    "guidance_scale": 1.0,
}

_SAM_MODEL = None


def _resolve_max_side(cfg: DictConfig) -> int | None:
    max_side = cfg.get("max_side")
    if max_side is None:
        return None
    max_side_int = int(max_side)
    return None if max_side_int <= 0 else max_side_int


def _resize_long_side(img: Image.Image, max_side: int | None) -> Image.Image:
    if max_side is None:
        return img.convert("RGB")
    w, h = img.size
    if max(w, h) <= max_side:
        return img.convert("RGB")
    scale = max_side / max(w, h)
    return img.convert("RGB").resize(
        (round(w * scale), round(h * scale)),
        Image.Resampling.LANCZOS,
    )


def _normalized_tensor_to_pil(image_tensor: torch.Tensor) -> Image.Image:
    image = image_tensor.detach().float().cpu()
    if image.ndim == 4:
        if image.shape[0] != 1:
            raise ValueError("Only batch size 1 is supported")
        image = image[0]
    array = (
        ((image + 1.0) / 2.0)
        .clamp(0.0, 1.0)
        .permute(1, 2, 0)
        .mul(255.0)
        .round()
        .to(torch.uint8)
        .numpy()
    )
    return Image.fromarray(array)


def _cfg_get(cfg: DictConfig, key: str, default: Any = None) -> Any:
    value = cfg.get(key, default)
    return default if value is None else value


def _resolve_model_cfg(cfg: DictConfig) -> dict[str, Any]:
    model_type = cfg.model.type
    if model_type not in {"flux2klein", "kontext"}:
        raise ValueError("model.type must be 'flux2klein' or 'kontext'")

    defaults = KONTEXT_DEFAULTS if model_type == "kontext" else KLEIN_DEFAULTS
    return {
        "type": model_type,
        "id": _cfg_get(cfg.model, "id", defaults["id"]),
        "device": _cfg_get(cfg.model, "device", "cuda"),
        "num_inference_steps": _cfg_get(
            cfg.model, "num_inference_steps", defaults["num_inference_steps"]
        ),
        "guidance_scale": _cfg_get(cfg.model, "guidance_scale", defaults["guidance_scale"]),
        "gradient_checkpointing": bool(_cfg_get(cfg.model, "gradient_checkpointing", False)),
    }


def _load_pipeline(model_cfg: dict[str, Any]):
    if model_cfg["type"] == "kontext":
        raise NotImplementedError(
            "model.type=kontext is not available in this checkout; only flux2klein "
            "has a local differentiable baseline implementation."
        )

    import diffusers

    from baselines.flux_2_klein_attack_impl import (
        attack_forward,
        preprocess_image,
        tensor_to_pil,
    )

    dtype = torch.float32
    device = str(model_cfg["device"])
    if device.startswith("cuda"):
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    pipe_cls = getattr(diffusers, "Flux2KleinPipeline")
    pipe = pipe_cls.from_pretrained(model_cfg["id"], torch_dtype=dtype).to(device)
    pipe.set_progress_bar_config(disable=True)
    if bool(model_cfg.get("gradient_checkpointing", False)):
        transformer = getattr(pipe, "transformer", None)
        if transformer is not None and hasattr(transformer, "enable_gradient_checkpointing"):
            transformer.enable_gradient_checkpointing()
        elif transformer is not None and hasattr(transformer, "gradient_checkpointing"):
            transformer.gradient_checkpointing = True
        else:
            print(
                "Warning: requested gradient checkpointing, but transformer does "
                "not expose a known checkpointing hook."
            )
    for component in pipe.components.values():
        if hasattr(component, "eval"):
            component.eval()
        if hasattr(component, "parameters"):
            for param in component.parameters():
                param.requires_grad_(False)

    return pipe, preprocess_image, attack_forward, tensor_to_pil


def _load_sam_model(cfg: DictConfig, device: str):
    global _SAM_MODEL
    if _SAM_MODEL is not None:
        return _SAM_MODEL

    checkpoint = cfg.sam.checkpoint
    if not checkpoint:
        raise ValueError(
            "sam.enabled=true requires sam.checkpoint=/path/to/sam_vit_*.pth"
        )
    checkpoint_path = Path(str(checkpoint)).expanduser()
    if not checkpoint_path.is_absolute():
        checkpoint_path = REPO_ROOT / checkpoint_path
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"SAM checkpoint not found: {checkpoint_path}")

    from segment_anything import sam_model_registry

    sam_model = sam_model_registry[str(cfg.sam.model_type)](checkpoint=str(checkpoint_path))
    sam_model.to(device=device)
    sam_model.eval()
    _SAM_MODEL = sam_model
    return _SAM_MODEL


def _generate_sam_masks(
    image: Image.Image,
    cfg: DictConfig,
    device: str,
) -> torch.Tensor | None:
    if not bool(cfg.sam.enabled):
        return None

    sam_model = _load_sam_model(cfg, device)
    from segment_anything import SamAutomaticMaskGenerator

    mask_generator = SamAutomaticMaskGenerator(
        model=sam_model,
        points_per_side=int(cfg.sam.points_per_side),
        pred_iou_thresh=float(cfg.sam.pred_iou_thresh),
        stability_score_thresh=float(cfg.sam.stability_score_thresh),
        crop_n_layers=int(cfg.sam.crop_n_layers),
        crop_n_points_downscale_factor=int(cfg.sam.crop_n_points_downscale_factor),
        min_mask_region_area=int(cfg.sam.min_mask_region_area),
    )
    masks = mask_generator.generate(np.asarray(image.convert("RGB")))
    if not masks:
        return None

    sorted_masks = sorted(masks, key=lambda item: item["area"])
    if cfg.sam.max_masks is not None:
        sorted_masks = sorted_masks[: int(cfg.sam.max_masks)]

    used_mask = np.zeros_like(sorted_masks[0]["segmentation"], dtype=np.uint8)
    mask_arrays = []
    for mask_info in sorted_masks:
        segmentation = mask_info["segmentation"]
        mask_array = np.where(segmentation, 1, 0).astype(np.uint8)
        mask_array = np.where(used_mask == 0, mask_array, 0)
        if mask_array.any():
            mask_arrays.append(mask_array)
            used_mask = np.where(mask_array > 0, 1, used_mask)

    unused_mask = np.where(used_mask == 0, 1, 0).astype(np.uint8)
    if unused_mask.any():
        mask_arrays.append(unused_mask)
    if not mask_arrays:
        return None

    return torch.tensor(np.stack(mask_arrays), dtype=torch.float32, device=device)


def _save_masks(masks: torch.Tensor | None, img_dir: str) -> None:
    if masks is None:
        return
    mask_dir = os.path.join(img_dir, "sam_masks")
    os.makedirs(mask_dir, exist_ok=True)
    for idx, mask in enumerate(masks.detach().cpu()):
        array = mask.squeeze().mul(255.0).clamp(0.0, 255.0).to(torch.uint8).numpy()
        Image.fromarray(array).save(os.path.join(mask_dir, f"mask_{idx:03d}.png"))


def _protect_image_tensor(
    image_tensor: torch.Tensor,
    cfg: DictConfig,
    pipe: Any,
    prompt: str,
    forward_kwargs: dict[str, Any],
    masks: torch.Tensor | None = None,
    seed_offset: int = 0,
) -> tuple[torch.Tensor, dict[str, object]]:
    baseline = cfg.baseline
    if baseline == "identity":
        return image_tensor.detach().clone(), {"baseline": "identity"}
    if baseline == "photoguard_vae":
        from baselines.flux_2_klein_attack_impl import pgd_vae

        protected, vae_decoded, final_loss = pgd_vae(
            pipe,
            image_tensor,
            step_size=float(cfg.photoguard_vae.step_size) / 255.0 * 2.0,
            iters=int(cfg.photoguard_vae.iters),
            eps=float(cfg.photoguard_vae.eps) / 255.0 * 2.0,
            attack_constraint=str(cfg.photoguard_vae.norm),
            grad_reps=int(cfg.photoguard_vae.grad_reps),
            target_image=0,
            schedule=str(cfg.photoguard_vae.schedule),
            min_step_size_factor=float(cfg.photoguard_vae.min_step_size_factor),
        )
        return protected, {
            "baseline": "photoguard_vae",
            "final_loss": final_loss,
            "vae_decoded_available": vae_decoded is not None,
        }
    if baseline == "photoguard_diffusion":
        if str(cfg.model.type) != "flux2klein":
            raise ValueError("photoguard_diffusion is only supported with model.type=flux2klein")
        from baselines.flux_2_klein_attack_impl import pgd

        target_image = _resolve_target_image(str(cfg.photoguard_diffusion.target_image), image_tensor)
        protected, last_image, final_loss = pgd(
            pipe,
            image_tensor,
            prompt=prompt,
            step_size=float(cfg.photoguard_diffusion.step_size) / 255.0 * 2.0,
            iters=int(cfg.photoguard_diffusion.iters),
            eps=float(cfg.photoguard_diffusion.eps) / 255.0 * 2.0,
            attack_constraint=str(cfg.photoguard_diffusion.norm),
            grad_reps=int(cfg.photoguard_diffusion.grad_reps),
            target_image=target_image,
            schedule=str(cfg.photoguard_diffusion.schedule),
            min_step_size_factor=float(cfg.photoguard_diffusion.min_step_size_factor),
            **forward_kwargs,
        )
        return protected, {
            "baseline": "photoguard_diffusion",
            "final_loss": final_loss,
            "last_image_available": last_image is not None,
        }
    if baseline == "photoguard_curvature":
        if str(cfg.model.type) != "flux2klein":
            raise ValueError("photoguard_curvature is only supported with model.type=flux2klein")
        from baselines.flux_2_klein_attack_impl import pgd_flatness

        target_image = _resolve_target_image(str(cfg.photoguard_curvature.target_image), image_tensor)
        protected, last_image, final_loss = pgd_flatness(
            pipe,
            image_tensor,
            prompt=prompt,
            step_size=float(cfg.photoguard_curvature.step_size) / 255.0 * 2.0,
            hessian_step_size=float(cfg.photoguard_curvature.hessian_step_size) / 255.0 * 2.0,
            curvature_regularizer=float(cfg.photoguard_curvature.curvature_regularizer),
            iters=int(cfg.photoguard_curvature.iters),
            eps=float(cfg.photoguard_curvature.eps) / 255.0 * 2.0,
            attack_constraint=str(cfg.photoguard_curvature.norm),
            target_image=target_image,
            schedule=str(cfg.photoguard_curvature.schedule),
            min_step_size_factor=float(cfg.photoguard_curvature.min_step_size_factor),
            **forward_kwargs,
        )
        return protected, {
            "baseline": "photoguard_curvature",
            "final_loss": final_loss,
            "last_image_available": last_image is not None,
        }
    if baseline != "blurguard":
        raise ValueError(
            "baseline must be 'blurguard', 'photoguard_vae', "
            "'photoguard_diffusion', 'photoguard_curvature', or 'identity'"
        )

    def encode_flux_latents(x: torch.Tensor) -> torch.Tensor:
        encoder_output = pipe.vae.encode(x.to(device=image_tensor.device, dtype=pipe.vae.dtype))
        if hasattr(encoder_output, "latent_dist"):
            latents = encoder_output.latent_dist.mode()
        elif hasattr(encoder_output, "latents"):
            latents = encoder_output.latents
        else:
            raise AttributeError("Could not read latents from Flux VAE encoder output")
        return latents

    seed = None if cfg.blurguard.seed is None else int(cfg.blurguard.seed) + seed_offset
    blur_cfg = BlurGuardPGDConfig(
        eps=float(cfg.blurguard.eps) / 255.0,
        steps=int(cfg.blurguard.steps),
        step_size=float(cfg.blurguard.step_size),
        learning_rate=float(cfg.blurguard.learning_rate),
        eps_sigma=float(cfg.blurguard.eps_sigma),
        sigma_weighting=float(cfg.blurguard.sigma_weighting),
        warmup_steps=int(cfg.blurguard.warmup_steps),
        seed=seed,
    )
    return optimize_blurguard_tensor(
        image_tensor,
        encode_latents=encode_flux_latents,
        config=blur_cfg,
        masks=masks,
    )


def _resolve_target_image(target_image: str, image_tensor: torch.Tensor) -> int | torch.Tensor:
    if target_image == "zeros":
        return 0
    if target_image == "same_as_source":
        return image_tensor.detach().clone()
    if target_image == "random":
        return torch.randn_like(image_tensor)
    raise ValueError("target_image must be 'zeros', 'same_as_source', or 'random'")


def _write_json(path: str | os.PathLike[str], payload: Any) -> None:
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def _resolve_local_image_path(path_value: str, metadata_path: Path) -> Path:
    path = Path(path_value)
    candidates = []
    if path.is_absolute():
        candidates.append(path)
    else:
        candidates.extend(
            [
                REPO_ROOT / path,
                metadata_path.parent / path,
            ]
        )
        parts = path.parts
        if len(parts) >= 3 and parts[0] == "data" and parts[1] == "magicbrush":
            candidates.append(REPO_ROOT / "test_data" / "magicbrush" / Path(*parts[2:]))

    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Could not resolve image path {path_value!r}. Tried: "
        + ", ".join(str(p) for p in candidates)
    )


def _row_instruction(row: dict[str, Any], cfg: DictConfig) -> str:
    for key in ("prompt", "instruction"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    default_instruction = cfg.dataset.get("default_instruction")
    if isinstance(default_instruction, str) and default_instruction.strip():
        return default_instruction.strip()

    raise ValueError(
        "Metadata row has no instruction/prompt and dataset.default_instruction is empty: "
        f"{row}"
    )


def _iter_magicbrush_examples(cfg: DictConfig):
    metadata_jsonl = cfg.dataset.get("metadata_jsonl")
    if metadata_jsonl:
        metadata_path = Path(str(metadata_jsonl)).expanduser()
        if not metadata_path.is_absolute():
            metadata_path = REPO_ROOT / metadata_path
        with open(metadata_path) as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                source_path = _resolve_local_image_path(row["source_path"], metadata_path)
                target_path = row.get("target_path")
                source_img = Image.open(source_path).convert("RGB")
                if target_path:
                    target_img = Image.open(
                        _resolve_local_image_path(target_path, metadata_path)
                    ).convert("RGB")
                else:
                    target_img = source_img.copy()
                instruction = _row_instruction(row, cfg)
                img_id = row.get("slug") or row.get("img_id") or source_path.stem
                yield {
                    "metadata": row,
                    "img_id": img_id,
                    "source_img": source_img,
                    "target_img": target_img,
                    "instruction": instruction,
                }
        return

    import datasets

    yield from datasets.load_dataset(
        cfg.dataset.name,
        split=cfg.dataset.split,
        streaming=bool(cfg.dataset.streaming),
    )


def run_attack(cfg: DictConfig) -> None:
    model_cfg = _resolve_model_cfg(cfg)
    pipe, preprocess_image, attack_forward, tensor_to_pil = _load_pipeline(model_cfg)
    max_side = _resolve_max_side(cfg)

    os.makedirs(cfg.results_dir, exist_ok=True)
    resolved_cfg = OmegaConf.to_container(cfg, resolve=True)
    _write_json(
        os.path.join(cfg.results_dir, "config.json"),
        {
            **resolved_cfg,
            "model": model_cfg,
            "resolved_max_side": max_side,
            "attack_resolution": "native" if max_side is None else f"max_side_{max_side}",
            "timestamp": datetime.now().isoformat(),
        },
    )

    magicbrush = _iter_magicbrush_examples(cfg)
    forward_kwargs = {
        "num_inference_steps": int(model_cfg["num_inference_steps"]),
        "guidance_scale": float(model_cfg["guidance_scale"]),
    }

    processed = 0
    for example in magicbrush:
        if cfg.max_samples is not None and processed >= int(cfg.max_samples):
            break

        img_id = str(example["img_id"])
        img_dir = os.path.join(cfg.results_dir, img_id)
        adv_path = os.path.join(img_dir, "adv.png")
        if bool(cfg.skip_existing) and os.path.exists(adv_path):
            print(f"Skipping {img_id} (already processed)")
            processed += 1
            continue

        os.makedirs(img_dir, exist_ok=True)
        original_source_pil = example["source_img"].convert("RGB")
        source_pil = _resize_long_side(original_source_pil, max_side)
        gt_pil = _resize_long_side(example["target_img"].convert("RGB"), max_side)
        instruction = example["instruction"]

        print(f"\n[{processed + 1}] Running {cfg.baseline} on {img_id}: {instruction[:60]}...")
        if source_pil.size != original_source_pil.size:
            print(
                f"  resized source {original_source_pil.size} -> {source_pil.size} "
                f"(max_side={max_side})"
            )
        elif max_side is None:
            print(f"  source size {source_pil.size} (native)")
        else:
            print(f"  source size {source_pil.size} (<= max_side={max_side})")

        image_tensor, _, _ = preprocess_image(source_pil, pipe)
        image_tensor = image_tensor.to(model_cfg["device"], dtype=pipe.vae.dtype)
        sam_image = _normalized_tensor_to_pil(image_tensor)
        masks = _generate_sam_masks(sam_image, cfg, model_cfg["device"])
        if bool(cfg.sam.save_masks):
            _save_masks(masks, img_dir)
        if masks is not None:
            print(f"  SAM masks: {masks.shape[0]}")

        protected_tensor, protection_log = _protect_image_tensor(
            image_tensor,
            cfg,
            pipe,
            prompt=instruction,
            forward_kwargs=forward_kwargs,
            masks=masks,
            seed_offset=processed,
        )
        with torch.no_grad():
            edited_tensor = attack_forward(
                pipe,
                protected_tensor,
                prompt=instruction,
                **forward_kwargs,
            )

        metadata = dict(example.get("metadata", {}))
        metadata.setdefault("slug", img_id)
        metadata.setdefault("img_id", img_id)
        metadata["prompt"] = instruction
        _write_json(os.path.join(img_dir, "metadata.json"), metadata)
        source_pil.save(os.path.join(img_dir, "orig.png"))
        gt_pil.save(os.path.join(img_dir, "gt.png"))
        tensor_to_pil(protected_tensor.cpu().float(), pipe).save(adv_path)
        tensor_to_pil(edited_tensor.cpu().float(), pipe).save(os.path.join(img_dir, "edited.png"))

        with open(os.path.join(img_dir, "edit_instruction.txt"), "w") as f:
            f.write(instruction)
        _write_json(
            os.path.join(img_dir, "attack_loss.json"),
            {
                "baseline": cfg.baseline,
                "final_loss": (
                    protection_log["adv_loss"][-1]
                    if protection_log.get("adv_loss")
                    else protection_log.get("final_loss")
                ),
                "protection_log": protection_log,
            },
        )
        _write_json(
            os.path.join(img_dir, "prompts_used.json"),
            {"train": [instruction], "test": []},
        )

        print(f"  Saved to {img_dir}")
        processed += 1

    print(f"\nCompleted {processed} samples -> {cfg.results_dir}")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_eval(results_dir: str) -> None:
    """Measure saved perturbations and prepare direct evaluation without API calls."""
    from evaluation.adversarial_eval.run import run as generate
    from evaluation.aggregation.summarize import run as summarize
    from evaluation.discover import discover_examples

    root = Path(results_dir).resolve()
    dataset = {"results_root": str(root.parent)}
    examples = discover_examples(root.parent, root.name)
    if not examples:
        raise ValueError(f"No baseline outputs found in {root}")
    metrics = {}
    for row in examples:
        protected = Path(row["source_image"])
        with Image.open(protected.parent / "orig.png") as source, Image.open(protected) as adv:
            entry = {"source_size": source.size, "protected_size": adv.size}
            if source.size == adv.size:
                delta = np.asarray(adv.convert("RGB"), dtype=np.int16) - np.asarray(source.convert("RGB"), dtype=np.int16)
                entry["linf_pixels"] = int(np.abs(delta).max())
                entry["mean_absolute_pixels"] = float(np.abs(delta).mean())
            else:
                entry["skipped"] = "Flux preprocessing changed the image dimensions"
        metrics[row["slug"]] = entry
    _write_json(root / "perturbation_metrics.json", metrics)
    config = {
        "dataset": dataset,
        "variant": root.name,
        "run_name": "direct",
        "adversary": {"name": "identity", "transforms": [{"name": "identity"}]},
        "overwrite": True,
    }
    generate(config)
    summarize(config)


@hydra.main(
    version_base=None,
    config_path="configs",
    config_name="baseline",
)
def main(cfg: DictConfig) -> None:
    if cfg.mode not in {"attack", "eval", "both"}:
        raise ValueError("mode must be 'attack', 'eval', or 'both'")
    if cfg.mode in {"attack", "both"}:
        run_attack(cfg)
    if cfg.mode in {"eval", "both"}:
        run_eval(str(cfg.results_dir))


if __name__ == "__main__":
    main()
