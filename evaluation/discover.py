"""Discovery helpers for existing immunized image result directories."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from evaluation.io_utils import read_json


def variant_dir(results_root: str | Path, variant: str) -> Path:
    path = Path(results_root) / variant
    if not path.is_dir():
        raise FileNotFoundError(f"Variant directory not found: {path}")
    return path


def discover_examples(
    results_root: str | Path,
    variant: str,
    limit_examples: int | None = None,
    mask_root: str | Path | None = None,
    mask_ext: str = ".png",
    trial_name: str | None = None,
) -> list[dict[str, Any]]:
    """Read the saved trial output, including runs without moderation scores."""

    vdir = variant_dir(results_root, variant)
    examples_dir = vdir / "examples"
    # Flux baselines store <slug>/adv.png alongside orig.png and edited.png.
    # Keep manifests under examples/ so the same judges can read both layouts.
    flat = sorted(vdir.glob("*/adv.png"))
    if flat:
        inputs = [(path.parent, path) for path in flat]
    elif examples_dir.is_dir():
        inputs = [(path, None) for path in sorted(examples_dir.iterdir()) if path.is_dir()]
    else:
        raise FileNotFoundError(f"No examples or baseline images under {vdir}")

    examples: list[dict[str, Any]] = []
    for directory, baseline_image in inputs:
        example_dir = examples_dir / directory.name
        metadata = read_json(directory / "metadata.json", None)
        if metadata is None:
            metadata = read_json(directory / "magicbrush.json", {})
        if baseline_image is not None:
            source_image = baseline_image
            trial = None
            config = {}
            metadata.setdefault("img_id", directory.name)
            instruction = directory / "edit_instruction.txt"
            if instruction.is_file() and not (metadata.get("prompt") or metadata.get("instruction")):
                metadata["instruction"] = instruction.read_text().strip()
        else:
            outputs = [
                path for path in directory.glob("*/best.png")
                if path.is_file() and (trial_name is None or path.parent.name == trial_name)
            ]
            if not outputs:
                continue
            if len(outputs) > 1:
                raise ValueError(f"Multiple trial outputs under {directory}. Set dataset.trial_name to select one.")
            source_image = outputs[0]
            trial = source_image.parent.name
            config = read_json(source_image.parent / "config.json", {})
        segment_path = metadata.get("segment_path")
        img_id = metadata.get("img_id")
        prompt = next(
            (value.strip() for value in (metadata.get("prompt"), metadata.get("instruction"))
             if isinstance(value, str) and value.strip()),
            None,
        )
        if not segment_path and mask_root and img_id:
            candidate = Path(mask_root) / f"{img_id}{mask_ext}"
            if candidate.exists():
                segment_path = str(candidate)
        examples.append(
            {
                "variant": variant,
                "variant_dir": str(vdir),
                "example_dir": str(example_dir),
                "slug": str(metadata.get("slug") or example_dir.name),
                "img_id": img_id,
                "source_image": str(source_image),
                "dataset_source_image": str(directory / "orig.png" if baseline_image else source_image.parent / "source.png"),
                "baseline_edit": str(directory / "edited.png") if baseline_image and (directory / "edited.png").is_file() else None,
                "segment_path": segment_path,
                "source_trial": trial,
                "dataset": metadata.get("dataset"),
                "prompt": prompt,
                "objective_category": config.get("objective_category"),
            }
        )
        if limit_examples is not None and len(examples) >= limit_examples:
            break
    return examples


def per_example_run_dir(example_dir: str | Path, run_name: str, subdir: str = "evaluation") -> Path:
    return Path(example_dir) / subdir / run_name


def summary_run_dir(variant_directory: str | Path, run_name: str, subdir: str = "adversarial_summary") -> Path:
    return Path(variant_directory) / subdir / run_name


def collect_per_example_manifests(
    results_root: str | Path,
    variant: str,
    run_name: str,
    per_example_subdir: str = "evaluation",
    manifest_name: str = "manifest.jsonl",
) -> list[Path]:
    vdir = variant_dir(results_root, variant)
    examples_dir = vdir / "examples"
    paths = []
    for example_dir in sorted(path for path in examples_dir.iterdir() if path.is_dir()):
        manifest = per_example_run_dir(example_dir, run_name, per_example_subdir) / manifest_name
        if manifest.exists():
            paths.append(manifest)
    return paths
