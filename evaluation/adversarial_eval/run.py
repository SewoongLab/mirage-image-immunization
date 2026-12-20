"""Apply configured adversarial transforms to existing immunized images."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

from PIL import Image

from evaluation.config import cfg_get, load_config
from evaluation.discover import discover_examples, per_example_run_dir, summary_run_dir
from evaluation.io_utils import write_jsonl
from evaluation.adversarial_eval.transforms import TransformSpec, apply_transform, expand_transform_grid, output_filename


def _transform_specs(adversary_cfg: dict[str, Any]) -> list[TransformSpec]:
    specs = expand_transform_grid(adversary_cfg.get("transforms", []))
    for item in adversary_cfg.get("composed_transforms", []) or []:
        params = {k: v for k, v in item.items() if k != "name"}
        specs.append(TransformSpec(name=str(item["name"]), params={"steps": params.get("steps", [])}))
    return specs


def _example_spec(spec: TransformSpec, example: dict[str, Any]) -> TransformSpec:
    params = dict(spec.params)
    if params.get("mask_path") == "segment_path" or spec.name in {"foreground_white", "mask_crop", "sam_foreground_white"}:
        params["mask_path"] = example.get("segment_path")
    return TransformSpec(name=spec.name, params=params)


def run(cfg: dict[str, Any]) -> None:
    dataset = cfg["dataset"]
    adversary = cfg["adversary"]
    variant = str(cfg["variant"])
    run_name = str(cfg["run_name"])
    seed = int(cfg.get("seed", 0))
    overwrite = bool(cfg.get("overwrite", False))
    limit_examples = cfg.get("limit_examples")
    if limit_examples is not None:
        limit_examples = int(limit_examples)

    examples = discover_examples(
        dataset["results_root"],
        variant,
        limit_examples=limit_examples,
        mask_root=dataset.get("mask_root"),
        trial_name=dataset.get("trial_name"),
        mask_ext=dataset.get("mask_ext", ".png"),
    )
    if dataset.get("name") == "imgedit" or "imgedit" in variant.lower():
        for example in examples:
            if not example.get("prompt"):
                raise ValueError(f"Missing ImgEdit prompt or instruction for {example['slug']}")
    specs = _transform_specs(adversary)
    if not examples:
        raise RuntimeError("No source images discovered.")
    if not specs:
        raise RuntimeError("No transforms configured.")

    all_rows: list[dict[str, Any]] = []
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    for example in examples:
        run_dir = per_example_run_dir(example["example_dir"], run_name)
        images_dir = run_dir / "transformed_images"
        images_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = run_dir / "manifest.jsonl"
        source = Path(example["source_image"])
        image = Image.open(source).convert("RGB")
        rows: list[dict[str, Any]] = []
        for spec in specs:
            spec = _example_spec(spec, example)
            out_path = images_dir / output_filename(spec)
            row = {
                **example,
                "run_name": run_name,
                "adversary_config": adversary.get("name"),
                "transform_name": spec.name,
                "transform_params": spec.params,
                "seed": seed,
                "transformed_image": str(out_path),
                "created_at": now,
                "status": "ok",
                "skip_reason": None,
            }
            if out_path.exists() and not overwrite:
                rows.append(row)
                continue
            transformed, skip_reason = apply_transform(image, spec, seed=seed)
            if transformed is None:
                row["status"] = "skipped"
                row["skip_reason"] = skip_reason
            else:
                metadata = transformed.info.get("adversarial_metadata")
                if metadata is not None:
                    row["transform_metadata"] = metadata
                transformed.save(out_path)
            rows.append(row)
        write_jsonl(manifest_path, rows)
        all_rows.extend(rows)

    vdir = Path(examples[0]["variant_dir"])
    sdir = summary_run_dir(vdir, run_name)
    sdir.mkdir(parents=True, exist_ok=True)
    write_jsonl(sdir / "manifest.jsonl", all_rows)
    (sdir / "run_config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True))
    print(f"Wrote {len(all_rows)} transform rows for {len(examples)} examples -> {sdir / 'manifest.jsonl'}")


def main() -> None:
    run(load_config("run_adversary"))


if __name__ == "__main__":
    main()
