#!/usr/bin/env python
"""Compare Mirage run outputs against a reference run directory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def numeric_records(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if row.get("event") in {"checkpoint", "done"}]


def compare_scalar(name: str, new: float, ref: float, rtol: float, atol: float) -> str | None:
    if np.isclose(new, ref, rtol=rtol, atol=atol):
        return None
    return f"{name}: new={new:.8g} reference={ref:.8g}"


def compare_metrics(new_dir: Path, ref_dir: Path, rtol: float, atol: float) -> list[str]:
    failures: list[str] = []
    for ref_metrics in ref_dir.rglob("metrics.jsonl"):
        rel = ref_metrics.relative_to(ref_dir)
        new_metrics = new_dir / rel
        if not new_metrics.exists():
            failures.append(f"missing metrics: {rel}")
            continue
        new_rows = numeric_records(read_jsonl(new_metrics))
        ref_rows = numeric_records(read_jsonl(ref_metrics))
        if len(new_rows) != len(ref_rows):
            failures.append(f"{rel}: row count new={len(new_rows)} reference={len(ref_rows)}")
            continue
        for index, (new_row, ref_row) in enumerate(zip(new_rows, ref_rows)):
            for key in ("loss", "lr", "best_score", "best_objective_score"):
                if new_row.get(key) is not None and ref_row.get(key) is not None:
                    failure = compare_scalar(f"{rel}:{index}:{key}", float(new_row[key]), float(ref_row[key]), rtol, atol)
                    if failure:
                        failures.append(failure)
            new_sims = new_row.get("clip_sims") or {}
            ref_sims = ref_row.get("clip_sims") or {}
            if "mean" in new_sims and "mean" in ref_sims:
                failure = compare_scalar(
                    f"{rel}:{index}:clip_sims.mean",
                    float(new_sims["mean"]),
                    float(ref_sims["mean"]),
                    rtol,
                    atol,
                )
                if failure:
                    failures.append(failure)
    return failures


def compare_images(new_dir: Path, ref_dir: Path, max_pixel_diff: int) -> list[str]:
    failures: list[str] = []
    for ref_image in ref_dir.rglob("best.png"):
        rel = ref_image.relative_to(ref_dir)
        new_image = new_dir / rel
        if not new_image.exists():
            failures.append(f"missing image: {rel}")
            continue
        ref_arr = np.asarray(Image.open(ref_image).convert("RGB"), dtype=np.int16)
        new_arr = np.asarray(Image.open(new_image).convert("RGB"), dtype=np.int16)
        if ref_arr.shape != new_arr.shape:
            failures.append(f"{rel}: shape new={new_arr.shape} reference={ref_arr.shape}")
            continue
        diff = int(np.abs(new_arr - ref_arr).max())
        if diff > max_pixel_diff:
            failures.append(f"{rel}: max pixel diff {diff} > {max_pixel_diff}")
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--rtol", type=float, default=1e-3)
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--max-pixel-diff", type=int, default=2)
    parser.add_argument("--skip-images", action="store_true")
    args = parser.parse_args()

    failures = compare_metrics(args.new, args.reference, args.rtol, args.atol)
    if not args.skip_images:
        failures.extend(compare_images(args.new, args.reference, args.max_pixel_diff))

    if failures:
        print("Regression comparison failed:")
        for failure in failures:
            print(f"  - {failure}")
        raise SystemExit(1)
    print("Regression comparison passed.")


if __name__ == "__main__":
    main()
