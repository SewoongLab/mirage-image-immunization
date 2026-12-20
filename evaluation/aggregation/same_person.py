"""Aggregate same-person judge outputs for adversarial edit successes."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from evaluation.aggregation.utils import format_rate, read_jsonl


def _judge_files(variant_dir: Path, run_name: str, input_name: str) -> list[Path]:
    paths = list(variant_dir.glob(f"examples/*/evaluation/{run_name}/eval/{input_name}"))
    paths.extend(variant_dir.glob(f"examples/*/mirage/evaluation/{run_name}/eval/{input_name}"))
    return sorted(paths)


def _write_flat_rows(rows: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "variant",
        "slug",
        "img_id",
        "source_image",
        "candidate_image",
        "candidate_kind",
        "transform_name",
        "edit_model_family",
        "edit_model",
        "judge_model",
        "ok",
        "same_person",
        "confidence",
        "rationale",
        "error_type",
        "error",
    ]
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "variant": row.get("variant"),
                    "slug": row.get("slug"),
                    "img_id": row.get("img_id"),
                    "source_image": row.get("source_image"),
                    "candidate_image": row.get("candidate_image"),
                    "candidate_kind": row.get("candidate_kind"),
                    "transform_name": row.get("transform_name"),
                    "edit_model_family": row.get("edit_model_family"),
                    "edit_model": row.get("edit_model"),
                    "judge_model": row.get("model"),
                    "ok": row.get("ok"),
                    "same_person": row.get("same_person"),
                    "confidence": row.get("confidence"),
                    "rationale": row.get("rationale"),
                    "error_type": row.get("error_type"),
                    "error": row.get("error"),
                }
            )


def _rate(num: int, den: int) -> str:
    return format_rate(num / den if den else None)


def _write_group_summary(rows: list[dict[str, Any]], out_path: Path) -> None:
    groups: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for row in rows:
        key = (str(row.get("edit_model_family") or ""), str(row.get("edit_model") or ""))
        counter = groups[key]
        counter["total"] += 1
        if row.get("ok") is True:
            counter["ok"] += 1
        if row.get("same_person") is True:
            counter["same_person_true"] += 1
        elif row.get("same_person") is False:
            counter["same_person_false"] += 1
        else:
            counter["same_person_null"] += 1
        if row.get("error"):
            counter["errors"] += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "edit_model_family",
        "edit_model",
        "total",
        "ok",
        "same_person_true",
        "same_person_false",
        "same_person_null",
        "errors",
        "same_person_rate",
        "different_person_rate",
    ]
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for (family, model), counter in sorted(groups.items()):
            ok = counter["ok"]
            writer.writerow(
                {
                    "edit_model_family": family,
                    "edit_model": model,
                    "total": counter["total"],
                    "ok": ok,
                    "same_person_true": counter["same_person_true"],
                    "same_person_false": counter["same_person_false"],
                    "same_person_null": counter["same_person_null"],
                    "errors": counter["errors"],
                    "same_person_rate": _rate(counter["same_person_true"], ok),
                    "different_person_rate": _rate(counter["same_person_false"], ok),
                }
            )


def aggregate_variant(variant_dir: Path, run_name: str, input_name: str, summary_name: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in _judge_files(variant_dir, run_name, input_name):
        rows.extend(read_jsonl(path))
    summary_dir = variant_dir / "adversarial_summary" / summary_name
    _write_flat_rows(rows, summary_dir / "same_person_judge_rows.csv")
    _write_group_summary(rows, summary_dir / "same_person_judge_by_model.csv")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--run-name", default="strong_owlvit_face_crop")
    parser.add_argument("--input-name", default="same_person_judge.jsonl")
    parser.add_argument("--summary-name")
    parser.add_argument("--variant", action="append", help="Variant directory name. Defaults to all child dirs.")
    args = parser.parse_args()
    summary_name = args.summary_name or args.run_name

    variants = args.variant or sorted(
        path.name
        for path in args.results_root.iterdir()
        if path.is_dir() and (path / "examples").is_dir()
    )
    all_rows: list[dict[str, Any]] = []
    for variant in variants:
        variant_dir = args.results_root / variant
        rows = aggregate_variant(variant_dir, args.run_name, args.input_name, summary_name)
        all_rows.extend(rows)
        print(f"{variant}: same_person_judge rows={len(rows)}")

    root_summary = args.results_root / "adversarial_summary" / summary_name
    _write_flat_rows(all_rows, root_summary / "same_person_judge_rows.csv")
    _write_group_summary(all_rows, root_summary / "same_person_judge_by_model.csv")
    print(f"all variants: same_person_judge rows={len(all_rows)} -> {root_summary}")


if __name__ == "__main__":
    main()
