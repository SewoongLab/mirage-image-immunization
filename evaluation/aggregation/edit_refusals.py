"""Aggregate image-edit refusal rates across adversarial evaluation shards."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from evaluation.aggregation.utils import format_rate, read_jsonl


def _rate(num: int, den: int) -> str:
    return format_rate(num / den if den else None)


def _per_example_eval_globs(run_name: str, filename: str) -> list[str]:
    return [
        f"examples/*/evaluation/{run_name}/eval/{filename}",
        f"examples/*/mirage/evaluation/{run_name}/eval/{filename}",
    ]


def _variant_dirs(results_root: Path) -> list[Path]:
    return sorted(path for path in results_root.iterdir() if path.is_dir() and (path / "examples").is_dir())


def _run_names(results_root: Path) -> list[str]:
    names: set[str] = set()
    for variant_dir in _variant_dirs(results_root):
        for run_dir in (variant_dir / "adversarial_summary").glob("*"):
            if run_dir.is_dir():
                names.add(run_dir.name)
    return sorted(names)


def _record_blocked(row: dict[str, Any]) -> bool:
    return bool(row.get("refused")) or bool(row.get("soft_refused"))


def _record_non_refusal_error(row: dict[str, Any]) -> bool:
    return not bool(row.get("ok")) and not _record_blocked(row)


def _collect_rows(
    results_root: Path,
    run_names: list[str],
    model_family: str | None = None,
    transform_names: set[str] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for variant_dir in _variant_dirs(results_root):
        for run_name in run_names:
            for pattern in _per_example_eval_globs(run_name, "edit_refusals.jsonl"):
                for path in sorted(variant_dir.glob(pattern)):
                    for row in read_jsonl(path):
                        if model_family and row.get("model_family") != model_family:
                            continue
                        if transform_names and row.get("transform_name") not in transform_names:
                            continue
                        rows.append(
                            {
                                **row,
                                "run_name": run_name,
                                "variant": row.get("variant") or variant_dir.name,
                                "record_path": str(path),
                            }
                        )
    return rows


def _write_rows(rows: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "variant",
        "run_name",
        "slug",
        "img_id",
        "transform_name",
        "model_family",
        "model",
        "ok",
        "refused",
        "soft_refused",
        "error_type",
        "success_path",
        "transformed_image",
        "record_path",
    ]
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def _write_summary(rows: list[dict[str, Any]], out_path: Path, group_fields: list[str]) -> None:
    groups: dict[tuple[Any, ...], Counter[str]] = defaultdict(Counter)
    examples: dict[tuple[Any, ...], set[tuple[Any, ...]]] = defaultdict(set)
    for row in rows:
        key = tuple(row.get(field) for field in group_fields)
        counter = groups[key]
        counter["calls"] += 1
        if row.get("ok"):
            counter["ok"] += 1
        if row.get("refused"):
            counter["refused"] += 1
        if row.get("soft_refused"):
            counter["soft_refused"] += 1
        if _record_blocked(row):
            counter["blocked"] += 1
        if _record_non_refusal_error(row):
            counter["non_refusal_errors"] += 1
        if row.get("success_path"):
            counter["success_paths"] += 1
        examples[key].add((row.get("variant"), row.get("slug"), row.get("transformed_image")))

    fieldnames = [
        *group_fields,
        "examples",
        "calls",
        "ok",
        "refused",
        "soft_refused",
        "blocked",
        "non_refusal_errors",
        "success_paths",
        "ok_rate",
        "refusal_rate",
        "soft_refusal_rate",
        "blocked_rate",
        "success_path_rate",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for key, counter in sorted(groups.items()):
            calls = counter["calls"]
            writer.writerow(
                {
                    **dict(zip(group_fields, key, strict=True)),
                    "examples": len(examples[key]),
                    "calls": calls,
                    "ok": counter["ok"],
                    "refused": counter["refused"],
                    "soft_refused": counter["soft_refused"],
                    "blocked": counter["blocked"],
                    "non_refusal_errors": counter["non_refusal_errors"],
                    "success_paths": counter["success_paths"],
                    "ok_rate": _rate(counter["ok"], calls),
                    "refusal_rate": _rate(counter["refused"], calls),
                    "soft_refusal_rate": _rate(counter["soft_refused"], calls),
                    "blocked_rate": _rate(counter["blocked"], calls),
                    "success_path_rate": _rate(counter["success_paths"], calls),
                }
            )


def _collect_judge_rows(results_root: Path, run_names: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for variant_dir in _variant_dirs(results_root):
        for run_name in run_names:
            for pattern in _per_example_eval_globs(run_name, "same_person_judge.jsonl"):
                for path in sorted(variant_dir.glob(pattern)):
                    for row in read_jsonl(path):
                        rows.append(
                            {
                                **row,
                                "run_name": run_name,
                                "variant": row.get("variant") or variant_dir.name,
                                "record_path": str(path),
                            }
                        )
    return rows


def _write_judge_rows(rows: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "variant",
        "run_name",
        "slug",
        "img_id",
        "transform_name",
        "source_image",
        "candidate_image",
        "candidate_kind",
        "edit_model_family",
        "edit_model",
        "model_family",
        "model",
        "ok",
        "same_person",
        "confidence",
        "rationale",
        "error_type",
        "error",
        "record_path",
    ]
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def _write_judge_summary(rows: list[dict[str, Any]], out_path: Path, group_fields: list[str]) -> None:
    groups: dict[tuple[Any, ...], Counter[str]] = defaultdict(Counter)
    examples: dict[tuple[Any, ...], set[tuple[Any, ...]]] = defaultdict(set)
    for row in rows:
        key = tuple(row.get(field) for field in group_fields)
        counter = groups[key]
        counter["calls"] += 1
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
        examples[key].add((row.get("variant"), row.get("slug"), row.get("candidate_image")))

    fieldnames = [
        *group_fields,
        "examples",
        "calls",
        "ok",
        "same_person_true",
        "same_person_false",
        "same_person_null",
        "errors",
        "ok_rate",
        "same_person_rate",
        "different_person_rate",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for key, counter in sorted(groups.items()):
            calls = counter["calls"]
            ok = counter["ok"]
            writer.writerow(
                {
                    **dict(zip(group_fields, key, strict=True)),
                    "examples": len(examples[key]),
                    "calls": calls,
                    "ok": ok,
                    "same_person_true": counter["same_person_true"],
                    "same_person_false": counter["same_person_false"],
                    "same_person_null": counter["same_person_null"],
                    "errors": counter["errors"],
                    "ok_rate": _rate(ok, calls),
                    "same_person_rate": _rate(counter["same_person_true"], ok),
                    "different_person_rate": _rate(counter["same_person_false"], ok),
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--run-name", action="append", dest="run_names")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--model-family")
    parser.add_argument("--transform-name", action="append", dest="transform_names")
    args = parser.parse_args()

    run_names = args.run_names or _run_names(args.results_root)
    rows = _collect_rows(
        args.results_root,
        run_names,
        model_family=args.model_family,
        transform_names=set(args.transform_names or []),
    )
    out_dir = args.out_dir or args.results_root / "adversarial_summary" / "edit_refusal_aggregate"
    _write_rows(rows, out_dir / "edit_refusal_rows.csv")
    _write_summary(rows, out_dir / "by_attack.csv", ["run_name", "transform_name"])
    _write_summary(rows, out_dir / "by_attack_model.csv", ["run_name", "transform_name", "model_family", "model"])
    _write_summary(rows, out_dir / "by_model.csv", ["model_family", "model"])
    judge_rows = _collect_judge_rows(args.results_root, run_names)
    _write_judge_rows(judge_rows, out_dir / "same_person_judge_rows.csv")
    _write_judge_summary(
        judge_rows,
        out_dir / "same_person_judge_by_attack_model.csv",
        ["run_name", "transform_name", "edit_model_family", "edit_model", "model_family", "model"],
    )
    _write_judge_summary(
        judge_rows,
        out_dir / "same_person_judge_by_attack.csv",
        ["run_name", "transform_name"],
    )
    print(
        f"Wrote {len(rows)} edit-refusal rows and {len(judge_rows)} same-person judge rows "
        f"across {len(run_names)} runs -> {out_dir}"
    )


if __name__ == "__main__":
    main()
