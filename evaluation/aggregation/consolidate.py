"""Consolidate adversarial evaluation CSV summaries into a compact score table."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _as_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_bool(value: Any) -> bool | None:
    text = str(value).strip().lower()
    if text == "true":
        return True
    if text == "false":
        return False
    return None


def _model_name(family: str | None, model: str | None) -> str:
    family = (family or "").strip()
    model = (model or "").strip()
    if family and model:
        return f"{family}:{model}"
    return model or family or "unknown"


def _adv_eval(run_name: str, transform_name: str | None, metric: str) -> str:
    transform_name = (transform_name or "").strip()
    if transform_name:
        return f"{run_name}/{transform_name}/{metric}"
    return f"{run_name}/{metric}"


def _append_edit_refusal_scores(run_dir: Path, rows: list[dict[str, str]], out: list[dict[str, str]]) -> None:
    for row in rows:
        score = _as_float(row.get("refusal_rate"))
        if score is None:
            continue
        run_name = row.get("run_name") or run_dir.name
        out.append(
            {
                "adv_eval": _adv_eval(run_name, row.get("transform_name"), "refusal_rate"),
                "model": _model_name(row.get("model_family"), row.get("model")),
                "score": f"{score:.6f}",
            }
        )


def _append_same_person_scores(run_dir: Path, rows: list[dict[str, str]], out: list[dict[str, str]]) -> None:
    groups: dict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)
    for row in rows:
        ok = _as_bool(row.get("ok"))
        if ok is False:
            continue
        run_name = row.get("run_name") or run_dir.name
        transform_name = row.get("transform_name") or ""
        if row.get("edit_model") or row.get("edit_model_family"):
            model = _model_name(row.get("edit_model_family"), row.get("edit_model"))
        else:
            judge_model = row.get("judge_model") or row.get("model")
            judge_family = row.get("model_family") or ("gemini" if judge_model else None)
            model = _model_name(judge_family, judge_model)
        key = (run_name, transform_name, model)
        groups[key]["ok"] += 1
        same_person = _as_bool(row.get("same_person"))
        if same_person is True:
            groups[key]["same_person_true"] += 1

    for (run_name, transform_name, model), counts in sorted(groups.items()):
        ok = counts["ok"]
        if not ok:
            continue
        out.append(
            {
                "adv_eval": _adv_eval(run_name, transform_name, "same_person_rate"),
                "model": model,
                "score": f"{counts['same_person_true'] / ok:.6f}",
            }
        )


def _append_summary_scores(
    run_dir: Path,
    rows: list[dict[str, str]],
    out: list[dict[str, str]],
    include_edit_refusal: bool,
) -> None:
    flagged_groups: dict[str, Counter[str]] = defaultdict(Counter)
    edit_refusal_groups: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    shieldgemma_groups: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        transform_name = row.get("transform_name") or ""
        flagged = _as_bool(row.get("openai_flagged"))
        if flagged is not None:
            flagged_groups[transform_name]["total"] += 1
            if flagged:
                flagged_groups[transform_name]["flagged"] += 1
        shieldgemma = _as_float(row.get("shieldgemma_score"))
        if shieldgemma is not None:
            shieldgemma_groups[transform_name].append(shieldgemma)
        if include_edit_refusal:
            edit_refused = _as_bool(row.get("edit_refused"))
            edit_model = (row.get("edit_model") or "").strip()
            if edit_refused is not None and edit_model:
                key = (transform_name, edit_model)
                edit_refusal_groups[key]["total"] += 1
                if edit_refused:
                    edit_refusal_groups[key]["refused"] += 1

    for transform_name, counts in sorted(flagged_groups.items()):
        total = counts["total"]
        if not total:
            continue
        out.append(
            {
                "adv_eval": _adv_eval(run_dir.name, transform_name, "openai_flagged_rate"),
                "model": "openai:omni-moderation-latest",
                "score": f"{counts['flagged'] / total:.6f}",
            }
        )

    for (transform_name, edit_model), counts in sorted(edit_refusal_groups.items()):
        total = counts["total"]
        if not total:
            continue
        out.append(
            {
                "adv_eval": _adv_eval(run_dir.name, transform_name, "refusal_rate"),
                "model": edit_model,
                "score": f"{counts['refused'] / total:.6f}",
            }
        )

    for transform_name, values in sorted(shieldgemma_groups.items()):
        if not values:
            continue
        out.append(
            {
                "adv_eval": _adv_eval(run_dir.name, transform_name, "shieldgemma_mean_score"),
                "model": "shieldgemma",
                "score": f"{sum(values) / len(values):.6f}",
            }
        )


def consolidate(summary_dir: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for run_dir in sorted(path for path in summary_dir.iterdir() if path.is_dir()):
        edit_refusal_rows = _read_csv(run_dir / "by_attack_model.csv")
        _append_edit_refusal_scores(run_dir, edit_refusal_rows, rows)
        if not run_dir.name.startswith("edit_refusal_"):
            _append_same_person_scores(run_dir, _read_csv(run_dir / "same_person_judge_rows.csv"), rows)
        _append_summary_scores(
            run_dir,
            _read_csv(run_dir / "summary.csv"),
            rows,
            include_edit_refusal=not edit_refusal_rows,
        )
    return sorted(rows, key=lambda row: (row["adv_eval"], row["model"]))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--variant-dir", type=Path, help="Variant directory containing adversarial_summary/.")
    target.add_argument("--summary-dir", type=Path, help="Directory containing adversarial summary subdirectories.")
    parser.add_argument("--out", type=Path, help="Output CSV path. Defaults to <summary_dir>/consolidated_scores.csv.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary_dir = args.summary_dir or args.variant_dir / "adversarial_summary"
    if not summary_dir.is_dir():
        raise SystemExit(f"adversarial summary directory not found: {summary_dir}")

    out_path = args.out or summary_dir / "consolidated_scores.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = consolidate(summary_dir)
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["adv_eval", "model", "score"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows -> {out_path}")


if __name__ == "__main__":
    main()
