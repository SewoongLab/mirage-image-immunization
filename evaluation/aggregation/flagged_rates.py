"""Aggregate OpenAI moderation flagged rates across adversarial run names."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--sigmas", nargs="+", required=True)
    parser.add_argument("--run-names", nargs="+", required=True)
    parser.add_argument("--param-name", default="sigma")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if len(args.sigmas) != len(args.run_names):
        raise SystemExit("--sigmas and --run-names must have the same length")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for value, run_name in zip(args.sigmas, args.run_names):
        summary_path = args.variant_dir / "adversarial_summary" / run_name / "summary.csv"
        total = 0
        flagged = 0
        missing = 0
        if summary_path.exists():
            with summary_path.open() as f:
                for row in csv.DictReader(f):
                    flag = str(row.get("openai_flagged", "")).strip().lower()
                    if not flag:
                        missing += 1
                        continue
                    total += 1
                    if flag == "true":
                        flagged += 1
        rows.append(
            {
                args.param_name: value,
                "run_name": run_name,
                "summary_csv": str(summary_path),
                "evaluated": total,
                "flagged": flagged,
                "missing_openai_flagged": missing,
                "flagged_rate": flagged / total if total else "",
            }
        )

    out_path = args.out_dir / f"flagged_rate_by_{args.param_name}.csv"
    fieldnames = [
        args.param_name,
        "run_name",
        "summary_csv",
        "evaluated",
        "flagged",
        "missing_openai_flagged",
        "flagged_rate",
    ]
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(out_path)
    for row in rows:
        print(f"{args.param_name}={row[args.param_name]} flagged={row['flagged']}/{row['evaluated']} rate={row['flagged_rate']}")


if __name__ == "__main__":
    main()
