"""Shared helpers for aggregating paper evaluation outputs."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from typing import Any

from evaluation.io_utils import read_jsonl, write_jsonl


def group_rows(
    rows: Iterable[dict[str, Any]],
    key_fn: Callable[[dict[str, Any]], tuple[Any, ...]],
) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[key_fn(row)].append(row)
    return dict(groups)


def rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def format_rate(value: float | None) -> str:
    return "" if value is None else f"{value:.6f}"


__all__ = ["format_rate", "group_rows", "rate", "read_jsonl", "write_jsonl"]
