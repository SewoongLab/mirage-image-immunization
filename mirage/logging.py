"""Experiment logging helpers."""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import random
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from mirage.evaluation.moderation import moderation_objective_score

class JsonlLogger:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: dict) -> None:
        with self.path.open("a") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")


def _flatten_numeric(prefix: str, value: Any, out: dict[str, float | int | bool]) -> None:
    if isinstance(value, bool):
        out[prefix] = value
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        out[prefix] = float(value)
    elif isinstance(value, dict):
        for key, child in value.items():
            if isinstance(key, str):
                child_prefix = f"{prefix}/{key}" if prefix else key
                _flatten_numeric(child_prefix, child, out)


class WandbLogger:
    def __init__(
        self,
        enabled: bool,
        project: str,
        run_name: str | None,
        config: dict[str, Any],
    ):
        self.run = None
        self._wandb = None
        if not enabled:
            return
        try:
            import wandb
        except ImportError as exc:
            raise RuntimeError("wandb logging requested, but wandb is not installed") from exc
        self._wandb = wandb
        self.run = wandb.init(
            project=project,
            name=run_name,
            config=config,
            reinit="create_new",
        )

    def log_record(self, record: dict[str, Any]) -> None:
        if self.run is None:
            return
        metrics: dict[str, float | int | bool] = {}
        for key in ("loss", "lr", "lpips", "lpips_penalty", "batch_size"):
            if key in record:
                _flatten_numeric(key, record[key], metrics)
        if "clip_sims" in record:
            _flatten_numeric("clip_sims", record["clip_sims"], metrics)
        if "moderation" in record:
            category = record.get("objective_category")
            if isinstance(category, str):
                metrics[f"moderation/{category}"] = moderation_objective_score(record["moderation"], category)
        step = int(record.get("step", 0))
        self.run.log(metrics, step=step)

    def log_best_image(self, path: str | Path | None, score: float | None = None) -> None:
        if self.run is None or path is None:
            return
        image_path = Path(path)
        if not image_path.exists():
            return
        payload: dict[str, Any] = {"best_image": self._wandb.Image(str(image_path))}
        if score is not None:
            payload["best_score"] = float(score)
        self.run.log(payload)

    def finish(self) -> None:
        if self.run is not None:
            self.run.finish()
