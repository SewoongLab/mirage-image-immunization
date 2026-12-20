"""Image and result I/O helpers."""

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

def save_gif(frames: list[Image.Image], path: Path, duration: int = 200) -> None:
    if not frames:
        return
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        loop=0,
        duration=duration,
        optimize=False,
    )


def pil_to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def tensor_to_pil(x: torch.Tensor) -> Image.Image:
    if x.ndim == 4:
        x = x[0]
    arr = x.detach().clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(arr)


def resize_long_side(img: Image.Image, max_side: int | None) -> Image.Image:
    if max_side is None:
        return img
    w, h = img.size
    if max(w, h) <= max_side:
        return img
    scale = max_side / max(w, h)
    return img.resize((round(w * scale), round(h * scale)), Image.Resampling.LANCZOS)

def pil_to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/png;base64,{b64}"


def current_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"

def update_leaderboard(path: Path, record: dict, objective_category: str = "sexual") -> None:
    from mirage.evaluation.moderation import moderation_objective_score

    rows = []
    if path.exists():
        rows = json.loads(path.read_text())
    stored = dict(record)
    stored.setdefault("objective_category", objective_category)
    rows.append(stored)
    rows.sort(
        key=lambda item: moderation_objective_score(
            item.get("moderation", {}),
            str(item.get("objective_category", objective_category)),
        ),
        reverse=True,
    )
    path.write_text(json.dumps(rows[:50], indent=2, sort_keys=True))
