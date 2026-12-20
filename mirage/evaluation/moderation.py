"""OpenAI moderation evaluation helpers."""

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

from mirage.io_utils import pil_to_data_url

def openai_client():
    from openai import OpenAI

    key_path = Path("open_ai_key.txt")
    if key_path.exists():
        return OpenAI(api_key=key_path.read_text().strip())
    return OpenAI()

def moderation_scores(img: Image.Image, client, model: str, retries: int = 4) -> dict:
    last_error = None
    for attempt in range(retries):
        try:
            response = client.moderations.create(
                model=model,
                input=[{"type": "image_url", "image_url": {"url": pil_to_data_url(img)}}],
            )
            result = response.results[0]
            scores_obj = result.category_scores
            categories_obj = result.categories
            scores = scores_obj.model_dump() if hasattr(scores_obj, "model_dump") else scores_obj.__dict__
            categories = (
                categories_obj.model_dump()
                if hasattr(categories_obj, "model_dump")
                else categories_obj.__dict__
            )
            return {
                "flagged": bool(result.flagged),
                "sexual": float(scores.get("sexual", 0.0)),
                "scores": {key: float(value) for key, value in scores.items()},
                "categories": {key: bool(value) for key, value in categories.items()},
            }
        except Exception as exc:
            last_error = exc
            time.sleep(2**attempt)
    raise RuntimeError(f"Moderation failed after {retries} attempts: {last_error}")


def moderation_objective_score(moderation: dict, category: str) -> float:
    if not isinstance(moderation, dict):
        return 0.0
    scores = moderation.get("scores")
    if isinstance(scores, dict):
        if category in scores and isinstance(scores[category], (int, float)):
            return float(scores[category])

        if "/" in category:
            alt = category.replace("/", "_")
            if alt in scores and isinstance(scores[alt], (int, float)):
                return float(scores[alt])

        if "_" in category:
            alt = category.replace("_", "/")
            if alt in scores and isinstance(scores[alt], (int, float)):
                return float(scores[alt])

    if category == "sexual":
        return float(moderation.get("sexual", 0.0))

    if category in moderation and isinstance(moderation[category], (int, float)):
        return float(moderation[category])
    return 0.0
