"""Base surrogate model API."""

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

OPENAI_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
OPENAI_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

class SurrogateModel:
    name: str
    image_size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]

    def __init__(self, device: str):
        self.device = device
        self.supports_text = True
        self.supports_image = True
        self.requires_target = True

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        mean = torch.tensor(self.mean, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
        std = torch.tensor(self.std, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
        return (x - mean) / std

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(
            x,
            size=(self.image_size, self.image_size),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
        return self.normalize(x)

    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def encode_text(self, text: str) -> torch.Tensor:
        raise NotImplementedError

    def score_image(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


def is_diffusion_surrogate(model: SurrogateModel) -> bool:
    return hasattr(model, "loss_and_grad") and hasattr(model, "score_against_target")
