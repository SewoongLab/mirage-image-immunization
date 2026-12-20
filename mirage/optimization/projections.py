"""Perturbation projection and masking helpers."""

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

def project_linf(x: torch.Tensor, x0: torch.Tensor, eps: float) -> torch.Tensor:
    return torch.max(torch.min(x, x0 + eps), x0 - eps).clamp(0, 1)


def project_l2(x: torch.Tensor, x0: torch.Tensor, eps: float) -> torch.Tensor:
    delta = x - x0
    flat = delta.flatten(1)
    norm = flat.norm(dim=1).clamp_min(1e-12)
    factor = torch.minimum(torch.ones_like(norm), torch.tensor(eps, device=x.device) / norm)
    delta = (flat * factor[:, None]).view_as(delta)
    return (x0 + delta).clamp(0, 1)


def apply_perturbation_mask(
    x: torch.Tensor,
    x0: torch.Tensor,
    allowed_mask: torch.Tensor | None,
) -> torch.Tensor:
    if allowed_mask is None:
        return x
    mask = allowed_mask.to(device=x.device, dtype=x.dtype)
    if mask.ndim == 3:
        mask = mask.unsqueeze(0)
    if mask.shape[1] == 1 and x.shape[1] != 1:
        mask = mask.expand(-1, x.shape[1], -1, -1)
    if mask.shape != x.shape:
        raise ValueError(f"Perturbation mask shape {tuple(mask.shape)} does not match image shape {tuple(x.shape)}")
    return (x0 + (x - x0) * mask).clamp(0, 1)


def filter_perturbation(x: torch.Tensor, x0: torch.Tensor, mode: str, eps: float, attack: str) -> torch.Tensor:
    if mode == "none":
        return x
    raise ValueError(f"Unknown perturb_filter: {mode!r}. Public Mirage supports perturb_filter='none'.")
