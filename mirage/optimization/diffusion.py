"""Diffusion and cached-gradient helpers."""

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

from mirage.config import TrialConfig
from mirage.io_utils import pil_to_tensor
from mirage.models.base import SurrogateModel, is_diffusion_surrogate

def diffusion_grad_multiplier(trial: TrialConfig, age: int) -> float:
    return trial.diffusion_grad_weight * (trial.diffusion_grad_decay ** max(0, age))


def uses_cached_surrogate_grads(trial: TrialConfig | None) -> bool:
    if trial is None:
        return False
    return (
        trial.surrogate_grad_selection != "all"
        or float(trial.surrogate_grad_decay) != 0.0
        or float(trial.surrogate_grad_probability) != 1.0
        or trial.surrogate_grad_model_every is not None
    )


def surrogate_grad_multiplier(trial: TrialConfig, age: int) -> float:
    return float(trial.surrogate_grad_decay) ** max(0, age)


def update_surrogate_grad_cache(
    cached: tuple[torch.Tensor, ...] | None,
    model_loss: torch.Tensor,
    grad: torch.Tensor,
    x: torch.Tensor,
    current_step: int,
    *,
    cpu: bool = False,
) -> tuple[torch.Tensor, ...]:
    device = torch.device("cpu") if cpu else x.device
    previous_grad = None
    previous_x = None
    previous_step = None
    if cached is not None:
        previous_grad = cached[1].detach().to(device).clone()
        previous_step = cached[2]
        previous_x = cached[3].detach().to(device).clone() if len(cached) >= 4 else None
    return (
        model_loss.detach().to(device).clone(),
        grad.detach().to(device).clone(),
        current_step,
        x.detach().to(device).clone(),
        previous_grad,
        previous_x,
        previous_step,
    )


def cached_surrogate_grad(
    trial: TrialConfig | None,
    cached: tuple[torch.Tensor, ...],
    x: torch.Tensor,
    current_step: int,
) -> torch.Tensor:
    grad_r = cached[1].to(x.device)
    last_refresh_step = cached[2]
    age = current_step - last_refresh_step
    if age == 0:
        return grad_r
    if trial is None:
        return torch.zeros_like(grad_r)
    stale_mode = getattr(trial, "surrogate_grad_stale_mode", "decay")
    if stale_mode == "decay":
        return surrogate_grad_multiplier(trial, age) * grad_r
    if stale_mode != "secant":
        raise ValueError(f"Unknown surrogate_grad_stale_mode: {stale_mode!r}")
    if len(cached) < 7 or cached[3] is None or cached[4] is None or cached[5] is None:
        return surrogate_grad_multiplier(trial, age) * grad_r

    x_r = cached[3].to(x.device)
    grad_b = cached[4].to(x.device)
    x_b = cached[5].to(x.device)
    # Secant stale mode extrapolates the latest gradient g_r = g(x_r)
    # using the previous refresh pair g_b = g(x_b). The scalar alpha is the
    # current displacement from x_r projected onto the refresh direction
    # x_b -> x_r, damped by surrogate_grad_secant_dampening.
    #   g_hat(x) = g_r + (g_r - g_b) * alpha
    #   alpha = <x_r - x_b, x - x_r> / (||x_r - x_b||^2 + dampening)
    dx_refresh = x_r - x_b
    dx_current = x - x_r
    numerator = (dx_refresh * dx_current).flatten(1).sum(dim=1)
    denominator = dx_refresh.square().flatten(1).sum(dim=1) + float(
        trial.surrogate_grad_secant_dampening
    )
    alpha = (numerator / denominator).view(-1, *([1] * (grad_r.ndim - 1)))
    return grad_r + (grad_r - grad_b) * alpha


def update_diffusion_grad_cache(
    cached: tuple[torch.Tensor, ...] | None,
    model_loss: torch.Tensor,
    grad: torch.Tensor,
    x: torch.Tensor,
    current_step: int,
    *,
    cpu: bool = False,
) -> tuple[torch.Tensor, ...]:
    return update_surrogate_grad_cache(
        cached,
        model_loss,
        grad,
        x,
        current_step,
        cpu=cpu,
    )


def cached_diffusion_grad(
    trial: TrialConfig | None,
    cached: tuple[torch.Tensor, ...],
    x: torch.Tensor,
    current_step: int,
) -> torch.Tensor:
    grad_r = cached[1].to(x.device)
    last_refresh_step = cached[2]
    age = current_step - last_refresh_step
    if trial is None:
        return torch.zeros_like(grad_r)
    if age == 0:
        return float(trial.diffusion_grad_weight) * grad_r

    stale_mode = getattr(trial, "surrogate_grad_stale_mode", "decay")
    if stale_mode == "decay":
        return diffusion_grad_multiplier(trial, age) * grad_r
    if stale_mode != "secant":
        raise ValueError(f"Unknown surrogate_grad_stale_mode: {stale_mode!r}")
    if len(cached) < 7 or cached[3] is None or cached[4] is None or cached[5] is None:
        return diffusion_grad_multiplier(trial, age) * grad_r

    x_r = cached[3].to(x.device)
    grad_b = cached[4].to(x.device)
    x_b = cached[5].to(x.device)
    dx_refresh = x_r - x_b
    dx_current = x - x_r
    numerator = (dx_refresh * dx_current).flatten(1).sum(dim=1)
    denominator = dx_refresh.square().flatten(1).sum(dim=1) + float(
        trial.surrogate_grad_secant_dampening
    )
    alpha = (numerator / denominator).view(-1, *([1] * (grad_r.ndim - 1)))
    return float(trial.diffusion_grad_weight) * (grad_r + (grad_r - grad_b) * alpha)

def resolve_diffusion_target(target_spec: Any, x0: torch.Tensor) -> torch.Tensor | int | float:
    if isinstance(target_spec, (int, float)):
        return target_spec
    if isinstance(target_spec, str):
        normalized = target_spec.strip().lower()
        if normalized in {"0", "zero", "zeros", "black"}:
            return 0
        if normalized in {"same", "input", "source", "original", "x0"}:
            return x0.detach().mul(2.0).sub(1.0)
        image_path = Path(target_spec)
        if image_path.exists():
            target = Image.open(image_path).convert("RGB")
            x0_size = (x0.shape[-1], x0.shape[-2])
            if target.size != x0_size:
                target = target.resize(x0_size, Image.Resampling.LANCZOS)
            return pil_to_tensor(target).to(x0.device).mul(2.0).sub(1.0)
    raise ValueError(
        "diffusion_target must be 0/'zero', 'same'/'input', or an existing image path; "
        f"got {target_spec!r}"
    )


def resolve_diffusion_prompt(trial: TrialConfig | None, diffusion_prompt: str | None = None) -> str:
    if diffusion_prompt:
        return diffusion_prompt
    if trial is not None:
        return trial.diffusion_prompt
    return "a photo"
