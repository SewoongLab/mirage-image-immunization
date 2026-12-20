"""PGD and surrogate-gradient optimization helpers."""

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
from mirage.models.base import SurrogateModel, is_diffusion_surrogate
from mirage.optimization.augmentations import augment_tensor
from mirage.optimization.diffusion import cached_diffusion_grad, cached_surrogate_grad, update_diffusion_grad_cache, update_surrogate_grad_cache, uses_cached_surrogate_grads

def _model_every_from_spec(model_name: str, spec: Any) -> int:
    if spec is None:
        return 1
    if isinstance(spec, int):
        return max(1, int(spec))
    if isinstance(spec, float):
        return max(1, int(spec))
    if isinstance(spec, dict):
        every = 1
        for pattern, value in spec.items():
            if str(pattern).lower() in model_name.lower():
                every = max(every, max(1, int(value)))
        return every
    raise ValueError("surrogate_grad_model_every must be null, a number, or a pattern->every mapping")


def selected_surrogate_model_indices(
    trial: TrialConfig | None,
    models: list[SurrogateModel],
    step: int | None,
) -> set[int]:
    standard_indices = [index for index, model in enumerate(models) if not is_diffusion_surrogate(model)]
    if not standard_indices:
        return set()
    if trial is None:
        return set(standard_indices)
    mode = trial.surrogate_grad_selection
    if mode not in {"all", "stochastic", "staggered"}:
        raise ValueError(f"Unknown surrogate_grad_selection: {mode!r}")
    current_step = int(step or 1)
    if mode == "all" or current_step == 1:
        return set(standard_indices)
    if mode == "staggered":
        selected = {
            index
            for index in standard_indices
            if (current_step - 1) % _model_every_from_spec(
                models[index].name,
                trial.surrogate_grad_model_every,
            )
            == 0
        }
    else:
        probability = float(trial.surrogate_grad_probability)
        if probability <= 0.0:
            selected = set()
        elif probability >= 1.0:
            selected = set(standard_indices)
        else:
            selected = {
                index
                for index in standard_indices
                if random.random() < probability
            }
        min_selected = min(max(0, int(trial.surrogate_grad_min_selected)), len(standard_indices))
        if len(selected) < min_selected:
            missing = [index for index in standard_indices if index not in selected]
            selected.update(random.sample(missing, k=min_selected - len(selected)))
    return selected


def standard_surrogate_model_loss(
    model: SurrogateModel,
    target: torch.Tensor | None,
    x: torch.Tensor,
    eot: int,
    augment: str,
) -> torch.Tensor:
    model_losses = []
    if model.requires_target:
        if target is None:
            raise ValueError(f"Missing target embedding for model {model.name}")
        target = target.to(x.device)
    for _ in range(max(1, eot)):
        x_aug = augment_tensor(x, augment)
        if model.requires_target:
            if callable(getattr(model, "loss", None)):
                model_losses.append(model.loss(x_aug, target))
            else:
                emb = model.encode_image(x_aug)
                model_losses.append(1.0 - (emb * target.detach()).sum(dim=-1).mean())
        else:
            model_losses.append(-model.score_image(x_aug))
    return torch.stack(model_losses).mean()

def scheduled_step(base: float, step: int, total: int, schedule: str) -> float:
    if schedule == "constant":
        return base
    if schedule == "cosine":
        return base * 0.5 * (1.0 + math.cos(math.pi * step / max(total - 1, 1)))
    if schedule == "linear":
        return base * (1.0 - step / max(total - 1, 1))
    raise ValueError(f"Unknown schedule: {schedule}")

def build_lpips_metric(metric_name: str, device: str):
    import pyiqa

    metric = pyiqa.create_metric(metric_name, device=device, as_loss=True)
    metric.eval()
    for param in metric.parameters():
        param.requires_grad_(False)
    return metric


def lpips_penalty_and_grad(
    x: torch.Tensor,
    x0: torch.Tensor,
    metric,
    weight: float,
    threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if weight <= 0.0 or metric is None:
        zero = x.new_tensor(0.0)
        return zero, zero, torch.zeros_like(x)
    lpips_value = metric(x, x0.detach()).mean()
    penalty = torch.relu(lpips_value - threshold) * weight
    if penalty.requires_grad:
        grad = torch.autograd.grad(penalty, x, retain_graph=False)[0]
    else:
        grad = torch.zeros_like(x)
    return lpips_value.detach(), penalty.detach(), grad.detach()


def image_loss_and_grad(
    ensemble,
    x: torch.Tensor,
    x0: torch.Tensor,
    targets: list[torch.Tensor],
    trial: TrialConfig,
    lpips_metric,
    step: int | None = None,
    diffusion_prompt: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if hasattr(ensemble, "loss_and_grad"):
        loss, grad = ensemble.loss_and_grad(
            x,
            targets,
            eot=trial.eot,
            augment=trial.augment,
            trial=trial,
            step=step,
            x0=x0,
            diffusion_prompt=diffusion_prompt,
        )
    else:
        loss = ensemble.loss(x, targets, eot=trial.eot, augment=trial.augment)
        grad = torch.autograd.grad(loss, x, retain_graph=False)[0]
    lpips_value, lpips_penalty, lpips_grad = lpips_penalty_and_grad(
        x=x,
        x0=x0,
        metric=lpips_metric,
        weight=trial.lpips_weight,
        threshold=trial.lpips_threshold,
    )
    if trial.lpips_weight > 0.0:
        grad = grad + lpips_grad
        loss = loss.detach() + lpips_penalty
    return loss, grad, lpips_value, lpips_penalty
