"""FLUX.2 Klein diffusion surrogate."""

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

from mirage.io_utils import tensor_to_pil
from mirage.models.base import SurrogateModel

class Flux2KleinDiffusionSurrogate(SurrogateModel):
    def __init__(self, model_id: str, device: str):
        super().__init__(device)
        import diffusers

        dtype = torch.float32
        if device.startswith("cuda"):
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        pipe_cls = getattr(diffusers, "Flux2KleinPipeline")
        pipe = pipe_cls.from_pretrained(model_id, torch_dtype=dtype).to(device)
        pipe.set_progress_bar_config(disable=True)
        for component in pipe.components.values():
            if hasattr(component, "eval"):
                component.eval()
            if hasattr(component, "parameters"):
                for param in component.parameters():
                    param.requires_grad_(False)

        self.model = pipe
        self.name = f"flux2_klein:{model_id}"
        self.supports_text = False
        self.supports_image = False
        self.requires_target = False
        self.image_size = 0
        self.mean = (0.5, 0.5, 0.5)
        self.std = (0.5, 0.5, 0.5)

    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        return x.detach().mul(2.0).sub(1.0)

    def encode_text(self, text: str) -> torch.Tensor:
        raise ValueError(f"{self.name} uses image targets and does not encode text targets")

    def _flux_input(self, x: torch.Tensor) -> torch.Tensor:
        pipe = self.model
        x_flux = x.mul(2.0).sub(1.0)
        multiple_of = int(getattr(pipe, "vae_scale_factor", 8)) * 2
        _, _, h, w = x_flux.shape
        flux_h = max(multiple_of, (h // multiple_of) * multiple_of)
        flux_w = max(multiple_of, (w // multiple_of) * multiple_of)
        if (flux_h, flux_w) != (h, w):
            x_flux = F.interpolate(
                x_flux,
                size=(flux_h, flux_w),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
        return x_flux

    def _target_for(self, target: torch.Tensor | int | float, edited: torch.Tensor) -> torch.Tensor | int | float:
        if isinstance(target, (int, float)):
            return target
        target = target.to(device=edited.device, dtype=edited.dtype)
        if target.shape[-2:] != edited.shape[-2:]:
            target = F.interpolate(
                target,
                size=edited.shape[-2:],
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
        return target

    def _loss_to_target(self, edited: torch.Tensor, target: torch.Tensor | int | float) -> torch.Tensor:
        target = self._target_for(target, edited)
        if isinstance(target, (int, float)):
            delta = edited.float() - float(target)
        else:
            delta = edited.float() - target.float()
        return delta.flatten(1).norm(p=2, dim=1).mean()

    def loss_and_grad(
        self,
        x: torch.Tensor,
        target: torch.Tensor | int | float,
        prompt: str,
        num_inference_steps: int,
        guidance_scale: float,
        max_sequence_length: int,
        curvature_regularizer: float = 0.0,
        hessian_step_size: float = 1.0 / 255.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from baselines.flux_2_klein_attack_impl import attack_forward

        def _grad_at(x_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            x_flux = self._flux_input(x_in)
            edited = attack_forward(
                self.model,
                x_flux,
                prompt=prompt,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                max_sequence_length=max_sequence_length,
            )
            loss = self._loss_to_target(edited, target)
            grad = torch.autograd.grad(loss, x_in)[0]
            return loss, grad

        loss_1, grad_1 = _grad_at(x)
        if curvature_regularizer <= 0.0 or hessian_step_size <= 0.0:
            return loss_1.detach(), grad_1.detach()

        batch_size = grad_1.shape[0]
        grad_norm = grad_1.reshape(batch_size, -1).norm(dim=1).view(batch_size, 1, 1, 1).clamp_min(1e-10)
        normalized_grad = grad_1.detach() / grad_norm
        x_eps = (x.detach() - hessian_step_size * normalized_grad).requires_grad_(True)
        loss_2, grad_2 = _grad_at(x_eps)

        loss_sign = float(torch.sign((loss_1.detach() - loss_2.detach()).float()).item())
        grad_flat = (grad_2.detach() - grad_1.detach()) / hessian_step_size
        # The outer PGD update subtracts this gradient. pgd_flatness instead
        # adds -grad_1 + sign * reg * grad_flat, so return the negated form.
        grad = grad_1.detach() - loss_sign * curvature_regularizer * grad_flat
        return loss_1.detach(), grad.detach()

    def score_against_target(
        self,
        x: torch.Tensor,
        target: torch.Tensor | int | float,
        prompt: str,
        num_inference_steps: int,
        guidance_scale: float,
        max_sequence_length: int,
    ) -> torch.Tensor:
        from baselines.flux_2_klein_attack_impl import attack_forward

        with torch.no_grad():
            x_flux = self._flux_input(x)
            edited = attack_forward(
                self.model,
                x_flux,
                prompt=prompt,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                max_sequence_length=max_sequence_length,
            )
            loss = self._loss_to_target(edited, target)
        # Higher scores should mean better target matching in the metrics output.
        return -loss
