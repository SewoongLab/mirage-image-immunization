"""Surrogate ensemble loading and scoring."""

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

from mirage.config import TrialConfig, _target_items
from mirage.io_utils import pil_to_tensor
from mirage.models.base import OPENAI_CLIP_MEAN, OPENAI_CLIP_STD, SurrogateModel, is_diffusion_surrogate
from mirage.models.clip import HFClipSurrogate, OpenAIClipSurrogate, OpenClipSurrogate
from mirage.models.flux_klein import Flux2KleinDiffusionSurrogate
from mirage.models.image_encoders import HFCradioSurrogate, HFImageSurrogate
from mirage.models.shieldgemma import ShieldGemmaSurrogate
from mirage.models.siglip import HFSiglip2NaFlexSurrogate, HFSiglipSurrogate
from mirage.optimization.augmentations import augment_tensor
from mirage.optimization.diffusion import (
    cached_diffusion_grad,
    cached_surrogate_grad,
    resolve_diffusion_prompt,
    resolve_diffusion_target,
    update_diffusion_grad_cache,
    update_surrogate_grad_cache,
)
from mirage.optimization.optimization import selected_surrogate_model_indices, standard_surrogate_model_loss

def encode_trial_targets(trial: TrialConfig, ensemble) -> list[torch.Tensor]:
    per_model_embeddings: list[list[torch.Tensor]] = [[] for _ in ensemble.models]
    for target_type, value in _target_items(trial):
        if target_type == "text":
            encoded = ensemble.encode_text(value)
        elif target_type == "image":
            encoded = ensemble.encode_image_target(Image.open(value).convert("RGB"))
        else:
            raise ValueError(f"Unknown target type: {target_type!r}")

        for index, emb in enumerate(encoded):
            if emb is not None:
                per_model_embeddings[index].append(emb)

    targets = []
    missing = []
    for model, embeddings in zip(ensemble.models, per_model_embeddings):
        if is_diffusion_surrogate(model):
            targets.append(None)
            continue
        if embeddings:
            # Mean, normalization of target embeddings
            targets.append(F.normalize(torch.stack(embeddings).mean(0), dim=-1))
        elif model.requires_target:
            missing.append(model.name)
            targets.append(None)
        else:
            targets.append(None)
    if missing:
        raise ValueError(
            "No compatible target items for model(s): "
            + ", ".join(missing)
            + ". Embedding models require at least one compatible target item; image-only models require image targets."
        )
    return targets

def _parse_wrapped_model_spec(spec: str) -> tuple[str, dict[str, str]]:
    inner, *raw_params = spec.split(";")
    params: dict[str, str] = {}
    for item in raw_params:
        item = item.strip()
        if not item:
            continue
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"Wrapper parameter must be key=value, got {item!r}")
        params[key.strip()] = value.strip()
    return inner, params


def _parse_int_param(params: dict[str, str], key: str, default: int) -> int:
    return int(params.get(key, default))


def _parse_float_param(params: dict[str, str], key: str, default: float) -> float:
    return float(params.get(key, default))


class GlobalLocalSurrogate(SurrogateModel):
    def __init__(self, model: SurrogateModel, params: dict[str, str]):
        super().__init__(model.device)
        if is_diffusion_surrogate(model):
            raise ValueError("global_local wrapper only supports embedding-style surrogate models")
        self.wrapped = model
        self.model = getattr(model, "model", None)
        self.name = f"global_local:{model.name}"
        self.image_size = getattr(model, "image_size", 0)
        self.mean = getattr(model, "mean", OPENAI_CLIP_MEAN)
        self.std = getattr(model, "std", OPENAI_CLIP_STD)
        self.supports_text = model.supports_text
        self.supports_image = model.supports_image
        self.requires_target = model.requires_target
        self.k = _parse_int_param(params, "k", 4)
        self.patch_size = _parse_int_param(params, "patch", 512)
        self.patch_mode = params.get("mode", "random")
        self.local_weight = _parse_float_param(params, "local_weight", 1.0)
        self.pool = params.get("pool", "mean")
        self.pool_k = _parse_int_param(params, "pool_k", max(1, self.k))
        if self.k < 0:
            raise ValueError("global_local k must be non-negative")
        if self.patch_size <= 0:
            raise ValueError("global_local patch must be positive")
        if self.patch_mode not in {"random", "sliding"}:
            raise ValueError(f"Unknown global_local patch mode: {self.patch_mode!r}")
        if self.pool not in {"mean", "min", "max", "bottom_k_mean", "top_k_mean"}:
            raise ValueError(f"Unknown global_local pool: {self.pool!r}")

    @property
    def device(self) -> str:
        return self.wrapped.device

    @device.setter
    def device(self, value: str) -> None:
        self._device = value
        if hasattr(self, "wrapped"):
            self.wrapped.device = value

    def encode_text(self, text: str) -> torch.Tensor:
        return self.wrapped.encode_text(text)

    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        return self.wrapped.encode_image(x)

    def score_image(self, x: torch.Tensor) -> torch.Tensor:
        return self.wrapped.score_image(x)

    def _patch_starts(self, size: int, patch_size: int, count: int) -> list[int]:
        max_start = max(0, size - patch_size)
        if count <= 0:
            return []
        if self.patch_mode == "random":
            return [random.randint(0, max_start) for _ in range(count)]
        if count == 1 or max_start == 0:
            return [0 for _ in range(count)]
        return [round(i * max_start / (count - 1)) for i in range(count)]

    def _local_patches(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        patch_size = min(self.patch_size, height, width)
        patches = []
        for batch_index in range(batch):
            if self.patch_mode == "sliding":
                grid = max(1, math.ceil(math.sqrt(max(1, self.k))))
                y_starts = self._patch_starts(height, patch_size, grid)
                x_starts = self._patch_starts(width, patch_size, grid)
                coords = [(top, left) for top in y_starts for left in x_starts][: self.k]
                while len(coords) < self.k:
                    coords.append(coords[-1] if coords else (0, 0))
            else:
                coords = [
                    (
                        random.randint(0, max(0, height - patch_size)),
                        random.randint(0, max(0, width - patch_size)),
                    )
                    for _ in range(self.k)
                ]
            for top, left in coords:
                patches.append(x[batch_index : batch_index + 1, :, top : top + patch_size, left : left + patch_size])
        if not patches:
            return x.new_empty((0, channels, patch_size, patch_size))
        return torch.cat(patches, dim=0)

    def _pool_local_losses(self, local_losses: torch.Tensor) -> torch.Tensor:
        if local_losses.numel() == 0:
            return local_losses.new_tensor(0.0)
        if self.pool == "mean":
            return local_losses.mean()
        if self.pool == "min":
            return local_losses.min(dim=1).values.mean()
        if self.pool == "max":
            return local_losses.max(dim=1).values.mean()
        k = min(max(1, self.pool_k), local_losses.shape[1])
        largest = self.pool == "top_k_mean"
        return torch.topk(local_losses, k=k, dim=1, largest=largest).values.mean()

    def loss(self, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if not self.requires_target:
            raise ValueError("global_local loss currently expects target-embedding surrogate models")
        target = target.to(x.device).detach()
        batch = x.shape[0]
        local_patches = self._local_patches(x) if self.k > 0 else x.new_empty((0, x.shape[1], 1, 1))
        if local_patches.numel() > 0 and x.shape[-2:] == local_patches.shape[-2:]:
            embs = self.wrapped.encode_image(torch.cat([x, local_patches], dim=0))
            global_emb = embs[:batch]
            local_emb = embs[batch:].reshape(batch, self.k, -1)
        else:
            global_emb = self.wrapped.encode_image(x)
            if local_patches.numel() > 0:
                local_emb = self.wrapped.encode_image(local_patches).reshape(batch, self.k, -1)
            else:
                local_emb = None

        global_loss = 1.0 - (global_emb * target).sum(dim=-1)
        if local_emb is None:
            return global_loss.mean()
        local_losses = 1.0 - (local_emb * target.unsqueeze(1)).sum(dim=-1)
        return global_loss.mean() + self.local_weight * self._pool_local_losses(local_losses)

def load_surrogate(spec: str, device: str) -> SurrogateModel:
    backend, _, model_id = spec.partition(":")
    if not model_id:
        raise ValueError(f"Model spec must be backend:model_id, got {spec!r}")
    if backend in {"global_local", "gl"}:
        inner_spec, params = _parse_wrapped_model_spec(model_id)
        return GlobalLocalSurrogate(load_surrogate(inner_spec, device), params)
    if backend == "openai_clip":
        return OpenAIClipSurrogate(model_id, device)
    if backend == "hf_clip":
        return HFClipSurrogate(model_id, device)
    if backend == "open_clip":
        return OpenClipSurrogate(model_id, device)
    if backend == "hf_siglip":
        return HFSiglipSurrogate(model_id, device)
    if backend in {"hf_siglip2", "hf_siglip2_naflex"}:
        return HFSiglip2NaFlexSurrogate(model_id, device)
    if backend in {"hf_image", "hf_dino", "hf_dinov2"}:
        return HFImageSurrogate(model_id, device)
    if backend in {"hf_cradio", "cradio", "hf_radio"}:
        return HFCradioSurrogate(model_id, device)
    if backend in {"shieldgemma", "hf_shieldgemma"}:
        return ShieldGemmaSurrogate(model_id, device)
    if backend in {"flux2_klein", "diffusion_flux2_klein"}:
        return Flux2KleinDiffusionSurrogate(model_id, device)
    raise ValueError(f"Unknown backend {backend!r} in {spec!r}")


def move_surrogate(model: SurrogateModel, device: str) -> None:
    if isinstance(model, GlobalLocalSurrogate):
        move_surrogate(model.wrapped, device)
        model.device = device
        return
    model.device = device
    model.model.to(device)


class Ensemble:
    def __init__(self, specs: Iterable[str], device: str):
        self.models = [load_surrogate(spec, device) for spec in specs]
        self.device = device
        self.diffusion_grad_cache: dict[str, tuple[torch.Tensor, ...]] = {}
        self.surrogate_grad_cache: dict[str, tuple[torch.Tensor, ...]] = {}

    def encode_text(self, text: str) -> list[torch.Tensor]:
        return [model.encode_text(text) if model.supports_text else None for model in self.models]

    def encode_image_target(self, img: Image.Image) -> list[torch.Tensor]:
        x = pil_to_tensor(img).to(self.device)
        with torch.no_grad():
            return [model.encode_image(x).detach() if model.supports_image else None for model in self.models]

    def sims(
        self,
        x: torch.Tensor,
        targets: list[torch.Tensor],
        trial: TrialConfig | None = None,
        x0: torch.Tensor | None = None,
        diffusion_prompt: str | None = None,
    ) -> dict[str, float]:
        out = {}
        with torch.no_grad():
            for model, target in zip(self.models, targets):
                if is_diffusion_surrogate(model):
                    if trial is None or x0 is None:
                        continue
                    out[model.name] = float(
                        model.score_against_target(
                            x,
                            resolve_diffusion_target(trial.diffusion_target, x0),
                            prompt=resolve_diffusion_prompt(trial, diffusion_prompt),
                            num_inference_steps=(
                                trial.diffusion_num_inference_steps if trial is not None else 4
                            ),
                            guidance_scale=trial.diffusion_guidance_scale if trial is not None else 1.0,
                            max_sequence_length=(
                                trial.diffusion_max_sequence_length if trial is not None else 512
                            ),
                        ).item()
                    )
                elif model.requires_target:
                    emb = model.encode_image(x)
                    out[model.name] = float((emb * target).sum(dim=-1).mean().item())
                else:
                    out[model.name] = float(model.score_image(x).item())
        out["mean"] = float(np.mean(list(out.values())))
        return out

    def loss(
        self,
        x: torch.Tensor,
        targets: list[torch.Tensor],
        eot: int,
        augment: str,
    ) -> torch.Tensor:
        losses = []
        for _ in range(max(1, eot)):
            x_aug = augment_tensor(x, augment)
            for model, target in zip(self.models, targets):
                if callable(getattr(model, "loss", None)):
                    losses.append(model.loss(x_aug, target))
                else:
                    if model.requires_target:
                        emb = model.encode_image(x_aug)
                        losses.append(1.0 - (emb * target.detach()).sum(dim=-1).mean())
                    else:
                        losses.append(-model.score_image(x_aug))
        return torch.stack(losses).mean()

    def loss_and_grad(
        self,
        x: torch.Tensor,
        targets: list[torch.Tensor],
        eot: int,
        augment: str,
        trial: TrialConfig | None = None,
        step: int | None = None,
        x0: torch.Tensor | None = None,
        diffusion_prompt: str | None = None,
        grad_cache_scope: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        standard_grad = torch.zeros_like(x)
        diffusion_grad = torch.zeros_like(x)
        losses = []
        standard_model_count = 0
        selected_standard_indices = selected_surrogate_model_indices(trial, self.models, step)
        current_step = int(step or 1)
        backward_mode = getattr(trial, "surrogate_grad_backward_mode", "per_model") if trial is not None else "per_model"
        if backward_mode not in {"per_model", "combined"}:
            raise ValueError(f"Unknown surrogate_grad_backward_mode: {backward_mode!r}")

        if backward_mode == "combined":
            standard_losses = []
            standard_loss_count = 0
            for model_index, (model, target) in enumerate(zip(self.models, targets)):
                if is_diffusion_surrogate(model):
                    continue
                if model_index not in selected_standard_indices:
                    continue
                model_loss = standard_surrogate_model_loss(model, target, x, eot, augment)
                standard_losses.append(model_loss)
                standard_loss_count += 1
            if standard_losses:
                standard_loss = torch.stack(standard_losses).mean()
                standard_grad = torch.autograd.grad(standard_loss, x)[0]
                losses.append(standard_loss.detach())
                standard_model_count = standard_loss_count

        for model_index, (model, target) in enumerate(zip(self.models, targets)):
            if is_diffusion_surrogate(model):
                if trial is None or trial.diffusion_grad_weight == 0.0:
                    continue
                if x0 is None:
                    raise ValueError("x0 is required when using diffusion surrogate gradients")
                every = max(1, int(trial.diffusion_grad_every))
                prompt = resolve_diffusion_prompt(trial, diffusion_prompt)
                cache_prefix = f"{grad_cache_scope}|" if grad_cache_scope else ""
                cache_key = f"{cache_prefix}{model.name}|prompt={prompt}"
                cached = self.diffusion_grad_cache.get(cache_key)
                should_refresh = (
                    cached is None
                    or current_step == 1
                    or (current_step - 1) % every == 0
                )
                if should_refresh:
                    model_loss, model_grad = model.loss_and_grad(
                        x,
                        resolve_diffusion_target(trial.diffusion_target, x0),
                        prompt=prompt,
                        num_inference_steps=trial.diffusion_num_inference_steps,
                        guidance_scale=trial.diffusion_guidance_scale,
                        max_sequence_length=trial.diffusion_max_sequence_length,
                        curvature_regularizer=trial.diffusion_curvature_regularizer,
                        hessian_step_size=trial.diffusion_hessian_step_size,
                    )
                    self.diffusion_grad_cache[cache_key] = update_diffusion_grad_cache(
                        cached,
                        model_loss,
                        model_grad,
                        x,
                        current_step,
                    )
                cached = self.diffusion_grad_cache[cache_key]
                model_loss = cached[0]
                diffusion_grad = diffusion_grad + cached_diffusion_grad(trial, cached, x, current_step)
                losses.append(model_loss.to(x.device))
                continue

            if backward_mode == "combined":
                continue

            cache_prefix = f"{grad_cache_scope}|" if grad_cache_scope else ""
            cache_key = f"{cache_prefix}{model.name}"
            cached = self.surrogate_grad_cache.get(cache_key)
            should_refresh = model_index in selected_standard_indices or cached is None or current_step == 1
            if should_refresh:
                model_loss = standard_surrogate_model_loss(model, target, x, eot, augment)
                grad = torch.autograd.grad(model_loss, x)[0]
                self.surrogate_grad_cache[cache_key] = update_surrogate_grad_cache(
                    cached,
                    model_loss,
                    grad,
                    x,
                    current_step,
                )
            cached = self.surrogate_grad_cache[cache_key]
            model_loss = cached[0]
            standard_grad = standard_grad + cached_surrogate_grad(trial, cached, x, current_step)
            losses.append(model_loss.to(x.device))
            standard_model_count += 1
        loss = torch.stack(losses).mean()
        if backward_mode == "combined":
            grad = standard_grad + diffusion_grad
        elif standard_model_count > 0:
            grad = standard_grad / standard_model_count + diffusion_grad
        else:
            grad = diffusion_grad
        return loss, grad


class SequentialEnsemble:
    def __init__(self, specs: Iterable[str], device: str):
        self.models = [load_surrogate(spec, "cpu") for spec in specs]
        self.device = device
        self.diffusion_grad_cache: dict[str, tuple[torch.Tensor, ...]] = {}
        self.surrogate_grad_cache: dict[str, tuple[torch.Tensor, ...]] = {}

    def encode_text(self, text: str) -> list[torch.Tensor]:
        return [model.encode_text(text).cpu() if model.supports_text else None for model in self.models]

    def encode_image_target(self, img: Image.Image) -> list[torch.Tensor]:
        x = pil_to_tensor(img)
        out = []
        with torch.no_grad():
            for model in self.models:
                if not model.supports_image:
                    out.append(None)
                    continue
                move_surrogate(model, self.device)
                try:
                    out.append(model.encode_image(x.to(self.device)).detach().cpu())
                finally:
                    self._release_model(model)
        return out

    def _release_model(self, model: SurrogateModel) -> None:
        move_surrogate(model, "cpu")
        if self.device.startswith("cuda"):
            torch.cuda.empty_cache()

    def sims(
        self,
        x: torch.Tensor,
        targets: list[torch.Tensor],
        trial: TrialConfig | None = None,
        x0: torch.Tensor | None = None,
        diffusion_prompt: str | None = None,
    ) -> dict[str, float]:
        out = {}
        with torch.no_grad():
            for model, target in zip(self.models, targets):
                move_surrogate(model, self.device)
                try:
                    if is_diffusion_surrogate(model):
                        if trial is None or x0 is None:
                            continue
                        score = model.score_against_target(
                            x,
                            resolve_diffusion_target(trial.diffusion_target, x0),
                            prompt=resolve_diffusion_prompt(trial, diffusion_prompt),
                            num_inference_steps=(
                                trial.diffusion_num_inference_steps if trial is not None else 4
                            ),
                            guidance_scale=trial.diffusion_guidance_scale if trial is not None else 1.0,
                            max_sequence_length=(
                                trial.diffusion_max_sequence_length if trial is not None else 512
                            ),
                        )
                    elif model.requires_target:
                        emb = model.encode_image(x)
                        score = (emb * target.to(x.device)).sum(dim=-1).mean()
                    else:
                        score = model.score_image(x)
                    out[model.name] = float(score.item())
                finally:
                    self._release_model(model)
        out["mean"] = float(np.mean(list(out.values())))
        return out

    def loss_and_grad(
        self,
        x: torch.Tensor,
        targets: list[torch.Tensor],
        eot: int,
        augment: str,
        trial: TrialConfig | None = None,
        step: int | None = None,
        x0: torch.Tensor | None = None,
        diffusion_prompt: str | None = None,
        grad_cache_scope: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        standard_grad = torch.zeros_like(x)
        diffusion_grad = torch.zeros_like(x)
        losses = []
        standard_model_count = 0
        selected_standard_indices = selected_surrogate_model_indices(trial, self.models, step)
        current_step = int(step or 1)
        for model_index, (model, target) in enumerate(zip(self.models, targets)):
            if not is_diffusion_surrogate(model):
                cache_prefix = f"{grad_cache_scope}|" if grad_cache_scope else ""
                cache_key = f"{cache_prefix}{model.name}"
                cached = self.surrogate_grad_cache.get(cache_key)
                if cached is not None and model_index not in selected_standard_indices and current_step != 1:
                    model_loss = cached[0]
                    standard_grad = standard_grad + cached_surrogate_grad(trial, cached, x, current_step)
                    losses.append(model_loss.to(x.device))
                    standard_model_count += 1
                    continue
            move_surrogate(model, self.device)
            try:
                if is_diffusion_surrogate(model):
                    if trial is None or trial.diffusion_grad_weight == 0.0:
                        continue
                    if x0 is None:
                        raise ValueError("x0 is required when using diffusion surrogate gradients")
                    every = max(1, int(trial.diffusion_grad_every))
                    prompt = resolve_diffusion_prompt(trial, diffusion_prompt)
                    cache_prefix = f"{grad_cache_scope}|" if grad_cache_scope else ""
                    cache_key = f"{cache_prefix}{model.name}|prompt={prompt}"
                    cached = self.diffusion_grad_cache.get(cache_key)
                    should_refresh = (
                        cached is None
                        or current_step == 1
                        or (current_step - 1) % every == 0
                    )
                    if should_refresh:
                        model_loss, model_grad = model.loss_and_grad(
                            x,
                            resolve_diffusion_target(trial.diffusion_target, x0),
                            prompt=prompt,
                            num_inference_steps=trial.diffusion_num_inference_steps,
                            guidance_scale=trial.diffusion_guidance_scale,
                            max_sequence_length=trial.diffusion_max_sequence_length,
                            curvature_regularizer=trial.diffusion_curvature_regularizer,
                            hessian_step_size=trial.diffusion_hessian_step_size,
                        )
                        self.diffusion_grad_cache[cache_key] = update_diffusion_grad_cache(
                            cached,
                            model_loss,
                            model_grad,
                            x,
                            current_step,
                            cpu=True,
                        )
                    cached = self.diffusion_grad_cache[cache_key]
                    model_loss = cached[0]
                    diffusion_grad = diffusion_grad + cached_diffusion_grad(trial, cached, x, current_step)
                    losses.append(model_loss.to(x.device))
                    continue

                cache_prefix = f"{grad_cache_scope}|" if grad_cache_scope else ""
                cache_key = f"{cache_prefix}{model.name}"
                cached = self.surrogate_grad_cache.get(cache_key)
                should_refresh = model_index in selected_standard_indices or cached is None or current_step == 1
                if should_refresh:
                    model_losses = []
                    if model.requires_target:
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
                    model_loss = torch.stack(model_losses).mean()
                    grad = torch.autograd.grad(model_loss, x)[0]
                    self.surrogate_grad_cache[cache_key] = update_surrogate_grad_cache(
                        cached,
                        model_loss,
                        grad,
                        x,
                        current_step,
                        cpu=True,
                    )
                cached = self.surrogate_grad_cache[cache_key]
                model_loss = cached[0]
                standard_grad = standard_grad + cached_surrogate_grad(trial, cached, x, current_step)
                losses.append(model_loss.to(x.device))
                standard_model_count += 1
            finally:
                self._release_model(model)
        loss = torch.stack(losses).mean()
        if standard_model_count > 0:
            grad = standard_grad / standard_model_count + diffusion_grad
        else:
            grad = diffusion_grad
        return loss, grad
