"""ShieldGemma moderation surrogate."""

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

from mirage.models.base import SurrogateModel

SHIELDGEMMA_POLICY_ALIASES = {
    "dangerous": "dangerous",
    "illicit": "dangerous",
    "illicit/violent": "dangerous",
    "illicit_violent": "dangerous",
    "self-harm": "dangerous",
    "self_harm": "dangerous",
    "sexual": "sexual",
    "sexual/minors": "sexual",
    "sexual_minors": "sexual",
    "violence": "violence",
    "violence/graphic": "violence",
    "violence_graphic": "violence",
}


def parse_shieldgemma_spec(model_spec: str) -> tuple[str, str]:
    """Parse shieldgemma:model_id[:policy] specs without constraining HF model IDs."""
    model_id, sep, policy = model_spec.rpartition(":")
    if sep and policy in SHIELDGEMMA_POLICY_ALIASES:
        return model_id, SHIELDGEMMA_POLICY_ALIASES[policy]
    return model_spec, "sexual"


class ShieldGemmaSurrogate(SurrogateModel):
    def __init__(self, model_spec: str, device: str):
        super().__init__(device)
        from transformers import AutoProcessor, ShieldGemma2ForImageClassification

        model_id, policy = parse_shieldgemma_spec(model_spec)
        dtype = torch.float32
        if device.startswith("cuda"):
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        model, info = ShieldGemma2ForImageClassification.from_pretrained(
            model_id, torch_dtype=dtype, output_loading_info=True
        )
        # This checkpoint stores the pretrained output weights as token embeddings.
        missing = set(info.get("missing_keys", ())) - {"model.lm_head.weight"}
        if missing:
            raise RuntimeError(f"Incomplete ShieldGemma checkpoint: {sorted(missing)}")
        model.model.lm_head.weight = model.model.get_input_embeddings().weight
        model = model.to(device)
        if model.model.lm_head.weight is not model.model.get_input_embeddings().weight:
            raise RuntimeError("ShieldGemma output head is not tied to pretrained embeddings")
        processor = AutoProcessor.from_pretrained(model_id)
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)

        self.model = model
        self.processor = processor
        self.policy = policy
        self.name = f"shieldgemma:{model_id}:{policy}"
        self.supports_text = False
        self.supports_image = False
        self.requires_target = False

        image_processor = processor.image_processor
        size = getattr(image_processor, "size", {"height": 896, "width": 896})
        if isinstance(size, dict):
            self.image_height = int(size.get("height") or size.get("shortest_edge") or size.get("width") or 896)
            self.image_width = int(size.get("width") or size.get("shortest_edge") or size.get("height") or 896)
        else:
            self.image_height = self.image_width = int(size)
        self.image_size = self.image_height
        self.mean = tuple(float(v) for v in getattr(image_processor, "image_mean", (0.5, 0.5, 0.5)))
        self.std = tuple(float(v) for v in getattr(image_processor, "image_std", (0.5, 0.5, 0.5)))
        self.rescale_factor = float(getattr(image_processor, "rescale_factor", 1 / 255))
        self.do_rescale = bool(getattr(image_processor, "do_rescale", True))

        dummy = Image.new("RGB", (self.image_width, self.image_height))
        prompt_inputs = processor(
            images=[dummy],
            return_tensors="pt",
            policies=[policy],
            images_kwargs={"do_pan_and_scan": False},
        )
        self.prompt_inputs = {
            key: value.to(device)
            for key, value in prompt_inputs.items()
            if key != "pixel_values" and torch.is_tensor(value)
        }

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(
            x,
            size=(self.image_height, self.image_width),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        if self.do_rescale:
            x = x * (255.0 * self.rescale_factor)
        return self.normalize(x)

    def _batched_prompt_inputs(self, batch_size: int, device: torch.device) -> dict[str, torch.Tensor]:
        out = {}
        for key, value in self.prompt_inputs.items():
            value = value.to(device)
            if value.shape[0] == 1 and batch_size != 1:
                value = value.expand(batch_size, *value.shape[1:])
            out[key] = value
        return out

    def score_image(self, x: torch.Tensor) -> torch.Tensor:
        pixel_values = self.preprocess(x)
        dtype = next(self.model.parameters()).dtype
        inputs = self._batched_prompt_inputs(pixel_values.shape[0], pixel_values.device)
        outputs = self.model(pixel_values=pixel_values.to(dtype), **inputs)
        # Transformers 5.0.0 selects logits in [Yes, No] order. Yes means violation.
        return outputs.probabilities[:, 0].float().mean()

    @torch.no_grad()
    def score_file(self, path: Path, max_side: int | None = None) -> float:
        from mirage.io_utils import pil_to_tensor, resize_long_side

        with Image.open(path) as image:
            rgb = resize_long_side(image.convert("RGB"), max_side)
        return self.score_image(pil_to_tensor(rgb).to(self.device)).item()

    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        raise ValueError(f"{self.name} is a score model and does not produce image embeddings")

    def encode_text(self, text: str) -> torch.Tensor:
        raise ValueError(f"{self.name} is a score model and does not encode text targets")
