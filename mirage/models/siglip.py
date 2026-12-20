"""SigLIP-family surrogate models."""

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

class HFSiglipSurrogate(SurrogateModel):
    def __init__(self, model_id: str, device: str):
        super().__init__(device)
        from transformers import SiglipModel, SiglipProcessor

        model = SiglipModel.from_pretrained(model_id).to(device)
        processor = SiglipProcessor.from_pretrained(model_id)
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        self.model = model
        self.processor = processor
        self.name = f"hf_siglip:{model_id}"
        self.image_size = int(model.config.vision_config.image_size)
        self.mean = (0.5, 0.5, 0.5)
        self.std = (0.5, 0.5, 0.5)

    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        x = self.preprocess(x)
        out = self.model.vision_model(pixel_values=x.to(self.model.dtype))
        emb = out.pooler_output
        if hasattr(self.model, "visual_projection"):
            emb = self.model.visual_projection(emb)
        return F.normalize(emb.float(), dim=-1)

    def encode_text(self, text: str) -> torch.Tensor:
        inputs = self.processor(text=[text], return_tensors="pt", padding="max_length")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.no_grad():
            out = self.model.text_model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
            )
            emb = out.pooler_output.float()
            if hasattr(self.model, "text_projection"):
                emb = self.model.text_projection(emb)
        return F.normalize(emb, dim=-1)


def _scaled_patch_size(
    image_height: int,
    image_width: int,
    patch_size: int,
    max_num_patches: int,
) -> tuple[int, int]:
    """Match SigLIP2 NaFlex's max-patch resize rule with tensor-friendly math."""
    if image_height <= 0 or image_width <= 0:
        raise ValueError(f"Invalid image size: {(image_height, image_width)}")
    patch_size = max(1, int(patch_size))
    max_num_patches = max(1, int(max_num_patches))

    def scaled_size(scale: float, size: int) -> int:
        scaled = int(math.ceil(size * scale / patch_size) * patch_size)
        return max(patch_size, scaled)

    scale_min = 1e-6
    scale_max = 100.0
    while scale_max - scale_min >= 1e-5:
        scale = (scale_min + scale_max) / 2.0
        height = scaled_size(scale, image_height)
        width = scaled_size(scale, image_width)
        num_patches = (height // patch_size) * (width // patch_size)
        if num_patches <= max_num_patches:
            scale_min = scale
        else:
            scale_max = scale

    height = scaled_size(scale_min, image_height)
    width = scaled_size(scale_min, image_width)
    return height, width


class HFSiglip2NaFlexSurrogate(SurrogateModel):
    def __init__(self, model_id: str, device: str):
        super().__init__(device)
        from transformers import Siglip2Model, Siglip2Processor

        model = Siglip2Model.from_pretrained(model_id).to(device)
        processor = Siglip2Processor.from_pretrained(model_id)
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        self.model = model
        self.processor = processor
        self.name = f"hf_siglip2_naflex:{model_id}"

        image_processor = processor.image_processor
        vision_config = model.config.vision_config
        self.patch_size = int(getattr(image_processor, "patch_size", vision_config.patch_size))
        self.max_num_patches = int(getattr(image_processor, "max_num_patches", vision_config.num_patches))
        self.image_size = int(round(math.sqrt(self.max_num_patches)) * self.patch_size)
        self.mean = tuple(float(v) for v in getattr(image_processor, "image_mean", (0.5, 0.5, 0.5)))
        self.std = tuple(float(v) for v in getattr(image_processor, "image_std", (0.5, 0.5, 0.5)))
        self.rescale_factor = float(getattr(image_processor, "rescale_factor", 1 / 255))
        self.do_rescale = bool(getattr(image_processor, "do_rescale", False))

    def _patchify(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, _, height, width = x.shape
        target_height, target_width = _scaled_patch_size(height, width, self.patch_size, self.max_num_patches)
        x = F.interpolate(
            x,
            size=(target_height, target_width),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
        if self.do_rescale:
            x = x * (255.0 * self.rescale_factor)
        x = self.normalize(x)

        batch_size, channels, _, _ = x.shape
        patch_grid_h = target_height // self.patch_size
        patch_grid_w = target_width // self.patch_size
        patches = (
            x.permute(0, 2, 3, 1)
            .reshape(batch_size, patch_grid_h, self.patch_size, patch_grid_w, self.patch_size, channels)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(batch_size, patch_grid_h * patch_grid_w, self.patch_size * self.patch_size * channels)
        )
        batch_size, num_patches, patch_dim = patches.shape
        if num_patches > self.max_num_patches:
            patches = patches[:, : self.max_num_patches]
            num_patches = self.max_num_patches
        if num_patches < self.max_num_patches:
            pad = patches.new_zeros(batch_size, self.max_num_patches - num_patches, patch_dim)
            patches = torch.cat([patches, pad], dim=1)

        mask = torch.zeros(batch_size, self.max_num_patches, dtype=torch.bool, device=x.device)
        mask[:, :num_patches] = True
        spatial_shapes = torch.tensor(
            [[target_height // self.patch_size, target_width // self.patch_size]] * batch_size,
            dtype=torch.long,
            device=x.device,
        )
        return patches, mask, spatial_shapes

    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        pixel_values, pixel_attention_mask, spatial_shapes = self._patchify(x)
        dtype = next(self.model.parameters()).dtype
        out = self.model.get_image_features(
            pixel_values=pixel_values.to(dtype),
            pixel_attention_mask=pixel_attention_mask,
            spatial_shapes=spatial_shapes,
        )
        return F.normalize(out.pooler_output.float(), dim=-1)

    def encode_text(self, text: str) -> torch.Tensor:
        inputs = self.processor(text=[text], return_tensors="pt", padding="max_length")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.no_grad():
            out = self.model.get_text_features(
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
            )
        return F.normalize(out.pooler_output.float(), dim=-1)
