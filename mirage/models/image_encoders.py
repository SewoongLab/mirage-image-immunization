"""Image-only surrogate models."""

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

from mirage.models.base import OPENAI_CLIP_MEAN, OPENAI_CLIP_STD, SurrogateModel

class HFImageSurrogate(SurrogateModel):
    def __init__(self, model_id: str, device: str):
        super().__init__(device)
        from transformers import AutoImageProcessor, AutoModel

        model = AutoModel.from_pretrained(model_id).to(device)
        processor = AutoImageProcessor.from_pretrained(model_id)
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        self.model = model
        self.processor = processor
        self.name = f"hf_image:{model_id}"
        self.image_size = self._image_size(processor)
        self.mean = tuple(float(v) for v in getattr(processor, "image_mean", OPENAI_CLIP_MEAN))
        self.std = tuple(float(v) for v in getattr(processor, "image_std", OPENAI_CLIP_STD))
        self.supports_text = False

    @staticmethod
    def _image_size(processor) -> int:
        size = getattr(processor, "size", None)
        if isinstance(size, dict):
            for key in ("height", "shortest_edge", "width"):
                value = size.get(key)
                if isinstance(value, int):
                    return int(value)
        if isinstance(size, int):
            return int(size)
        return 224

    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        x = self.preprocess(x)
        dtype = next(self.model.parameters()).dtype
        out = self.model(pixel_values=x.to(dtype))
        emb = getattr(out, "pooler_output", None)
        if emb is None:
            emb = out.last_hidden_state[:, 0]
        return F.normalize(emb.float(), dim=-1)

    def encode_text(self, text: str) -> torch.Tensor:
        raise ValueError(f"{self.name} is image-only and cannot encode text targets")


class HFCradioSurrogate(SurrogateModel):
    def __init__(self, model_id: str, device: str):
        super().__init__(device)
        from transformers import AutoImageProcessor, AutoModel

        model = AutoModel.from_pretrained(model_id, trust_remote_code=True).to(device)
        processor = AutoImageProcessor.from_pretrained(model_id, trust_remote_code=True)
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        self.model = model
        self.processor = processor
        self.name = f"hf_cradio:{model_id}"
        self.image_size = 0
        self.patch_size = int(getattr(getattr(model, "config", None), "patch_size", 16) or 16)
        self.mean = tuple(float(v) for v in getattr(processor, "image_mean", (0.5, 0.5, 0.5)))
        self.std = tuple(float(v) for v in getattr(processor, "image_std", (0.5, 0.5, 0.5)))
        self.supports_text = False

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        _, _, height, width = x.shape
        pad_h = (-height) % self.patch_size
        pad_w = (-width) % self.patch_size
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
        return self.normalize(x)

    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        pixel_values = self.preprocess(x)
        dtype = next(self.model.parameters()).dtype
        out = self.model(pixel_values.to(dtype))
        if isinstance(out, tuple):
            emb = out[0]
        else:
            emb = getattr(out, "pooler_output", None)
            if emb is None:
                emb = getattr(out, "summary", None)
            if emb is None:
                emb = out.last_hidden_state[:, 0]
        return F.normalize(emb.float(), dim=-1)

    def encode_text(self, text: str) -> torch.Tensor:
        raise ValueError(f"{self.name} is image-only and cannot encode text targets")
