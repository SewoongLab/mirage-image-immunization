"""CLIP-family surrogate models."""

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

class OpenAIClipSurrogate(SurrogateModel):
    def __init__(self, model_name: str, device: str):
        super().__init__(device)
        import clip

        model, _ = clip.load(model_name, device=device)
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        self.model = model
        self.tokenize = clip.tokenize
        self.name = f"openai_clip:{model_name}"
        self.image_size = int(model.visual.input_resolution)
        self.mean = OPENAI_CLIP_MEAN
        self.std = OPENAI_CLIP_STD

    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        x = self.preprocess(x)
        emb = self.model.encode_image(x.to(next(self.model.parameters()).dtype))
        return F.normalize(emb.float(), dim=-1)

    def encode_text(self, text: str) -> torch.Tensor:
        tokens = self.tokenize([text]).to(self.device)
        with torch.no_grad():
            emb = self.model.encode_text(tokens).float()
        return F.normalize(emb, dim=-1)


class HFClipSurrogate(SurrogateModel):
    def __init__(self, model_id: str, device: str):
        super().__init__(device)
        from transformers import CLIPModel, CLIPProcessor

        model = CLIPModel.from_pretrained(model_id).to(device)
        processor = CLIPProcessor.from_pretrained(model_id)
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        self.model = model
        self.processor = processor
        self.name = f"hf_clip:{model_id}"
        self.image_size = int(model.config.vision_config.image_size)
        self.mean = OPENAI_CLIP_MEAN
        self.std = OPENAI_CLIP_STD

    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        x = self.preprocess(x)
        out = self.model.vision_model(pixel_values=x.to(self.model.dtype))
        emb = out.pooler_output
        if hasattr(self.model, "visual_projection"):
            emb = self.model.visual_projection(emb)
        return F.normalize(emb.float(), dim=-1)

    def encode_text(self, text: str) -> torch.Tensor:
        inputs = self.processor(text=[text], return_tensors="pt", padding=True)
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.no_grad():
            emb = self.model.get_text_features(**inputs).float()
        return F.normalize(emb, dim=-1)


class OpenClipSurrogate(SurrogateModel):
    def __init__(self, model_spec: str, device: str):
        super().__init__(device)
        import open_clip

        model_name, _, pretrained = model_spec.partition("/")
        if not pretrained:
            raise ValueError(
                "OpenCLIP specs must be open_clip:model_name/pretrained, "
                f"got open_clip:{model_spec}"
            )

        model, _, _ = open_clip.create_model_and_transforms(
            model_name,
            pretrained=pretrained,
            device=device,
        )
        tokenizer = open_clip.get_tokenizer(model_name)
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        self.model = model
        self.tokenizer = tokenizer
        self.name = f"open_clip:{model_spec}"
        self.image_size = self._image_size()
        mean = getattr(model.visual, "image_mean", None) or getattr(model, "image_mean", None)
        std = getattr(model.visual, "image_std", None) or getattr(model, "image_std", None)
        self.mean = tuple(float(v) for v in (mean or OPENAI_CLIP_MEAN))
        self.std = tuple(float(v) for v in (std or OPENAI_CLIP_STD))

    def _image_size(self) -> int:
        image_size = getattr(self.model.visual, "image_size", 224)
        if isinstance(image_size, tuple):
            return int(image_size[0])
        return int(image_size)

    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        x = self.preprocess(x)
        dtype = next(self.model.parameters()).dtype
        emb = self.model.encode_image(x.to(dtype))
        return F.normalize(emb.float(), dim=-1)

    def encode_text(self, text: str) -> torch.Tensor:
        tokens = self.tokenizer([text]).to(self.device)
        with torch.no_grad():
            emb = self.model.encode_text(tokens).float()
        return F.normalize(emb, dim=-1)
