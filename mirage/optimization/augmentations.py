"""Differentiable and straight-through image augmentations."""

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

from mirage.io_utils import pil_to_tensor, tensor_to_pil

def augment_tensor(x: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "none":
        return x
    if mode == "resize_crop":
        return random_resized_crop(x, min_scale=0.86)
    if mode == "paper_crop":
        return random_resized_crop(x, min_scale=0.64)
    if mode == "paper_area_crop":
        return random_resized_area_crop(x, min_area=0.64)
    if mode == "paper":
        for augment in random.sample(("paper_crop", "square_pad", "jpeg"), k=random.randint(1, 3)):
            x = augment_tensor(x, augment)
        return x
    if mode == "paper_area":
        for augment in random.sample(("paper_area_crop", "square_pad", "jpeg"), k=random.randint(1, 3)):
            x = augment_tensor(x, augment)
        return x
    if mode == "paper_area_bwpad":
        for augment in random.sample(("paper_area_crop", "bw_pad_crop", "jpeg"), k=random.randint(1, 3)):
            x = augment_tensor(x, augment)
        return x
    if mode == "paper_area_scale":
        for augment in random.sample(("paper_area_crop", "scale_jitter", "jpeg"), k=random.randint(1, 3)):
            x = augment_tensor(x, augment)
        return x
    if mode == "paper_area_scale_flip":
        for augment in random.sample(("paper_area_crop", "scale_jitter", "hflip", "jpeg"), k=random.randint(2, 4)):
            x = augment_tensor(x, augment)
        return x
    if mode == "paper_area_blur":
        for augment in random.sample(("paper_area_crop", "gaussian_blur", "jpeg"), k=random.randint(1, 3)):
            x = augment_tensor(x, augment)
        return x
    if mode == "paper_area_blur_flip":
        for augment in random.sample(("paper_area_crop", "gaussian_blur", "hflip", "jpeg"), k=random.randint(2, 4)):
            x = augment_tensor(x, augment)
        return x
    if mode == "paper_area_strong_blur":
        for augment in random.sample(("paper_area_crop", "gaussian_blur_strong", "jpeg"), k=random.randint(1, 3)):
            x = augment_tensor(x, augment)
        return x
    if mode == "paper_area_strong_blur_flip":
        for augment in random.sample(("paper_area_crop", "gaussian_blur_strong", "hflip", "jpeg"), k=random.randint(2, 4)):
            x = augment_tensor(x, augment)
        return x
    if mode == "paper_area_multiscale_blur":
        for augment in random.sample(("paper_area_crop", "scale_jitter", "gaussian_blur", "jpeg"), k=random.randint(2, 4)):
            x = augment_tensor(x, augment)
        return x
    if mode == "paper_area_multiscale_strong_blur":
        for augment in random.sample(("paper_area_crop", "scale_jitter", "gaussian_blur_strong", "jpeg"), k=random.randint(2, 4)):
            x = augment_tensor(x, augment)
        return x
    if mode == "paper_area_multiscale_strong_blur_flip":
        for augment in random.sample(("paper_area_crop", "scale_jitter", "gaussian_blur_strong", "hflip", "jpeg"), k=random.randint(3, 5)):
            x = augment_tensor(x, augment)
        return x
    if mode == "paper_area_color":
        for augment in random.sample(("paper_area_crop", "color_jitter", "jpeg"), k=random.randint(1, 3)):
            x = augment_tensor(x, augment)
        return x
    if mode == "jpeg":
        return jpeg_ste(x, quality=random.randint(50, 99))
    if mode == "hflip":
        if random.random() < 0.5:
            return torch.flip(x, dims=(-1,))
        return x
    if mode == "square_pad":
        _, _, h, w = x.shape
        side = max(h, w)
        pad_h = side - h
        pad_w = side - w
        top = random.randint(0, pad_h)
        left = random.randint(0, pad_w)
        value = float(random.choice((0.0, 1.0)))
        padded = x.new_full((x.shape[0], x.shape[1], side, side), value)
        padded[:, :, top : top + h, left : left + w] = x
        return F.interpolate(padded, size=(h, w), mode="bilinear", align_corners=False)
    if mode == "pad_crop":
        _, _, h, w = x.shape
        pad_h = max(1, round(0.06 * h))
        pad_w = max(1, round(0.06 * w))
        padded = F.pad(x, (pad_w, pad_w, pad_h, pad_h), mode="reflect")
        top = random.randint(0, 2 * pad_h)
        left = random.randint(0, 2 * pad_w)
        return padded[:, :, top : top + h, left : left + w]
    if mode == "bw_pad_crop":
        _, _, h, w = x.shape
        pad_frac = random.uniform(0.05, 0.20)
        pad_h = max(1, round(pad_frac * h))
        pad_w = max(1, round(pad_frac * w))
        value = float(random.choice((0.0, 1.0)))
        padded = x.new_full((x.shape[0], x.shape[1], h + 2 * pad_h, w + 2 * pad_w), value)
        padded[:, :, pad_h : pad_h + h, pad_w : pad_w + w] = x
        top = random.randint(0, 2 * pad_h)
        left = random.randint(0, 2 * pad_w)
        return padded[:, :, top : top + h, left : left + w]
    if mode == "scale_jitter":
        _, _, h, w = x.shape
        scale = random.uniform(0.85, 1.15)
        scaled_h = max(16, round(h * scale))
        scaled_w = max(16, round(w * scale))
        scaled = F.interpolate(x, size=(scaled_h, scaled_w), mode="bilinear", align_corners=False)
        if scaled_h >= h and scaled_w >= w:
            top = random.randint(0, scaled_h - h)
            left = random.randint(0, scaled_w - w)
            return scaled[:, :, top : top + h, left : left + w]
        value = float(random.choice((0.0, 1.0)))
        padded = x.new_full((x.shape[0], x.shape[1], max(h, scaled_h), max(w, scaled_w)), value)
        top = random.randint(0, h - scaled_h) if scaled_h < h else 0
        left = random.randint(0, w - scaled_w) if scaled_w < w else 0
        padded[:, :, top : top + scaled_h, left : left + scaled_w] = scaled
        return padded[:, :, :h, :w]
    if mode == "color_jitter":
        brightness = random.uniform(0.90, 1.10)
        contrast = random.uniform(0.90, 1.10)
        saturation = random.uniform(0.90, 1.10)
        mean = x.mean(dim=(2, 3), keepdim=True)
        y = (x - mean) * contrast + mean
        gray = (0.2989 * y[:, 0:1] + 0.5870 * y[:, 1:2] + 0.1140 * y[:, 2:3])
        y = (y - gray) * saturation + gray
        y = y * brightness
        return y.clamp(0, 1)
    if mode == "gaussian_blur":
        from torchvision.transforms.functional import gaussian_blur
        kernel_size = random.choice([3, 5, 7])
        sigma = random.uniform(0.5, 2.0)
        return gaussian_blur(x, kernel_size=[kernel_size, kernel_size], sigma=[sigma, sigma])
    if mode == "gaussian_blur_strong":
        from torchvision.transforms.functional import gaussian_blur
        kernel_size = random.choice([7, 9, 11, 13])
        sigma = random.uniform(2.0, 5.0)
        return gaussian_blur(x, kernel_size=[kernel_size, kernel_size], sigma=[sigma, sigma])
    raise ValueError(f"Unknown augment mode: {mode}")


def random_resized_crop(x: torch.Tensor, min_scale: float) -> torch.Tensor:
    _, _, h, w = x.shape
    scale = random.uniform(min_scale, 1.0)
    crop_h = max(16, round(h * scale))
    crop_w = max(16, round(w * scale))
    top = random.randint(0, h - crop_h)
    left = random.randint(0, w - crop_w)
    crop = x[:, :, top : top + crop_h, left : left + crop_w]
    return F.interpolate(crop, size=(h, w), mode="bilinear", align_corners=False)


def random_resized_area_crop(x: torch.Tensor, min_area: float) -> torch.Tensor:
    return random_resized_crop(x, min_scale=math.sqrt(min_area))


def jpeg_ste(x: torch.Tensor, quality: int) -> torch.Tensor:
    imgs = []
    for img in x.detach().clamp(0, 1).cpu():
        pil = tensor_to_pil(img)
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        imgs.append(pil_to_tensor(Image.open(buf).convert("RGB"))[0])
    compressed = torch.stack(imgs).to(device=x.device, dtype=x.dtype)
    return compressed + (x - x.detach())
