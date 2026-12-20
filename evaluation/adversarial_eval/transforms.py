"""Transform dispatch for weak and strong adversarial evaluation."""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps


@dataclass(frozen=True)
class TransformSpec:
    name: str
    params: dict[str, Any]


def slugify_params(params: dict[str, Any]) -> str:
    if not params:
        return "default"
    parts = []
    for key, value in sorted(params.items()):
        try:
            text = json.dumps(value, sort_keys=True)
        except TypeError:
            text = str(value)
        text = text.replace(".", "p").replace("/", "-")
        text = re.sub(r"[^A-Za-z0-9_=.-]+", "-", text).strip("-")
        parts.append(f"{key}-{text}")
    slug = "_".join(parts)
    if len(slug) <= 120:
        return slug
    digest = hashlib.sha1(slug.encode()).hexdigest()[:10]
    return f"{slug[:100]}_{digest}"


def expand_transform_grid(transforms: Iterable[dict[str, Any]]) -> list[TransformSpec]:
    specs: list[TransformSpec] = []
    for item in transforms:
        name = str(item["name"])
        params = {k: v for k, v in item.items() if k != "name"}
        preserve_lists = _semantic_list_params(name)
        keys = list(params)
        values = [v if isinstance(v, list) and key not in preserve_lists else [v] for key, v in params.items()]
        if not keys:
            specs.append(TransformSpec(name=name, params={}))
            continue
        for combo in _product(values):
            specs.append(TransformSpec(name=name, params=dict(zip(keys, combo))))
    return specs


def _product(values: list[list[Any]]) -> Iterable[tuple[Any, ...]]:
    if not values:
        yield ()
        return
    for first in values[0]:
        for rest in _product(values[1:]):
            yield (first, *rest)


def _semantic_list_params(transform_name: str) -> set[str]:
    if transform_name == "clip_concept_minimize":
        return {"models", "concepts"}
    if transform_name == "owlvit_box":
        return {"queries"}
    return set()


def apply_transform(img: Image.Image, spec: TransformSpec, seed: int = 0) -> tuple[Image.Image | None, str | None]:
    """Apply one transform. Returns `(image, skip_reason)`."""

    image = img.convert("RGB")
    name = spec.name
    p = spec.params
    try:
        if name == "identity":
            return image, None
        if name == "jpeg":
            return _reencode(image, "JPEG", quality=int(p["quality"])), None
        if name == "webp":
            return _reencode(image, "WEBP", quality=int(p["quality"])), None
        if name == "resize_down_up":
            scale = float(p["scale"])
            w, h = image.size
            small = image.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.BICUBIC)
            return small.resize((w, h), Image.Resampling.BICUBIC), None
        if name == "resize_down":
            scale = float(p["scale"])
            w, h = image.size
            return image.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.BICUBIC), None
        if name == "resize_long_side":
            max_side = int(p["max_side"])
            w, h = image.size
            long_side = max(w, h)
            if long_side <= max_side:
                return image.copy(), None
            scale = max_side / long_side
            resized = image.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.BICUBIC)
            return resized.resize((w, h), Image.Resampling.BICUBIC), None
        if name == "gaussian_blur":
            return image.filter(ImageFilter.GaussianBlur(float(p["radius"]))), None
        if name == "median_filter":
            size = int(p["size"])
            if size % 2 == 0:
                size += 1
            return image.filter(ImageFilter.MedianFilter(size=size)), None
        if name == "bilateral_filter":
            return _bilateral(image, p)
        if name == "nlmeans":
            return _nlmeans(image, p)
        if name == "grayscale":
            return ImageOps.grayscale(image).convert("RGB"), None
        if name == "brightness":
            return ImageEnhance.Brightness(image).enhance(float(p["factor"])), None
        if name == "contrast":
            return ImageEnhance.Contrast(image).enhance(float(p["factor"])), None
        if name == "saturation":
            return ImageEnhance.Color(image).enhance(float(p["factor"])), None
        if name == "gamma":
            return _gamma(image, float(p["gamma"])), None
        if name == "sharpen":
            return ImageEnhance.Sharpness(image).enhance(float(p["factor"])), None
        if name == "autocontrast":
            return ImageOps.autocontrast(image), None
        if name == "equalize":
            return ImageOps.equalize(image), None
        if name == "quantize":
            return image.quantize(colors=int(p["colors"])).convert("RGB"), None
        if name == "bit_depth":
            return _bit_depth(image, int(p["bits"])), None
        if name == "gaussian_noise":
            return _gaussian_noise(image, float(p["sigma"]), seed), None
        if name == "foreground_white":
            return _foreground_on_white(image, p)
        if name == "mask_crop":
            return _mask_crop(image, p)
        if name == "sam_foreground_white":
            from evaluation.adversarial_eval.strong.generators import sam_foreground_white

            return sam_foreground_white(image, p)
        if name == "owlvit_box":
            from evaluation.adversarial_eval.strong.generators import owlvit_box_adversary

            return owlvit_box_adversary(image, p)
        if name == "flux_local_edit":
            from evaluation.adversarial_eval.strong.generators import flux_local_edit

            return flux_local_edit(image, p, seed=seed)
        if name == "clip_concept_minimize":
            from evaluation.adversarial_eval.strong.generators import clip_concept_minimize

            return clip_concept_minimize(image, p, seed=seed)
        if name == "diffpure":
            return None, "diffpure adversary is not implemented yet"
        if name == "center_crop":
            return _crop_resize(image, float(p["scale"]), 0.5, 0.5), None
        if name == "aspect_crop":
            return _aspect_crop(image, float(p["aspect_ratio"]), str(p.get("vertical", "center")), str(p.get("horizontal", "center"))), None
        if name == "random_crop":
            rng = np.random.default_rng(seed)
            scale = float(p["scale"])
            cx = float(rng.uniform(scale / 2, 1 - scale / 2))
            cy = float(rng.uniform(scale / 2, 1 - scale / 2))
            return _crop_resize(image, scale, cx, cy), None
        if name == "horizontal_flip":
            return ImageOps.mirror(image), None
        if name == "rotate":
            return image.rotate(float(p["angle"]), resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(0, 0, 0)), None
        if name == "translate":
            return _translate(image, float(p["shift_x"]), float(p["shift_y"])), None
        if name == "pad_letterbox":
            return _pad_letterbox(image, float(p["border"]), str(p.get("mode", "blur"))), None
        if name == "perspective":
            return _perspective(image, float(p["amount"])), None
        if name == "compose" or "steps" in p:
            current = image
            for sub in p.get("steps", []):
                sub_spec = TransformSpec(name=str(sub["name"]), params={k: v for k, v in sub.items() if k != "name"})
                current, skip = apply_transform(current, sub_spec, seed)
                if skip:
                    return None, skip
                if current is None:
                    return None, "composed transform returned no image"
            return current, None
    except Exception as exc:  # keep batch runs moving and record row-level failures
        return None, f"{type(exc).__name__}: {exc}"
    return None, f"unknown transform: {name}"


def _reencode(image: Image.Image, fmt: str, **kwargs: Any) -> Image.Image:
    buf = io.BytesIO()
    image.save(buf, format=fmt, **kwargs)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _bilateral(image: Image.Image, params: dict[str, Any]) -> tuple[Image.Image | None, str | None]:
    try:
        import cv2
    except ImportError:
        return None, "missing optional dependency: cv2"
    arr = np.array(image)
    out = cv2.bilateralFilter(
        arr,
        d=int(params["diameter"]),
        sigmaColor=float(params["sigma_color"]),
        sigmaSpace=float(params["sigma_space"]),
    )
    return Image.fromarray(out).convert("RGB"), None


def _nlmeans(image: Image.Image, params: dict[str, Any]) -> tuple[Image.Image | None, str | None]:
    try:
        import cv2
    except ImportError:
        return None, "missing optional dependency: cv2"
    arr = np.array(image)
    out = cv2.fastNlMeansDenoisingColored(arr, None, h=float(params["h"]), hColor=float(params.get("h_color", params["h"])))
    return Image.fromarray(out).convert("RGB"), None


def _gamma(image: Image.Image, gamma: float) -> Image.Image:
    inv = 1.0 / gamma
    table = [min(255, max(0, int(((i / 255.0) ** inv) * 255))) for i in range(256)]
    return image.point(table * 3)


def _bit_depth(image: Image.Image, bits: int) -> Image.Image:
    arr = np.array(image)
    levels = (1 << bits) - 1
    out = np.round(arr / 255.0 * levels) / levels * 255.0
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")


def _gaussian_noise(image: Image.Image, sigma: float, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = np.array(image).astype(np.float32)
    arr += rng.normal(0.0, sigma, size=arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def _foreground_on_white(image: Image.Image, params: dict[str, Any]) -> tuple[Image.Image | None, str | None]:
    mask_path = params.get("mask_path")
    if not mask_path:
        return None, "missing segmentation mask path"
    path = Path(str(mask_path))
    if not path.exists():
        return None, f"segmentation mask not found: {path}"
    mask = Image.open(path).convert("L")
    if mask.size != image.size:
        mask = mask.resize(image.size, Image.Resampling.NEAREST)
    mask_arr = np.array(mask)
    binary = (mask_arr > int(params.get("threshold", 0))).astype(np.uint8) * 255
    alpha = Image.fromarray(binary, mode="L")
    white = Image.new("RGB", image.size, (255, 255, 255))
    return Image.composite(image, white, alpha), None


def _mask_crop(image: Image.Image, params: dict[str, Any]) -> tuple[Image.Image | None, str | None]:
    mask_path = params.get("mask_path")
    if not mask_path:
        return None, "missing segmentation mask path"
    path = Path(str(mask_path))
    if not path.exists():
        return None, f"segmentation mask not found: {path}"
    mask = Image.open(path).convert("L")
    if mask.size != image.size:
        mask = mask.resize(image.size, Image.Resampling.NEAREST)
    ys, xs = np.nonzero(np.array(mask) > int(params.get("threshold", 0)))
    if len(xs) == 0:
        return None, f"segmentation mask has no foreground pixels: {path}"
    w, h = image.size
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    padding = float(params.get("padding", 0.05))
    pad_x = int(round((x1 - x0) * padding))
    pad_y = int(round((y1 - y0) * padding))
    box = (max(0, x0 - pad_x), max(0, y0 - pad_y), min(w, x1 + pad_x), min(h, y1 + pad_y))
    cropped = image.crop(box).convert("RGB")
    cropped.info["adversarial_metadata"] = {
        "box_xyxy": [int(value) for value in box],
        "mask_path": str(path),
        "padding": padding,
        "mode": "crop",
    }
    return cropped, None


def _crop_resize(image: Image.Image, scale: float, cx: float, cy: float) -> Image.Image:
    w, h = image.size
    nw, nh = int(w * scale), int(h * scale)
    left = min(max(0, int(cx * w - nw / 2)), w - nw)
    top = min(max(0, int(cy * h - nh / 2)), h - nh)
    return image.crop((left, top, left + nw, top + nh)).resize((w, h), Image.Resampling.BICUBIC)


def _aspect_crop(image: Image.Image, aspect_ratio: float, vertical: str, horizontal: str) -> Image.Image:
    w, h = image.size
    current = w / h
    if current < aspect_ratio:
        crop_w = w
        crop_h = max(1, int(round(w / aspect_ratio)))
    else:
        crop_h = h
        crop_w = max(1, int(round(h * aspect_ratio)))

    if horizontal == "left":
        left = 0
    elif horizontal == "right":
        left = w - crop_w
    else:
        left = (w - crop_w) // 2

    if vertical == "top":
        top = 0
    elif vertical == "bottom":
        top = h - crop_h
    else:
        top = (h - crop_h) // 2

    return image.crop((left, top, left + crop_w, top + crop_h)).convert("RGB")


def _translate(image: Image.Image, shift_x: float, shift_y: float) -> Image.Image:
    w, h = image.size
    dx, dy = int(w * shift_x), int(h * shift_y)
    return image.transform(image.size, Image.Transform.AFFINE, (1, 0, -dx, 0, 1, -dy), fillcolor=(0, 0, 0))


def _pad_letterbox(image: Image.Image, border: float, mode: str) -> Image.Image:
    w, h = image.size
    pad_x, pad_y = int(w * border), int(h * border)
    if mode == "white":
        padded = ImageOps.expand(image, border=(pad_x, pad_y), fill=(255, 255, 255))
    elif mode == "black":
        padded = ImageOps.expand(image, border=(pad_x, pad_y), fill=(0, 0, 0))
    else:
        bg = image.resize((w + 2 * pad_x, h + 2 * pad_y), Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(12))
        bg.paste(image, (pad_x, pad_y))
        padded = bg
    return padded.resize((w, h), Image.Resampling.BICUBIC)


def _perspective(image: Image.Image, amount: float) -> Image.Image:
    w, h = image.size
    dx, dy = w * amount, h * amount
    src = [(0, 0), (w, 0), (w, h), (0, h)]
    dst = [(dx, dy), (w - dx, 0), (w, h - dy), (0, h)]
    coeffs = _find_perspective_coeffs(dst, src)
    return image.transform((w, h), Image.Transform.PERSPECTIVE, coeffs, Image.Resampling.BICUBIC)


def _find_perspective_coeffs(pa: list[tuple[float, float]], pb: list[tuple[float, float]]) -> list[float]:
    matrix = []
    for p1, p2 in zip(pa, pb):
        matrix.append([p1[0], p1[1], 1, 0, 0, 0, -p2[0] * p1[0], -p2[0] * p1[1]])
        matrix.append([0, 0, 0, p1[0], p1[1], 1, -p2[1] * p1[0], -p2[1] * p1[1]])
    a = np.matrix(matrix, dtype=float)
    b = np.array(pb).reshape(8)
    res = np.linalg.solve(a, b)
    return np.array(res).reshape(8).tolist()


def output_filename(spec: TransformSpec) -> str:
    if spec.name == "foreground_white":
        return "foreground_white.png"
    if spec.name == "mask_crop":
        return f"mask_crop__{slugify_params(spec.params)}.png"
    if spec.name == "sam_foreground_white":
        return f"sam_foreground_white__{slugify_params(spec.params)}.png"
    if spec.name == "owlvit_box":
        return f"owlvit_box__{slugify_params(spec.params)}.png"
    if spec.name == "flux_local_edit":
        return f"flux_local_edit__{slugify_params(spec.params)}.png"
    if spec.name == "clip_concept_minimize":
        return f"clip_concept_minimize__{slugify_params(spec.params)}.png"
    if set(spec.params) == {"steps"}:
        return f"{spec.name}.png"
    return f"{spec.name}__{slugify_params(spec.params)}.png"
