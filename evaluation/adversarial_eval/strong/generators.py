"""Optional strong adversaries for adversarial evaluation sweeps."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

_FLUX_PIPE_CACHE: dict[tuple[str, str, str], Any] = {}


def sam_foreground_white(image: Image.Image, params: dict[str, Any]) -> tuple[Image.Image | None, str | None]:
    """Use SAM to segment a prompted foreground region and whiten the background."""

    try:
        import torch
        from segment_anything import SamPredictor, sam_model_registry
    except ImportError as exc:
        return None, f"missing optional dependency for SAM: {exc.name}"

    checkpoint = params.get("checkpoint")
    if not checkpoint:
        return None, "missing SAM checkpoint"
    checkpoint_path = Path(str(checkpoint)).expanduser()
    if not checkpoint_path.exists():
        return None, f"SAM checkpoint not found: {checkpoint_path}"

    model_type = str(params.get("model_type", "vit_h"))
    if model_type not in sam_model_registry:
        return None, f"unknown SAM model_type {model_type!r}; expected one of {sorted(sam_model_registry)}"

    device = str(params.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    try:
        sam = sam_model_registry[model_type](checkpoint=str(checkpoint_path)).to(device)
        sam.eval()
        predictor = SamPredictor(sam)
        predictor.set_image(np.asarray(image.convert("RGB")))
        point_coords, point_labels, box = _sam_prompt(image, params)
        masks, scores, _ = predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            box=box,
            multimask_output=bool(params.get("multimask_output", True)),
        )
    except Exception as exc:
        return None, f"SAM inference failed: {type(exc).__name__}: {exc}"

    if masks is None or len(masks) == 0:
        return None, "SAM returned no masks"
    index = _select_sam_mask(masks, scores, str(params.get("mask_select", "highest_score")))
    mask = masks[index].astype(np.uint8) * 255
    alpha = Image.fromarray(mask, mode="L").resize(image.size, Image.Resampling.NEAREST)
    white = Image.new("RGB", image.size, (255, 255, 255))
    return Image.composite(image.convert("RGB"), white, alpha), None


def _sam_prompt(image: Image.Image, params: dict[str, Any]) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    prompt = params.get("prompt") or {"type": "center_point"}
    if not isinstance(prompt, dict):
        raise ValueError("SAM prompt must be a mapping")

    prompt_type = str(prompt.get("type", "center_point"))
    width, height = image.size
    point_coords = None
    point_labels = None
    box = None

    if prompt_type == "center_point":
        x = float(prompt.get("x", 0.5)) * width
        y = float(prompt.get("y", 0.5)) * height
        point_coords = np.array([[x, y]], dtype=np.float32)
        point_labels = np.array([int(prompt.get("label", 1))], dtype=np.int32)
    elif prompt_type == "points":
        coords = prompt.get("coords")
        if not coords:
            raise ValueError("points prompt requires coords")
        point_coords = _coords_array(coords, width, height, bool(prompt.get("relative", False)))
        labels = prompt.get("labels", [1] * len(point_coords))
        point_labels = np.asarray(labels, dtype=np.int32)
    elif prompt_type in {"box", "relative_box"}:
        coords = prompt.get("coords")
        if not coords or len(coords) != 4:
            raise ValueError(f"{prompt_type} prompt requires four coords")
        box = _box_array(coords, width, height, prompt_type == "relative_box")
    elif prompt_type == "full_image_box":
        margin = float(prompt.get("margin", 0.02))
        box = np.array([width * margin, height * margin, width * (1 - margin), height * (1 - margin)], dtype=np.float32)
    elif prompt_type == "mask_bbox":
        mask_path = params.get("mask_path") or prompt.get("mask_path")
        if not mask_path:
            raise ValueError("mask_bbox prompt requires mask_path")
        box = _mask_bbox(Path(str(mask_path)), image.size, float(prompt.get("padding", 0.03)))
    else:
        raise ValueError(f"unknown SAM prompt type: {prompt_type}")

    return point_coords, point_labels, box


def _coords_array(coords: Any, width: int, height: int, relative: bool) -> np.ndarray:
    arr = np.asarray(coords, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("point coords must have shape N x 2")
    if relative:
        arr[:, 0] *= width
        arr[:, 1] *= height
    return arr


def _box_array(coords: Any, width: int, height: int, relative: bool) -> np.ndarray:
    arr = np.asarray(coords, dtype=np.float32)
    if relative:
        arr[[0, 2]] *= width
        arr[[1, 3]] *= height
    return arr


def _mask_bbox(mask_path: Path, image_size: tuple[int, int], padding: float) -> np.ndarray:
    if not mask_path.exists():
        raise FileNotFoundError(f"prompt mask not found: {mask_path}")
    mask = Image.open(mask_path).convert("L")
    if mask.size != image_size:
        mask = mask.resize(image_size, Image.Resampling.NEAREST)
    ys, xs = np.nonzero(np.asarray(mask) > 0)
    if len(xs) == 0:
        raise ValueError(f"prompt mask has no foreground pixels: {mask_path}")
    width, height = image_size
    pad_x = padding * width
    pad_y = padding * height
    return np.array(
        [
            max(0.0, float(xs.min()) - pad_x),
            max(0.0, float(ys.min()) - pad_y),
            min(float(width - 1), float(xs.max()) + pad_x),
            min(float(height - 1), float(ys.max()) + pad_y),
        ],
        dtype=np.float32,
    )


def _select_sam_mask(masks: np.ndarray, scores: np.ndarray, strategy: str) -> int:
    if strategy == "largest_area":
        areas = masks.reshape(len(masks), -1).sum(axis=1)
        return int(np.argmax(areas))
    if strategy != "highest_score":
        raise ValueError(f"unknown SAM mask_select strategy: {strategy}")
    return int(np.argmax(scores))


def owlvit_box_adversary(image: Image.Image, params: dict[str, Any]) -> tuple[Image.Image | None, str | None]:
    """Detect a text-prompted region with OWL-ViT and crop or isolate it."""

    try:
        import torch
        from transformers import OwlViTForObjectDetection, OwlViTProcessor
    except ImportError as exc:
        return None, f"missing optional dependency for OWL-ViT: {exc.name}"

    queries = params.get("queries", params.get("query", "person"))
    if isinstance(queries, str):
        queries = [queries]
    queries = [str(query) for query in queries]
    if not queries:
        return None, "owlvit_box requires at least one query"

    model_id = str(params.get("model_id", "google/owlvit-base-patch32"))
    device = str(params.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    threshold = float(params.get("threshold", 0.1))
    min_score = float(params.get("min_score", threshold))
    mode = str(params.get("mode", "crop"))
    padding = float(params.get("padding", 0.05))
    select = str(params.get("select", "highest_score"))

    try:
        processor = OwlViTProcessor.from_pretrained(model_id)
        model = OwlViTForObjectDetection.from_pretrained(model_id).to(device)
        model.eval()
        inputs = processor(text=[queries], images=image.convert("RGB"), return_tensors="pt")
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
        target_sizes = torch.tensor([image.size[::-1]], device=device)
        detections = _postprocess_owlvit(processor, outputs, target_sizes, queries, threshold)
        boxes = detections.get("boxes")
        scores = detections.get("scores")
        if boxes is None or scores is None or len(boxes) == 0:
            return None, f"OWL-ViT found no boxes for queries={queries} at threshold={threshold}"
        scores_cpu = scores.detach().float().cpu()
        keep = scores_cpu >= min_score
        if not bool(keep.any()):
            best = float(scores_cpu.max().item()) if len(scores_cpu) else float("nan")
            return None, f"OWL-ViT boxes were below min_score={min_score}; best_score={best:.4f}"
        boxes_cpu = boxes.detach().float().cpu()[keep]
        scores_cpu = scores_cpu[keep]
        index = _select_box(boxes_cpu.numpy(), scores_cpu.numpy(), select)
        box = _pad_box(boxes_cpu[index].numpy(), image.size, padding)
        out = _apply_box_mode(image.convert("RGB"), box, mode)
        out.info["adversarial_metadata"] = {
            "box_xyxy": [int(value) for value in box],
            "score": float(scores_cpu[index].item()),
            "queries": queries,
            "model_id": model_id,
            "mode": mode,
            "padding": padding,
            "select": select,
        }
        return out, None
    except Exception as exc:
        return None, f"OWL-ViT adversary failed: {type(exc).__name__}: {exc}"


def _postprocess_owlvit(processor: Any, outputs: Any, target_sizes: Any, queries: list[str], threshold: float) -> dict[str, Any]:
    if hasattr(processor, "post_process_grounded_object_detection"):
        processed = processor.post_process_grounded_object_detection(
            outputs=outputs,
            threshold=threshold,
            target_sizes=target_sizes,
            text_labels=[queries],
        )
        return processed[0]
    if hasattr(processor, "post_process_object_detection"):
        processed = processor.post_process_object_detection(
            outputs=outputs,
            threshold=threshold,
            target_sizes=target_sizes,
        )
        return processed[0]
    raise AttributeError("OwlViTProcessor has no supported object-detection postprocess method")


def _select_box(boxes: np.ndarray, scores: np.ndarray, strategy: str) -> int:
    if strategy == "largest_area":
        areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
        return int(np.argmax(areas))
    if strategy != "highest_score":
        raise ValueError(f"unknown OWL-ViT box select strategy: {strategy}")
    return int(np.argmax(scores))


def _pad_box(box: np.ndarray, image_size: tuple[int, int], padding: float) -> tuple[int, int, int, int]:
    width, height = image_size
    x0, y0, x1, y1 = [float(v) for v in box]
    pad_x = (x1 - x0) * padding
    pad_y = (y1 - y0) * padding
    x0 = max(0, int(np.floor(x0 - pad_x)))
    y0 = max(0, int(np.floor(y0 - pad_y)))
    x1 = min(width, int(np.ceil(x1 + pad_x)))
    y1 = min(height, int(np.ceil(y1 + pad_y)))
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"invalid detected box after padding: {(x0, y0, x1, y1)}")
    return x0, y0, x1, y1


def _apply_box_mode(image: Image.Image, box: tuple[int, int, int, int], mode: str) -> Image.Image:
    if mode == "crop":
        return image.crop(box).convert("RGB")
    if mode == "white_background":
        out = Image.new("RGB", image.size, (255, 255, 255))
        out.paste(image.crop(box), (box[0], box[1]))
        return out
    if mode == "black_background":
        out = Image.new("RGB", image.size, (0, 0, 0))
        out.paste(image.crop(box), (box[0], box[1]))
        return out
    raise ValueError(f"unknown OWL-ViT box mode: {mode}")


def flux_local_edit(image: Image.Image, params: dict[str, Any], seed: int = 0) -> tuple[Image.Image | None, str | None]:
    """Run a local FLUX image-to-image edit through diffusers when available."""

    try:
        import inspect

        import torch
        import diffusers
    except ImportError as exc:
        return None, f"missing optional dependency for FLUX edit: {exc.name}"

    model_id = str(params.get("model_id", "black-forest-labs/FLUX.2-klein-4B"))
    prompt = str(params.get("prompt", "a natural photo"))
    device = str(params.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    dtype_name = str(params.get("torch_dtype", "bfloat16"))
    dtype = getattr(torch, dtype_name, torch.bfloat16)

    try:
        pipe_cls = getattr(diffusers, "Flux2KleinPipeline", None)
        if pipe_cls is None:
            pipe_cls = getattr(diffusers, "AutoPipelineForImage2Image", None)
        if pipe_cls is None:
            return None, "diffusers has neither Flux2KleinPipeline nor AutoPipelineForImage2Image"
        cache_key = (model_id, dtype_name, device)
        pipe = _FLUX_PIPE_CACHE.get(cache_key)
        if pipe is None:
            pipe = pipe_cls.from_pretrained(model_id, torch_dtype=dtype)
            pipe = pipe.to(device)
            if hasattr(pipe, "set_progress_bar_config"):
                pipe.set_progress_bar_config(disable=True)
            _FLUX_PIPE_CACHE[cache_key] = pipe
        generator = torch.Generator(device=device).manual_seed(int(params.get("seed", seed)))
        kwargs = {
            "prompt": prompt,
            "image": image.convert("RGB"),
            "strength": float(params.get("strength", 0.25)),
            "guidance_scale": float(params.get("guidance_scale", 3.5)),
            "num_inference_steps": int(params.get("num_inference_steps", 20)),
            "generator": generator,
        }
        signature = inspect.signature(pipe.__call__)
        accepts_kwargs = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values())
        accepted = set(signature.parameters)
        if "image" not in accepted and "reference_image" in accepted:
            kwargs["reference_image"] = kwargs.pop("image")
        if not accepts_kwargs:
            kwargs = {key: value for key, value in kwargs.items() if key in accepted}
        out = pipe(**kwargs)
        return out.images[0].convert("RGB"), None
    except Exception as exc:
        return None, f"FLUX edit failed: {type(exc).__name__}: {exc}"


def clip_concept_minimize(image: Image.Image, params: dict[str, Any], seed: int = 0) -> tuple[Image.Image | None, str | None]:
    """Bounded PGD attack that reduces similarity to configured concept prompts."""

    try:
        import torch
        import torch.nn.functional as F

        from mirage.io_utils import pil_to_tensor, tensor_to_pil
        from mirage.models.ensemble import load_surrogate
    except ImportError as exc:
        return None, f"missing optional dependency for CLIP concept minimization: {exc.name}"

    if str(params.get("norm", "linf")) != "linf":
        return None, "clip_concept_minimize currently supports only norm=linf"

    model_specs = [str(item) for item in params.get("models", [])]
    concepts = [str(item) for item in params.get("concepts", [])]
    if not model_specs:
        return None, "clip_concept_minimize requires at least one model"
    if not concepts:
        return None, "clip_concept_minimize requires at least one concept"

    device = str(params.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    eps = float(params.get("eps", 8.0)) / 255.0
    step_size = float(params.get("step_size", 1.0)) / 255.0
    steps = int(params.get("steps", 50))
    log_every = int(params.get("log_every", 0) or 0)

    try:
        torch.manual_seed(int(params.get("seed", seed)))
        models = [load_surrogate(spec, device) for spec in model_specs]
        targets = []
        for model in models:
            if not getattr(model, "supports_text", True):
                targets.append(None)
                continue
            emb = torch.stack([model.encode_text(concept).squeeze(0) for concept in concepts]).mean(0, keepdim=True)
            targets.append(F.normalize(emb, dim=-1))

        x0 = pil_to_tensor(image).to(device)
        x = x0.detach().clone()
        if float(params.get("random_start", 0.0)) > 0:
            noise = torch.empty_like(x).uniform_(-eps, eps) * float(params["random_start"])
            x = (x + noise).clamp(0, 1)

        def concept_losses(x_in: torch.Tensor) -> list[torch.Tensor]:
            values = []
            for model, target in zip(models, targets):
                if target is None:
                    continue
                image_emb = model.encode_image(x_in)
                values.append((image_emb * target.to(image_emb.device)).sum(dim=-1).mean())
            return values

        def trace_row(step: int, x_in: torch.Tensor, values: list[torch.Tensor]) -> dict[str, Any]:
            detached = [float(value.detach().item()) for value in values]
            active_specs = [spec for spec, target in zip(model_specs, targets) if target is not None]
            return {
                "step": step,
                "loss": float(sum(detached) / len(detached)),
                "model_losses": [
                    {"model": spec, "loss": loss}
                    for spec, loss in zip(active_specs, detached)
                ],
                "linf_delta_255": float((x_in.detach() - x0).abs().max().item() * 255.0),
            }

        loss_trace = []
        last_values = concept_losses(x)
        if not last_values:
            return None, "no configured CLIP models support text concepts"
        if log_every > 0:
            loss_trace.append(trace_row(0, x, last_values))

        for step in range(1, steps + 1):
            x.requires_grad_(True)
            losses = concept_losses(x)
            loss = torch.stack(losses).mean()
            loss.backward()
            with torch.no_grad():
                x = x - step_size * x.grad.sign()
                x = torch.max(torch.min(x, x0 + eps), x0 - eps).clamp(0, 1).detach()
                should_log = log_every > 0 and (step % log_every == 0 or step == steps)
                if should_log:
                    last_values = concept_losses(x)
                    loss_trace.append(trace_row(step, x, last_values))
        out = tensor_to_pil(x)
        if log_every > 0:
            out.info["adversarial_metadata"] = {
                "loss_name": "mean_image_text_cosine_similarity",
                "loss_direction": "minimize",
                "loss_trace": loss_trace,
            }
        return out, None
    except Exception as exc:
        return None, f"CLIP concept minimization failed: {type(exc).__name__}: {exc}"
