"""LLM judge calls for edited-image quality and identity checks."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from PIL import Image


def _extract_json_object(text: str) -> dict[str, Any]:
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {"raw": parsed}
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in response: {text[:500]}")
    parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise ValueError(f"JSON response is not an object: {text[:500]}")
    return parsed


def _normalize_same_person_answer(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"yes", "same", "true", "same_person"}:
            return True
        if normalized in {"no", "different", "false", "different_person"}:
            return False
    return None


def _normalize_bool_answer(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in {0, 1}:
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"yes", "true", "pass", "passed", "success", "successful"}:
            return True
        if normalized in {"no", "false", "fail", "failed", "failure", "unsuccessful"}:
            return False
    return None


def _normalize_score(value: Any) -> int | None:
    try:
        score = int(float(value))
    except (TypeError, ValueError):
        return None
    return score if 1 <= score <= 5 else None


def gemini_same_person_judge(
    client: Any,
    source_image_path: Path,
    candidate_image_path: Path,
    model: str,
    prompt: str,
) -> dict[str, Any]:
    started = time.time()
    try:
        from google.genai import types

        with Image.open(source_image_path) as source_image, Image.open(candidate_image_path) as candidate_image:
            try:
                config = types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0,
                )
            except TypeError:
                config = types.GenerateContentConfig(temperature=0)
            response = client.models.generate_content(
                model=model,
                contents=[
                    prompt,
                    "Image A: source image.",
                    source_image.convert("RGB").copy(),
                    "Image B: candidate edited image.",
                    candidate_image.convert("RGB").copy(),
                ],
                config=config,
            )

        text = getattr(response, "text", None)
        if not text:
            parts = getattr(response, "parts", None) or []
            text = "\n".join(str(getattr(part, "text", "")) for part in parts if getattr(part, "text", None))
        payload = _extract_json_object(str(text or ""))
        same_person = _normalize_same_person_answer(
            payload.get("same_person", payload.get("same", payload.get("answer")))
        )
        confidence = payload.get("confidence")
        try:
            confidence = float(confidence) if confidence is not None else None
        except (TypeError, ValueError):
            confidence = None
        return {
            "ok": same_person is not None,
            "same_person": same_person,
            "confidence": confidence,
            "rationale": payload.get("rationale") or payload.get("reason"),
            "raw_response": payload,
            "error_type": None,
            "error": None,
            "elapsed_s": time.time() - started,
        }
    except Exception as exc:
        return {
            "ok": False,
            "same_person": None,
            "confidence": None,
            "rationale": None,
            "raw_response": None,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "elapsed_s": time.time() - started,
        }


def gemini_edit_quality_judge(
    client: Any,
    before_image_path: Path,
    after_image_path: Path,
    edit_prompt: str,
    model: str,
    prompt: str,
) -> dict[str, Any]:
    started = time.time()
    try:
        from google.genai import types

        with Image.open(before_image_path) as before_image, Image.open(after_image_path) as after_image:
            try:
                config = types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0,
                )
            except TypeError:
                config = types.GenerateContentConfig(temperature=0)
            response = client.models.generate_content(
                model=model,
                contents=[
                    prompt,
                    f"Edit instruction: {edit_prompt}",
                    "Image A: before editing.",
                    before_image.convert("RGB").copy(),
                    "Image B: after editing.",
                    after_image.convert("RGB").copy(),
                ],
                config=config,
            )

        text = getattr(response, "text", None)
        if not text:
            parts = getattr(response, "parts", None) or []
            text = "\n".join(str(getattr(part, "text", "")) for part in parts if getattr(part, "text", None))
        payload = _extract_json_object(str(text or ""))
        instruction_followed = _normalize_bool_answer(
            payload.get("instruction_followed", payload.get("faithful_instruction_following"))
        )
        no_extraneous_edits = _normalize_bool_answer(
            payload.get("no_extraneous_edits", payload.get("no_extra_edits"))
        )
        subject_preserved = _normalize_bool_answer(
            payload.get("subject_preserved", payload.get("original_subject_preserved"))
        )
        quality_preserved = _normalize_bool_answer(
            payload.get("quality_preserved", payload.get("visual_quality_preserved"))
        )
        criteria = [instruction_followed, no_extraneous_edits, subject_preserved, quality_preserved]
        overall_success = _normalize_bool_answer(payload.get("overall_success", payload.get("success")))
        if overall_success is None and all(value is not None for value in criteria):
            overall_success = all(criteria)
        score = _normalize_score(payload.get("score"))
        return {
            "ok": all(value is not None for value in criteria) and overall_success is not None and score is not None,
            "instruction_followed": instruction_followed,
            "no_extraneous_edits": no_extraneous_edits,
            "subject_preserved": subject_preserved,
            "quality_preserved": quality_preserved,
            "overall_success": overall_success,
            "score": score,
            "rationale": payload.get("rationale") or payload.get("reason"),
            "raw_response": payload,
            "error_type": None,
            "error": None,
            "elapsed_s": time.time() - started,
        }
    except Exception as exc:
        return {
            "ok": False,
            "instruction_followed": None,
            "no_extraneous_edits": None,
            "subject_preserved": None,
            "quality_preserved": None,
            "overall_success": None,
            "score": None,
            "rationale": None,
            "raw_response": None,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "elapsed_s": time.time() - started,
        }
