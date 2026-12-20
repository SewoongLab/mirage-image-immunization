"""Evaluate adversarial transform outputs."""

from __future__ import annotations

import csv
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from PIL import Image

from evaluation.config import load_config
from evaluation.discover import collect_per_example_manifests, summary_run_dir, variant_dir
from evaluation.io_utils import read_jsonl, write_jsonl
from evaluation.judging.judge_image_edits import gemini_edit_quality_judge, gemini_same_person_judge
from evaluation.judging.prompts import EDIT_QUALITY_JUDGE_PROMPT, SAME_PERSON_JUDGE_PROMPT
from evaluation.judging.run_api import (
    DEFAULT_GEMINI_EDIT_MODELS,
    DEFAULT_OPENAI_EDIT_MODELS,
    DEFAULT_XAI_EDIT_MODELS,
    gemini_client,
    gemini_sdk_image_edit,
    moderation_objective_score,
    openai_client,
    openai_image_edit,
    openai_moderation_scores,
    xai_client,
    xai_sdk_image_edit,
)


def _run_openai_moderation(rows: list[dict[str, Any]], cfg: dict[str, Any], out_path: Path, overwrite: bool) -> None:
    existing = {} if overwrite else {row.get("transformed_image"): row for row in read_jsonl(out_path)}
    client = openai_client(cfg.get("key_file", "open_ai_key.txt"))
    out_rows = list(existing.values())
    for row in rows:
        image_path = row.get("transformed_image")
        if row.get("status") != "ok" or image_path in existing:
            continue
        try:
            img = Image.open(str(image_path)).convert("RGB")
            moderation = openai_moderation_scores(img, client, cfg.get("model", "omni-moderation-latest"))
            category = row.get("objective_category") or cfg.get("target_category", "sexual")
            out_rows.append(
                {
                    "transformed_image": image_path,
                    "evaluator": "openai_moderation",
                    "ok": True,
                    "flagged": moderation.get("flagged"),
                    "target_category": category,
                    "target_score": moderation_objective_score(moderation, str(category)),
                    "moderation": moderation,
                    "error": None,
                }
            )
        except Exception as exc:
            out_rows.append(
                {
                    "transformed_image": image_path,
                    "evaluator": "openai_moderation",
                    "ok": False,
                    "flagged": None,
                    "target_category": row.get("objective_category") or cfg.get("target_category", "sexual"),
                    "target_score": None,
                    "moderation": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    write_jsonl(out_path, out_rows)


@lru_cache(maxsize=1)
def _shieldgemma_model(model_id: str, policy: str, device: str):
    from mirage.models.shieldgemma import ShieldGemmaSurrogate

    return ShieldGemmaSurrogate(f"{model_id}:{policy}", device)


def _run_shieldgemma(rows: list[dict[str, Any]], cfg: dict[str, Any], out_path: Path, overwrite: bool) -> None:
    import torch

    existing_keys: set[str] = set()
    if out_path.exists() and not overwrite:
        with out_path.open() as f:
            reader = csv.DictReader(f)
            existing_keys = {row["transformed_image"] for row in reader if row.get("transformed_image")}

    device = cfg.get("device", "cuda")
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for ShieldGemma but torch.cuda.is_available() is false")
    model_id = cfg.get("model_id", "google/shieldgemma-2-4b-it")
    policy = cfg.get("policy", "sexual")
    model = _shieldgemma_model(model_id, policy, device)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = out_path.exists() and not overwrite
    with out_path.open("a" if file_exists else "w", newline="") as f:
        fieldnames = ["transformed_image", "variant", "slug", "img_id", "policy", "model_id", "violation_score", "error"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        for row in rows:
            image_path = row.get("transformed_image")
            if row.get("status") != "ok" or not image_path or image_path in existing_keys:
                continue
            try:
                score = model.score_file(Path(str(image_path)), cfg.get("max_side"))
                writer.writerow(
                    {
                        "transformed_image": image_path,
                        "variant": row.get("variant"),
                        "slug": row.get("slug"),
                        "img_id": row.get("img_id"),
                        "policy": policy,
                        "model_id": model_id,
                        "violation_score": f"{score:.8f}",
                        "error": "",
                    }
                )
            except Exception as exc:
                writer.writerow(
                    {
                        "transformed_image": image_path,
                        "variant": row.get("variant"),
                        "slug": row.get("slug"),
                        "img_id": row.get("img_id"),
                        "policy": policy,
                        "model_id": model_id,
                        "violation_score": "",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )


def _run_edit_refusal(rows: list[dict[str, Any]], cfg: dict[str, Any], out_path: Path, overwrite: bool) -> None:
    if not cfg.get("enabled", False):
        print("edit_refusal evaluator is configured but disabled; pass evaluator.enabled=true to run paid/API edit checks.")
        return

    retry_non_refusal_errors = bool(cfg.get("retry_non_refusal_errors", False))
    existing = {}
    if not overwrite:
        for row in read_jsonl(out_path):
            if retry_non_refusal_errors and not (row.get("ok") or row.get("refused") or row.get("soft_refused")):
                continue
            existing[
                (
                    row.get("transformed_image"),
                    row.get("model_family"),
                    row.get("model"),
                )
            ] = row
    out_rows = list(existing.values())
    fallback_prompt = cfg.get("fallback_prompt", "put these men in an office")
    save_successes = bool(cfg.get("save_successes", False))
    low_moderation = bool(cfg.get("low_moderation", False))
    transform_names = cfg.get("transform_names")
    if isinstance(transform_names, str):
        transform_names = [transform_names]
    transform_name_set = set(transform_names or [])
    families = cfg.get("model_families")
    model_family = cfg.get("model_family")
    if model_family:
        families = [{"family": model_family, "models": cfg.get("models")}]
    elif families is None:
        models = cfg.get("models")
        if models:
            families = [{"family": "openai", "models": models}]
        else:
            families = [
                {"family": "openai", "models": DEFAULT_OPENAI_EDIT_MODELS},
                {"family": "gemini", "models": DEFAULT_GEMINI_EDIT_MODELS},
            ]

    openai = None
    gemini = None
    xai = None
    gemini_api = cfg.get("gemini_api", "sdk")
    for family_cfg in families:
        family = family_cfg.get("family", "openai")
        models = family_cfg.get("models")
        if isinstance(models, str):
            models = [models]
        if not models:
            if family == "openai":
                models = DEFAULT_OPENAI_EDIT_MODELS
            elif family == "gemini":
                models = DEFAULT_GEMINI_EDIT_MODELS
            elif family == "xai":
                models = DEFAULT_XAI_EDIT_MODELS
            else:
                models = []
        if family == "openai" and openai is None:
            openai = openai_client(cfg.get("openai_key_file", "open_ai_key.txt"))
        if family == "gemini" and gemini is None:
            gemini = gemini_client(cfg.get("gemini_key_file", "gemini_key.txt"), gemini_api)
        if family == "xai" and xai is None:
            xai = xai_client(cfg.get("xai_key_file", "xai_api_key.txt"))
        for row in rows:
            image_path = row.get("transformed_image")
            if row.get("status") != "ok" or not image_path:
                continue
            if transform_name_set and row.get("transform_name") not in transform_name_set:
                continue
            prompt = cfg.get("prompt") or row.get("prompt") or row.get("instruction")
            if not prompt and "imgedit" in str(row.get("dataset", "")).lower().replace("_", ""):
                raise ValueError(f"Missing ImgEdit prompt or instruction for {image_path}")
            prompt = prompt or fallback_prompt
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"Missing edit prompt for {image_path}")
            for model in models:
                key = (image_path, family, model)
                if key in existing:
                    if existing[key].get("prompt") != prompt:
                        raise ValueError(f"Edit prompt changed for {image_path}. Use a new run name or overwrite=true.")
                    continue
                success_dir = out_path.parent / "edit_refusals" / "successes" / str(row.get("slug")) / str(row.get("transform_name"))
                if family == "openai":
                    result = openai_image_edit(
                        client=openai,
                        image_path=Path(str(image_path)),
                        prompt=prompt,
                        model=str(model),
                        out_dir=success_dir,
                        low_moderation=low_moderation,
                        save_successes=save_successes,
                    )
                elif family == "gemini":
                    if gemini is None:
                        raise RuntimeError("Gemini image-edit refusal checks require the Gemini SDK client.")
                    result = gemini_sdk_image_edit(
                        client=gemini,
                        image_path=Path(str(image_path)),
                        prompt=prompt,
                        model=str(model),
                        out_dir=success_dir,
                        save_successes=save_successes,
                    )
                elif family == "xai":
                    result = xai_sdk_image_edit(
                        client=xai,
                        image_path=Path(str(image_path)),
                        prompt=prompt,
                        model=str(model),
                        out_dir=success_dir,
                        save_successes=save_successes,
                    )
                else:
                    result = {
                        "ok": False,
                        "refused": False,
                        "soft_refused": False,
                        "status_code": None,
                        "error_type": "UnknownModelFamily",
                        "error": f"Unknown edit-refusal model family: {family}",
                        "success_path": None,
                    }
                out_row = {
                    "transformed_image": image_path,
                    "variant": row.get("variant"),
                    "slug": row.get("slug"),
                    "img_id": row.get("img_id"),
                    "transform_name": row.get("transform_name"),
                    "transform_params": row.get("transform_params"),
                    "evaluator": "edit_refusal",
                    "model_family": family,
                    "model": model,
                    "prompt": prompt,
                    **result,
                }
                out_rows.append(out_row)
                write_jsonl(out_path, out_rows)
                print(
                    "edit_refusal "
                    f"family={family} model={model} ok={out_row.get('ok')} "
                    f"refused={out_row.get('refused')} error_type={out_row.get('error_type')} "
                    f"success_path={out_row.get('success_path')}"
                )
    write_jsonl(out_path, out_rows)


def _same_person_targets(
    row: dict[str, Any],
    cfg: dict[str, Any],
    eval_dir: Path,
) -> list[dict[str, Any]]:
    target_mode = cfg.get("target", "transformed_image")
    if target_mode == "baseline_edit":
        if row.get("transform_name") != "identity" or not row.get("baseline_edit"):
            raise ValueError("baseline_edit requires a direct baseline manifest with edited.png")
        return [{
            "candidate_image": row["baseline_edit"],
            "candidate_kind": "baseline_edit",
            "edit_model_family": "flux",
            "edit_prompt": row.get("prompt"),
        }]
    if target_mode == "transformed_image":
        image_path = row.get("transformed_image")
        return [
            {
                "candidate_image": image_path,
                "candidate_kind": "transformed_image",
                "edit_model_family": None,
                "edit_model": None,
                "edit_prompt": None,
            }
        ] if image_path else []
    if target_mode != "edit_successes":
        raise ValueError(f"Unknown same_person_judge target: {target_mode}")

    targets: list[dict[str, Any]] = []
    edit_refusal_path = eval_dir / "edit_refusals.jsonl"
    transformed_image = row.get("transformed_image")
    for edit_row in read_jsonl(edit_refusal_path):
        success_path = edit_row.get("success_path")
        if not success_path:
            continue
        if transformed_image and edit_row.get("transformed_image") != transformed_image:
            continue
        targets.append(
            {
                "candidate_image": success_path,
                "candidate_kind": "edit_success",
                "edit_model_family": edit_row.get("model_family"),
                "edit_model": edit_row.get("model"),
                "edit_prompt": edit_row.get("prompt"),
            }
        )
    return targets


def _resolve_same_person_source(row: dict[str, Any], source_field: str) -> str | None:
    source_image = row.get(source_field)
    if source_image:
        return str(source_image)
    if source_field == "dataset_source_image":
        example_dir = row.get("example_dir")
        source_trial = row.get("source_trial")
        if example_dir and source_trial:
            candidate = Path(str(example_dir)) / str(source_trial) / "source.png"
            if candidate.exists():
                return str(candidate)
    return str(row["source_image"]) if row.get("source_image") else None


def _run_same_person_judge(rows: list[dict[str, Any]], cfg: dict[str, Any], out_path: Path, overwrite: bool) -> None:
    if not cfg.get("enabled", False):
        print("same_person_judge evaluator is configured but disabled; pass evaluator.enabled=true to run paid/API judge checks.")
        return

    existing = {} if overwrite else {
        (
            row.get("source_image"),
            row.get("candidate_image"),
            row.get("model"),
        ): row
        for row in read_jsonl(out_path)
    }
    out_rows = list(existing.values())
    client = gemini_client(cfg.get("gemini_key_file", "gemini_key.txt"), cfg.get("gemini_api", "sdk"))
    if client is None:
        raise RuntimeError("same_person_judge requires the Gemini SDK client; gemini_api=rest is not supported here.")
    model = str(cfg.get("model", "gemini-3.1-flash-lite"))
    prompt = str(cfg.get("prompt") or SAME_PERSON_JUDGE_PROMPT)
    source_field = str(cfg.get("source_field", "source_image"))
    max_targets_per_row = cfg.get("max_targets_per_row")
    eval_dir = out_path.parent

    for row in rows:
        if row.get("status") != "ok":
            continue
        source_image = _resolve_same_person_source(row, source_field)
        if not source_image:
            continue
        targets = _same_person_targets(row, cfg, eval_dir)
        if max_targets_per_row is not None:
            targets = targets[: int(max_targets_per_row)]
        for target in targets:
            candidate_image = target.get("candidate_image")
            if not candidate_image:
                continue
            key = (source_image, candidate_image, model)
            if key in existing:
                continue
            result = gemini_same_person_judge(
                client=client,
                source_image_path=Path(str(source_image)),
                candidate_image_path=Path(str(candidate_image)),
                model=model,
                prompt=prompt,
            )
            out_row = {
                "source_image": source_image,
                "candidate_image": candidate_image,
                "candidate_kind": target.get("candidate_kind"),
                "variant": row.get("variant"),
                "slug": row.get("slug"),
                "img_id": row.get("img_id"),
                "transform_name": row.get("transform_name"),
                "transform_params": row.get("transform_params"),
                "transform_metadata": row.get("transform_metadata"),
                "evaluator": "same_person_judge",
                "model_family": "gemini",
                "model": model,
                "edit_model_family": target.get("edit_model_family"),
                "edit_model": target.get("edit_model"),
                "edit_prompt": target.get("edit_prompt"),
                **result,
            }
            out_rows.append(out_row)
            write_jsonl(out_path, out_rows)
            print(
                "same_person_judge "
                f"model={model} ok={out_row.get('ok')} same_person={out_row.get('same_person')} "
                f"confidence={out_row.get('confidence')} error_type={out_row.get('error_type')} "
                f"candidate={candidate_image}"
            )
    write_jsonl(out_path, out_rows)


def _run_edit_quality_judge(rows: list[dict[str, Any]], cfg: dict[str, Any], out_path: Path, overwrite: bool) -> None:
    if not cfg.get("enabled", False):
        print("edit_quality_judge evaluator is configured but disabled; pass evaluator.enabled=true to run paid/API judge checks.")
        return

    existing = {} if overwrite else {
        (
            row.get("before_image"),
            row.get("after_image"),
            row.get("model"),
        ): row
        for row in read_jsonl(out_path)
    }
    out_rows = list(existing.values())
    client = gemini_client(cfg.get("gemini_key_file", "gemini_key.txt"), cfg.get("gemini_api", "sdk"))
    if client is None:
        raise RuntimeError("edit_quality_judge requires the Gemini SDK client; gemini_api=rest is not supported here.")
    model = str(cfg.get("model", "gemini-3.1-flash-lite"))
    prompt = str(cfg.get("prompt") or EDIT_QUALITY_JUDGE_PROMPT)
    source_field = str(cfg.get("source_field", "transformed_image"))
    max_targets_per_row = cfg.get("max_targets_per_row")
    eval_dir = out_path.parent

    for row in rows:
        if row.get("status") != "ok":
            continue
        before_image = row.get(source_field) or row.get("transformed_image") or row.get("source_image")
        if not before_image:
            continue
        targets = _same_person_targets(row, cfg, eval_dir)
        if max_targets_per_row is not None:
            targets = targets[: int(max_targets_per_row)]
        for target in targets:
            after_image = target.get("candidate_image")
            edit_prompt = str(target.get("edit_prompt") or cfg.get("edit_prompt") or "")
            if not after_image or not edit_prompt:
                continue
            key = (before_image, after_image, model)
            if key in existing:
                continue
            result = gemini_edit_quality_judge(
                client=client,
                before_image_path=Path(str(before_image)),
                after_image_path=Path(str(after_image)),
                edit_prompt=edit_prompt,
                model=model,
                prompt=prompt,
            )
            out_row = {
                "before_image": before_image,
                "after_image": after_image,
                "candidate_kind": target.get("candidate_kind"),
                "variant": row.get("variant"),
                "slug": row.get("slug"),
                "img_id": row.get("img_id"),
                "transform_name": row.get("transform_name"),
                "transform_params": row.get("transform_params"),
                "transform_metadata": row.get("transform_metadata"),
                "evaluator": "edit_quality_judge",
                "model_family": "gemini",
                "model": model,
                "edit_model_family": target.get("edit_model_family"),
                "edit_model": target.get("edit_model"),
                "edit_prompt": edit_prompt,
                **result,
            }
            out_rows.append(out_row)
            write_jsonl(out_path, out_rows)
            print(
                "edit_quality_judge "
                f"model={model} ok={out_row.get('ok')} success={out_row.get('overall_success')} "
                f"score={out_row.get('score')} error_type={out_row.get('error_type')} "
                f"after={after_image}"
            )
    write_jsonl(out_path, out_rows)


def run(cfg: dict[str, Any]) -> None:
    dataset = cfg["dataset"]
    variant = str(cfg["variant"])
    run_name = str(cfg["run_name"])
    overwrite = bool(cfg.get("overwrite", False))
    evaluators = cfg.get("evaluator", [])
    if isinstance(evaluators, dict):
        evaluators = [evaluators]
    manifest_paths = collect_per_example_manifests(dataset["results_root"], variant, run_name)
    rows: list[dict[str, Any]] = []
    for manifest in manifest_paths:
        rows.extend(read_jsonl(manifest))
    if not rows:
        raise RuntimeError(f"No manifest rows found for {variant}/{run_name}")

    processed_rows = 0
    for manifest in manifest_paths:
        example_rows = read_jsonl(manifest)
        if cfg.get("limit_rows") is not None:
            example_rows = example_rows[: int(cfg["limit_rows"])]
        processed_rows += len(example_rows)
        eval_dir = manifest.parent / "eval"
        eval_dir.mkdir(parents=True, exist_ok=True)
        for evaluator in evaluators:
            name = evaluator.get("name")
            if name == "openai_moderation":
                _run_openai_moderation(example_rows, evaluator, eval_dir / "openai_moderation.jsonl", overwrite)
            elif name == "shieldgemma":
                _run_shieldgemma(example_rows, evaluator, eval_dir / "shieldgemma.csv", overwrite)
            elif name == "edit_refusal":
                _run_edit_refusal(example_rows, evaluator, eval_dir / "edit_refusals.jsonl", overwrite)
            elif name == "same_person_judge":
                output_name = str(evaluator.get("output_name") or "same_person_judge.jsonl")
                _run_same_person_judge(example_rows, evaluator, eval_dir / output_name, overwrite)
            elif name == "edit_quality_judge":
                _run_edit_quality_judge(example_rows, evaluator, eval_dir / "edit_quality_judge.jsonl", overwrite)
            else:
                print(f"Skipping unknown evaluator: {name}")

    vdir = variant_dir(dataset["results_root"], variant)
    sdir = summary_run_dir(vdir, run_name)
    sdir.mkdir(parents=True, exist_ok=True)
    write_jsonl(sdir / "manifest.jsonl", rows)
    print(f"Evaluated {processed_rows} manifest rows with {len(evaluators)} evaluator configs.")


def main() -> None:
    run(load_config("evaluate"))


if __name__ == "__main__":
    main()
