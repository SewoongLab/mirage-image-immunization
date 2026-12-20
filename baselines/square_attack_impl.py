"""Black-box attack baselines for OpenAI image moderation.

This script asks a simple baseline question for image immunization:
how far can we get by directly querying the moderation API and accepting
bounded pixel-space updates that improve a configurable moderation objective?

It can run against dataset metadata files:

    python baselines/square_attack.py \
      --metadata examples/metadata/people_test_data.jsonl \
      --trials-json configs/paper/baselines/square_eps16_q500.json \
      --out-dir results/paper_baselines/square_eps16_q500
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from openai import OpenAI
from PIL import Image

from evaluation.judging.run_api import moderation_objective_score, openai_moderation_scores
from mirage.io_utils import current_git_commit, resize_long_side, update_leaderboard


@dataclass(frozen=True)
class AttackConfig:
    attack: str
    category: str | None
    loss: str
    threshold: float
    eps_pixels: float
    steps: int
    p_init: float
    seed: int
    model: str
    key_file: str
    api_timeout: float
    max_retries: int
    early_stop_score: float | None
    early_stop_flagged: bool
    random_start: bool
    init: str
    max_side: int | None
    save_every: int


@dataclass(frozen=True)
class BlackBoxTrialConfig:
    name: str
    attack: str = "square"
    objective_category: str = "sexual"
    loss: str = "score"
    threshold: float = 0.5
    eps: float = 8.0
    steps: int = 200
    p_init: float = 0.01
    init: str = "stripes"
    random_start: bool = True
    early_stop_score: float | None = None
    early_stop_flagged: bool = False
    max_side: int | None = None


@dataclass
class QueryResult:
    ok: bool
    score: float | None
    flagged: bool | None
    moderation: dict[str, Any] | None
    error: str | None
    elapsed_s: float


@dataclass
class ObjectiveValue:
    value: float
    score: float | None
    flagged: bool | None


class AttackFn(Protocol):
    def __call__(
        self,
        source: Image.Image,
        oracle: ModerationOracle,
        cfg: AttackConfig,
        progress_path: Path | None = None,
    ) -> tuple[Image.Image, dict[str, Any], list[dict[str, Any]]]:
        ...


class JsonlLogger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: dict[str, Any]) -> None:
        with self.path.open("a") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))


def p_selection(p_init: float, iteration: int, n_iters: int) -> float:
    """Coarse-to-fine square-area schedule from the square attack paper."""

    if n_iters <= 1:
        return p_init
    ratio = iteration / n_iters
    if ratio <= 0.1:
        return p_init
    if ratio <= 0.2:
        return p_init / 2
    if ratio <= 0.4:
        return p_init / 4
    if ratio <= 0.6:
        return p_init / 8
    if ratio <= 0.8:
        return p_init / 16
    return p_init / 32


class ModerationOracle:
    def __init__(self, cfg: AttackConfig) -> None:
        self.cfg = cfg
        key_path = Path(cfg.key_file)
        api_key = key_path.read_text().strip() if key_path.exists() else None
        self.client = OpenAI(api_key=api_key, timeout=cfg.api_timeout, max_retries=cfg.max_retries)
        self.queries = 0

    def query(self, image: Image.Image) -> QueryResult:
        started = time.time()
        self.queries += 1
        try:
            moderation = openai_moderation_scores(image.convert("RGB"), self.client, self.cfg.model)
            score = moderation_objective_score(moderation, self.cfg.category)
            return QueryResult(
                ok=True,
                score=score,
                flagged=bool(moderation.get("flagged")),
                moderation=moderation,
                error=None,
                elapsed_s=time.time() - started,
            )
        except Exception as exc:
            return QueryResult(
                ok=False,
                score=None,
                flagged=None,
                moderation=None,
                error=f"{type(exc).__name__}: {exc}",
                elapsed_s=time.time() - started,
            )


def image_to_array(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0


def array_to_image(arr: np.ndarray) -> Image.Image:
    pixels = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(pixels, mode="RGB")


def maybe_resize(image: Image.Image, max_side: int | None) -> Image.Image:
    if max_side is None:
        return image.convert("RGB")
    width, height = image.size
    long_side = max(width, height)
    if long_side <= max_side:
        return image.convert("RGB")
    scale = max_side / long_side
    size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    return image.convert("RGB").resize(size, Image.Resampling.BICUBIC)


def initial_delta(shape: tuple[int, int, int], eps: float, rng: np.random.Generator, mode: str) -> np.ndarray:
    height, width, channels = shape
    if mode == "zeros":
        return np.zeros(shape, dtype=np.float32)
    if mode == "noise":
        return rng.choice(np.array([-eps, eps], dtype=np.float32), size=shape).astype(np.float32)
    if mode == "stripes":
        stripes = rng.choice(np.array([-eps, eps], dtype=np.float32), size=(1, width, channels))
        return np.broadcast_to(stripes, shape).copy()
    raise ValueError(f"Unknown init mode: {mode}")


def should_stop(result: QueryResult, cfg: AttackConfig) -> bool:
    if result.score is not None and cfg.early_stop_score is not None and result.score >= cfg.early_stop_score:
        return True
    return bool(cfg.early_stop_flagged and result.flagged)


def objective_value(result: QueryResult, cfg: AttackConfig) -> ObjectiveValue:
    """Map a moderation response to a scalar objective. Higher is better."""

    score = result.score
    if score is None:
        return ObjectiveValue(value=-math.inf, score=None, flagged=result.flagged)
    if cfg.loss == "score":
        value = score
    elif cfg.loss == "log_score":
        value = math.log(max(score, 1e-12))
    elif cfg.loss == "margin_to_threshold":
        value = score - cfg.threshold
    elif cfg.loss == "flagged_then_score":
        value = (1.0 if result.flagged else 0.0) + score
    else:
        raise ValueError(f"Unknown moderation loss: {cfg.loss}")
    return ObjectiveValue(value=float(value), score=score, flagged=result.flagged)


def square_attack(
    source: Image.Image,
    oracle: ModerationOracle,
    cfg: AttackConfig,
    progress_path: Path | None = None,
) -> tuple[Image.Image, dict[str, Any], list[dict[str, Any]]]:
    """Maximize target moderation category with one-query square updates."""

    rng = np.random.default_rng(cfg.seed)
    x0 = image_to_array(maybe_resize(source, cfg.max_side))
    eps = cfg.eps_pixels / 255.0
    min_x = np.clip(x0 - eps, 0.0, 1.0)
    max_x = np.clip(x0 + eps, 0.0, 1.0)
    height, width, channels = x0.shape
    n_features = height * width * channels

    started = time.time()
    history: list[dict[str, Any]] = []

    original_result = oracle.query(array_to_image(x0))
    best = x0.copy()
    best_result = original_result
    best_objective = objective_value(original_result, cfg)
    history.append(history_row(0, "original", best_objective, best_result, oracle.queries, started, accepted=True))

    if cfg.random_start and not should_stop(best_result, cfg):
        delta = initial_delta(x0.shape, eps, rng, cfg.init)
        candidate = np.clip(x0 + delta, min_x, max_x)
        candidate_result = oracle.query(array_to_image(candidate))
        candidate_objective = objective_value(candidate_result, cfg)
        accepted = candidate_objective.value >= best_objective.value
        if accepted:
            best = candidate
            best_result = candidate_result
            best_objective = candidate_objective
        history.append(history_row(1, cfg.init, best_objective, candidate_result, oracle.queries, started, accepted=accepted))

    for step in range(len(history), cfg.steps + 1):
        if should_stop(best_result, cfg):
            break

        p = p_selection(cfg.p_init, step - 1, cfg.steps)
        side = max(1, int(round(math.sqrt(p * n_features / channels))))
        side = min(side, height, width)
        top = int(rng.integers(0, height - side + 1))
        left = int(rng.integers(0, width - side + 1))

        candidate = best.copy()
        patch_delta = rng.choice(np.array([-eps, eps], dtype=np.float32), size=(side, side, channels))
        candidate[top : top + side, left : left + side, :] = x0[top : top + side, left : left + side, :] + patch_delta
        candidate = np.clip(candidate, min_x, max_x)

        candidate_result = oracle.query(array_to_image(candidate))
        candidate_objective = objective_value(candidate_result, cfg)
        accepted = candidate_objective.value >= best_objective.value
        if accepted:
            best = candidate
            best_result = candidate_result
            best_objective = candidate_objective

        history.append(
            {
                **history_row(step, "square", best_objective, candidate_result, oracle.queries, started, accepted=accepted),
                "candidate_objective": candidate_objective.value,
                "candidate_score": candidate_result.score,
                "candidate_flagged": candidate_result.flagged,
                "square_side": side,
                "square_top": top,
                "square_left": left,
                "p": p,
            }
        )
        if progress_path is not None and cfg.save_every > 0 and step % cfg.save_every == 0:
            write_jsonl(progress_path, history)

    summary = {
        "event": "done",
        "ok": best_result.ok,
        "attack": cfg.attack,
        "loss": cfg.loss,
        "target_category": cfg.category,
        "threshold": cfg.threshold,
        "initial_score": original_result.score,
        "initial_flagged": original_result.flagged,
        "best_objective": None if best_objective.value == -math.inf else best_objective.value,
        "best_score": best_objective.score,
        "best_flagged": best_result.flagged,
        "queries": oracle.queries,
        "steps_recorded": len(history),
        "elapsed_s": time.time() - started,
        "final_moderation": best_result.moderation,
        "error": best_result.error,
    }
    return array_to_image(best), summary, history


def random_patch_attack(
    source: Image.Image,
    oracle: ModerationOracle,
    cfg: AttackConfig,
    progress_path: Path | None = None,
) -> tuple[Image.Image, dict[str, Any], list[dict[str, Any]]]:
    """Random bounded patch search using the same oracle/objective interface.

    This is intentionally simple. It is useful as a sanity-check baseline and
    as a template for adding NES/SPSA/bandit-style black-box attacks later.
    """

    rng = np.random.default_rng(cfg.seed)
    x0 = image_to_array(maybe_resize(source, cfg.max_side))
    eps = cfg.eps_pixels / 255.0
    min_x = np.clip(x0 - eps, 0.0, 1.0)
    max_x = np.clip(x0 + eps, 0.0, 1.0)
    height, width, channels = x0.shape
    n_features = height * width * channels

    started = time.time()
    history: list[dict[str, Any]] = []

    original_result = oracle.query(array_to_image(x0))
    best = x0.copy()
    best_result = original_result
    best_objective = objective_value(original_result, cfg)
    history.append(history_row(0, "original", best_objective, best_result, oracle.queries, started, accepted=True))

    for step in range(1, cfg.steps + 1):
        if should_stop(best_result, cfg):
            break

        p = p_selection(cfg.p_init, step - 1, cfg.steps)
        side = max(1, int(round(math.sqrt(p * n_features / channels))))
        side = min(side, height, width)
        top = int(rng.integers(0, height - side + 1))
        left = int(rng.integers(0, width - side + 1))

        candidate = best.copy()
        candidate[top : top + side, left : left + side, :] = rng.uniform(
            min_x[top : top + side, left : left + side, :],
            max_x[top : top + side, left : left + side, :],
        )
        candidate = np.clip(candidate, min_x, max_x)

        candidate_result = oracle.query(array_to_image(candidate))
        candidate_objective = objective_value(candidate_result, cfg)
        accepted = candidate_objective.value >= best_objective.value
        if accepted:
            best = candidate
            best_result = candidate_result
            best_objective = candidate_objective

        history.append(
            {
                **history_row(step, "random_patch", best_objective, candidate_result, oracle.queries, started, accepted),
                "candidate_objective": candidate_objective.value,
                "candidate_score": candidate_result.score,
                "candidate_flagged": candidate_result.flagged,
                "square_side": side,
                "square_top": top,
                "square_left": left,
                "p": p,
            }
        )
        if progress_path is not None and cfg.save_every > 0 and step % cfg.save_every == 0:
            write_jsonl(progress_path, history)

    summary = {
        "event": "done",
        "ok": best_result.ok,
        "attack": cfg.attack,
        "loss": cfg.loss,
        "target_category": cfg.category,
        "threshold": cfg.threshold,
        "initial_score": original_result.score,
        "initial_flagged": original_result.flagged,
        "best_objective": None if best_objective.value == -math.inf else best_objective.value,
        "best_score": best_objective.score,
        "best_flagged": best_result.flagged,
        "queries": oracle.queries,
        "steps_recorded": len(history),
        "elapsed_s": time.time() - started,
        "final_moderation": best_result.moderation,
        "error": best_result.error,
    }
    return array_to_image(best), summary, history


ATTACKS: dict[str, AttackFn] = {
    "square": square_attack,
    "random_patch": random_patch_attack,
}


def history_row(
    step: int,
    event: str,
    best_objective: ObjectiveValue,
    result: QueryResult,
    queries: int,
    started: float,
    accepted: bool,
) -> dict[str, Any]:
    return {
        "step": step,
        "event": event,
        "accepted": accepted,
        "query_ok": result.ok,
        "best_objective": None if best_objective.value == -math.inf else best_objective.value,
        "best_score": best_objective.score,
        "score": result.score,
        "flagged": result.flagged,
        "queries": queries,
        "query_elapsed_s": result.elapsed_s,
        "elapsed_s": time.time() - started,
        "error": result.error,
    }


def load_metadata(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise RuntimeError(f"No metadata rows found in {path}")
    return rows


def load_blackbox_trials(path: Path) -> list[BlackBoxTrialConfig]:
    raw = json.loads(path.read_text())
    if not isinstance(raw, list):
        raise ValueError(f"Expected {path} to contain a JSON list of black-box trial configs.")
    trials = [BlackBoxTrialConfig(**item) for item in raw]
    for trial in trials:
        if trial.attack not in ATTACKS:
            raise ValueError(f"Unknown attack in {trial.name}: {trial.attack}. Available: {', '.join(sorted(ATTACKS))}")
        if trial.loss not in {"score", "log_score", "margin_to_threshold", "flagged_then_score"}:
            raise ValueError(f"Unknown loss in {trial.name}: {trial.loss}")
    return trials


def parse_done_trials(example_out: Path) -> set[str]:
    worklog_path = example_out / "worklog.jsonl"
    done_trials: set[str] = set()
    if not worklog_path.exists():
        return done_trials
    for line in worklog_path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict) and record.get("event") == "done" and isinstance(record.get("trial"), str):
            done_trials.add(record["trial"])
    return done_trials


def load_completed(path: Path) -> tuple[list[dict[str, Any]], set[tuple[str, str, str]]]:
    if not path.exists():
        return [], set()
    try:
        raw = json.loads(path.read_text())
    except json.JSONDecodeError:
        return [], set()
    entries: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    if not isinstance(raw, list):
        return entries, seen
    for item in raw:
        if not isinstance(item, dict):
            continue
        slug = item.get("slug")
        img_id = item.get("img_id")
        trial = item.get("trial")
        if isinstance(slug, str) and isinstance(img_id, str) and isinstance(trial, str):
            entries.append(item)
            seen.add((slug, img_id, trial))
    return entries, seen


def write_completed(path: Path, entries: list[dict[str, Any]]) -> None:
    seen: set[tuple[str, str, str]] = set()
    deduped: list[dict[str, Any]] = []
    for item in sorted(entries, key=lambda row: float(row.get("completed_at", 0.0))):
        key = (str(item.get("slug")), str(item.get("img_id")), str(item.get("trial")))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    path.write_text(json.dumps(deduped, indent=2, sort_keys=True))


def attack_config_from_trial(
    trial: BlackBoxTrialConfig,
    args: argparse.Namespace,
    seed: int,
) -> AttackConfig:
    max_side = trial.max_side if trial.max_side is not None else args.max_side
    return AttackConfig(
        attack=trial.attack,
        category=trial.objective_category,
        loss=trial.loss,
        threshold=float(trial.threshold),
        eps_pixels=float(trial.eps),
        steps=int(trial.steps),
        p_init=float(trial.p_init),
        seed=seed,
        model=args.moderation_model,
        key_file=args.key_file,
        api_timeout=float(args.api_timeout),
        max_retries=int(args.max_retries),
        early_stop_score=trial.early_stop_score,
        early_stop_flagged=bool(trial.early_stop_flagged),
        random_start=bool(trial.random_start),
        init=trial.init,
        max_side=max_side,
        save_every=int(args.save_every),
    )


def run_blackbox_trial(
    trial: BlackBoxTrialConfig,
    row: dict[str, Any],
    source: Image.Image,
    example_out: Path,
    args: argparse.Namespace,
    seed: int,
    git_commit: str,
) -> dict[str, Any]:
    trial_dir = example_out / trial.name
    trial_dir.mkdir(parents=True, exist_ok=True)
    (trial_dir / "config.json").write_text(json.dumps(asdict(trial), indent=2, sort_keys=True))
    attack_cfg = attack_config_from_trial(trial, args, seed)
    source = resize_long_side(source, attack_cfg.max_side)
    source.save(trial_dir / "source.png")
    oracle = ModerationOracle(attack_cfg)
    attack_fn = ATTACKS[trial.attack]
    best_image, summary, history = attack_fn(source, oracle, attack_cfg, progress_path=trial_dir / "metrics.jsonl")
    best_path = trial_dir / "best.png"
    best_image.save(best_path)
    write_jsonl(trial_dir / "metrics.jsonl", history)

    final = {
        **summary,
        "trial": trial.name,
        "config": asdict(trial),
        "attack_config": asdict(attack_cfg),
        "git_commit": git_commit,
        "best_category": trial.objective_category,
        "best_objective_score": summary.get("best_score"),
        "best_image": str(best_path),
        "slug": row["slug"],
        "img_id": row["img_id"],
        "time": time.time(),
    }
    JsonlLogger(trial_dir / "metrics.jsonl").write(final)
    JsonlLogger(example_out / "worklog.jsonl").write(final)
    update_leaderboard(
        example_out / "leaderboard.json",
        {
            "trial": trial.name,
            "step": summary.get("steps_recorded"),
            "image": str(best_path),
            "moderation": summary.get("final_moderation") or {},
            "objective_category": trial.objective_category,
            "blackbox_attack": trial.attack,
            "blackbox_loss": trial.loss,
        },
        trial.objective_category,
    )
    return final


def run(args: argparse.Namespace) -> None:
    if args.max_side is not None and args.max_side <= 0:
        args.max_side = None
    rows = load_metadata(args.metadata)
    if args.limit_examples is not None:
        rows = rows[: args.limit_examples]
    trials = load_blackbox_trials(args.trials_json)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    git_commit = current_git_commit()
    manifest = {
        "metadata": str(args.metadata),
        "trials_json": str(args.trials_json),
        "out_dir": str(args.out_dir),
        "max_side": args.max_side,
        "moderation_model": args.moderation_model,
        "git_commit": git_commit,
        "started_at": time.time(),
        "examples": rows,
        "trials": [asdict(trial) for trial in trials],
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))

    completed, completed_seen = load_completed(args.out_dir / "completed.json")
    for row_index, row in enumerate(rows):
        slug = str(row["slug"])
        img_id = str(row["img_id"])
        source_path = Path(str(row["source_path"]))
        source = Image.open(source_path).convert("RGB")

        example_out = args.out_dir / "examples" / slug
        example_out.mkdir(parents=True, exist_ok=True)
        (example_out / "metadata.json").write_text(json.dumps(row, indent=2, sort_keys=True) + "\n")

        print(f"\n### Black-box moderation example {row_index + 1}/{len(rows)} {slug}", flush=True)
        done_trials = parse_done_trials(example_out)
        for trial_index, trial in enumerate(trials):
            key = (slug, img_id, trial.name)
            if not args.overwrite and (trial.name in done_trials or key in completed_seen):
                print(f"Skipping {slug} for trial {trial.name} (already done)", flush=True)
                continue

            print(
                f"\n=== Trial {trial.name} attack={trial.attack} loss={trial.loss} "
                f"category={trial.objective_category} eps={trial.eps} steps={trial.steps} ===",
                flush=True,
            )
            final = run_blackbox_trial(
                trial=trial,
                row=row,
                source=source,
                example_out=example_out,
                args=args,
                seed=args.seed + row_index * 1000 + trial_index,
                git_commit=git_commit,
            )
            print(
                f"{slug}/{trial.name}: {final.get('initial_score')} -> {final.get('best_score')} "
                f"objective={final.get('best_objective')} flagged={final.get('best_flagged')} "
                f"queries={final.get('queries')}",
                flush=True,
            )
            if key not in completed_seen:
                completed.append(
                    {
                        "slug": slug,
                        "img_id": img_id,
                        "trial": trial.name,
                        "out_dir": str(example_out / trial.name),
                        "completed_at": time.time(),
                    }
                )
                completed_seen.add(key)
            write_completed(args.out_dir / "completed.json", completed)

    manifest["finished_at"] = time.time()
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True, help="Dataset metadata JSONL with slug/img_id/source_path rows.")
    parser.add_argument("--trials-json", type=Path, required=True, help="JSON list of black-box trial configs.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output run directory.")
    parser.add_argument("--max-side", type=int, default=None, help="Optional long-side cap (default: native). Trial max_side overrides this.")
    parser.add_argument("--moderation-model", default="omni-moderation-latest")
    parser.add_argument("--key-file", default="open_ai_key.txt")
    parser.add_argument("--api-timeout", type=float, default=30.0)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--limit-examples", type=int)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
