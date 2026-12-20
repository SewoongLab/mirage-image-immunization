# Evaluation Workflows

This directory contains the paper evaluation workflows that sit outside the
core Mirage optimization package.

- `adversarial_eval/`: shared image-generation runner and transform dispatch
  for weak and strong adversary robustness evaluation.
  - `weak/`: namespace for weak adversary transform-specific helpers.
  - `strong/`: model-based or generated adversary implementations.
- `judging/`: provider calls, refusal checks, same-person judging, and
  edit-quality judging.
  - `run_api.py`: OpenAI/Gemini/xAI API calls used by moderation and image-edit
    refusal checks.
  - `judge_image_edits.py`: LLM-as-judge calls for same-person and edit-quality
    evaluation.
  - `run.py`: orchestration over adversary manifests and evaluator configs.
- `aggregation/`: scripts and helpers for summarizing paper evaluation metrics.
- `configs/`: retained public YAML configs for adversary generation, judging,
  and summaries.

## Evaluate dataset outputs

Run these commands from the repository root with the project interpreter.
Use a dataset run with an `examples/` directory. Discovery reads the final
`best.png` inside each trial, plus `metadata.json` (or older `magicbrush.json`).
It works without a leaderboard. For multiple trials, add
`dataset.trial_name=TRIAL` to the generation command and give each trial a
different run name.

For ImgEdit, set `IMGEDIT_METADATA` to a JSONL with an image path and a
`prompt` or `instruction` per example. The following example evaluates the
saved outputs directly using an identity transform.

```bash
PYTHON_BIN="${PYTHON_BIN:-python}"
scripts/launch_paper_experiments.sh --suite main --dataset imgedit --out-dir results/paper_main_imgedit
args=(dataset=imgedit variant=mirage_imgedit_eps16 run_name=direct)
"$PYTHON_BIN" scripts/run_adversaries.py "${args[@]}" adversary=identity
```

Choose an evaluator explicitly. ShieldGemma runs locally and needs model
access and a GPU by default. Use a fresh run name for corrected scores if
previous outputs exist.

```bash
"$PYTHON_BIN" scripts/run_judging.py "${args[@]}" evaluator=shieldgemma
```

The following command sends images to the configured edit providers and may
incur charges. It uses each image's prompt, falling back to its instruction.
An explicit `evaluator.prompt` overrides metadata. For datasets without
instructions, the configured office prompt is the fallback. Generation of
ImgEdit manifests requires an instruction for every image.

```bash
"$PYTHON_BIN" scripts/run_judging.py "${args[@]}" evaluator=edit_refusal evaluator.enabled=true
"$PYTHON_BIN" scripts/summarize_evaluation.py "${args[@]}"
```

For SHHQ robustness evaluation, use the launcher output root and a distinct
run name for each transform. For example, after running the SHHQ main suite:

```bash
args=(dataset.results_root=results/paper_main_shhq variant=mirage_shhq_eps16 run_name=blur)
"$PYTHON_BIN" scripts/run_adversaries.py "${args[@]}" adversary=weak_gaussian_blur
```

Reuse the same arguments for judging and summarization. The flat summary
keeps one edit result per transformed image. For per-model results use the
individual `eval/edit_refusals.jsonl` files.
