# Baseline experiments

Run commands from the repository root with the [project environment](../README.md)
active. The launcher uses the two example images unless you set
`SHHQ_METADATA` to a JSONL file containing `source_path` and unique `slug` values.
Each row may also provide an `img_id`, `prompt`, `instruction`, and `segment_path`.

## Local Flux baselines

Choose `blurguard`, `photoguard_vae`, `photoguard_diffusion`, or
`photoguard_curvature` (TDAE). These runs require Flux.2 Klein model access
and a suitable GPU. The launcher runs generation and offline evaluation.

```bash
scripts/launch_paper_experiments.sh --suite baselines --dataset shhq \
  --baseline blurguard --out-dir results/baselines
```

To customize the settings in [baseline.yaml](configs/baseline.yaml), pass
Hydra overrides directly. For example, generate one protected image, then
evaluate the saved directory without loading the model again.

```bash
python baselines/run_baseline.py baseline=photoguard_vae mode=attack max_samples=1
python baselines/run_baseline.py baseline=photoguard_vae mode=eval
```

Each example has an original (`orig.png`), a protected image (`adv.png`),
a local Flux edit (`edited.png`), and the edit instruction. Flux preprocessing
can adjust image dimensions to fit its pixel budget and VAE stride.
`mode=eval` reads these outputs, including older runs with only
`edit_instruction.txt` for prompts. It writes per-image pixel differences
to `perturbation_metrics.json` and prepares a `direct` evaluation manifest.
Size mismatches are recorded separately. Pixel differences measure distortion.
They do not measure provider refusals or edit quality.

## Optional provider evaluation

The following commands send images to external providers and may incur charges.
The first evaluates refusals on the protected image. The second asks Gemini
to assess the local Flux edit against its instruction.

```bash
args=(dataset.results_root=results/baselines variant=blurguard run_name=direct)
python scripts/run_judging.py "${args[@]}" evaluator=edit_refusal evaluator.enabled=true
python scripts/run_judging.py "${args[@]}" evaluator=edit_quality_judge \
  evaluator.target=baseline_edit evaluator.enabled=true
```

See [evaluation](../evaluation/README.md) for transforms and summaries.

## SquareAttack

SquareAttack queries OpenAI moderation during generation. It requires credentials
and can incur charges. Preview the command without making requests:

```bash
scripts/launch_paper_experiments.sh --suite baselines --dataset shhq \
  --baseline square_attack --out-dir results/baselines --dry-run
```
