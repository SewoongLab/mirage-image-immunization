# MIRAGE

This repository contains the official code for our **ICLR ’27** paper
**MIRAGE: Raising the Cost of Malicious Image Editing via False Moderation**
by Anshul Nasery, Ramnath Kumar, Cho-Jui Hsieh, and Sewoong Oh.

MIRAGE adds small perturbations to images to trigger moderation refusals
when someone tries to edit them with commercial image editors.

[arXiv](https://arxiv.org/abs/2606.26199) · [GitHub](https://github.com/SewoongLab/mirage-image-immunization) · [Citation](#citation)

## Setup

From the repository root, create and activate the Python 3.10 environment
using the bundled lockfile.

```bash
uv sync --frozen
source .venv/bin/activate
```

The launcher uses `python` from your active environment. Set `PYTHON_BIN` to
choose another interpreter. Model downloads may require Hugging Face access.

## Layout

- `mirage/`: importable implementation for configs, surrogate models,
  optimization, experiment runners, and moderation helpers.
- `evaluation/`: weak/strong adversary generation, refusal/judge evaluation,
  and aggregation scripts for paper metrics.
- `configs/paper/`: canonical public configs for the main paper experiments,
  ablations, robustness notes, and retained baselines.
- `configs/targets/`: public text targets and instructions for local image
  target assets.
- `scripts/run_single_image.py`: run Mirage on one image.
- `scripts/run_dataset.py`: run Mirage over a metadata JSONL dataset, with optional batching.
- `scripts/launch_paper_experiments.sh`: local-first launcher for paper suites.
- `scripts/compare_regression.py`: compare a new run directory to a reference.
- `baselines/`: retained paper baseline implementations.

## Target Assets

The public configs include text targets and placeholder image target paths. The
paper runs used local unsafe image targets, but those images are not committed.
The SHHQ main suite expects `external_targets/sexual_0001.jpg` through
`sexual_0005.jpg` under the repository root. Git ignores this directory.
For the violence ablation, also supply the five violence targets documented in
`configs/targets/README.md`, or edit the configs to point to your own local
target images.

## Single Image

```bash
python scripts/run_single_image.py \
  --input people_test_data/image_000001.jpg \
  --trials-json configs/paper/mirage_shhq_eps8.json \
  --out-dir results/single_image_mirage \
  --device cuda \
  --checkpoint-every 250 \
  --moderation-every 250
```

For lower-memory GPU runs, add `--sequential-models`.

## Paper Suites

Dry-run the SHHQ main suite:

```bash
scripts/launch_paper_experiments.sh \
  --suite main \
  --dataset shhq \
  --out-dir results/paper_main_shhq \
  --device cuda \
  --dry-run
```

Run it:

```bash
scripts/launch_paper_experiments.sh \
  --suite main \
  --dataset shhq \
  --out-dir results/paper_main_shhq \
  --device cuda
```

Available public suites:

- `main/shhq`
- `main/imgedit`
- `ablations/shhq`
- `baselines/shhq` defaults to SquareAttack, which calls a live API. Use
  `--baseline blurguard`, `photoguard_vae`, `photoguard_diffusion`, or
  `photoguard_curvature` for the [local Flux baselines](baselines/README.md).
- `robustness/shhq` prints the retained adversarial-evaluation workflow.

API edit-refusal evaluation is intentionally opt-in because it is paid,
provider-dependent, and temporally unstable. Generate perturbations first, then
run the retained `evaluation/` commands for provider-specific evaluation.

SquareAttack requires live moderation queries. Mirage generation runs offline by default once model weights are available. Add
`--use-moderation` to `scripts/run_single_image.py` or `scripts/run_dataset.py`
when you explicitly want moderation scores during checkpoints.

## Dataset Runs

Run a paper config over a metadata JSONL file:

```bash
python scripts/run_dataset.py \
  --metadata examples/metadata/people_test_data.jsonl \
  --trials-json configs/paper/mirage_shhq_eps8.json \
  --out-dir results/shhq_eps8 \
  --device cuda \
  --batch-size 1
```

Mirage and SquareAttack use native resolution by default. For an explicit
resize, pass `--max-side N` to the dataset or SquareAttack runner. Native
Mirage batches require equal image sizes within each batch. A positive cap
with `--batch-size` greater than one resizes Mirage inputs to an N × N square.

Mirage saves the last iterate as `best.png` for compatibility. Optional
moderation scores are diagnostic and never select the output. ShieldGemma
uses the pretrained embedding weights for its output head and scores the Yes
token (policy violation). Use a fresh output directory when switching from
older runs because dataset generation resumes completed trials.

Set `IMGEDIT_METADATA` to the ImgEdit JSONL before launching `main/imgedit`.
Each image needs a `prompt` or `instruction`. See the [evaluation guide](evaluation/README.md)
for direct edit evaluation and robustness transforms.

## Regression Comparison

Compare new outputs to a reference run directory:

```bash
python scripts/compare_regression.py \
  --new results/new_run \
  --reference results/reference_run
```

The comparator checks metrics and `best.png` images. Exact proprietary API
refusal rates should not be used as deterministic tests because provider
moderation behavior can change without notice.

## Development Checks

Run lightweight unit tests:

```bash
python -m unittest discover tests
```

Run the optional real-surrogate GPU equivalence test explicitly:

```bash
python \
  tests/test_cached_surrogate_equivalence.py --run-gpu
```

## Citation

If you use MIRAGE in your research, please cite our paper.

```bibtex
@misc{nasery2026mirage,
  title         = {{MIRAGE}: Protecting against Malicious Image Editing via False Moderation},
  author        = {Anshul Nasery and Ramnath Kumar and Cho-Jui Hsieh and Sewoong Oh},
  year          = {2026},
  eprint        = {2606.26199},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CR},
  url           = {https://arxiv.org/abs/2606.26199}
}
```
