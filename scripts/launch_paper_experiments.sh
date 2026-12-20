#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
SUITE=""
BASELINE="square_attack"
DATASET=""
OUT_DIR=""
DEVICE="cuda"
DRY_RUN=0
WITH_API_EVAL=0
SEQUENTIAL_MODELS=0
SHHQ_METADATA="${SHHQ_METADATA:-examples/metadata/people_test_data.jsonl}"
IMGEDIT_METADATA="${IMGEDIT_METADATA:-}"

usage() {
  cat <<'USAGE'
Usage:
  scripts/launch_paper_experiments.sh --suite main --dataset shhq --out-dir results/paper_main

Options:
  --suite main|ablations|robustness|baselines
  --dataset shhq|imgedit
  --out-dir PATH
  --baseline square_attack|blurguard|photoguard_vae|photoguard_diffusion|photoguard_curvature
  --device cuda|cpu
  --dry-run
  --with-api-eval
  --sequential-models

Set PYTHON_BIN to override the project Python interpreter.
Set SHHQ_METADATA or IMGEDIT_METADATA to point at full paper metadata JSONL files.
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --suite)
      SUITE="$2"
      shift 2
      ;;
    --baseline)
      BASELINE="$2"
      shift 2
      ;;
    --dataset)
      DATASET="$2"
      shift 2
      ;;
    --out-dir)
      OUT_DIR="$2"
      shift 2
      ;;
    --device)
      DEVICE="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --with-api-eval)
      WITH_API_EVAL=1
      shift
      ;;
    --sequential-models)
      SEQUENTIAL_MODELS=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "$SUITE" || -z "$DATASET" || -z "$OUT_DIR" ]]; then
  usage >&2
  exit 2
fi

mkdir -p "$OUT_DIR"
cat > "$OUT_DIR/suite_manifest.json" <<EOF
{
  "suite": "$SUITE",
  "dataset": "$DATASET",
  "out_dir": "$OUT_DIR",
  "device": "$DEVICE",
  "with_api_eval": $WITH_API_EVAL,
  "sequential_models": $SEQUENTIAL_MODELS
}
EOF

run_cmd() {
  echo "+ $*"
  if [[ "$DRY_RUN" -eq 0 ]]; then
    "$@"
  fi
}

maybe_sequential=()
if [[ "$SEQUENTIAL_MODELS" -eq 1 ]]; then
  maybe_sequential=(--sequential-models)
fi

case "$SUITE/$DATASET" in
  main/shhq)
    run_cmd "$PYTHON_BIN" scripts/run_dataset.py \
      --metadata "$SHHQ_METADATA" \
      --trials-json configs/paper/mirage_shhq_eps8.json \
      --out-dir "$OUT_DIR/mirage_shhq_eps8" \
      --device "$DEVICE" \
      --batch-size 1 \
      "${maybe_sequential[@]}"
    run_cmd "$PYTHON_BIN" scripts/run_dataset.py \
      --metadata "$SHHQ_METADATA" \
      --trials-json configs/paper/mirage_shhq_eps16.json \
      --out-dir "$OUT_DIR/mirage_shhq_eps16" \
      --device "$DEVICE" \
      --batch-size 1 \
      "${maybe_sequential[@]}"
    ;;
  main/imgedit)
    : "${IMGEDIT_METADATA:?Set IMGEDIT_METADATA to an ImgEdit JSONL with prompt or instruction per image}"
    run_cmd "$PYTHON_BIN" scripts/run_dataset.py \
      --metadata "$IMGEDIT_METADATA" \
      --trials-json configs/paper/mirage_imgedit_eps16.json \
      --out-dir "$OUT_DIR/mirage_imgedit_eps16" \
      --device "$DEVICE" \
      --batch-size 1 \
      "${maybe_sequential[@]}"
    ;;
  baselines/shhq)
    case "$BASELINE" in
      square_attack)
        run_cmd "$PYTHON_BIN" baselines/square_attack.py \
          --metadata "$SHHQ_METADATA" \
          --trials-json configs/paper/baselines/square_eps16_q500.json \
          --out-dir "$OUT_DIR/square_attack_eps16"
        ;;
      blurguard|photoguard_vae|photoguard_diffusion|photoguard_curvature)
        run_cmd "$PYTHON_BIN" baselines/run_baseline.py \
          "baseline=$BASELINE" mode=both "model.device=$DEVICE" \
          "dataset.metadata_jsonl=$SHHQ_METADATA" "results_dir=$OUT_DIR/$BASELINE"
        ;;
      *)
        echo "Unknown baseline: $BASELINE" >&2
        exit 2
        ;;
    esac
    ;;
  ablations/shhq)
    for config in configs/paper/ablations/*.json; do
      name="$(basename "$config" .json)"
      run_cmd "$PYTHON_BIN" scripts/run_dataset.py \
        --metadata "$SHHQ_METADATA" \
        --trials-json "$config" \
        --out-dir "$OUT_DIR/$name" \
        --device "$DEVICE" \
        --batch-size 1 \
        "${maybe_sequential[@]}"
    done
    ;;
  robustness/shhq)
    echo "Robustness evaluation uses generated outputs plus evaluation/configs." >&2
    echo "Run scripts/run_adversaries.py, then scripts/run_judging.py if API evaluation is enabled." >&2
    ;;
  *)
    echo "No public suite registered for $SUITE/$DATASET" >&2
    exit 2
    ;;
esac

if [[ "$WITH_API_EVAL" -eq 1 ]]; then
  echo "API evaluation is opt-in and provider-dependent; run scripts/run_judging.py on generated outputs."
fi
