# Robustness evaluation

The default SHHQ input is `results/paper_main_shhq/mirage_shhq_eps16`.
After generating it with the main suite, run the transform and summary from
the repository root. These commands make no provider calls.

```bash
python scripts/run_adversaries.py adversary=weak_gaussian_blur run_name=blur
python scripts/summarize_evaluation.py run_name=blur
```

Use a distinct run name for each [adversary configuration](../../../evaluation/configs/adversary).
Override `dataset.results_root` and `variant` for other inputs. See the
[evaluation guide](../../../evaluation/README.md) for optional judging.
