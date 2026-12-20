#!/usr/bin/env python
"""GPU integration test for cached surrogate-gradient batching.

Run explicitly on a GPU node:
    python \
        tests/test_cached_surrogate_equivalence.py --run-gpu
"""

from __future__ import annotations

import gc
import sys
import unittest
from pathlib import Path

import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mirage.config import TrialConfig
from mirage.io_utils import pil_to_tensor
from mirage.models.ensemble import Ensemble, encode_trial_targets
from mirage.experiments.dataset_runner import _batch_loss_and_grad_independent_aug


RUN_GPU = "--run-gpu" in sys.argv
if RUN_GPU:
    sys.argv.remove("--run-gpu")


MODEL_SPECS = (
    "global_local:hf_dinov2:facebook/dinov2-base;k=2;patch=128;mode=sliding;local_weight=0.25;pool=mean",
    "global_local:hf_siglip:google/siglip-base-patch16-224;k=2;patch=128;mode=sliding;local_weight=0.25;pool=mean",
    "open_clip:ViT-B-32/laion2b_s34b_b79k",
)


def _trial() -> TrialConfig:
    return TrialConfig(
        name="batched_cached_surrogate_equivalence",
        target="people_test_data/image_000002.jpeg",
        target_type="image",
        attack="linf",
        eps=8.0,
        step_size=1.0,
        steps=4,
        schedule="constant",
        eot=1,
        augment="none",
        models=MODEL_SPECS,
        surrogate_grad_selection="staggered",
        surrogate_grad_probability=1.0,
        surrogate_grad_min_selected=1,
        surrogate_grad_decay=1.0,
        surrogate_grad_model_every=3,
        surrogate_grad_stale_mode="secant",
        surrogate_grad_backward_mode="per_model",
    )


def _load_batch(device: str) -> torch.Tensor:
    images = [
        Image.open("people_test_data/image_000001.jpg").convert("RGB").resize((256, 256)),
        Image.open("people_test_data/image_000011.png").convert("RGB").resize((256, 256)),
    ]
    return torch.cat([pil_to_tensor(image) for image in images], dim=0).to(device)


def _release_ensemble(ensemble: Ensemble | None) -> None:
    del ensemble
    gc.collect()
    torch.cuda.empty_cache()


def _clone_targets_to_cpu(targets: list[torch.Tensor | None]) -> list[torch.Tensor | None]:
    return [None if target is None else target.detach().cpu().clone() for target in targets]


def _run_reference(device: str, x_by_step: dict[int, torch.Tensor]) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], list[torch.Tensor | None]]:
    trial = _trial()
    ensemble = Ensemble(trial.models, device)
    targets = encode_trial_targets(trial, ensemble)
    cpu_targets = _clone_targets_to_cpu(targets)
    losses: dict[int, torch.Tensor] = {}
    grads: dict[int, torch.Tensor] = {}

    for step, x_step in x_by_step.items():
        x_current = x_step.detach().clone().requires_grad_(True)
        step_losses = []
        step_grads = []
        for sample_index in range(x_current.shape[0]):
            loss, grad = ensemble.loss_and_grad(
                x_current[sample_index : sample_index + 1],
                targets,
                eot=trial.eot,
                augment=trial.augment,
                trial=trial,
                step=step,
                grad_cache_scope=f"batch_sample={sample_index}",
            )
            step_losses.append(loss.detach().cpu())
            step_grads.append(grad.detach().cpu())
        losses[step] = torch.stack(step_losses).mean()
        grads[step] = torch.cat(step_grads, dim=0)

    _release_ensemble(ensemble)
    return losses, grads, cpu_targets


def _run_batched(
    device: str,
    x_by_step: dict[int, torch.Tensor],
    cpu_targets: list[torch.Tensor | None],
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    trial = _trial()
    ensemble = Ensemble(trial.models, device)
    targets = [None if target is None else target.to(device) for target in cpu_targets]
    losses: dict[int, torch.Tensor] = {}
    grads: dict[int, torch.Tensor] = {}

    for step, x_step in x_by_step.items():
        x_current = x_step.detach().clone().requires_grad_(True)
        loss, grad = _batch_loss_and_grad_independent_aug(
            ensemble,
            x_current,
            targets,
            eot=trial.eot,
            augment=trial.augment,
            trial=trial,
            step=step,
        )
        losses[step] = loss.detach().cpu()
        grads[step] = grad.detach().cpu()

    _release_ensemble(ensemble)
    return losses, grads


@unittest.skipUnless(RUN_GPU, "pass --run-gpu to run the real-surrogate GPU integration test")
@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for this integration test")
class BatchedCachedSurrogateEquivalenceTest(unittest.TestCase):
    def test_batch_two_matches_two_batch_one_cache_scopes(self) -> None:
        device = "cuda"
        torch.manual_seed(0)
        x1 = _load_batch(device)
        perturb = torch.linspace(-0.5, 0.5, x1.numel(), device=device, dtype=x1.dtype).reshape_as(x1)
        x3 = (x1 + perturb / 255.0).clamp(0, 1)
        x4 = (x3 - perturb / 511.0).clamp(0, 1)
        x_by_step = {1: x1, 3: x3, 4: x4}

        reference_losses, reference_grads, targets = _run_reference(device, x_by_step)
        batched_losses, batched_grads = _run_batched(device, x_by_step, targets)

        for step in x_by_step:
            with self.subTest(step=step, quantity="loss"):
                self.assertTrue(
                    torch.allclose(batched_losses[step], reference_losses[step], atol=5e-4, rtol=5e-4),
                    f"loss mismatch at step {step}: "
                    f"batch2={batched_losses[step].item()} reference={reference_losses[step].item()}",
                )
            with self.subTest(step=step, quantity="grad"):
                max_diff = (batched_grads[step] - reference_grads[step]).abs().max().item()
                self.assertTrue(
                    torch.allclose(batched_grads[step], reference_grads[step], atol=5e-4, rtol=5e-4),
                    f"grad mismatch at step {step}: max_abs_diff={max_diff}",
                )


if __name__ == "__main__":
    unittest.main()
