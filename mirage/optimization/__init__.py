"""Optimization utilities for Mirage perturbation generation."""

from mirage.optimization.augmentations import augment_tensor
from mirage.optimization.optimization import image_loss_and_grad, scheduled_step
from mirage.optimization.projections import apply_perturbation_mask, project_l2, project_linf

__all__ = [
    "apply_perturbation_mask",
    "augment_tensor",
    "image_loss_and_grad",
    "project_l2",
    "project_linf",
    "scheduled_step",
]
