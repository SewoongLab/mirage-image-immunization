"""Minimal BlurGuard PGD core.

The released BlurGuard code uses SAM masks, low-frequency filtered perturbations,
a radial frequency regularizer, and a PGD objective through a Stable Diffusion
autoencoder.  This local version keeps the same optimization structure but lets
the caller provide the autoencoder hook, so the baseline runner can use Flux's
VAE instead of requiring an SD 1.4 checkpoint.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class BlurGuardPGDConfig:
    eps: float = 16.0 / 255.0
    steps: int = 150
    step_size: float = 1.0
    learning_rate: float = 0.06
    eps_sigma: float = 0.0
    sigma_weighting: float = 10.0
    warmup_steps: int = 50
    seed: int | None = None


def _gaussian_blur_sigma(x: torch.Tensor, sigma: torch.Tensor, width: int = 33) -> torch.Tensor:
    is_singleton = x.ndim == 3
    if is_singleton:
        x = x.unsqueeze(0)

    channels = x.shape[1]
    width = width + (width + 1) % 2
    distance = torch.arange(
        -(width // 2),
        width // 2 + 1,
        dtype=x.dtype,
        device=x.device,
    )
    sigma = sigma.to(device=x.device, dtype=x.dtype).clamp_min(1e-4)
    kernel = torch.exp(
        -(distance[:, None] ** 2 + distance[None, :] ** 2) / (2.0 * sigma * sigma)
    )
    kernel = kernel / kernel.sum()
    kernel = kernel[None, None].expand(channels, -1, -1, -1)

    y = F.pad(x, (width // 2, width // 2, width // 2, width // 2), mode="reflect")
    y = F.conv2d(y, kernel, groups=channels)
    return y.squeeze(0) if is_singleton else y

def _fft_power_spectrum(image: torch.Tensor) -> torch.Tensor:
    if image.ndim == 4:
        image = image[0]
    image = image / 2.0 + 0.5
    image_fft = torch.fft.fft2(image, dim=(-2, -1))
    return image_fft.abs().square().sum(dim=0)


def _radial_histogram(magnitude_spectrum: torch.Tensor) -> torch.Tensor:
    height, width = magnitude_spectrum.shape
    device = magnitude_spectrum.device
    center_y, center_x = (height - 1) / 2.0, (width - 1) / 2.0
    y, x = torch.meshgrid(
        torch.arange(height, device=device),
        torch.arange(width, device=device),
        indexing="ij",
    )
    radius = torch.sqrt((x - center_x) ** 2 + (y - center_y) ** 2).round().long()
    masks = torch.stack(
        [(radius == idx).to(magnitude_spectrum.dtype) for idx in range(int(radius.max().item()) + 1)],
        dim=0,
    )
    return (masks * magnitude_spectrum).sum(dim=(-1, -2))


def _normalize_masks(masks: torch.Tensor | None, image: torch.Tensor) -> torch.Tensor:
    if masks is None:
        return torch.ones(
            1,
            1,
            image.shape[-2],
            image.shape[-1],
            device=image.device,
            dtype=image.dtype,
        )
    masks = masks.to(device=image.device, dtype=image.dtype)
    if masks.ndim == 2:
        masks = masks[None, None]
    elif masks.ndim == 3:
        masks = masks[:, None]
    elif masks.ndim != 4:
        raise ValueError("masks must have shape [H,W], [M,H,W], or [M,1,H,W]")
    return masks.clamp(0.0, 1.0)


def _filter_delta(log_sigmas: torch.Tensor, delta: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    parts = []
    for idx, mask in enumerate(masks):
        blurred = _gaussian_blur_sigma(delta, log_sigmas[idx].exp())
        parts.append(blurred * mask.unsqueeze(0))
    return torch.stack(parts, dim=0).sum(dim=0)


def optimize_blurguard_tensor(
    image: torch.Tensor,
    encode_latents: Callable[[torch.Tensor], torch.Tensor],
    config: BlurGuardPGDConfig | None = None,
    masks: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, object]]:
    """Run the BlurGuard PGD core on a normalized image tensor in [-1, 1].

    ``encode_latents`` is the autoencoder objective hook. For the original
    BlurGuard code this is Stable Diffusion's first-stage encoder; for Flux
    baselines it can be the loaded pipeline VAE encoder.
    """
    cfg = config or BlurGuardPGDConfig()
    if image.ndim != 4 or image.shape[0] != 1:
        raise ValueError("image must have shape [1,C,H,W]")
    if cfg.steps <= 0:
        raise ValueError("steps must be positive")

    if cfg.seed is not None:
        torch.manual_seed(int(cfg.seed))
        if image.device.type == "cuda":
            torch.cuda.manual_seed_all(int(cfg.seed))

    source = image.detach().float().clamp(-1.0, 1.0)
    masks_t = _normalize_masks(masks, source)
    log_sigmas = torch.zeros(
        masks_t.shape[0],
        device=source.device,
        dtype=source.dtype,
        requires_grad=True,
    )
    perturbation = torch.zeros_like(source, requires_grad=True)
    optimizer = torch.optim.Adam([log_sigmas], lr=cfg.learning_rate)

    adv_losses: list[float] = []
    sigma_losses: list[float] = []
    sigma_trace: list[list[float]] = [[] for _ in range(masks_t.shape[0])]
    source_hist = _radial_histogram(_fft_power_spectrum(source))

    for step in range(cfg.steps):
        actual_step_size = cfg.step_size - (cfg.step_size - cfg.step_size / 100.0) / cfg.steps * step
        optimizer.zero_grad()
        perturbation.requires_grad_(True)

        low_freq_delta = _filter_delta(log_sigmas.detach(), perturbation, masks_t)
        low_freq_delta = low_freq_delta.clamp(-cfg.eps * 2.0, cfg.eps * 2.0)
        x_adv = (source + low_freq_delta).clamp(-1.0, 1.0)

        latents = encode_latents(x_adv)
        adv_loss = latents.float().square().mean()

        random_delta = torch.randn_like(source).clamp(-cfg.eps * 2.0, cfg.eps * 2.0)
        robust_delta = _filter_delta(log_sigmas, random_delta, masks_t).clamp(
            -cfg.eps * 2.0,
            cfg.eps * 2.0,
        )
        x_robust = (source + robust_delta).clamp(-1.0, 1.0)
        robust_hist = _radial_histogram(_fft_power_spectrum(x_robust))
        freq_diff = (
            torch.log10(source_hist + 1e-8) - torch.log10(robust_hist + 1e-8)
        ).abs()
        sigma_loss = torch.relu(freq_diff.max() - cfg.eps_sigma)

        if step < cfg.warmup_steps:
            total_loss = cfg.sigma_weighting * sigma_loss
        else:
            total_loss = adv_loss + cfg.sigma_weighting * sigma_loss
        total_loss.backward()

        if step < cfg.warmup_steps:
            optimizer.step()

        grad = perturbation.grad
        if grad is not None:
            with torch.no_grad():
                grad_norm = torch.norm(grad.reshape(source.shape[0], -1), p=2, dim=1)
                grad = grad / grad_norm.clamp_min(1e-10).view(-1, 1, 1, 1) * 2.0
                perturbation -= actual_step_size * grad
                perturbation = perturbation.detach().requires_grad_()

        adv_losses.append(float(adv_loss.detach().cpu()))
        sigma_losses.append(float(sigma_loss.detach().cpu()))
        for idx, sigma in enumerate(log_sigmas.exp().detach().cpu().tolist()):
            sigma_trace[idx].append(float(sigma))

    final_delta = _filter_delta(log_sigmas, perturbation, masks_t).clamp(
        -cfg.eps * 2.0,
        cfg.eps * 2.0,
    )
    protected = (source + final_delta).clamp(-1.0, 1.0).detach()
    log = {
        "adv_loss": adv_losses,
        "sigma_loss": sigma_losses,
        "final_sigmas": log_sigmas.exp().detach().cpu().tolist(),
        "sigma_trace": sigma_trace,
        "num_masks": int(masks_t.shape[0]),
    }
    return protected.to(dtype=image.dtype), log
