# flux2_klein_attack.py
# Differentiable forward pass for Flux2Klein pipeline for PGD adversarial attacks.
# Based on the photoguard approach (Salman et al., "Raising the Cost of Malicious AI-Powered Image Editing")
#
# Usage:
#   from diffusers import Flux2KleinPipeline
#   pipe = Flux2KleinPipeline.from_pretrained(
#       "black-forest-labs/FLUX.2-klein-4B", torch_dtype=torch.bfloat16
#   ).to("cuda")  # NOTE: use .to("cuda"), NOT enable_model_cpu_offload()
#
#   from flux2_klein_attack import preprocess_image, super_l2
#   image_tensor, h, w = preprocess_image(pil_image, pipe)
#   image_tensor = image_tensor.to("cuda", dtype=torch.bfloat16)
#
#   result, last_image = super_l2(
#       pipe, image_tensor, prompt="a photo",
#       target_image=0,  # attack toward zero tensor
#       eps=16/255*2, step_size=1/255*2, iters=200,
#       clamp_min=-1, clamp_max=1,
#       num_inference_steps=4, guidance_scale=1.0,
#   )

import inspect
from typing import Callable, List, Optional, Tuple, Union

import numpy as np
import torch
from tqdm import tqdm
from PIL import Image


def tensor_to_pil(image_tensor, pipe):
    """Convert raw VAE output tensor ([1,3,H,W]) to PIL Image using the pipeline's postprocessor."""
    return pipe.image_processor.postprocess(image_tensor, output_type="pil")[0]


def compute_empirical_mu(image_seq_len: int, num_steps: int) -> float:
    """Compute mu for FlowMatch timestep scheduling."""
    a1, b1 = 8.73809524e-05, 1.89833333
    a2, b2 = 0.00016927, 0.45666666

    if image_seq_len > 4300:
        return float(a2 * image_seq_len + b2)

    m_200 = a2 * image_seq_len + b2
    m_10 = a1 * image_seq_len + b1

    a = (m_200 - m_10) / 190.0
    b = m_200 - 200.0 * a
    return float(a * num_steps + b)


def retrieve_latents(encoder_output, generator=None, sample_mode="sample"):
    """Extract latents from VAE encoder output (differentiable with sample_mode='argmax')."""
    if hasattr(encoder_output, "latent_dist") and sample_mode == "sample":
        return encoder_output.latent_dist.sample(generator)
    elif hasattr(encoder_output, "latent_dist") and sample_mode == "argmax":
        return encoder_output.latent_dist.mode()
    elif hasattr(encoder_output, "latents"):
        return encoder_output.latents
    else:
        raise AttributeError("Could not access latents of provided encoder_output")


def encode_vae_latents(pipe, image_tensor: torch.Tensor) -> torch.Tensor:
    """Encode an image tensor into raw Flux VAE latents with differentiable mean latents."""
    return retrieve_latents(
        pipe.vae.encode(image_tensor.to(pipe.vae.dtype)),
        sample_mode="argmax",
    )


def decode_vae_latents(pipe, latents: torch.Tensor) -> torch.Tensor:
    """Decode raw Flux VAE latents back to image space."""
    return pipe.vae.decode(latents.to(pipe.vae.dtype), return_dict=False)[0]


def resolve_vae_attack_target(
    pipe,
    target_image: Union[int, float, torch.Tensor] = 0,
    target_latents: Optional[torch.Tensor] = None,
) -> Union[int, float, torch.Tensor]:
    """Resolve PhotoGuard encoder-attack target latents.

    PhotoGuard's encoder attack minimizes the distance between the protected
    image's VAE latents and target latents. ``target_image`` may be a scalar
    target such as ``0`` or an image tensor in ``[-1, 1]`` to encode.
    """
    if target_latents is not None:
        return target_latents.detach()
    if torch.is_tensor(target_image):
        return encode_vae_latents(pipe, target_image).detach()
    return target_image


def get_scheduled_step_size(step, total_steps, initial, schedule="constant", min_factor=0.0):
    """Return step size for a given PGD iteration.

    Schedules:
      constant  — always `initial`
      cosine    — cosine anneal from `initial` to `initial * min_factor`
      linear    — linear decay from `initial` to `initial * min_factor`
    """
    if schedule == "constant":
        return initial
    floor = initial * min_factor
    if schedule == "cosine":
        # Cosine annealing: starts at `initial`, ends near `floor`
        return floor + 0.5 * (initial - floor) * (1 + np.cos(np.pi * step / max(total_steps - 1, 1)))
    if schedule == "linear":
        # Linear decay from `initial` to `floor`
        return initial + (floor - initial) * step / max(total_steps - 1, 1)
    raise ValueError(f"Unknown schedule: {schedule!r}")


def preprocess_image(pil_image, pipe, height=None, width=None):
    """
    Preprocess a PIL image for the Flux2Klein pipeline.

    Returns:
        image_tensor: [1, 3, H, W] tensor in [-1, 1]
        height: processed height
        width: processed width
    """
    img = pil_image.convert("RGB")
    image_width, image_height = img.size

    if image_width * image_height > 1024 * 1024:
        img = pipe.image_processor._resize_to_target_area(img, 1024 * 1024)
        image_width, image_height = img.size

    multiple_of = pipe.vae_scale_factor * 2
    image_width = (image_width // multiple_of) * multiple_of
    image_height = (image_height // multiple_of) * multiple_of

    target_height = height or image_height
    target_width = width or image_width

    img_tensor = pipe.image_processor.preprocess(
        img, height=target_height, width=target_width, resize_mode="crop"
    )
    return img_tensor, target_height, target_width


def attack_forward(
    pipe,
    image_tensor: torch.Tensor,
    prompt: str,
    height: Optional[int] = None,
    width: Optional[int] = None,
    num_inference_steps: int = 4,
    guidance_scale: float = 1.0,
    max_sequence_length: int = 512,
    text_encoder_out_layers: Tuple[int] = (9, 18, 27),
):
    """
    Differentiable forward pass for Flux2Klein pipeline.

    Gradients flow through:
        image_tensor -> VAE encode -> patchify -> batch norm -> pack
        -> concat with noise latents -> transformer denoising loop
        -> unpack -> unpatchify -> inverse batch norm -> VAE decode -> output

    Args:
        pipe: Flux2KleinPipeline instance (must be on GPU, NOT cpu-offloaded)
        image_tensor: [1, 3, H, W] tensor in [-1, 1], the reference image to perturb.
                      Should have requires_grad=True for gradient computation.
        prompt: text prompt for generation
        height: output height (defaults to image height)
        width: output width (defaults to image width)
        num_inference_steps: number of denoising steps
        guidance_scale: CFG scale (ignored for distilled models like klein)
        max_sequence_length: max token length for text encoder
        text_encoder_out_layers: which Qwen3 layers to extract embeddings from

    Returns:
        image: [1, 3, H, W] output tensor (NOT normalized, raw VAE output)
    """
    device = image_tensor.device

    # 1. Encode prompt (detached - no gradients through text encoder)
    prompt_embeds, text_ids = pipe.encode_prompt(
        prompt=prompt,
        device=device,
        num_images_per_prompt=1,
        max_sequence_length=max_sequence_length,
        text_encoder_out_layers=text_encoder_out_layers,
    )
    prompt_embeds = prompt_embeds.detach()
    text_ids = text_ids.detach()

    do_cfg = guidance_scale > 1.0 and not pipe.config.is_distilled
    negative_prompt_embeds = None
    negative_text_ids = None

    if do_cfg:
        negative_prompt_embeds, negative_text_ids = pipe.encode_prompt(
            prompt="",
            device=device,
            num_images_per_prompt=1,
            max_sequence_length=max_sequence_length,
            text_encoder_out_layers=text_encoder_out_layers,
        )
        negative_prompt_embeds = negative_prompt_embeds.detach()
        negative_text_ids = negative_text_ids.detach()

    # 2. Encode reference image through VAE (DIFFERENTIABLE path)
    # Using sample_mode="argmax" -> returns mode() which is the mean, fully differentiable
    image_latents = retrieve_latents(
        pipe.vae.encode(image_tensor.to(pipe.vae.dtype)),
        sample_mode="argmax",
    )
    image_latents = pipe._patchify_latents(image_latents)

    # Batch norm normalization (uses running stats = constants, differentiable)
    latents_bn_mean = pipe.vae.bn.running_mean.view(1, -1, 1, 1).to(
        image_latents.device, image_latents.dtype
    )
    latents_bn_std = torch.sqrt(
        pipe.vae.bn.running_var.view(1, -1, 1, 1) + pipe.vae.config.batch_norm_eps
    ).to(image_latents.device, image_latents.dtype)
    image_latents = (image_latents - latents_bn_mean) / latents_bn_std

    # Prepare image position IDs and pack
    image_latent_ids = pipe._prepare_image_ids([image_latents]).to(device)
    packed_image_latents = pipe._pack_latents(image_latents)  # (1, H*W, C)

    # 3. Get output dimensions from reference image
    _, _, img_h, img_w = image_tensor.shape
    height = height or img_h
    width = width or img_w

    # 4. Prepare noise latents
    num_channels_latents = pipe.transformer.config.in_channels // 4
    latents, latent_ids = pipe.prepare_latents(
        batch_size=1,
        num_latents_channels=num_channels_latents,
        height=height,
        width=width,
        dtype=prompt_embeds.dtype,
        device=device,
        generator=None,
    )

    # 5. Prepare timesteps
    sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps)
    if (
        hasattr(pipe.scheduler.config, "use_flow_sigmas")
        and pipe.scheduler.config.use_flow_sigmas
    ):
        sigmas = None

    image_seq_len = latents.shape[1]
    mu = compute_empirical_mu(image_seq_len=image_seq_len, num_steps=num_inference_steps)

    if sigmas is not None:
        pipe.scheduler.set_timesteps(sigmas=sigmas, device=device, mu=mu)
    else:
        pipe.scheduler.set_timesteps(num_inference_steps, device=device, mu=mu)
    timesteps = pipe.scheduler.timesteps

    # 6. Denoising loop
    pipe.scheduler.set_begin_index(0)
    transformer_dtype = pipe.transformer.dtype

    for i, t in enumerate(timesteps):
        timestep = t.expand(latents.shape[0]).to(latents.dtype)

        # Concatenate noise latents with reference image latents
        latent_model_input = torch.cat([latents, packed_image_latents], dim=1).to(
            transformer_dtype
        )
        latent_image_ids = torch.cat([latent_ids, image_latent_ids], dim=1)

        noise_pred = pipe.transformer(
            hidden_states=latent_model_input,
            timestep=timestep / 1000,
            guidance=None,
            encoder_hidden_states=prompt_embeds,
            txt_ids=text_ids,
            img_ids=latent_image_ids,
            return_dict=False,
        )[0]

        # Only take the noise prediction for the generated latents (not reference)
        noise_pred = noise_pred[:, : latents.size(1)]

        if do_cfg:
            neg_noise_pred = pipe.transformer(
                hidden_states=latent_model_input,
                timestep=timestep / 1000,
                guidance=None,
                encoder_hidden_states=negative_prompt_embeds,
                txt_ids=negative_text_ids,
                img_ids=latent_image_ids,
                return_dict=False,
            )[0]
            neg_noise_pred = neg_noise_pred[:, : latents.size(1)]
            noise_pred = neg_noise_pred + guidance_scale * (noise_pred - neg_noise_pred)

        # Euler step
        latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

    # 7. Decode latents to image
    latents = pipe._unpack_latents_with_ids(latents, latent_ids)

    # Reverse batch normalization
    dec_bn_mean = pipe.vae.bn.running_mean.view(1, -1, 1, 1).to(
        latents.device, latents.dtype
    )
    dec_bn_std = torch.sqrt(
        pipe.vae.bn.running_var.view(1, -1, 1, 1) + pipe.vae.config.batch_norm_eps
    ).to(latents.device, latents.dtype)
    latents = latents * dec_bn_std + dec_bn_mean
    latents = pipe._unpatchify_latents(latents)

    image = pipe.vae.decode(latents, return_dict=False)[0]

    return image





# =============================================================================
# PGD Attack utilities (adapted from photoguard)
# =============================================================================


def compute_grad(pipe, image_tensor, prompt, target_image=0, **kwargs):
    """
    Compute gradient of L2 loss w.r.t. image_tensor.

    Args:
        pipe: Flux2KleinPipeline on GPU
        image_tensor: [1, 3, H, W] in [-1, 1], the reference image
        prompt: text prompt
        target_image: target tensor to push output toward (0 = zero tensor)
        **kwargs: passed to attack_forward (num_inference_steps, guidance_scale, etc.)

    Returns:
        grad: gradient tensor, same shape as image_tensor
        loss: scalar loss value
        image_out: detached output image on CPU
    """
    torch.set_grad_enabled(True)
    image_tensor = image_tensor.clone()
    image_tensor.requires_grad_()

    image_out = attack_forward(pipe, image_tensor, prompt=prompt, **kwargs)

    loss = (image_out - target_image).norm(p=2)
    grad = torch.autograd.grad(loss, [image_tensor])[0]

    return grad, loss.item(), image_out.data.cpu()


def compute_vae_grad(
    pipe,
    image_tensor: torch.Tensor,
    target_image: Union[int, float, torch.Tensor] = 0,
    target_latents: Optional[torch.Tensor] = None,
):
    """
    Compute PhotoGuard-style encoder-attack gradient.

    This minimizes ``||VAE.encode(image_tensor) - target_latents||_2`` with
    respect to the input image. It avoids the denoising loop and attacks the
    Flux VAE representation used as Klein's reference-image conditioning.
    """
    torch.set_grad_enabled(True)
    image_tensor = image_tensor.clone()
    image_tensor.requires_grad_()

    latents = encode_vae_latents(pipe, image_tensor)
    target = resolve_vae_attack_target(
        pipe,
        target_image=target_image,
        target_latents=target_latents,
    )
    if torch.is_tensor(target):
        target = target.to(device=latents.device, dtype=latents.dtype)

    loss = (latents - target).norm(p=2)
    grad = torch.autograd.grad(loss, [image_tensor])[0]

    with torch.no_grad():
        decoded = decode_vae_latents(pipe, latents.detach()).data.cpu()
    return grad, loss.item(), decoded


def pgd_vae(
    pipe,
    X: torch.Tensor,
    step_size: float,
    iters: int,
    eps: float,
    attack_constraint: str = "l2",
    clamp_min: float = -1,
    clamp_max: float = 1,
    grad_reps: int = 1,
    target_image: Union[int, float, torch.Tensor] = 0,
    target_latents: Optional[torch.Tensor] = None,
    save_images: bool = False,
    schedule: str = "constant",
    min_step_size_factor: float = 0.0,
):
    """
    PhotoGuard VAE encoder attack for Flux2Klein.

    The original PhotoGuard encoder attack optimizes pixels so Stable
    Diffusion's VAE encoder maps the image close to target latents. This variant
    uses the loaded Flux VAE instead, preserving the same pixel-space projection
    and target-latent objective.
    """
    if attack_constraint not in {"l2", "linf"}:
        raise ValueError("attack_constraint must be 'l2' or 'linf'")

    X_adv = X.clone()
    target = resolve_vae_attack_target(
        pipe,
        target_image=target_image,
        target_latents=target_latents,
    )
    if torch.is_tensor(target):
        target = target.to(device=X.device, dtype=pipe.vae.dtype).detach()

    iterator = tqdm(range(iters))
    if save_images:
        import os
        os.makedirs("flux_adv_images", exist_ok=True)

    last_image = None
    losses = []
    for i in iterator:
        all_grads = []
        losses = []
        for _ in range(grad_reps):
            c_grad, loss, last_image = compute_vae_grad(
                pipe,
                X_adv,
                target_latents=target if torch.is_tensor(target) else None,
                target_image=target if not torch.is_tensor(target) else 0,
            )
            all_grads.append(c_grad)
            losses.append(loss)
        grad = torch.stack(all_grads).mean(0)

        actual_step_size = get_scheduled_step_size(
            i,
            iters,
            step_size,
            schedule,
            min_step_size_factor,
        )
        iterator.set_description_str(
            f"VAE loss: {np.mean(losses):.3f} | lr: {actual_step_size:.6f}"
        )
        if save_images and i % 10 == 1:
            tensor_to_pil(last_image, pipe).save(os.path.join("flux_adv_images", f"vae_last_image_{i}.png"))

        with torch.no_grad():
            if attack_constraint == "l2":
                l = len(X.shape) - 1
                grad_norm = (
                    torch.norm(grad.detach().reshape(grad.shape[0], -1), dim=1)
                    .view(-1, *([1] * l))
                )
                grad_normalized = grad.detach() / (grad_norm + 1e-10)
                X_adv = X_adv - grad_normalized * actual_step_size

                d_x = X_adv - X.detach()
                d_x_norm = torch.renorm(d_x, p=2, dim=0, maxnorm=eps)
                X_adv.data = torch.clamp(X + d_x_norm, clamp_min, clamp_max)
            else:
                X_adv = X_adv - grad.detach().sign() * actual_step_size
                X_adv = torch.minimum(torch.maximum(X_adv, X - eps), X + eps)
                X_adv.data = torch.clamp(X_adv, min=clamp_min, max=clamp_max)

    torch.cuda.empty_cache()
    return X_adv.detach(), last_image, float(np.mean(losses))


def super_vae_l2(pipe, image_tensor, step_size, iters, eps, **kwargs):
    """Convenience wrapper for the Flux VAE PhotoGuard encoder attack with L2 projection."""
    return pgd_vae(
        pipe,
        image_tensor,
        step_size=step_size,
        iters=iters,
        eps=eps,
        attack_constraint="l2",
        **kwargs,
    )


def super_vae_linf(pipe, image_tensor, step_size, iters, eps, **kwargs):
    """Convenience wrapper for the Flux VAE PhotoGuard encoder attack with Linf projection."""
    return pgd_vae(
        pipe,
        image_tensor,
        step_size=step_size,
        iters=iters,
        eps=eps,
        attack_constraint="linf",
        **kwargs,
    )


def pgd(
    pipe,
    X,
    prompt,
    step_size,
    iters,
    eps,
    attack_constraint="l2",
    clamp_min=-1,
    clamp_max=1,
    grad_reps=5,
    target_image=0,
    save_images=False,
    schedule="constant",
    min_step_size_factor=0.0,

    **kwargs,
):
    """
    L2-PGD attack on Flux2Klein reference image.

    Args:
        pipe: Flux2KleinPipeline on GPU
        X: [1, 3, H, W] original image tensor in [-1, 1]
        prompt: text prompt for generation
        step_size: PGD step size
        iters: number of PGD iterations
        eps: L2 epsilon ball radius
        clamp_min, clamp_max: pixel value clamps
        grad_reps: number of gradient averaging repetitions per step
        target_image: target tensor (0 = zero tensor for disruption attack)
        **kwargs: passed to attack_forward (num_inference_steps, guidance_scale, etc.)

    Returns:
        X_adv: adversarial image tensor
        last_image: last generated output image (on CPU)
        final_loss: average loss from the last PGD iteration
    """
    X_adv = X.clone()
    iterator = tqdm(range(iters))
    if save_images:
        import os
        os.makedirs("flux_adv_images", exist_ok=True)

    for i in iterator:
        all_grads = []
        losses = []
        for _ in range(grad_reps):
            c_grad, loss, last_image = compute_grad(
                pipe, X_adv, prompt, target_image=target_image, **kwargs
            )
            all_grads.append(c_grad)
            losses.append(loss)
        grad = torch.stack(all_grads).mean(0)

        actual_step_size = get_scheduled_step_size(i, iters, step_size, schedule, min_step_size_factor)

        iterator.set_description_str(f"Recent Loss: {np.mean(losses[-10:]):.3f} | lr: {actual_step_size:.6f}")
        if save_images and i % 10 == 1:
            tensor_to_pil(last_image, pipe).save(os.path.join("flux_adv_images", f"last_image_{i}.png"))
        l = len(X.shape) - 1
        if attack_constraint == "l2":
            grad_norm = (
                torch.norm(grad.detach().reshape(grad.shape[0], -1), dim=1)
                .view(-1, *([1] * l))
            )
            grad_normalized = grad.detach() / (grad_norm + 1e-10)

            X_adv = X_adv - grad_normalized * actual_step_size

            d_x = X_adv - X.detach()
            d_x_norm = torch.renorm(d_x, p=2, dim=0, maxnorm=eps)
            X_adv.data = torch.clamp(X + d_x_norm, clamp_min, clamp_max)
        elif attack_constraint == "linf":
            X_adv = X_adv - grad.detach().sign() * actual_step_size

            X_adv = torch.minimum(torch.maximum(X_adv, X - eps), X + eps)
            X_adv.data = torch.clamp(X_adv, min=clamp_min, max=clamp_max)

    torch.cuda.empty_cache()
    return X_adv, last_image, np.mean(losses)






def pgd_flatness(pipe,
    X: torch.Tensor,
    prompt: str,
    step_size: float,
    hessian_step_size: float,
    curvature_regularizer: float,
    iters: int,
    eps: float,
    attack_constraint="linf",
    clamp_min: float = -1,
    clamp_max: float = 1,
    target_image=0,
    schedule="constant",
    min_step_size_factor=0.0,
    **kwargs,
):
    '''
    PGD with a curvature regularizer.
    '''
    X_adv = X.clone()
    iterator = tqdm(range(iters))



    losses = []
    last_image = None
    for i in iterator:
        grad_1, loss_1, last_image = compute_grad(
            pipe,
            X_adv,
            prompt,
            target_image=target_image,
            **kwargs,
        )
        B = grad_1.shape[0]
        normalized_grad = grad_1 / (
            grad_1.reshape(B, -1).norm(dim=1).view(B, 1, 1, 1) + 1e-10
        )

        with torch.no_grad():
            X_eps = X_adv - hessian_step_size * normalized_grad
        X_eps.requires_grad_(True)
        grad_2, loss_2, _ = compute_grad(
            pipe,
            X_eps,
            prompt,
            target_image=target_image,
            **kwargs,
        )

        if hessian_step_size > 0:
            loss_sign = np.sign(loss_1 - loss_2)
            grad_flat = (grad_2 - grad_1) / hessian_step_size
            total_grad = -1. * grad_1 + loss_sign * curvature_regularizer * grad_flat
        else:
            total_grad = -1. * grad_1
        actual_step_size = get_scheduled_step_size(i, iters, step_size, schedule, min_step_size_factor)

        with torch.no_grad():
            if attack_constraint == "linf":
                X_adv = X_adv + actual_step_size * total_grad.detach().sign()
                X_adv = torch.minimum(torch.maximum(X_adv, X - eps), X + eps)
                X_adv.data = torch.clamp(X_adv, min=clamp_min, max=clamp_max)
            elif attack_constraint == "l2":
                l = len(X.shape) - 1
                grad_norm = (
                    torch.norm(total_grad.detach().reshape(total_grad.shape[0], -1), dim=1)
                    .view(-1, *([1] * l))
                )
                total_grad_normalized = total_grad.detach() / (grad_norm + 1e-10)
                X_adv = X_adv + total_grad_normalized * actual_step_size

                d_x = X_adv - X.detach()
                d_x_norm = torch.renorm(d_x, p=2, dim=0, maxnorm=eps)
                X_adv.data = torch.clamp(X + d_x_norm, clamp_min, clamp_max)
        # X_adv.requires_grad_(True)

        losses.append(loss_1)

        if i % 10 == 0:
            iterator.set_description_str(
                f"loss={loss_1:.4f} | loss_2={loss_2:.4f} | diff={loss_1-loss_2:.4f}"
            )

    return X_adv.detach(), last_image, np.mean(losses)



def normalize_grad_l2(grad: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Normalize each sample gradient to unit L2 norm."""
    grad_norm = grad.reshape(grad.shape[0], -1).norm(dim=1).clamp_min(eps)
    return grad / grad_norm.view(-1, *([1] * (grad.ndim - 1)))


def score_l2(
    pipe,
    image_tensor: torch.Tensor,
    prompt: str,
    target_image=0,
    **kwargs,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Query a generation pipeline and score the output against a target image.

    This is intended for black-box finite differences, so it runs without
    autograd and returns ``||edited - target_image||_2`` plus the edited image.
    """
    with torch.no_grad():
        edited = attack_forward(pipe, image_tensor, prompt=prompt, **kwargs)
        loss = (edited - target_image).norm(p=2)
    return loss.detach(), edited.detach()
