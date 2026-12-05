"""
Phase 5: Continuous-Time Flow Matching Reverse Euler ODE Sampler
Generates high-resolution 256x256 automotive images from text prompts using trained DiT-Air.

Follows:
1. MIT / Oxford Practical Guide to Flow Matching (arXiv:2506.02070):
   - Reverse Euler integration from t=1.0 (pure Gaussian noise) to t=0.0 (clean latent).
   - dx_t / dt = v_theta(x_t, t, c) => x_{t-dt} = x_t - dt * v_theta.
2. Apple DiT-Air (arXiv:2503.10618):
   - Single-Stream joint attention transformer velocity prediction.
3. Classifier-Free Guidance (CFG):
   - v_guided = v_null + w * (v_text - v_null), typically w in [1.5, 4.0].
"""

import sys
import argparse
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn as nn
from torchvision.utils import save_image, make_grid
from diffusers import AutoencoderKL
from transformers import CLIPTokenizer, CLIPTextModel

# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from step_3_dit.dit_model import DiTAir, DiTConfig

VAE_SCALE = 0.18215


def load_sampling_pipeline(
    checkpoint_path: str,
    device: torch.device,
    use_ema: bool = True
):
    print(f"\n[Sampler] Loading checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    # Instantiate DiT-Air model
    config = DiTConfig(
        latent_size=32,
        in_channels=4,
        patch_size=2,
        hidden_size=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4.0,
        text_dim=512,
        max_text_len=77,
        dropout=0.0
    )
    model = DiTAir(config)

    # Load weights (EMA preferred for smoother generative quality)
    if use_ema and "ema_state_dict" in checkpoint and len(checkpoint["ema_state_dict"]) > 0:
        print("[Sampler] Loading Exponential Moving Average (EMA) shadow weights.")
        model.load_state_dict(checkpoint["ema_state_dict"])
    else:
        print("[Sampler] Loading raw model state dict weights.")
        model.load_state_dict(checkpoint["model_state_dict"])

    model = model.to(device).eval()

    # Load learned null text embedding for CFG
    null_text_emb = checkpoint.get("null_text_emb", None)
    if null_text_emb is not None:
        null_text_emb = null_text_emb.to(device)
    else:
        null_text_emb = torch.zeros(77, 512, device=device)

    # Load CLIP text encoder & tokenizer
    print("[Sampler] Loading pre-trained CLIP text encoder...")
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()

    # Load Stability AI VAE
    print("[Sampler] Loading pre-trained Stability AI VAE decoder...")
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(device).eval()

    return model, null_text_emb, tokenizer, text_encoder, vae


@torch.no_grad()
def encode_prompts(
    prompts: List[str],
    tokenizer: CLIPTokenizer,
    text_encoder: CLIPTextModel,
    device: torch.device
) -> torch.Tensor:
    tokens = tokenizer(
        prompts,
        padding="max_length",
        max_length=77,
        truncation=True,
        return_tensors="pt"
    ).input_ids.to(device)
    embeddings = text_encoder(tokens).last_hidden_state
    return embeddings.float()


@torch.no_grad()
def sample_euler_ode(
    model: nn.Module,
    text_emb: torch.Tensor,
    null_text_emb: torch.Tensor,
    num_steps: int = 25,
    cfg_scale: float = 2.5,
    device: torch.device = torch.device("cpu"),
    seed: Optional[int] = 42
) -> torch.Tensor:
    """
    Solves the continuous reverse ODE:
    dx_t / dt = v_theta(x_t, t, c)
    from t = 1.0 (noise) down to t = 0.0 (clean latent) in num_steps steps.
    """
    if seed is not None:
        torch.manual_seed(seed)

    B = text_emb.shape[0]
    # Sample initial prior noise x_1 ~ N(0, I): [B, 4, 32, 32]
    x_t = torch.randn(B, 4, 32, 32, device=device)

    # Expand null embedding for CFG batch
    null_expanded = null_text_emb.unsqueeze(0).expand(B, -1, -1)

    dt = 1.0 / num_steps
    time_steps = torch.linspace(1.0, dt, num_steps, device=device)

    for step_idx, t_val in enumerate(time_steps):
        t_batch = torch.full((B,), t_val.item(), device=device, dtype=torch.float32)

        # Classifier-Free Guidance forward pass
        if cfg_scale > 1.0:
            # Predict conditional velocity
            v_cond = model(x_t, t_batch, text_emb)
            # Predict unconditional velocity
            v_uncond = model(x_t, t_batch, null_expanded)
            # Extrapolate
            v_pred = v_uncond + cfg_scale * (v_cond - v_uncond)
        else:
            v_pred = model(x_t, t_batch, text_emb)

        # Euler update backwards in time: x_{t - dt} = x_t - dt * v_pred
        x_t = x_t - dt * v_pred

    return x_t


@torch.no_grad()
def decode_latents_to_images(
    latents: torch.Tensor,
    vae: AutoencoderKL
) -> torch.Tensor:
    """Decodes 4-channel latents [B, 4, 32, 32] to RGB images [B, 3, 256, 256]."""
    z = latents / VAE_SCALE
    images = vae.decode(z).sample
    images = (images.clamp(-1.0, 1.0) + 1.0) / 2.0
    return images


def main():
    parser = argparse.ArgumentParser(description="Phase 5: DiT-Air Flow Matching Sampling")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/model_best.pt", help="Path to checkpoint")
    parser.add_argument("--output_dir", type=str, default="outputs/samples", help="Output directory")
    parser.add_argument("--num_steps", type=int, default=25, help="Number of Euler ODE integration steps (default: 25)")
    parser.add_argument("--cfg_scale", type=float, default=2.5, help="Classifier-Free Guidance scale (default: 2.5)")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "mps"], help="Inference device (default: cpu to not disturb MPS training)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--tag", type=str, default="sample", help="Tag prefix for saved files")
    args = parser.parse_args()

    device = torch.device(args.device)
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    prompts = [
        "a red sports car parked on a scenic road",
        "a luxury white sedan in a modern showroom",
        "a classic vintage muscle car in matte black",
        "a sleek electric hypercar with glowing headlights"
    ]

    print("\n" + "=" * 65)
    print("PHASE 5: DIT-AIR FLOW MATCHING GENERATION")
    print("=" * 65)
    print(f"Device: {device}")
    print(f"Integration Steps: {args.num_steps}")
    print(f"CFG Scale: {args.cfg_scale}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Prompts to generate: {len(prompts)}")
    for i, p in enumerate(prompts):
        print(f"  [{i+1}] {p}")

    model, null_text_emb, tokenizer, text_encoder, vae = load_sampling_pipeline(
        args.checkpoint,
        device=device,
        use_ema=True
    )

    print("\n[Sampler] Encoding text prompts with CLIP...")
    text_emb = encode_prompts(prompts, tokenizer, text_encoder, device)

    print(f"[Sampler] Solving Reverse Euler ODE ({args.num_steps} steps, CFG={args.cfg_scale})...")
    latents = sample_euler_ode(
        model=model,
        text_emb=text_emb,
        null_text_emb=null_text_emb,
        num_steps=args.num_steps,
        cfg_scale=args.cfg_scale,
        device=device,
        seed=args.seed
    )

    print("[Sampler] Decoding latents to 256x256 RGB images via VAE...")
    images = decode_latents_to_images(latents, vae)

    # Save individual images
    saved_paths = []
    for idx, (img, prompt) in enumerate(zip(images, prompts)):
        clean_name = f"{args.tag}_{idx+1}_{prompt[:25].replace(' ', '_')}.png"
        file_path = output_path / clean_name
        save_image(img, file_path)
        saved_paths.append(file_path)
        print(f"  Saved: {file_path}")

    # Save 2x2 comparison grid
    grid_path = output_path / f"{args.tag}_grid.png"
    grid = make_grid(images, nrow=2, padding=4, normalize=False)
    save_image(grid, grid_path)
    print(f"\n[Sampler] Comparison grid saved: {grid_path}")
    print("=" * 65)


if __name__ == "__main__":
    main()
