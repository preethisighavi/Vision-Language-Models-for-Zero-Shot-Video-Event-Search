"""
Phase 3: Post-Training / Transfer Learning via Low-Rank Adaptation (LoRA) on Wan2.1-T2V-1.3B.

Strictly follows Wan 2.1 (arXiv:2503.20314, Section 4.1.2 & Section 5):
  - Frozen Base DiT (WanTransformer3DModel) + Pluggable Attention LoRA Adapters
    (to_q, to_k, to_v, to_out.0 across all 30 transformer blocks; ~11.8M trainable params)
  - Flow Matching velocity MSE loss:
      noisy = sigma * noise + (1 - sigma) * clean,   sigma = sigmoid(u), u ~ N(0, 1)
      target = noise - clean,   timestep = sigma * 1000.0
  - 10% Classifier-Free Guidance (CFG) conditioning dropout with null_text_emb.pt
  - AdamW (lr=1e-4, weight_decay=1e-3), grad_accum_steps=4, max_grad_norm=1.0
  - Dynamic LR decay (ReduceLROnPlateau) + early stopping on deterministic val MSE
"""

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from diffusers import (
    AutoencoderKLWan,
    FlowMatchEulerDiscreteScheduler,
    WanPipeline,
    WanTransformer3DModel,
)
from peft import LoraConfig, PeftModel, get_peft_model

sys.path.append(str(Path(__file__).resolve().parent.parent))
from step_0_baseline.run_step0_baseline import save_video_mp4_and_gif

MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
MAX_SEQ_LEN = 512
TEXT_DIM = 4096


def load_padded_text(path: str, dtype: torch.dtype = torch.float16) -> torch.Tensor:
    """Loads [seq_len, 4096] cached UMT5 tensor and zero-pads to [512, 4096]."""
    raw = torch.load(path, map_location="cpu").to(dtype)
    padded = torch.zeros((MAX_SEQ_LEN, TEXT_DIM), dtype=dtype)
    seq_len = min(raw.shape[0], MAX_SEQ_LEN)
    padded[:seq_len] = raw[:seq_len]
    return padded


class CachedWanVideoDataset(Dataset):
    """Dataset of pre-cached Wan-VAE latents ([16, 5, 60, 104]) and padded UMT5 embeddings."""

    def __init__(self, manifest_path: Path):
        self.records: List[Dict] = []
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if (
                    Path(rec["latent_cache_path"]).exists()
                    and Path(rec["text_cache_path"]).exists()
                ):
                    self.records.append(rec)
        if not self.records:
            raise RuntimeError(f"No valid cached records found in {manifest_path}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict:
        rec = self.records[idx]
        latent = torch.load(rec["latent_cache_path"], map_location="cpu").to(torch.float16)
        text_emb = load_padded_text(rec["text_cache_path"], dtype=torch.float16)
        return {
            "idx": idx,
            "latent": latent,
            "text_emb": text_emb,
            "dataset": rec["dataset"],
            "id": rec["id"],
            "caption": rec["caption"],
        }


def compute_flow_matching_loss(
    transformer: torch.nn.Module,
    clean: torch.Tensor,
    text_emb: torch.Tensor,
    null_text_emb: Optional[torch.Tensor] = None,
    cfg_dropout: float = 0.0,
    det_seeds: Optional[List[int]] = None,
) -> torch.Tensor:
    """Computes Wan 2.1 Flow Matching MSE loss with Logit-Normal timestep sampling."""
    bsz = clean.shape[0]
    device = clean.device

    if cfg_dropout > 0.0 and null_text_emb is not None:
        drop_mask = torch.rand((bsz,), device=device) < cfg_dropout
        if drop_mask.any():
            text_emb = text_emb.clone()
            text_emb[drop_mask] = null_text_emb

    if det_seeds is not None:
        # Fixed per-sample noise and logit-normal u so validation loss tracks progress cleanly
        noise_list, u_list = [], []
        for s in det_seeds:
            g = torch.Generator("cpu").manual_seed(int(s))
            noise_list.append(torch.randn(clean.shape[1:], generator=g, dtype=torch.float32))
            u_list.append(torch.randn((1,), generator=g, dtype=torch.float32))
        noise = torch.stack(noise_list, dim=0).to(device=device, dtype=clean.dtype)
        u = torch.cat(u_list, dim=0).to(device=device, dtype=torch.float32)
    else:
        noise = torch.randn_like(clean)
        u = torch.randn((bsz,), device=device, dtype=torch.float32)

    sigma = torch.sigmoid(u).clamp(1e-3, 1.0 - 1e-3)
    sigma_5d = sigma.view(bsz, 1, 1, 1, 1).to(clean.dtype)
    noisy = sigma_5d * noise + (1.0 - sigma_5d) * clean
    timestep = sigma * 1000.0

    pred = transformer(
        hidden_states=noisy,
        timestep=timestep,
        encoder_hidden_states=text_emb,
        return_dict=False,
    )[0]
    target = (noise - clean).float()
    return F.mse_loss(pred.float(), target)


@torch.no_grad()
def evaluate_validation_loss(
    transformer: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
) -> float:
    transformer.eval()
    total_loss = 0.0
    total_count = 0
    for batch in val_loader:
        clean = batch["latent"].to(device=device, dtype=torch.float16)
        text_emb = batch["text_emb"].to(device=device, dtype=torch.float16)
        seeds = [100_000 + int(i) for i in batch["idx"].tolist()]
        loss = compute_flow_matching_loss(
            transformer,
            clean=clean,
            text_emb=text_emb,
            null_text_emb=None,
            cfg_dropout=0.0,
            det_seeds=seeds,
        )
        bsz = clean.shape[0]
        total_loss += float(loss.item()) * bsz
        total_count += bsz
    transformer.train()
    return total_loss / max(1, total_count)


@torch.no_grad()
def generate_cached_preview(
    transformer: torch.nn.Module,
    sample_item: Dict,
    null_text_emb: torch.Tensor,
    out_dir: Path,
    tag: str,
    device: torch.device,
    steps: int = 20,
    guidance_scale: float = 5.0,
):
    """Decodes one preview video using the pre-cached text embedding without loading UMT5."""
    out_dir.mkdir(parents=True, exist_ok=True)
    transformer.eval()
    scheduler = FlowMatchEulerDiscreteScheduler(shift=3.0)
    scheduler.set_timesteps(steps, device=device)

    g = torch.Generator("cpu").manual_seed(42)
    latents = torch.randn((1, 16, 5, 60, 104), generator=g, dtype=torch.float32).to(
        device=device, dtype=torch.float16
    )
    cond_emb = sample_item["text_emb"].unsqueeze(0).to(device=device, dtype=torch.float16)
    uncond_emb = null_text_emb.unsqueeze(0).to(device=device, dtype=torch.float16)

    for t in scheduler.timesteps:
        ts = t.expand(1).to(device=device, dtype=torch.float32)
        pred_cond = transformer(
            hidden_states=latents, timestep=ts, encoder_hidden_states=cond_emb, return_dict=False
        )[0]
        pred_uncond = transformer(
            hidden_states=latents, timestep=ts, encoder_hidden_states=uncond_emb, return_dict=False
        )[0]
        noise_pred = pred_uncond + guidance_scale * (pred_cond - pred_uncond)
        latents = scheduler.step(noise_pred, t, latents, return_dict=False)[0]

    # Temporarily offload latents, load VAE cleanly on MPS to decode, then release VAE
    vae = AutoencoderKLWan.from_pretrained(MODEL_ID, subfolder="vae", torch_dtype=torch.float32).to(device).eval()
    l_mean = torch.tensor(vae.config.latents_mean, device=device, dtype=torch.float32).view(1, 16, 1, 1, 1)
    l_std = torch.tensor(vae.config.latents_std, device=device, dtype=torch.float32).view(1, 16, 1, 1, 1)
    z = latents.float() * l_std + l_mean
    video = vae.decode(z, return_dict=False)[0]
    vid_np = ((video[0].clamp(-1.0, 1.0) + 1.0) / 2.0).permute(1, 2, 3, 0).cpu().numpy()
    frames = [Image.fromarray((f * 255).astype(np.uint8)).convert("RGB") for f in vid_np]

    mp4_path = out_dir / f"preview_{tag}.mp4"
    gif_path = out_dir / f"preview_{tag}.gif"
    save_video_mp4_and_gif(frames, mp4_path, gif_path, fps=8)

    picks = [frames[0], frames[4], frames[8], frames[12], frames[-1]]
    strip = Image.new("RGB", (832 * len(picks), 480))
    for i, im in enumerate(picks):
        strip.paste(im, (i * 832, 0))
    strip.save(out_dir / f"preview_{tag}_strip.png")
    print(f"[Preview] Saved -> {mp4_path} (caption: '{sample_item['caption'][:70]}')")

    del vae, video, z, latents
    if device.type == "mps":
        torch.mps.empty_cache()
    gc.collect()
    transformer.train()


def build_lora_transformer(lora_rank: int, lora_alpha: int, device: torch.device) -> PeftModel:
    print(f"[Phase 3] Loading base WanTransformer3DModel ({MODEL_ID}) in float16...")
    base = WanTransformer3DModel.from_pretrained(
        MODEL_ID, subfolder="transformer", torch_dtype=torch.float16
    )
    base.enable_gradient_checkpointing()

    lora_cfg = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
        lora_dropout=0.0,
        bias="none",
    )
    model = get_peft_model(base, lora_cfg)
    # Keep trainable LoRA weights in float32 for AdamW numerical stability
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.to(device)
    model.print_trainable_parameters()
    return model


def save_lora_checkpoint(model: PeftModel, save_dir: Path, metadata: Dict):
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(save_dir))
    with open(save_dir / "training_meta.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_root", type=str, default="datasets_v2/cache_480p")
    parser.add_argument("--ckpt_dir", type=str, default="checkpoints_phase3")
    parser.add_argument("--out_dir", type=str, default="outputs_phase3")
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--cfg_dropout", type=float, default=0.10)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--max_epochs", type=int, default=20)
    parser.add_argument("--early_stop_patience", type=int, default=5)
    parser.add_argument("--lr_patience", type=int, default=2)
    parser.add_argument("--preview_every", type=int, default=5)
    parser.add_argument("--max_steps", type=int, default=0, help="Optional step cap for smoke testing")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cache_root = Path(args.cache_root)
    ckpt_root = Path(args.ckpt_dir)
    out_root = Path(args.out_dir)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)

    train_ds = CachedWanVideoDataset(cache_root / "train_cached.jsonl")
    val_ds = CachedWanVideoDataset(cache_root / "val_cached.jsonl")
    null_text_emb = load_padded_text(str(cache_root / "null_text_emb.pt"), dtype=torch.float16).to(device)
    print(f"[Phase 3] Loaded cached datasets -> Train: {len(train_ds)} clips, Val: {len(val_ds)} clips")

    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    model = build_lora_transformer(args.lora_rank, args.lora_alpha, device=device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=args.lr, betas=(0.9, 0.999), weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=args.lr_patience, min_lr=1e-6
    )

    if args.max_steps > 0:
        print(f"[Smoke Test] Skipping initial full val eval (max_steps={args.max_steps})")
        best_val_loss = float("inf")
    else:
        t_v = time.time()
        init_val_loss = evaluate_validation_loss(model, val_loader, device=device)
        best_val_loss = init_val_loss
        print(f"[Phase 3] Baseline (Epoch 0) deterministic val_loss = {init_val_loss:.5f} ({time.time()-t_v:.1f}s)")
        save_lora_checkpoint(
            model,
            ckpt_root / "wan_lora_best",
            {"epoch": 0, "val_loss": init_val_loss, "global_step": 0},
        )
        if args.preview_every > 0:
            generate_cached_preview(model, val_ds[0], null_text_emb, out_root, "epoch00_baseline", device=device)

    history: List[Dict] = []
    global_opt_step = 0
    no_improve_epochs = 0

    for epoch in range(1, args.max_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_losses: List[float] = []
        t_ep = time.time()

        for step_idx, batch in enumerate(train_loader):
            clean = batch["latent"].to(device=device, dtype=torch.float16)
            text_emb = batch["text_emb"].to(device=device, dtype=torch.float16)

            loss = compute_flow_matching_loss(
                model,
                clean=clean,
                text_emb=text_emb,
                null_text_emb=null_text_emb,
                cfg_dropout=args.cfg_dropout,
            )
            loss_scaled = loss / args.grad_accum
            loss_scaled.backward()
            epoch_losses.append(float(loss.item()))

            is_accum_boundary = ((step_idx + 1) % args.grad_accum == 0) or (step_idx + 1 == len(train_loader))
            if is_accum_boundary:
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_opt_step += 1

                if global_opt_step % 5 == 0 or args.max_steps > 0:
                    recent_loss = float(np.mean(epoch_losses[-args.grad_accum:]))
                    cur_lr = optimizer.param_groups[0]["lr"]
                    print(
                        f"  [Ep {epoch:02d} | OptStep {global_opt_step:04d} | Clip {step_idx+1}/{len(train_loader)}] "
                        f"train_mse={recent_loss:.5f} grad_norm={float(grad_norm):.3f} lr={cur_lr:.2e}"
                    )

            if args.max_steps > 0 and (step_idx + 1) >= args.max_steps:
                print(f"[Smoke Test] Reached max_steps={args.max_steps}. Running 1-batch val check & exit...")
                val_sub = [val_ds[0]]
                val_check_loss = evaluate_validation_loss(
                    model, DataLoader(val_sub, batch_size=1), device=device
                )
                save_lora_checkpoint(
                    model,
                    ckpt_root / "wan_lora_smoke",
                    {"epoch": epoch, "global_opt_step": global_opt_step, "val_loss": val_check_loss},
                )
                print(f"[Smoke Test] PASSED! train_mse={np.mean(epoch_losses):.5f}, val_check={val_check_loss:.5f}")
                return

        if device.type == "mps":
            torch.mps.empty_cache()

        val_loss = evaluate_validation_loss(model, val_loader, device=device)
        train_loss_mean = float(np.mean(epoch_losses))
        scheduler.step(val_loss)
        cur_lr = optimizer.param_groups[0]["lr"]
        ep_time = time.time() - t_ep

        improved = val_loss < (best_val_loss - 1e-5)
        if improved:
            best_val_loss = val_loss
            no_improve_epochs = 0
            save_lora_checkpoint(
                model,
                ckpt_root / "wan_lora_best",
                {
                    "epoch": epoch,
                    "global_opt_step": global_opt_step,
                    "train_loss": train_loss_mean,
                    "val_loss": val_loss,
                    "lr": cur_lr,
                },
            )
            tag_best = " [NEW BEST]"
        else:
            no_improve_epochs += 1
            tag_best = f" (no_improve {no_improve_epochs}/{args.early_stop_patience})"

        save_lora_checkpoint(
            model,
            ckpt_root / "wan_lora_latest",
            {
                "epoch": epoch,
                "global_opt_step": global_opt_step,
                "train_loss": train_loss_mean,
                "val_loss": val_loss,
                "best_val_loss": best_val_loss,
                "lr": cur_lr,
            },
        )

        rec = {
            "epoch": epoch,
            "global_opt_step": global_opt_step,
            "train_mse": round(train_loss_mean, 6),
            "val_mse": round(val_loss, 6),
            "best_val_mse": round(best_val_loss, 6),
            "lr": cur_lr,
            "epoch_sec": round(ep_time, 1),
        }
        history.append(rec)
        with open(ckpt_root / "training_history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        print(
            f"[Epoch {epoch:02d}/{args.max_epochs}] train_mse={train_loss_mean:.5f} | "
            f"val_mse={val_loss:.5f} | lr={cur_lr:.2e} | time={ep_time:.1f}s{tag_best}"
        )

        if args.preview_every > 0 and (epoch % args.preview_every == 0):
            generate_cached_preview(model, val_ds[0], null_text_emb, out_root, f"epoch{epoch:02d}", device=device)

        if no_improve_epochs >= args.early_stop_patience:
            print(
                f"[Early Stopping] Validation MSE did not improve for {args.early_stop_patience} epochs. "
                f"Best val_mse={best_val_loss:.5f}."
            )
            break

    print(f"\n=== PHASE 3 TRAINING COMPLETE! Best val_mse = {best_val_loss:.5f} -> {ckpt_root / 'wan_lora_best'} ===")


if __name__ == "__main__":
    main()
