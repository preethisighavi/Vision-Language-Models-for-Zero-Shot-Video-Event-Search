#!/usr/bin/env python3
"""
Step 1: Offline Latent and Text Pre-Caching Pipeline

Encodes raw images into compact VAE latents and captions into CLIP text embeddings.
Tensors are saved to disk in resolution buckets (256x256, 512x512, 1024x1024)
so the generative diffusion model can be trained with zero encoding overhead.
"""

import os
import time
import json
import argparse
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from diffusers import AutoencoderKL
from transformers import CLIPTokenizer, CLIPTextModel

# Hardware selection: Apple Silicon GPU (Metal) if available, otherwise CPU
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# Standard VAE latent scaling factor (normalizes latent features for diffusion)
VAE_SCALE = 0.18215


def load_models():
    """Loads the pre-trained VAE and CLIP text encoder in evaluation mode."""
    print(f"Loading VAE and CLIP models on device: {DEVICE}...")
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(DEVICE)
    vae.eval()

    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE)
    text_encoder.eval()

    return vae, tokenizer, text_encoder


class RawImageDataset(Dataset):
    """Loads image files from disk, converts to RGB, and resizes to target resolution."""
    def __init__(self, samples, target_res: int):
        self.samples = samples
        self.target_res = target_res
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])  # Rescales pixels from [0, 1] to [-1, 1]
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        global_idx = item.get("global_idx", idx)
        try:
            with Image.open(item["img_path"]) as im:
                im = im.convert("RGB")
                if im.size != (self.target_res, self.target_res):
                    im = im.resize((self.target_res, self.target_res), Image.Resampling.BILINEAR)
                tensor = self.transform(im)
            caption = item["caption"] or "a photograph of a car"
            return {
                "idx": global_idx,
                "img": tensor,
                "caption": caption,
                "source": item.get("source", "unknown"),
                "valid": True
            }
        except Exception:
            # Fallback for unreadable or corrupted source images
            return {
                "idx": global_idx,
                "img": torch.zeros((3, self.target_res, self.target_res)),
                "caption": "",
                "source": item.get("source", "unknown"),
                "valid": False
            }


# ── Dataset Collection Helpers ─────────────────────────────────────────────

def collect_bucket_256(base_dir: Path):
    """Collects 256x256 image-text pairs (Stanford Cars 256 + Car Images 256)."""
    train_samples, val_samples = [], []
    sc_dir = base_dir / "data" / "processed_files" / "stanford_cars_256"
    meta_p = sc_dir / "metadata.jsonl"
    if meta_p.exists():
        with open(meta_p, "r", encoding="utf-8") as f:
            lines = [json.loads(line) for line in f if line.strip()]
        n_val = max(1, int(len(lines) * 0.05))
        for i, row in enumerate(lines):
            target = val_samples if i < n_val else train_samples
            target.append({
                "img_path": sc_dir / row["file_name"],
                "caption": row.get("caption", ""),
                "source": "stanford_cars"
            })

    ci_256 = base_dir / "data" / "processed_files" / "car_images_by_resolution" / "256x256"
    if ci_256.exists():
        imgs = sorted(ci_256.glob("*.jpg"))
        n_val = max(1, int(len(imgs) * 0.05))
        for i, img_p in enumerate(imgs):
            txt_p = img_p.with_suffix(".txt")
            caption = txt_p.read_text(encoding="utf-8").strip() if txt_p.exists() else ""
            target = val_samples if i < n_val else train_samples
            target.append({"img_path": img_p, "caption": caption, "source": "car_images_256"})

    return train_samples, val_samples


def collect_bucket_512(base_dir: Path):
    """Collects 512x512 image-text pairs (Car Images 512 + FLUX Cars + Fine-T2I)."""
    train_samples, val_samples = [], []
    ci_512 = base_dir / "data" / "processed_files" / "car_images_by_resolution" / "512x512"
    if ci_512.exists():
        imgs = sorted(ci_512.glob("*.jpg"))
        n_val = max(1, int(len(imgs) * 0.05))
        for i, img_p in enumerate(imgs):
            txt_p = img_p.with_suffix(".txt")
            caption = txt_p.read_text(encoding="utf-8").strip() if txt_p.exists() else ""
            target = val_samples if i < n_val else train_samples
            target.append({"img_path": img_p, "caption": caption, "source": "car_images_512"})

    flux_dir = base_dir / "data" / "original_data" / "flux_cars_bg"
    meta_p = flux_dir / "metadata.jsonl"
    if meta_p.exists():
        with open(meta_p, "r", encoding="utf-8") as f:
            lines = [json.loads(line) for line in f if line.strip()]
        n_val = max(1, int(len(lines) * 0.05))
        for i, row in enumerate(lines):
            target = val_samples if i < n_val else train_samples
            target.append({
                "img_path": flux_dir / row["file_name"],
                "caption": row.get("caption", ""),
                "source": "flux_cars"
            })

    fine_dir = base_dir / "data" / "original_data" / "fine_t2i_ml" / "train"
    if fine_dir.exists():
        fine_imgs = sorted(fine_dir.glob("*.jpg"))
        n_val = max(1, int(len(fine_imgs) * 0.05))
        for i, img_p in enumerate(fine_imgs):
            txt_p = img_p.with_suffix(".txt")
            caption = txt_p.read_text(encoding="utf-8").strip() if txt_p.exists() else ""
            target = val_samples if i < n_val else train_samples
            target.append({"img_path": img_p, "caption": caption, "source": "fine_t2i"})

    return train_samples, val_samples


def collect_bucket_1024(base_dir: Path):
    """Collects 1024x1024 image-text pairs (Car Images 1024)."""
    train_samples, val_samples = [], []
    ci_1024 = base_dir / "data" / "processed_files" / "car_images_by_resolution" / "1024x1024"
    if ci_1024.exists():
        imgs = sorted(ci_1024.glob("*.jpg"))
        n_val = max(1, int(len(imgs) * 0.05))
        for i, img_p in enumerate(imgs):
            txt_p = img_p.with_suffix(".txt")
            caption = txt_p.read_text(encoding="utf-8").strip() if txt_p.exists() else ""
            target = val_samples if i < n_val else train_samples
            target.append({"img_path": img_p, "caption": caption, "source": "car_images_1024"})

    return train_samples, val_samples


# ── Batch Pre-Caching Engine ───────────────────────────────────────────────

def process_samples(samples, out_dir: Path, target_res: int, vae, tokenizer, text_encoder, batch_size=32, num_workers=4):
    """
    Encodes batches of images and prompts, writes .pt files, and updates manifest.jsonl.
    Skips files that are already cached to allow resuming interrupted jobs instantly.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"
    total = len(samples)

    for i, s in enumerate(samples):
        s["global_idx"] = i

    # Fast resume: detect which samples are already written to disk
    remaining_samples = []
    manifest_entries = []

    for s in samples:
        idx = s["global_idx"]
        lat_f = f"{idx:06d}_latent.pt"
        txt_f = f"{idx:06d}_text.pt"
        if (out_dir / lat_f).exists() and (out_dir / txt_f).exists():
            manifest_entries.append({
                "id": idx,
                "latent_path": lat_f,
                "text_path": txt_f,
                "caption": s["caption"],
                "source": s.get("source", "unknown"),
                "resolution": target_res
            })
        else:
            remaining_samples.append(s)

    already_done = len(manifest_entries)
    if already_done > 0:
        print(f"  Fast Resume: {already_done:,}/{total:,} samples already cached. Resuming remaining {len(remaining_samples):,}...")

    if not remaining_samples:
        print(f"  All {total:,} samples already cached in {out_dir.name}.")
        return total

    dataset = RawImageDataset(remaining_samples, target_res)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        prefetch_factor=2 if num_workers > 0 else None
    )

    prompt_cache = {}  # In-memory memoization to skip encoding duplicate text captions
    processed_count = already_done
    start_time = time.time()
    last_log_time = time.time()
    log_file_path = Path("/Users/abhinav/Desktop/diffusion model/step_1_precache/precache.log")

    print(f"  Processing {len(remaining_samples):,} samples (batch size {batch_size}, {num_workers} workers)...")

    for batch in loader:
        valid_mask = batch["valid"]
        if not valid_mask.any():
            continue

        valid_indices = [i for i, v in enumerate(valid_mask) if v]
        img_tensor = batch["img"][valid_indices].to(DEVICE)
        idxs = [batch["idx"][i].item() for i in valid_indices]
        captions = [batch["caption"][i] for i in valid_indices]
        sources = [batch["source"][i] for i in valid_indices]

        # 1. Encode image batch into VAE latent space
        with torch.inference_mode():
            latents = vae.encode(img_tensor).latent_dist.sample() * VAE_SCALE

        # 2. Encode text captions (using cache for duplicate prompts)
        text_embeddings = []
        for cap in captions:
            if cap in prompt_cache:
                text_embeddings.append(prompt_cache[cap])
            else:
                inputs = tokenizer([cap], padding="max_length", max_length=77, truncation=True, return_tensors="pt").to(DEVICE)
                with torch.inference_mode():
                    emb = text_encoder(**inputs).last_hidden_state.squeeze(0).cpu()
                prompt_cache[cap] = emb
                text_embeddings.append(emb)

        # 3. Save serialized .pt files to disk
        latents_cpu = latents.cpu()
        for j, global_idx in enumerate(idxs):
            lat_f = f"{global_idx:06d}_latent.pt"
            txt_f = f"{global_idx:06d}_text.pt"

            torch.save(latents_cpu[j], out_dir / lat_f)
            torch.save(text_embeddings[j], out_dir / txt_f)

            manifest_entries.append({
                "id": global_idx,
                "latent_path": lat_f,
                "text_path": txt_f,
                "caption": captions[j],
                "source": sources[j],
                "resolution": target_res
            })

        processed_count += len(idxs)

        # Periodic logging and ETA calculation
        now = time.time()
        if now - last_log_time >= 12.0 or processed_count == total:
            last_log_time = now
            elapsed = now - start_time
            done_this_run = processed_count - already_done
            speed = done_this_run / elapsed if elapsed > 0 else 0
            pct = (processed_count / total) * 100
            rem_items = total - processed_count
            eta_sec = rem_items / speed if speed > 0 else 0
            eta_str = time.strftime('%Hh %Mm %Ss', time.gmtime(eta_sec))
            msg = f"[{time.strftime('%H:%M:%S')}] {out_dir.name} ({target_res}x{target_res}): {processed_count:,}/{total:,} ({pct:.1f}%) | {speed:.1f} imgs/s | ETA: {eta_str}"
            print(msg, flush=True)
            with open(log_file_path, "a", encoding="utf-8") as lf:
                lf.write(msg + "\n")

        # Clean up tensors and periodically flush Metal memory cache to prevent memory buildup
        del img_tensor, latents, latents_cpu
        if processed_count % (batch_size * 20) < batch_size:
            torch.mps.empty_cache()

    # Write final manifest file
    with open(manifest_path, "w", encoding="utf-8") as f:
        for entry in sorted(manifest_entries, key=lambda x: x["id"]):
            f.write(json.dumps(entry) + "\n")

    print(f"  Finished: {len(manifest_entries):,} cached in {out_dir.name}.")
    return len(manifest_entries)


def main():
    parser = argparse.ArgumentParser(description="Pre-cache dataset into resolution buckets.")
    parser.add_argument("--bucket", choices=["256", "512", "1024", "all"], default="512")
    parser.add_argument("--workers", type=int, default=4, help="CPU workers for parallel image loading")
    parser.add_argument("--batch-size", type=int, default=0, help="Override default batch size")
    args = parser.parse_args()

    base_dir = Path("/Users/abhinav/Desktop/diffusion model")
    vae, tokenizer, text_encoder = load_models()

    # Default batch sizes tuned for Apple Silicon Unified Memory
    bucket_map = {
        "256": (collect_bucket_256, 256, 32),
        "512": (collect_bucket_512, 512, 32),
        "1024": (collect_bucket_1024, 1024, 16 if args.batch_size == 0 else args.batch_size)
    }

    target_buckets = ["512", "1024"] if args.bucket == "all" else [args.bucket]

    for b_name in target_buckets:
        collector, res, b_size = bucket_map[b_name]
        actual_bs = args.batch_size if args.batch_size > 0 else b_size
        print("\n" + "=" * 60)
        print(f"PRE-CACHING BUCKET: {b_name}x{b_name} (Batch Size: {actual_bs}, Workers: {args.workers})")
        print("=" * 60)
        train_samples, val_samples = collector(base_dir)

        out_dir = base_dir / "data" / "buckets" / f"bucket_{b_name}"
        process_samples(train_samples, out_dir / "train", res, vae, tokenizer, text_encoder, batch_size=actual_bs, num_workers=args.workers)
        process_samples(val_samples, out_dir / "val", res, vae, tokenizer, text_encoder, batch_size=actual_bs, num_workers=args.workers)

if __name__ == "__main__":
    main()
