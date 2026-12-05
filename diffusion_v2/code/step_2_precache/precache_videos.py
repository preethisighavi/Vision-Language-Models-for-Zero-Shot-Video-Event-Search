"""
Phase 2: Frozen Encoder Pre-Caching Pipeline for Wan 2.1 Transfer Learning.

Follows Wan 2.1 (arXiv:2503.20314, Sec. 4.1.3 & 4.2):
1. Stage A — Frozen UMT5 Text Encoder:
   Encodes all train/val captions + unconditional null prompt using exact
   WanPipeline prompt_clean + max_sequence_length=512 (slicing valid tokens <= 512).
   Unloads UMT5 completely from RAM before VAE encoding.
2. Stage B — Frozen 3D Wan-VAE (AutoencoderKLWan):
   Encodes standardized [1, 3, 17, 480, 832] video tensors into normalized [16, 5, 60, 104]
   3D latents using exact config latents_mean and latents_std scaling.
   Caches val split first and interleaves OpenVid-1M / MSVD / MSR-VTT in train so the cache
   is always balanced across all three datasets and safely resumable at any point.
3. Stage C — Automated Verification & Round-Trip Reconstruction Gate:
   Checks shapes, finite values, latent statistics (mean~0, std~1), and decodes
   cached latents back to MP4 + PNG strip for visual inspection.
"""

import argparse
import gc
import json
import sys
import time
from itertools import zip_longest
from pathlib import Path
from typing import List, Dict

import numpy as np
import torch
from PIL import Image
from diffusers import AutoencoderKLWan
from diffusers.pipelines.wan.pipeline_wan import prompt_clean
from transformers import AutoTokenizer, UMT5EncoderModel

sys.path.append(str(Path(__file__).resolve().parent.parent))
from step_0_baseline.run_step0_baseline import save_video_mp4_and_gif
from step_1_datasets.prepare_posttrain_data import load_and_preprocess_clip

MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
MAX_SEQ_LEN = 512


def interleave_by_dataset(items: List[Dict]) -> List[Dict]:
    """Interleaves records round-robin across datasets (openvid-1m, msvd, msr-vtt)."""
    buckets: Dict[str, List[Dict]] = {}
    for r in items:
        buckets.setdefault(r["dataset"], []).append(r)
    ordered = []
    for group in zip_longest(*[buckets[k] for k in sorted(buckets.keys())]):
        for item in group:
            if item is not None:
                ordered.append(item)
    return ordered


def write_cached_manifests(records: List[Dict], cache_root: Path):
    """Writes train_cached.jsonl and val_cached.jsonl for all records whose .pt files exist."""
    for split_name in ["train", "val"]:
        out_p = cache_root / f"{split_name}_cached.jsonl"
        sub = []
        for r in records:
            if r["_split"] != split_name:
                continue
            lat_p = r.get("latent_cache_path", "")
            txt_p = r.get("text_cache_path", "")
            if lat_p and txt_p and Path(lat_p).exists() and Path(txt_p).exists():
                sub.append({k: v for k, v in r.items() if k != "_split"})
        with open(out_p, "w", encoding="utf-8") as f:
            for item in sub:
                f.write(json.dumps(item) + "\n")


def cache_text_embeddings(
    records: List[Dict],
    cache_root: Path,
    device: torch.device,
    batch_size: int = 8,
):
    print("\n=== [Phase 2 - Stage A] Loading Frozen UMT5 Text Encoder ===")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer")
    text_encoder = UMT5EncoderModel.from_pretrained(
        MODEL_ID, subfolder="text_encoder", torch_dtype=torch.float16
    ).to(device).eval()
    print(f"[Stage A] UMT5 loaded on {device} in {time.time() - t0:.1f}s")

    # 1. Encode unconditional null prompt "" for CFG conditioning dropout
    null_path = cache_root / "null_text_emb.pt"
    if not null_path.exists():
        with torch.no_grad():
            tok = tokenizer(
                [""],
                padding="max_length",
                max_length=MAX_SEQ_LEN,
                truncation=True,
                add_special_tokens=True,
                return_attention_mask=True,
                return_tensors="pt",
            )
            seq_len = int(tok.attention_mask.gt(0).sum().item())
            emb = text_encoder(tok.input_ids.to(device), tok.attention_mask.to(device)).last_hidden_state
            torch.save(emb[0, :seq_len].to(torch.float16).cpu(), null_path)
        print(f"[Stage A] Saved unconditional null embedding -> {null_path} (tokens={seq_len})")

    # 2. Identify uncached items
    todo = []
    for rec in records:
        txt_out = cache_root / rec["_split"] / f"{rec['dataset']}__{rec['id']}__text.pt"
        txt_out.parent.mkdir(parents=True, exist_ok=True)
        rec["text_cache_path"] = str(txt_out)
        if not txt_out.exists():
            todo.append(rec)

    print(f"[Stage A] Encoding {len(todo)}/{len(records)} text prompts (skipping {len(records)-len(todo)} cached)...")
    t_start = time.time()
    with torch.no_grad():
        for i in range(0, len(todo), batch_size):
            batch = todo[i : i + batch_size]
            prompts = [prompt_clean(r["caption"]) for r in batch]
            tok = tokenizer(
                prompts,
                padding="max_length",
                max_length=MAX_SEQ_LEN,
                truncation=True,
                add_special_tokens=True,
                return_attention_mask=True,
                return_tensors="pt",
            )
            seq_lens = tok.attention_mask.gt(0).sum(dim=1).tolist()
            embs = text_encoder(
                tok.input_ids.to(device),
                tok.attention_mask.to(device),
            ).last_hidden_state

            for j, rec in enumerate(batch):
                v_len = int(seq_lens[j])
                tensor_slice = embs[j, :v_len].to(torch.float16).cpu().contiguous()
                assert not torch.isnan(tensor_slice).any(), f"NaN in text embedding for {rec['id']}"
                torch.save(tensor_slice, rec["text_cache_path"])

            done = min(i + batch_size, len(todo))
            if done % 100 == 0 or done == len(todo):
                elapsed = time.time() - t_start
                rate = done / max(elapsed, 1e-4)
                eta = (len(todo) - done) / max(rate, 1e-4)
                print(f"  [Stage A] {done}/{len(todo)} prompts cached ({rate:.1f} prompts/s, ETA: {eta:.0f}s)")

    # Unload UMT5 completely from memory
    del text_encoder, tokenizer
    if device.type == "mps":
        torch.mps.empty_cache()
    gc.collect()
    print("[Stage A] UMT5 unloaded from memory cleanly.")


def cache_video_latents(
    records: List[Dict],
    cache_root: Path,
    device: torch.device,
):
    print("\n=== [Phase 2 - Stage B] Loading Frozen 3D Wan-VAE (AutoencoderKLWan) ===")
    t0 = time.time()
    vae = AutoencoderKLWan.from_pretrained(
        MODEL_ID, subfolder="vae", torch_dtype=torch.float32
    ).to(device).eval()
    print(f"[Stage B] Wan-VAE loaded on {device} in {time.time() - t0:.1f}s")

    latents_mean = torch.tensor(vae.config.latents_mean, device=device, dtype=torch.float32).view(1, vae.config.z_dim, 1, 1, 1)
    latents_std = torch.tensor(vae.config.latents_std, device=device, dtype=torch.float32).view(1, vae.config.z_dim, 1, 1, 1)

    todo = []
    for rec in records:
        lat_out = cache_root / rec["_split"] / f"{rec['dataset']}__{rec['id']}__latent.pt"
        lat_out.parent.mkdir(parents=True, exist_ok=True)
        rec["latent_cache_path"] = str(lat_out)
        if not lat_out.exists():
            todo.append(rec)

    print(f"[Stage B] Encoding {len(todo)}/{len(records)} video clips (skipping {len(records)-len(todo)} cached)...")
    t_start = time.time()
    with torch.no_grad():
        for i, rec in enumerate(todo):
            vid_tensor = load_and_preprocess_clip(rec["video_path"]).unsqueeze(0).to(device=device, dtype=torch.float32)  # [1, 3, 17, 480, 832]
            posterior = vae.encode(vid_tensor).latent_dist
            z = posterior.mode()  # deterministic clean representation [1, 16, 5, 60, 104]
            x_norm = (z - latents_mean) / latents_std
            lat_cpu = x_norm.squeeze(0).to(torch.float16).cpu().contiguous()

            assert lat_cpu.shape == (16, 5, 60, 104), f"Unexpected latent shape: {lat_cpu.shape}"
            assert not torch.isnan(lat_cpu).any() and not torch.isinf(lat_cpu).any(), f"NaN/Inf in latent {rec['id']}"
            torch.save(lat_cpu, rec["latent_cache_path"])

            done = i + 1
            if done % 10 == 0 or done == len(todo):
                elapsed = time.time() - t_start
                rate = done / max(elapsed, 1e-4)
                eta = (len(todo) - done) / max(rate, 1e-4)
                print(f"  [Stage B] {done}/{len(todo)} clips encoded ({rate:.3f} clips/s, ETA: {eta/60:.1f} min)")
                if done % 25 == 0 or done == len(todo):
                    write_cached_manifests(records, cache_root)
                if device.type == "mps":
                    torch.mps.empty_cache()

    write_cached_manifests(records, cache_root)
    return vae, latents_mean, latents_std


def verify_and_roundtrip(
    records: List[Dict],
    vae: AutoencoderKLWan,
    latents_mean: torch.Tensor,
    latents_std: torch.Tensor,
    device: torch.device,
    verify_dir: Path,
):
    print("\n=== [Phase 2 - Stage C] Automated Verification & Round-Trip Reconstruction Gate ===")
    verify_dir.mkdir(parents=True, exist_ok=True)

    means, stds = [], []
    cached_recs = [r for r in records if Path(r.get("latent_cache_path", "")).exists()]
    sample_check_count = min(100, len(cached_recs))
    for rec in cached_recs[:sample_check_count]:
        lat = torch.load(rec["latent_cache_path"], map_location="cpu")
        txt = torch.load(rec["text_cache_path"], map_location="cpu")
        assert lat.shape == (16, 5, 60, 104), f"Shape failure: {lat.shape}"
        assert txt.ndim == 2 and txt.shape[1] == 4096 and 1 <= txt.shape[0] <= MAX_SEQ_LEN, f"Bad text shape: {txt.shape}"
        assert not torch.isnan(lat).any() and not torch.isnan(txt).any()
        means.append(float(lat.float().mean()))
        stds.append(float(lat.float().std()))

    print(f"[Gate] Checked {sample_check_count} cached pairs -> Latent mean avg: {np.mean(means):.4f}, std avg: {np.mean(stds):.4f}")

    # Round-trip decode first 2 clips back to MP4 + 5-frame preview strip
    with torch.no_grad():
        for idx in range(min(2, len(cached_recs))):
            rec = cached_recs[idx]
            x_norm = torch.load(rec["latent_cache_path"], map_location=device).unsqueeze(0).float()
            z_rec = x_norm * latents_std + latents_mean
            video_rec = vae.decode(z_rec, return_dict=False)[0]
            video_np = ((video_rec[0].clamp(-1.0, 1.0) + 1.0) / 2.0).permute(1, 2, 3, 0).cpu().numpy()
            frames = [Image.fromarray((f * 255).astype(np.uint8)).convert("RGB") for f in video_np]

            tag = f"roundtrip_{idx+1}_{rec['dataset']}"
            save_video_mp4_and_gif(frames, verify_dir / f"{tag}.mp4", verify_dir / f"{tag}.gif", fps=8)
            picks = [frames[0], frames[4], frames[8], frames[12], frames[-1]]
            strip = Image.new("RGB", (832 * len(picks), 480))
            for k, im in enumerate(picks):
                strip.paste(im, (k * 832, 0))
            strip.save(verify_dir / f"{tag}_strip.png")
            print(f"[Gate] Round-trip reconstruction saved -> {verify_dir / (tag + '_strip.png')}")

    del vae
    if device.type == "mps":
        torch.mps.empty_cache()
    gc.collect()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_root", type=str, default="datasets_v2/cache_480p")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on total clips")
    parser.add_argument("--val_limit", type=int, default=0, help="Exact validation clip cap")
    parser.add_argument("--train_limit", type=int, default=0, help="Exact training clip cap")
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cache_root = Path(args.cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)

    train_items = [json.loads(l) for l in open("datasets_v2/train_manifest.jsonl") if l.strip()]
    val_items = [json.loads(l) for l in open("datasets_v2/val_manifest.jsonl") if l.strip()]
    for r in train_items:
        r["_split"] = "train"
    for r in val_items:
        r["_split"] = "val"

    # Interleave datasets round-robin, and process val split first so evaluation is always ready
    val_ordered = interleave_by_dataset(val_items)
    train_ordered = interleave_by_dataset(train_items)

    # Also ensure already-cached clips come first so caps never lose existing cached files
    def cached_first(items):
        yes, no = [], []
        for r in items:
            lp = cache_root / r["_split"] / f"{r['dataset']}__{r['id']}__latent.pt"
            (yes if lp.exists() else no).append(r)
        return yes + no

    val_ordered = cached_first(val_ordered)
    train_ordered = cached_first(train_ordered)

    if args.val_limit > 0 or args.train_limit > 0:
        v_cap = args.val_limit if args.val_limit > 0 else len(val_ordered)
        t_cap = args.train_limit if args.train_limit > 0 else len(train_ordered)
        records = val_ordered[:v_cap] + train_ordered[:t_cap]
    elif args.limit > 0:
        n_va = min(len(val_ordered), max(1, int(round(args.limit * 0.10))))
        n_tr = max(1, args.limit - n_va)
        records = val_ordered[:n_va] + train_ordered[:n_tr]
    else:
        records = val_ordered + train_ordered

    print(f"[Phase 2] Pre-caching {len(records)} video-text pairs -> {cache_root} on {device}")
    cache_text_embeddings(records, cache_root, device=device, batch_size=8)
    vae, l_mean, l_std = cache_video_latents(records, cache_root, device=device)
    verify_and_roundtrip(records, vae, l_mean, l_std, device=device, verify_dir=Path("outputs_phase2_verify"))

    print("\n=== PHASE 2 PRE-CACHING & VERIFICATION COMPLETE! ===")


if __name__ == "__main__":
    main()
