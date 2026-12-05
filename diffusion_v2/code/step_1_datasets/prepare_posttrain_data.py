"""
Phase 1: Post-Training Video Data Curation, Standardization & Automated Verification Gate.

Following Wan 2.1 Paper (arXiv:2503.20314, Section 3.2):
- Validates all clips in datasets_v2/manifest.jsonl (OpenVid-1M, MSVD, MSR-VTT).
- Filters corrupted/too-short clips (< 17 frames or empty captions).
- Builds a stratified 90% Train / 10% Validation split with strict ID separation.
- Verifies uniform 17-frame temporal sampling + aspect-preserving center-crop to 832x480
  yields exact [3, 17, 480, 832] tensors in [-1.0, 1.0].
"""

import json
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List

import av
import numpy as np
import torch
from PIL import Image


TARGET_FRAMES = 17
TARGET_H = 480
TARGET_W = 832


def load_and_preprocess_clip(video_path: str, num_frames: int = TARGET_FRAMES, target_h: int = TARGET_H, target_w: int = TARGET_W) -> torch.Tensor:
    """
    Decodes video via PyAV, uniformly samples `num_frames` frames,
    aspect-preserving resizes & center-crops to (target_w, target_h),
    and returns float tensor [3, T, H, W] normalized to [-1.0, 1.0].
    """
    container = av.open(video_path)
    all_frames = [f.to_image().convert("RGB") for f in container.decode(video=0)]
    container.close()

    if len(all_frames) < num_frames:
        raise ValueError(f"Clip has only {len(all_frames)} frames (< {num_frames})")

    indices = np.linspace(0, len(all_frames) - 1, num_frames, dtype=int)
    processed = []
    target_aspect = target_w / target_h

    for idx in indices:
        img = all_frames[idx]
        w, h = img.size
        src_aspect = w / h
        if src_aspect > target_aspect:
            # wider than target -> fit height, center crop width
            new_h = target_h
            new_w = int(round(w * (target_h / h)))
        else:
            # taller than target -> fit width, center crop height
            new_w = target_w
            new_h = int(round(h * (target_w / w)))

        img = img.resize((max(target_w, new_w), max(target_h, new_h)), Image.Resampling.BICUBIC)
        rw, rh = img.size
        left = (rw - target_w) // 2
        top = (rh - target_h) // 2
        img = img.crop((left, top, left + target_w, top + target_h))
        arr = (np.array(img, dtype=np.float32) / 127.5) - 1.0  # [-1, 1]
        processed.append(arr)

    # [T, H, W, 3] -> [3, T, H, W]
    vid_np = np.stack(processed, axis=0)
    tensor = torch.from_numpy(vid_np).permute(3, 0, 1, 2).contiguous()
    return tensor


def inspect_video_fast(video_path: str) -> int:
    """Counts decodable video frames quickly via PyAV."""
    container = av.open(video_path)
    stream = container.streams.video[0]
    count = 0
    for packet in container.demux(stream):
        for _ in packet.decode():
            count += 1
            if count >= TARGET_FRAMES:
                container.close()
                return count
    container.close()
    return count


def main():
    manifest_in = Path("datasets_v2/manifest.jsonl")
    if not manifest_in.exists():
        raise FileNotFoundError(f"Missing {manifest_in}")

    with open(manifest_in, "r", encoding="utf-8") as f:
        raw_records = [json.loads(line) for line in f if line.strip()]

    print(f"[Phase 1] Auditing {len(raw_records)} clips from {manifest_in}...")
    valid_by_ds: Dict[str, List[Dict]] = {}
    rejected = []

    for i, rec in enumerate(raw_records):
        vp = rec.get("video_path", "")
        cap = rec.get("caption", "").strip()
        ds = rec.get("dataset", "unknown")
        if not vp or not Path(vp).exists() or not cap:
            rejected.append({"id": rec.get("id"), "reason": "missing_file_or_caption"})
            continue
        try:
            n_frames = inspect_video_fast(vp)
            if n_frames < TARGET_FRAMES:
                rejected.append({"id": rec.get("id"), "reason": f"too_short_{n_frames}"})
                continue
        except Exception as e:
            rejected.append({"id": rec.get("id"), "reason": f"decode_error:{e}"})
            continue

        valid_by_ds.setdefault(ds, []).append(rec)
        if (i + 1) % 200 == 0:
            print(f"  Verified {i+1}/{len(raw_records)} clips...")

    # Stratified 90/10 split with deterministic seed
    rng = random.Random(42)
    train_recs, val_recs = [], []
    split_stats = {}

    for ds, recs in sorted(valid_by_ds.items()):
        rng.shuffle(recs)
        n_val = max(1, int(round(len(recs) * 0.10)))
        val_sub = recs[:n_val]
        train_sub = recs[n_val:]
        train_recs.extend(train_sub)
        val_recs.extend(val_sub)
        split_stats[ds] = {"total_valid": len(recs), "train": len(train_sub), "val": len(val_sub)}

    train_out = Path("datasets_v2/train_manifest.jsonl")
    val_out = Path("datasets_v2/val_manifest.jsonl")
    for p, items in [(train_out, train_recs), (val_out, val_recs)]:
        with open(p, "w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item) + "\n")

    # Automated Exit Gate Checks
    train_ids = {(r["dataset"], r["id"]) for r in train_recs}
    val_ids = {(r["dataset"], r["id"]) for r in val_recs}
    overlap = train_ids & val_ids
    assert len(overlap) == 0, f"Train/Val overlap detected: {len(overlap)}"

    # Spot-check full preprocessing tensor contract across 1 sample per dataset
    sample_checks = {}
    for ds in sorted(valid_by_ds.keys()):
        sample_rec = next(r for r in train_recs if r["dataset"] == ds)
        ten = load_and_preprocess_clip(sample_rec["video_path"])
        assert ten.shape == (3, TARGET_FRAMES, TARGET_H, TARGET_W), f"Bad shape: {ten.shape}"
        assert not torch.isnan(ten).any() and not torch.isinf(ten).any(), "NaN/Inf in preprocessed clip"
        assert float(ten.min()) >= -1.001 and float(ten.max()) <= 1.001, "Out of [-1, 1] bounds"
        sample_checks[ds] = {
            "shape": list(ten.shape),
            "min": round(float(ten.min()), 4),
            "max": round(float(ten.max()), 4),
        }

    audit = {
        "total_input": len(raw_records),
        "total_valid": len(train_recs) + len(val_recs),
        "total_rejected": len(rejected),
        "train_count": len(train_recs),
        "val_count": len(val_recs),
        "train_val_overlap": len(overlap),
        "per_dataset": split_stats,
        "preprocessing_tensor_verification": sample_checks,
        "rejected_samples": rejected[:20],
    }
    audit_path = Path("datasets_v2/phase1_audit.json")
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    print("\n=== PHASE 1 COMPLETE & VERIFIED (EXIT GATES PASSED) ===")
    print(f"  Valid clips: {audit['total_valid']} / {audit['total_input']} (Rejected: {audit['total_rejected']})")
    print(f"  Train split: {audit['train_count']} -> {train_out}")
    print(f"  Val split  : {audit['val_count']} -> {val_out}")
    print(f"  Per dataset: {split_stats}")
    print(f"  Tensor contract verified: {sample_checks}")


if __name__ == "__main__":
    main()
