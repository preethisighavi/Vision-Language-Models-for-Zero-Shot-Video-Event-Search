"""
Phase 2 Execution Script: Flow Matching Forward Corruption on Bucket 256

Reads clean 256x256 latents from data/buckets/bucket_256/, applies straight-line
corruption (x_t = (1 - t)x_0 + t*x_1) and target velocity (v_t = x_1 - x_0),
and saves the resulting tensors into data/phase2_flow_distortion/bucket_256/.
"""

import sys
import gc
import json
import time
from pathlib import Path
import torch
from torch.utils.data import DataLoader

# Add project root to Python path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from step_1_precache.dataset import CachedLatentDataset
from step_2_flow.flow_engine import FlowDistortionEngine, FlowDistortionConfig


def process_split(split_name: str, src_bucket_dir: Path, out_base_dir: Path, engine: FlowDistortionEngine, device: torch.device):
    """Processes a single split ('train' or 'val') and serializes corrupted latents and velocities."""
    dataset = CachedLatentDataset(src_bucket_dir, split=split_name)
    out_dir = out_base_dir / split_name
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"

    print(f"\nProcessing {split_name} ({len(dataset):,} samples)...")

    # Use batch size 64 for efficient disk I/O and GPU computation
    loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=2)
    manifest_entries = []
    start_time = time.time()
    processed_count = 0

    for batch in loader:
        x_0 = batch["latent"].to(device)  # [B, 4, 32, 32]
        idxs = batch["id"]
        captions = batch["caption"]

        # Compute forward straight-line distortion and velocity
        with torch.no_grad():
            x_t, v_target, x_1, t = engine.corrupt(x_0)

        x_t_cpu = x_t.cpu()
        v_target_cpu = v_target.cpu()
        t_cpu = t.cpu()

        # Save individual sample files
        for i in range(x_0.shape[0]):
            raw_id = idxs[i]
            sample_id = int(raw_id.item()) if hasattr(raw_id, 'item') else int(raw_id)
            distorted_file = f"{sample_id:06d}_distorted_latent.pt"
            velocity_file = f"{sample_id:06d}_target_velocity.pt"

            torch.save(x_t_cpu[i], out_dir / distorted_file)
            torch.save(v_target_cpu[i], out_dir / velocity_file)

            manifest_entries.append({
                "id": sample_id,
                "clean_latent_path": f"{sample_id:06d}_latent.pt",
                "text_emb_path": f"{sample_id:06d}_text.pt",
                "distorted_latent_path": distorted_file,
                "target_velocity_path": velocity_file,
                "timestep": round(t_cpu[i].item(), 6),
                "caption": captions[i]
            })

        processed_count += x_0.shape[0]

        # Clean up batch memory
        del x_0, x_t, v_target, x_1, t, x_t_cpu, v_target_cpu, t_cpu
        if processed_count % 512 == 0:
            torch.mps.empty_cache() if torch.backends.mps.is_available() else None

    # Write manifest file
    with open(manifest_path, "w", encoding="utf-8") as f:
        for entry in sorted(manifest_entries, key=lambda x: x["id"]):
            f.write(json.dumps(entry) + "\n")

    elapsed = time.time() - start_time
    print(f"  Saved {len(manifest_entries):,} samples in {elapsed:.2f}s to {out_dir.relative_to(Path.cwd())}")
    return len(manifest_entries)


def main():
    print("=" * 60)
    print("PHASE 2: EXECUTION ON BUCKET 256 ONLY")
    print("=" * 60)

    # Clear residual memory
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")

    # Path configuration
    base_dir = Path("/Users/abhinav/Desktop/diffusion model")
    src_bucket_dir = base_dir / "data" / "buckets" / "bucket_256"
    out_dir = base_dir / "data" / "phase2_flow_distortion" / "bucket_256"

    # Optimal research hyperparameters (MIT/Oxford Guide, Algorithm 3)
    config = FlowDistortionConfig(
        time_shift=1.0,           # Uniform schedule optimal for 256x256
        sigma_noise=1.0,          # Standard normal Gaussian prior
        t_eps=1e-5,               # Boundary safety margin
        time_distribution="uniform"
    )
    engine = FlowDistortionEngine(config)

    # Execute on Bucket 256 (train and val)
    total_train = process_split("train", src_bucket_dir, out_dir, engine, device)
    total_val = process_split("val", src_bucket_dir, out_dir, engine, device)

    # Clear memory after execution
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    print("\n" + "=" * 60)
    print(f"PHASE 2 COMPLETED SUCCESSFULLY FOR BUCKET 256!")
    print(f"Output Directory: {out_dir}")
    print(f"Total Files Saved: {total_train:,} train + {total_val:,} val = {total_train + total_val:,} samples")
    print("=" * 60)


if __name__ == "__main__":
    main()
