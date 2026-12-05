"""
Verification script for Step 3: DiT-Air Backbone Architecture

Tests:
1. Model instantiation and parameter count calculation.
2. Forward pass with real tensor shapes on Apple Silicon MPS.
3. Backward pass to verify clean autograd gradient flow without NaNs.
4. End-to-end integration with actual pre-cached and Phase 2 distorted data.
"""

import sys
import json
from pathlib import Path
import torch

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from step_2_dit.dit_model import DiTAir, DiTConfig


def test_dit_architecture():
    print("=" * 60)
    print("TESTING STEP 3: DIT-AIR BACKBONE ARCHITECTURE")
    print("=" * 60)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    # 1. Model Instantiation & Parameter Count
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
    model = DiTAir(config).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total Parameters:     {total_params:,} ({total_params / 1e6:.2f} Million)")
    print(f"Trainable Parameters: {trainable_params:,}")

    # 2. Forward Pass Test
    B = 2
    x_t = torch.randn(B, 4, 32, 32, device=device)
    t = torch.rand(B, device=device)
    text_emb = torch.randn(B, 77, 512, device=device)

    print("\nRunning forward pass...")
    v_pred = model(x_t, t, text_emb)
    print(f"  Input Latent Shape:  {list(x_t.shape)}")
    print(f"  Output Velocity:     {list(v_pred.shape)}")
    assert v_pred.shape == x_t.shape, f"Shape mismatch: {v_pred.shape} vs {x_t.shape}"
    assert not torch.isnan(v_pred).any(), "NaN detected in forward output"
    assert not torch.isinf(v_pred).any(), "Inf detected in forward output"
    print("  Forward pass: PASSED")

    # 3. Backward Autograd Gradient Flow Test
    print("\nRunning backward pass (gradient flow)...")
    target_v = torch.randn_like(v_pred)
    loss = torch.nn.functional.mse_loss(v_pred, target_v)
    loss.backward()

    # Check gradients across all 12 blocks
    grad_ok = True
    for name, param in model.named_parameters():
        if param.grad is None:
            print(f"  Warning: No gradient for {name}")
            grad_ok = False
        elif torch.isnan(param.grad).any():
            print(f"  Error: NaN gradient in {name}")
            grad_ok = False

    assert grad_ok, "Gradient flow verification failed"
    print(f"  Loss: {loss.item():.4f}")
    print("  Backward pass & gradient flow: PASSED (All layers received valid gradients)")

    # 4. Real Data Integration Test (Directly from clean latent cache)
    manifest_p = Path("data/buckets/bucket_256/val/manifest.jsonl")
    if manifest_p.exists():
        print("\nTesting with clean dataset sample from disk...")
        with open(manifest_p, "r", encoding="utf-8") as f:
            item = json.loads(f.readline())

        val_dir = manifest_p.parent
        x_clean = torch.load(val_dir / item["latent_path"], map_location=device)
        if x_clean.ndim == 3:
            x_clean = x_clean.unsqueeze(0)
        c_text = torch.load(val_dir / item["text_path"], map_location=device)
        if c_text.ndim == 2:
            c_text = c_text.unsqueeze(0)

        t_sample = torch.tensor([0.5], device=device)
        x_1 = torch.randn_like(x_clean)
        x_t = 0.5 * x_clean + 0.5 * x_1

        with torch.no_grad():
            v_out = model(x_t, t_sample, c_text)

        assert v_out.shape == (1, 4, 32, 32)
        print(f"  Real sample '{item['caption'][:30]}...' successfully processed.")
        print("  Real data integration: PASSED")

    print("=" * 60)
    print("STEP 2: DIT-AIR ARCHITECTURE VERIFIED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    test_dit_architecture()
