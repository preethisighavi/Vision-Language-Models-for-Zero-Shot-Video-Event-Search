"""
Phase 3: Diffusion Transformer (DiT-Air) Backbone Architecture

Single-stream unified Vision Transformer designed for Flow Matching generative modeling.
Concatenates 77 CLIP text tokens with 256 image patch tokens into a unified 333-token sequence.
Features:
- 2D Rotary Position Embeddings (2D RoPE) for rigid automotive spatial geometry
- QK-Norm (RMSNorm on Query and Key) for numerical stability
- AdaLN-Zero (Adaptive Layer Normalization) for timestep conditioning
- Zero Dropout (research-proven for continuous velocity vector field regression)
"""

from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DiTConfig:
    """Hyperparameters for DiT-Air architecture (Tier Small, ~45M-88M parameters)."""
    latent_size: int = 32         # Spatial size of VAE latent (32 for 256x256 bucket)
    in_channels: int = 4          # VAE latent channels
    patch_size: int = 2           # 2x2 spatial patch -> 16x16 = 256 visual tokens
    hidden_size: int = 384        # Vector dimension of each token (d_model)
    depth: int = 12               # Number of stacked transformer blocks
    num_heads: int = 6            # 6 heads of dimension 64 (6 * 64 = 384)
    mlp_ratio: float = 4.0        # Expansion factor in dense MLP (384 -> 1536 -> 384)
    text_dim: int = 512           # Input dimension from CLIP text encoder
    max_text_len: int = 77        # Context token length from CLIP
    dropout: float = 0.0          # Strictly 0.0 as established in diffusion research


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization used for QK-Norm inside attention."""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * norm * self.scale


class SinusoidalTimestepEmbedding(nn.Module):
    """Converts continuous time t in [0, 1] into frequency waves + 2-layer MLP."""
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim)
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # Generate half-dimension frequencies
        half_dim = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half_dim, dtype=torch.float32, device=t.device) / half_dim)
        args = t[:, None] * freqs[None, :] * 1000.0
        embedding = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(embedding)


def apply_2d_rope(q: torch.Tensor, k: torch.Tensor, grid_size: int, text_len: int):
    """
    Applies 2D Rotary Position Embeddings (2D RoPE) to the image patch tokens.
    Leaves text tokens unaffected to preserve text-image relative invariant.
    """
    B, num_heads, seq_len, head_dim = q.shape
    device = q.device

    # Separate text tokens and image tokens
    q_text, q_img = q[:, :, :text_len], q[:, :, text_len:]
    k_text, k_img = k[:, :, :text_len], k[:, :, text_len:]

    # Create 2D coordinate grid (x, y) for the 16x16 image patches
    y = torch.arange(grid_size, device=device).unsqueeze(1).repeat(1, grid_size).flatten()
    x = torch.arange(grid_size, device=device).unsqueeze(0).repeat(grid_size, 1).flatten()

    half_head = head_dim // 2
    dim_half_quarter = half_head // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(dim_half_quarter, device=device) / dim_half_quarter)

    # Compute rotation angles for x and y coordinates
    theta_x = x[:, None] * freqs[None, :]  # [256, head_dim // 4]
    theta_y = y[:, None] * freqs[None, :]  # [256, head_dim // 4]
    theta_2d = torch.cat([theta_x, theta_y], dim=-1)  # [256, head_dim // 2]

    cos = torch.cos(theta_2d)[None, None, :, :]  # [1, 1, 256, head_dim // 2]
    sin = torch.sin(theta_2d)[None, None, :, :]

    def rotate_half(tensor):
        # Rotate first half with cos/sin
        t1, t2 = tensor[..., :half_head], tensor[..., half_head:]
        r1 = t1[..., :t1.shape[-1]//2]
        r2 = t1[..., t1.shape[-1]//2:]
        t1_rot = torch.cat([-r2, r1], dim=-1)
        return torch.cat([t1 * cos + t1_rot * sin, t2], dim=-1)

    q_img_rot = rotate_half(q_img)
    k_img_rot = rotate_half(k_img)

    q_out = torch.cat([q_text, q_img_rot], dim=2)
    k_out = torch.cat([k_text, k_img_rot], dim=2)
    return q_out, k_out


class SingleStreamJointAttention(nn.Module):
    """
    Unified multi-head attention processing text tokens and image tokens simultaneously.
    Includes QK-Norm and 2D RoPE.
    """
    def __init__(self, dim: int, num_heads: int, grid_size: int, text_len: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.grid_size = grid_size
        self.text_len = text_len

        # Combined QKV linear projection (replaces separate self- and cross-attention)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, seq_len, dim = x.shape
        qkv = self.qkv(x).reshape(B, seq_len, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Apply QK-Norm to prevent attention score blow-up
        q = self.q_norm(q)
        k = self.k_norm(k)

        # Apply 2D RoPE on spatial patch tokens
        q, k = apply_2d_rope(q, k, self.grid_size, self.text_len)

        # Hardware-accelerated scaled dot-product attention
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.permute(0, 2, 1, 3).reshape(B, seq_len, dim)
        return self.out_proj(out)


class DiTAirBlock(nn.Module):
    """
    A single Transformer Block featuring:
    1. AdaLN-Zero time-step modulation
    2. Single-stream joint attention with 2D RoPE
    3. Feed-Forward Network (MLP) with 4x expansion and GELU
    4. Residual connections
    """
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float, grid_size: int, text_len: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = SingleStreamJointAttention(dim, num_heads, grid_size, text_len)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden, dim)
        )

        # AdaLN modulation: predicts 6 parameters (scale1, shift1, gate1, scale2, shift2, gate2)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 6 * dim)
        )
        # Initialize gate weights to zero so initial forward pass acts as an identity function
        nn.init.zeros_(self.adaLN_modulation[1].weight)
        nn.init.zeros_(self.adaLN_modulation[1].bias)

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        # Predict 6 modulation parameters from time vector
        mod = self.adaLN_modulation(time_emb).chunk(6, dim=-1)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod

        # 1. Modulated Attention + Residual connection
        x_norm1 = self.norm1(x) * (1.0 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
        x = x + gate_msa.unsqueeze(1) * self.attn(x_norm1)

        # 2. Modulated MLP + Residual connection
        x_norm2 = self.norm2(x) * (1.0 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(x_norm2)

        return x


class DiTAir(nn.Module):
    """
    Complete Diffusion Transformer Backbone (DiT-Air).
    Maps (noisy_latent, timestep, text_embedding) -> predicted_velocity.
    """
    def __init__(self, config: DiTConfig = None):
        super().__init__()
        self.config = config or DiTConfig()
        c = self.config

        self.grid_size = c.latent_size // c.patch_size  # 32 // 2 = 16
        self.num_patches = self.grid_size ** 2          # 16 * 16 = 256
        self.patch_dim = c.in_channels * (c.patch_size ** 2)  # 4 * 4 = 16

        # Input projections
        self.patch_embed = nn.Linear(self.patch_dim, c.hidden_size)
        self.text_proj = nn.Linear(c.text_dim, c.hidden_size)
        self.time_embed = SinusoidalTimestepEmbedding(c.hidden_size)

        # Stack of 12 Transformer Blocks
        self.blocks = nn.ModuleList([
            DiTAirBlock(
                dim=c.hidden_size,
                num_heads=c.num_heads,
                mlp_ratio=c.mlp_ratio,
                grid_size=self.grid_size,
                text_len=c.max_text_len
            )
            for _ in range(c.depth)
        ])

        # Output unpatchification layers
        self.final_norm = nn.LayerNorm(c.hidden_size, elementwise_affine=False, eps=1e-6)
        self.final_linear = nn.Linear(c.hidden_size, self.patch_dim)
        self.final_adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(c.hidden_size, 2 * c.hidden_size)
        )
        # Initialize final projection with zeros
        nn.init.zeros_(self.final_linear.weight)
        nn.init.zeros_(self.final_linear.bias)
        nn.init.zeros_(self.final_adaLN[1].weight)
        nn.init.zeros_(self.final_adaLN[1].bias)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_t: Noisy latent tensor [B, 4, 32, 32]
            t: Timestep tensor [B]
            text_emb: Text embedding tensor [B, 77, 512]
        Returns:
            v_pred: Predicted velocity field [B, 4, 32, 32]
        """
        B, C, H, W = x_t.shape
        p = self.config.patch_size

        # 1. Patchify image: [B, 4, 32, 32] -> [B, 256, 16] -> [B, 256, 384]
        x_patches = x_t.reshape(B, C, self.grid_size, p, self.grid_size, p)
        x_patches = x_patches.permute(0, 2, 4, 1, 3, 5).reshape(B, self.num_patches, self.patch_dim)
        x_tokens = self.patch_embed(x_patches)

        # 2. Project text prompt: [B, 77, 512] -> [B, 77, 384]
        c_tokens = self.text_proj(text_emb)

        # 3. Concatenate tokens: [B, 77 + 256, 384] = [B, 333, 384]
        tokens = torch.cat([c_tokens, x_tokens], dim=1)

        # 4. Compute time conditioning vector: [B, 384]
        time_vec = self.time_embed(t)

        # 5. Pass through 12 Transformer Blocks
        for block in self.blocks:
            tokens = block(tokens, time_vec)

        # 6. Unpatchify: Discard text tokens, extract 256 visual tokens
        img_tokens = tokens[:, self.config.max_text_len:]

        # Final AdaLN modulation
        scale, shift = self.final_adaLN(time_vec).chunk(2, dim=-1)
        img_tokens = self.final_norm(img_tokens) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        out_patches = self.final_linear(img_tokens)  # [B, 256, 16]

        # Reshape patches back into spatial image: [B, 4, 32, 32]
        v_pred = out_patches.reshape(B, self.grid_size, self.grid_size, C, p, p)
        v_pred = v_pred.permute(0, 3, 1, 4, 2, 5).reshape(B, C, H, W)

        return v_pred
