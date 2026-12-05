"""
Step 2: Flow Matching Forward Pass Distortion Engine

Responsible ONLY for the forward process:
1. Samples continuous corruption time t.
2. Blends clean latents x_0 with Gaussian noise x_1 along a straight path: x_t = (1 - t) * x_0 + t * x_1.
3. Computes the ground-truth target velocity vector: v_target = x_1 - x_0.
4. Computes the velocity matching loss between model prediction and target velocity.
"""

from dataclasses import dataclass
import torch
import torch.nn.functional as F


@dataclass
class FlowDistortionConfig:
    """Hyperparameters governing the forward corruption process."""
    time_shift: float = 1.0            # Resolution time shift (1.0 for 256x256, 3.0 for 512x512, 5.0 for 1024x1024)
    sigma_noise: float = 1.0           # Standard deviation of the Gaussian noise prior x_1
    t_eps: float = 1e-5                # Boundary clamp margin to prevent numerical instability at t=0 and t=1
    time_distribution: str = "uniform" # "uniform" or "logit-normal"


class FlowDistortionEngine:
    """
    Engine for Step 2: Forward Pass Distortion and Target Velocity Generation.
    """
    def __init__(self, config: FlowDistortionConfig = None):
        self.config = config or FlowDistortionConfig()

    def sample_time(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """
        Samples continuous corruption time t in the range [t_eps, 1 - t_eps].
        Applies time-shift formula for resolution scaling if configured.
        """
        if self.config.time_distribution == "logit-normal":
            # Bell-curve sampling centered at middle noise levels
            u = torch.randn((batch_size,), device=device)
            t = torch.sigmoid(u)
        else:
            # Uniform sampling: all noise levels have equal probability
            t = torch.rand((batch_size,), device=device)

        # Clamp between t_eps and (1 - t_eps) to prevent division by zero or NaN
        t = t * (1.0 - 2.0 * self.config.t_eps) + self.config.t_eps

        # Resolution time-shift: adjusts noise schedule for higher pixel counts
        if self.config.time_shift != 1.0:
            s = self.config.time_shift
            t = (s * t) / (1.0 + (s - 1.0) * t)

        return t

    def corrupt(self, x_0: torch.Tensor, x_1: torch.Tensor = None, t: torch.Tensor = None):
        """
        Distorts clean image latent x_0 into noisy latent x_t along a straight line.
        Formula:
            x_t = (1 - t) * x_0 + t * x_1
            v_target = x_1 - x_0

        Args:
            x_0: Clean image latent [B, C, H, W]
            x_1: Pure Gaussian noise [B, C, H, W] (sampled if None)
            t: Corruption time [B] (sampled if None)

        Returns:
            x_t: Distorted latent tensor at time t
            v_target: Ground-truth target velocity vector (x_1 - x_0)
            x_1: Noise tensor used
            t: Timestep tensor used
        """
        batch_size = x_0.shape[0]
        device = x_0.device

        # 1. Sample pure Gaussian noise matching clean latent shape and variance
        if x_1 is None:
            x_1 = torch.randn_like(x_0) * self.config.sigma_noise

        # 2. Sample corruption clock time t
        if t is None:
            t = self.sample_time(batch_size, device)

        # Reshape t to [B, 1, 1, 1] for broadcasting across channels, height, and width
        t_broadcast = t.view(batch_size, 1, 1, 1)

        # 3. Straight-line linear distortion: blend car with noise
        x_t = (1.0 - t_broadcast) * x_0 + t_broadcast * x_1

        # 4. Target velocity: constant direction vector from car to noise
        v_target = x_1 - x_0

        return x_t, v_target, x_1, t

    def compute_loss(self, v_pred: torch.Tensor, v_target: torch.Tensor) -> torch.Tensor:
        """
        Calculates Mean Squared Error (MSE) between predicted velocity and target velocity.
        """
        return F.mse_loss(v_pred, v_target)
