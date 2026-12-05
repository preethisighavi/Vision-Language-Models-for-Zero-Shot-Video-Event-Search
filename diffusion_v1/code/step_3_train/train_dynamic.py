"""
Dynamic Flow Matching Training Engine with Automated Early Stopping.

Directly follows:
1. MIT / Oxford Practical Guide to Flow Matching (arXiv:2506.02070):
   - On-the-fly continuous optimal transport flow: x_t = (1 - t) * x_0 + t * x_1, v_t = x_1 - x_0.
   - Continuous velocity vector field regression via Mean Squared Error (MSE Loss).
2. Apple DiT-Air (arXiv:2503.10618):
   - Single-Stream Joint Attention, 2D RoPE, RMSNorm QK-Norm, AdaLN-Zero.
3. Diffusion Training Practical Recipe (arXiv:2512.01252):
   - AdamW with weight decay.
   - 10% Classifier-Free Guidance (CFG) text dropout using learned null embedding.
   - Exponential Moving Average (EMA) shadow weights (decay = 0.9999).
4. Automated Early Stopping:
   - Tracks held-out validation loss every `val_every` steps (default: 500).
   - If validation loss does not improve for `early_stopping_patience` checks,
     training terminates cleanly and saves `model_early_stopped.pt` alongside `model_best.pt`.
"""

import sys
import math
import copy
import json
import time
import argparse
from pathlib import Path
from typing import Dict, Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from step_2_dit.dit_model import DiTAir, DiTConfig


# ==============================================================================
# 1. Canonical Dynamic Flow Matching Dataset
# ==============================================================================

class DynamicFlowDataset(Dataset):
    """
    True Continuous Flow Matching Dataset.
    Loads clean pre-cached latents x_0 and text embeddings c from disk,
    and dynamically samples fresh continuous timesteps t and Gaussian noise x_1 on the fly.
    """
    def __init__(
        self,
        bucket_dir: str,
        split: str = "train",
        sigma: float = 1.0,
        t_eps: float = 1e-5,
        is_val: bool = False
    ):
        super().__init__()
        self.split_dir = Path(bucket_dir) / split
        self.manifest_path = self.split_dir / "manifest.jsonl"
        self.sigma = sigma
        self.t_eps = t_eps
        self.is_val = is_val

        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {self.manifest_path}")

        with open(self.manifest_path, "r", encoding="utf-8") as f:
            self.samples = [json.loads(line) for line in f if line.strip()]

        print(f"Loaded {len(self.samples)} {split} samples from {self.manifest_path}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.samples[idx]

        # 1. Load clean latent x_0: [4, H/8, W/8]
        latent_p = self.split_dir / item["latent_path"]
        x_0 = torch.load(latent_p, map_location="cpu")
        if x_0.ndim == 4 and x_0.shape[0] == 1:
            x_0 = x_0.squeeze(0)

        # 2. Load text embedding c: [77, 512]
        text_p = self.split_dir / item["text_path"]
        text_emb = torch.load(text_p, map_location="cpu")
        if text_emb.ndim == 3 and text_emb.shape[0] == 1:
            text_emb = text_emb.squeeze(0)

        # 3. Dynamic Flow Matching noise and time generation
        # Validation uses deterministic seed per sample index for reproducible benchmarking
        if self.is_val:
            generator = torch.Generator().manual_seed(42 + idx)
            t = float(torch.empty(1).uniform_(self.t_eps, 1.0 - self.t_eps, generator=generator).item())
            x_1 = torch.randn(x_0.shape, generator=generator) * self.sigma
        else:
            t = float(torch.empty(1).uniform_(self.t_eps, 1.0 - self.t_eps).item())
            x_1 = torch.randn_like(x_0) * self.sigma

        # Straight-line trajectory: x_t = (1 - t) * x_0 + t * x_1
        x_t = (1.0 - t) * x_0 + t * x_1

        # Constant velocity vector: v_t = x_1 - x_0
        v_t = x_1 - x_0

        return {
            "x_t": x_t.float(),
            "v_t": v_t.float(),
            "text_emb": text_emb.float(),
            "timestep": torch.tensor(t, dtype=torch.float32)
        }


# ==============================================================================
# 2. Exponential Moving Average (EMA) Tracker
# ==============================================================================

class EMAModel:
    """
    Maintains an Exponential Moving Average (EMA) shadow copy of model weights in CPU memory.
    Standard in diffusion models (decay = 0.9999).
    """
    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.decay = decay
        self.shadow = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone().detach().cpu()

    @torch.no_grad()
    def update(self, model: nn.Module):
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                device_val = param.data.detach().cpu()
                self.shadow[name].mul_(self.decay).add_(device_val, alpha=(1.0 - self.decay))

    def copy_to(self, model: nn.Module):
        """Copies shadow weights into the model for validation or inference."""
        for name, param in model.named_parameters():
            if name in self.shadow:
                param.data.copy_(self.shadow[name].to(param.device))

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v.cpu().clone() for k, v in self.shadow.items()}

    def load_state_dict(self, state_dict: Dict[str, torch.Tensor]):
        self.shadow = {k: v.detach().cpu().clone() for k, v in state_dict.items()}


# ==============================================================================
# 3. Learning Rate Scheduler Options
# ==============================================================================

def get_scheduler(
    optimizer: torch.optim.Optimizer,
    mode: str,
    num_warmup_steps: int,
    num_training_steps: int,
    min_lr_ratio: float = 0.05
):
    """
    Constructs the learning rate scheduler:
    - 'cosine': Linear warmup followed by cosine annealing decay.
    - 'constant': Constant fine-tuning learning rate (ideal for dynamic early stopping).
    - 'cosine_floor': Cosine decay that plateaus at min_lr_ratio (keeps a steady fine-tuning floor).
    """
    if mode == "constant":
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    elif mode == "cosine_floor":
        def lr_lambda(current_step: int):
            if current_step < num_warmup_steps:
                return float(current_step) / float(max(1, num_warmup_steps))
            progress = float(current_step - num_warmup_steps) / float(
                max(1, num_training_steps - num_warmup_steps)
            )
            progress = min(1.0, progress)
            cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            return max(min_lr_ratio, min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay)
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    else:  # 'cosine'
        def lr_lambda(current_step: int):
            if current_step < num_warmup_steps:
                return float(current_step) / float(max(1, num_warmup_steps))
            progress = float(current_step - num_warmup_steps) / float(
                max(1, num_training_steps - num_warmup_steps)
            )
            progress = min(1.0, progress)
            cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ==============================================================================
# 4. Training Engine with Dynamic Early Stopping
# ==============================================================================

class Trainer:
    """
    Canonical Flow Matching Training Engine on Apple Silicon MPS
    with automated Early Stopping based on validation loss trajectory.
    """
    def __init__(self, config: Dict[str, Any]):
        self.cfg = config

        # Select compute device
        if torch.backends.mps.is_available() and not self.cfg.get("force_cpu", False):
            self.device = torch.device("mps")
            print("Compute Device: Apple Silicon Metal Performance Shaders (MPS)")
        elif torch.cuda.is_available() and not self.cfg.get("force_cpu", False):
            self.device = torch.device("cuda")
            print("Compute Device: NVIDIA CUDA GPU")
        else:
            self.device = torch.device("cpu")
            print("Compute Device: CPU")

        # Initialize directories
        self.checkpoint_dir = Path(self.cfg.get("checkpoint_dir", "checkpoints"))
        self.log_dir = Path(self.cfg.get("log_dir", "logs"))
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Initialize DiT-Air model
        print("\nInitializing DiT-Air Backbone Architecture...")
        model_config = DiTConfig(
            latent_size=self.cfg.get("latent_size", 32),
            in_channels=4,
            patch_size=self.cfg.get("patch_size", 2),
            hidden_size=self.cfg.get("hidden_size", 384),
            depth=self.cfg.get("depth", 12),
            num_heads=self.cfg.get("num_heads", 6),
            mlp_ratio=self.cfg.get("mlp_ratio", 4.0),
            text_dim=512,
            max_text_len=77,
            dropout=0.0  # Strictly 0.0 per Diffusion Practical Recipe (arXiv:2512.01252)
        )
        self.model = DiTAir(model_config).to(self.device)
        total_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"Total Trainable Parameters: {total_params:,} ({total_params/1e6:.2f} Million)")

        # Classifier-Free Guidance: Learned Null Embedding for 10% prompt drop
        self.null_text_emb = nn.Parameter(torch.randn(77, 512, device=self.device) * 0.02)

        # Initialize EMA shadow model
        self.ema = EMAModel(self.model, decay=self.cfg.get("ema_decay", 0.9999))

        # Setup Optimizer: AdamW
        all_params = list(self.model.parameters()) + [self.null_text_emb]
        self.optimizer = torch.optim.AdamW(
            all_params,
            lr=self.cfg.get("learning_rate", 1e-4),
            betas=(self.cfg.get("beta1", 0.9), self.cfg.get("beta2", 0.999)),
            weight_decay=self.cfg.get("weight_decay", 1e-2),
            eps=1e-8
        )

        # Build DataLoaders
        self.train_loader, self.val_loader = self._build_dataloaders()

        # Calculate steps per epoch and total optimization steps
        accum_steps = self.cfg.get("grad_accum_steps", 2)
        steps_per_epoch = len(self.train_loader) // accum_steps
        self.total_steps = self.cfg.get("epochs", 1000) * steps_per_epoch
        print(f"Dataset Size: {len(self.train_loader.dataset)} training samples")
        print(f"Micro-Batch: {self.cfg.get('micro_batch_size', 32)}, Accumulation: {accum_steps}")
        print(f"Effective Batch Size: {self.cfg.get('micro_batch_size', 32) * accum_steps}")
        print(f"Steps per Epoch: {steps_per_epoch}")

        # Early Stopping Configuration
        self.early_stopping_patience = self.cfg.get("early_stopping_patience", 5)
        self.patience_counter = 0
        self.early_stopped = False
        print(f"Early Stopping Patience: {self.early_stopping_patience} checks "
              f"({self.early_stopping_patience * self.cfg.get('val_every', 500)} steps without improvement)")

        # Setup Learning Rate Scheduler
        lr_mode = self.cfg.get("lr_mode", "constant")
        self.scheduler = get_scheduler(
            self.optimizer,
            mode=lr_mode,
            num_warmup_steps=self.cfg.get("warmup_steps", 500),
            num_training_steps=self.total_steps,
            min_lr_ratio=self.cfg.get("min_lr_ratio", 0.10)
        )
        print(f"Learning Rate Mode: {lr_mode} (Base LR: {self.cfg.get('learning_rate', 1e-4)})")

        self.global_step = 0
        self.start_epoch = 0
        self.best_val_loss = float("inf")
        self.running_loss = 0.0
        self.log_steps_count = 0
        self.log_start_time = time.time()

        # Resume from checkpoint if requested
        if self.cfg.get("resume", None):
            self._load_checkpoint(self.cfg["resume"])

    def _build_dataloaders(self):
        bucket_dir = self.cfg.get("bucket_dir", "data/buckets/bucket_256")
        train_dataset = DynamicFlowDataset(
            bucket_dir=bucket_dir,
            split="train",
            is_val=False
        )
        val_dataset = DynamicFlowDataset(
            bucket_dir=bucket_dir,
            split="val",
            is_val=True
        )

        # Ensure training samples count is an exact multiple of effective batch size
        effective_batch = self.cfg.get("micro_batch_size", 32) * self.cfg.get("grad_accum_steps", 2)
        n_samples = (len(train_dataset.samples) // effective_batch) * effective_batch
        if n_samples < len(train_dataset.samples):
            train_dataset.samples = train_dataset.samples[:n_samples]

        n_workers = self.cfg.get("num_workers", 6)
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.cfg.get("micro_batch_size", 32),
            shuffle=True,
            num_workers=n_workers,
            drop_last=True,
            pin_memory=False,
            persistent_workers=(n_workers > 0)
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.cfg.get("micro_batch_size", 32),
            shuffle=False,
            num_workers=n_workers,
            drop_last=False,
            pin_memory=False,
            persistent_workers=(n_workers > 0)
        )
        return train_loader, val_loader

    def _apply_cfg_dropout(self, text_emb: torch.Tensor) -> torch.Tensor:
        """Classifier-Free Guidance Token Dropout (10% standard)."""
        p_drop = self.cfg.get("cfg_dropout_prob", 0.10)
        if p_drop <= 0.0 or not self.model.training:
            return text_emb

        B = text_emb.shape[0]
        mask = torch.rand(B, 1, 1, device=self.device) < p_drop
        null_expanded = self.null_text_emb.unsqueeze(0).expand(B, -1, -1)
        return torch.where(mask, null_expanded, text_emb)

    def train_epoch(self, epoch: int):
        self.model.train()
        accum_steps = self.cfg.get("grad_accum_steps", 2)
        self.optimizer.zero_grad()

        for micro_idx, batch in enumerate(self.train_loader):
            if self.early_stopped:
                break

            x_t = batch["x_t"].to(self.device)              # [B, 4, 32, 32]
            v_t = batch["v_t"].to(self.device)              # [B, 4, 32, 32]
            text_emb = batch["text_emb"].to(self.device)    # [B, 77, 512]
            timestep = batch["timestep"].float().to(self.device)    # [B]

            # Apply 10% CFG conditioning dropout
            text_conditioned = self._apply_cfg_dropout(text_emb)

            # Forward pass: predict velocity vector
            v_pred = self.model(x_t, timestep, text_conditioned)

            # Mean Squared Error Flow Matching Loss
            loss = F.mse_loss(v_pred, v_t)

            # Scale loss for gradient accumulation
            loss_accum = loss / accum_steps
            loss_accum.backward()

            self.running_loss += loss.item()

            # Optimizer step after accumulating batches
            if (micro_idx + 1) % accum_steps == 0:
                nn.utils.clip_grad_norm_(
                    list(self.model.parameters()) + [self.null_text_emb],
                    self.cfg.get("grad_clip_norm", 1.0)
                )

                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()

                # Update EMA shadow weights
                self.ema.update(self.model)

                self.global_step += 1
                self.log_steps_count += 1

                # Logging
                if self.global_step % self.cfg.get("log_every", 20) == 0:
                    avg_train_loss = self.running_loss / max(1, self.log_steps_count * accum_steps)
                    current_lr = self.scheduler.get_last_lr()[0]
                    elapsed = time.time() - self.log_start_time
                    samples_processed = self.log_steps_count * accum_steps * self.cfg.get("micro_batch_size", 32)
                    samples_per_sec = samples_processed / max(elapsed, 1e-4)

                    print(
                        f"Step {self.global_step:6d} | Epoch {epoch:3d} | "
                        f"Loss: {avg_train_loss:.4f} | LR: {current_lr:.6f} | "
                        f"Speed: {samples_per_sec:.1f} samp/s | "
                        f"Patience: {self.patience_counter}/{self.early_stopping_patience}"
                    )
                    sys.stdout.flush()
                    self.running_loss = 0.0
                    self.log_steps_count = 0
                    self.log_start_time = time.time()

                # Periodic MPS Memory Cleanup
                if self.device.type == "mps" and self.global_step % 200 == 0:
                    torch.mps.empty_cache()

                # Periodic Validation & Early Stopping Check
                if self.global_step % self.cfg.get("val_every", 500) == 0:
                    val_loss = self.validate()
                    self._save_checkpoint("latest", val_loss, epoch)

                    if val_loss < self.best_val_loss:
                        improvement = self.best_val_loss - val_loss
                        print(f"  >>> Improvement Detected! Val Loss decreased from {self.best_val_loss:.4f} to {val_loss:.4f} (-{improvement:.4f})")
                        self.best_val_loss = val_loss
                        self.patience_counter = 0
                        self._save_checkpoint("best", val_loss, epoch)
                        print(f"  >>> Saved New Best Checkpoint to checkpoints/model_best.pt")
                    else:
                        if self.early_stopping_patience > 0:
                            self.patience_counter += 1
                            increase = val_loss - self.best_val_loss
                            print(f"  [Early Stopping Tracker] Val Loss increased by +{increase:.4f} over best ({self.best_val_loss:.4f}). "
                                  f"Patience: {self.patience_counter}/{self.early_stopping_patience}")

                            if self.patience_counter >= self.early_stopping_patience:
                                print("\n" + "=" * 65)
                                print("[EARLY STOPPING TRIGGERED]")
                                print(f"Validation loss has increased / failed to improve for {self.patience_counter} consecutive evaluations.")
                                print(f"Best Validation Loss achieved: {self.best_val_loss:.4f}")
                                print("Terminating training loop to prevent overfitting.")
                                print("=" * 65)
                                self.early_stopped = True
                                self._save_checkpoint("early_stopped", val_loss, epoch)
                                sys.stdout.flush()
                                break

                    sys.stdout.flush()
                    self.model.train()

    @torch.no_grad()
    def validate(self) -> float:
        """Evaluates flow matching MSE on the held-out validation set."""
        print("\n--- Running Validation on Held-Out Samples ---")
        self.model.eval()
        total_val_loss = 0.0
        val_samples = 0

        for batch in self.val_loader:
            x_t = batch["x_t"].to(self.device)
            v_t = batch["v_t"].to(self.device)
            text_emb = batch["text_emb"].to(self.device)
            timestep = batch["timestep"].float().to(self.device)

            v_pred = self.model(x_t, timestep, text_emb)
            loss = F.mse_loss(v_pred, v_t, reduction="sum")

            total_val_loss += loss.item()
            val_samples += x_t.shape[0] * x_t.shape[1] * x_t.shape[2] * x_t.shape[3]

        mean_val_loss = total_val_loss / max(1, val_samples)
        print(f"Validation Flow Matching MSE Loss: {mean_val_loss:.4f}")
        sys.stdout.flush()
        return mean_val_loss

    def train(self):
        print("\n" + "=" * 65)
        print("STARTING DIT-AIR DYNAMIC EARLY-STOPPING FLOW MATCHING TRAINING")
        print("=" * 65)
        total_epochs = self.cfg.get("epochs", 1000)

        for epoch in range(self.start_epoch, total_epochs):
            self.train_epoch(epoch)
            if self.early_stopped:
                print(f"[Training Halter] Early stopping exited cleanly at Epoch {epoch}, Global Step {self.global_step}.")
                break

        final_val_loss = self.validate()
        self._save_checkpoint("final", final_val_loss, self.start_epoch + 1)
        print("\n" + "=" * 65)
        print("TRAINING SESSION TERMINATED!")
        print(f"Best Validation Loss: {self.best_val_loss:.4f}")
        print("Checkpoints saved in: " + str(self.checkpoint_dir))
        print("=" * 65)

    def _save_checkpoint(self, tag: str, val_loss: float, epoch: int):
        save_path = self.checkpoint_dir / f"model_{tag}.pt"
        checkpoint_data = {
            "epoch": epoch,
            "global_step": self.global_step,
            "model_state_dict": self.model.state_dict(),
            "null_text_emb": self.null_text_emb.data.cpu(),
            "ema_state_dict": self.ema.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "val_loss": val_loss,
            "best_val_loss": self.best_val_loss,
            "config": self.cfg
        }
        torch.save(checkpoint_data, save_path)

    def _load_checkpoint(self, path_str: str):
        path = Path(path_str)
        if not path.exists():
            print(f"Warning: Checkpoint path {path} does not exist. Starting fresh.")
            return

        print(f"Resuming training from checkpoint: {path}")
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.null_text_emb.data.copy_(checkpoint["null_text_emb"].to(self.device))
        self.ema.load_state_dict(checkpoint["ema_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        # If resuming with fresh learning rate, do not overwrite optimizer lr if user specified a fine-tuning rate
        user_lr = self.cfg.get("learning_rate", None)
        if user_lr:
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = user_lr

        if self.cfg.get("resume_scheduler", False) and "scheduler_state_dict" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        self.global_step = checkpoint.get("global_step", 0)
        self.start_epoch = checkpoint.get("epoch", 0)
        self.best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        print(f"Resumed at Epoch {self.start_epoch}, Global Step {self.global_step}, Best Val Loss {self.best_val_loss:.4f}")


# ==============================================================================
# 5. CLI Execution Interface
# ==============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Dynamic Early Stopping Flow Matching Training on Apple Silicon MPS")
    parser.add_argument("--bucket_dir", type=str, default="data/buckets/bucket_256", help="Path to clean pre-cached latents directory")
    parser.add_argument("--epochs", type=int, default=1000, help="Maximum number of training epochs ceiling (default: 1000)")
    parser.add_argument("--early_stopping_patience", type=int, default=5, help="Stop after N validation checks without improvement (default: 5)")
    parser.add_argument("--lr_mode", type=str, default="constant", choices=["constant", "cosine", "cosine_floor"], help="Learning rate schedule mode (default: constant for fine-tuning)")
    parser.add_argument("--micro_batch_size", type=int, default=32, help="Physical slice per forward pass on MPS (default: 32)")
    parser.add_argument("--grad_accum_steps", type=int, default=2, help="Gradient accumulation steps (default: 2 -> effective batch 64)")
    parser.add_argument("--learning_rate", type=float, default=2e-5, help="Learning rate (default: 2e-5 for dynamic fine-tuning)")
    parser.add_argument("--weight_decay", type=float, default=1e-2, help="AdamW weight decay (default: 1e-2)")
    parser.add_argument("--warmup_steps", type=int, default=100, help="Linear warmup steps (default: 100)")
    parser.add_argument("--val_every", type=int, default=500, help="Validation interval in optimization steps (default: 500)")
    parser.add_argument("--log_every", type=int, default=20, help="Logging interval in optimization steps (default: 20)")
    parser.add_argument("--cfg_dropout_prob", type=float, default=0.10, help="Classifier-Free Guidance text drop probability (default: 0.10)")
    parser.add_argument("--ema_decay", type=float, default=0.9999, help="Exponential Moving Average decay (default: 0.9999)")
    parser.add_argument("--grad_clip_norm", type=float, default=1.0, help="Maximum gradient norm (default: 1.0)")
    parser.add_argument("--num_workers", type=int, default=8, help="CPU DataLoader prefetch workers (default: 8)")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints", help="Directory to save checkpoints")
    parser.add_argument("--log_dir", type=str, default="logs", help="Directory to save logs")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume training from")
    parser.add_argument("--resume_scheduler", action="store_true", help="Whether to restore scheduler state when resuming")
    parser.add_argument("--force_cpu", action="store_true", help="Force CPU compute instead of MPS")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    config = vars(args)
    trainer = Trainer(config)
    trainer.train()
