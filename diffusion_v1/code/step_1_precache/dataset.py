import json
from pathlib import Path
import torch
from torch.utils.data import Dataset

class CachedLatentDataset(Dataset):
    """
    Dataset loader for pre-cached image latents and text embeddings.
    Reads pre-computed .pt tensors from disk to avoid running VAE and text encoders during training.
    """
    def __init__(self, bucket_dir: Path, split: str = "train"):
        """
        Loads the manifest file for the specified split ('train' or 'val').
        """
        self.split_dir = Path(bucket_dir) / split
        self.manifest_path = self.split_dir / "manifest.jsonl"

        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifest file not found: {self.manifest_path}")

        with open(self.manifest_path, "r", encoding="utf-8") as f:
            self.items = [json.loads(line) for line in f if line.strip()]

    def __len__(self):
        """Returns the total number of cached samples."""
        return len(self.items)

    def __getitem__(self, idx):
        """
        Loads and returns the pre-cached tensors for a single sample.
        - latent: compressed image tensor of shape [4, H/8, W/8]
        - text_emb: CLIP text embedding tensor of shape [77, 512]
        """
        item = self.items[idx]

        # Load pre-cached tensors directly into CPU memory
        latent = torch.load(self.split_dir / item["latent_path"], map_location="cpu")
        text_emb = torch.load(self.split_dir / item["text_path"], map_location="cpu")

        return {
            "latent": latent,
            "text_emb": text_emb,
            "caption": item["caption"],
            "id": item["id"]
        }
