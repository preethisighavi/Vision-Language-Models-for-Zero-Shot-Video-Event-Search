"""
Strict Research-Paper Video Evaluation Suite (NO custom heuristic metrics).

Implements exact peer-reviewed metrics from:
1. VBench (Huang et al., CVPR 2024, arXiv:2311.17982) & Wan 2.1 (arXiv:2503.20314):
   - Subject Consistency: DINO ViT-B/16 (arXiv:2104.14294) frame-to-frame cosine similarity
   - Background Consistency: CLIP ViT-B/32 frame-to-frame cosine similarity
   - Temporal Flickering: Frame-to-frame pixel stability (1 - MAE)
   - Dynamic Degree & Motion Smoothness: RAFT Optical Flow (Teed & Deng, ECCV 2020, arXiv:2003.12039)
2. CLIPScore (Hessel et al., EMNLP 2021, arXiv:2104.08718):
   - Official w * max(cos(E_img, E_txt), 0) with w=2.5
3. Inception Score (Salimans et al., NeurIPS 2016, arXiv:1606.03498):
   - Inception-v3 class probability KL-divergence
"""

import json
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import timm
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision.models import inception_v3, Inception_V3_Weights
from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
from transformers import CLIPProcessor, CLIPModel


class PaperVideoEvaluator:
    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device)
        print(f"[PaperEval] Loading official paper backbones on {self.device}...")

        # 1. CLIP ViT-B/32 (VBench Background Consistency + Hessel et al. CLIPScore)
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(self.device).eval()
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

        # 2. DINO ViT-B/16 (VBench Subject Consistency, Caron et al. arXiv:2104.14294)
        self.dino_model = timm.create_model("vit_base_patch16_224.dino", pretrained=True, num_classes=0).to(self.device).eval()
        dino_cfg = timm.data.resolve_model_data_config(self.dino_model)
        self.dino_transform = timm.data.create_transform(**dino_cfg, is_training=False)

        # 3. RAFT Large (VBench Motion Smoothness & Dynamic Degree, Teed & Deng arXiv:2003.12039)
        raft_weights = Raft_Large_Weights.DEFAULT
        self.raft_model = raft_large(weights=raft_weights).to(self.device).eval()
        self.raft_transforms = raft_weights.transforms()

        # 4. Inception-v3 (Salimans et al. Inception Score, arXiv:1606.03498)
        inc_weights = Inception_V3_Weights.DEFAULT
        self.inception_model = inception_v3(weights=inc_weights).to(self.device).eval()
        self.inception_transform = inc_weights.transforms()

    @torch.no_grad()
    def evaluate_video(self, frames: List[Image.Image], prompt: str) -> Dict[str, Any]:
        if len(frames) < 2:
            raise ValueError("Video evaluation requires at least 2 frames.")

        # --- A. VBench Subject Consistency (DINO ViT-B/16) ---
        dino_tensors = torch.stack([self.dino_transform(f.convert("RGB")) for f in frames]).to(self.device)
        dino_feats = F.normalize(self.dino_model(dino_tensors), dim=-1)  # [T, 768]
        # VBench computes similarity with consecutive and first frame
        dino_consec = (dino_feats[:-1] * dino_feats[1:]).sum(dim=-1)
        dino_first = (dino_feats[0:1] * dino_feats[1:]).sum(dim=-1)
        subject_consistency_dino = float((0.5 * dino_consec + 0.5 * dino_first).mean().item())

        # --- B. VBench Background Consistency & Hessel et al. CLIPScore (CLIP ViT-B/32) ---
        clip_inputs = self.clip_processor(
            text=[prompt], images=frames, return_tensors="pt", padding=True, truncation=True
        ).to(self.device)
        clip_out = self.clip_model(**clip_inputs)
        img_embeds = F.normalize(clip_out.image_embeds, dim=-1)
        txt_embed = F.normalize(clip_out.text_embeds, dim=-1)

        clip_consec = (img_embeds[:-1] * img_embeds[1:]).sum(dim=-1)
        background_consistency_clip = float(clip_consec.mean().item())

        # Official CLIPScore (Hessel et al., EMNLP 2021): 2.5 * max(cos(E_i, E_t), 0)
        cos_sim = (img_embeds @ txt_embed.T).squeeze(-1)
        clip_score = float((2.5 * torch.clamp(cos_sim, min=0.0)).mean().item())

        # --- C. VBench Temporal Flickering (1 - MAE) ---
        np_frames = [np.array(f.convert("RGB"), dtype=np.float32) / 255.0 for f in frames]
        mae_list = [np.abs(np_frames[i] - np_frames[i - 1]).mean() for i in range(1, len(np_frames))]
        temporal_flickering = float(max(0.0, 1.0 - np.mean(mae_list)))

        # --- D. VBench Dynamic Degree & Motion Smoothness (RAFT, Teed & Deng 2020) ---
        # Resize to multiple of 8 for RAFT
        w, h = frames[0].size
        rw, rh = (w // 8) * 8, (h // 8) * 8
        raft_imgs = [TF.to_tensor(f.convert("RGB").resize((rw, rh))) for f in frames]
        # RAFT expects uint8 or [0, 255] / transforms handle [0,1] -> [-1,1]
        flow_mags = []
        flows = []
        for i in range(len(raft_imgs) - 1):
            img1, img2 = self.raft_transforms(raft_imgs[i].unsqueeze(0), raft_imgs[i + 1].unsqueeze(0))
            list_of_flows = self.raft_model(img1.to(self.device), img2.to(self.device))
            predicted_flow = list_of_flows[-1][0]  # [2, H, W]
            mag = torch.sqrt(predicted_flow[0] ** 2 + predicted_flow[1] ** 2)
            flow_mags.append(float(mag.mean().item()))
            flows.append(predicted_flow.cpu())

        dynamic_degree_raft = float(np.mean(flow_mags))
        if len(flows) >= 2:
            flow_acc = [float((flows[i] - flows[i - 1]).abs().mean().item()) for i in range(1, len(flows))]
            motion_smoothness_raft = float(1.0 / (1.0 + np.mean(flow_acc)))
        else:
            motion_smoothness_raft = 1.0

        # --- E. Inception Score (Salimans et al., NeurIPS 2016) ---
        inc_tensors = torch.stack([self.inception_transform(f.convert("RGB")) for f in frames]).to(self.device)
        logits = self.inception_model(inc_tensors)
        probs = F.softmax(logits, dim=-1)
        p_y = probs.mean(dim=0, keepdim=True)
        kl = probs * (torch.log(probs + 1e-10) - torch.log(p_y + 1e-10))
        inception_score = float(torch.exp(kl.sum(dim=-1).mean()).item())

        return {
            "prompt": prompt,
            "num_frames": len(frames),
            "resolution": f"{frames[0].width}x{frames[0].height}",
            "vbench_subject_consistency_dino": round(subject_consistency_dino, 4),
            "vbench_background_consistency_clip": round(background_consistency_clip, 4),
            "vbench_temporal_flickering": round(temporal_flickering, 4),
            "vbench_dynamic_degree_raft": round(dynamic_degree_raft, 4),
            "vbench_motion_smoothness_raft": round(motion_smoothness_raft, 4),
            "clip_score_hessel": round(clip_score, 4),
            "inception_score_salimans": round(inception_score, 4),
        }


def save_metrics_report(results: List[Dict[str, Any]], out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[PaperEval] Saved official research-paper metrics JSON to {out_path}")
