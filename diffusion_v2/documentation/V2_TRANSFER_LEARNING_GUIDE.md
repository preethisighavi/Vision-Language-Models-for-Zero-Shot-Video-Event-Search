# Diffusion v2 — Video Transfer Learning Documentation

## Overview
Diffusion v2 implements video generation transfer learning using:
- **Primary Paper Method:** Wan 2.1 (`arXiv:2503.20314`, `Wan-AI/Wan2.1-T2V-1.3B-Diffusers`)
- **Comparative Baseline Experiment (Option B):** `cerspense/zeroscope_v2_576w` fine-tuned with LoRA (`r=16`, `lora_alpha=16`, `6,645,760` trainable params = `0.4687%` of `1,417,879,620`)

## Pipeline Stages (`code/`)
1. **`step_0_baseline/`**
   - `run_step0_baseline.py`: Loads `Wan2.1-T2V-1.3B-Diffusers` (`FlowMatchEulerDiscreteScheduler(shift=3.0)`, `float16`, `480x832`) and generates baseline 1-frame image and 17-frame video outputs.
   - `eval_metrics.py`: Research-paper evaluation suite (`VBench` DINO Subject Consistency, CLIP Background Consistency, Temporal Flickering, RAFT Dynamic Degree & Motion Smoothness, Hessel CLIPScore, Salimans Inception Score).
   - `eval_vbench_official.py`: Evaluates unmodified official prompts from `VBench_full_info.json`.
2. **`step_1_datasets/`**
   - `pull_video_datasets.py`: Downloads `1,400` captioned video clips (`400` OpenVid-1M, `500` MSVD, `500` MSR-VTT).
   - `prepare_posttrain_data.py`: Audits clips and builds stratified `90/10` train/val splits (`1,260` train, `140` val).
3. **`step_2_precache/`**
   - `precache_videos.py`: Pre-caches frozen `UMT5` text embeddings and normalized `Wan-VAE` latents (`[16, 5, 60, 104]`) + round-trip reconstruction check.
4. **`step_3_train/`**
   - `train_wan_lora.py` & `eval_phase3_vbench.py`: Wan 2.1 Flow Matching + Logit-Normal LoRA post-training and VBench evaluation.
   - `run_option_b_experiment.py` & `reeval_option_b.py`: Evaluates `zeroscope_v2_576w` before training, runs 3 epochs of LoRA transfer learning on `100` clips (`73` train / `27` val, `10%` CFG dropout, `AdamW lr=1e-4`), re-evaluates after training, and outputs a 3-way comparison against untouched `Wan2.1-T2V-1.3B-Diffusers`.

## Verified Evaluation Results (`results/reeval_three_way_comparison.json`)
| Metric | Original `zeroscope_v2_576w` | `zeroscope_v2_576w + LoRA` | Delta | Untouched `Wan2.1-T2V-1.3B` |
| --- | --- | --- | --- | --- |
| Subject Consistency (DINO) | `0.9725` | `0.9728` | `+0.0003` | `0.9615` |
| Background Consistency (CLIP) | `0.9922` | `0.9918` | `-0.0004` | `0.989` |
| Temporal Flickering | `0.9722` | `0.9766` | `+0.0044` | `0.9605` |
| Dynamic Degree (RAFT) | `0.3228` | `0.3364` | `+0.0136` | `1.989` |
| Motion Smoothness (RAFT) | `0.9256` | `0.9256` | `+0.0000` | `0.5094` |
| CLIPScore (Hessel) | `0.7178` | `0.7135` | `-0.0043` | `0.6509` |
| Inception Score (Salimans) | `1.1396` | `1.1497` | `+0.0101` | `1.1788` |
