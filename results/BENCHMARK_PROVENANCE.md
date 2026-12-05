# Workbook 2 Canonical Benchmark Provenance

This document records the canonical evaluation metrics reported in [Workbook 2.pdf](../docs/workbooks/Workbook%202.pdf) and traces how each metric was produced across the codebase, notebooks, checkpoints, and saved result files. Only these Workbook 2 metrics are retained in [model_results.csv](model_results.csv), [benchmarks_meta.yaml](../spartan-search/backend/benchmarks_meta.yaml), and [README.md](../README.md).

---

## 1. Canonical MSVD Test Metrics

Source sections in `Workbook 2.pdf`: Section 4.5 (pp. 37–38), Section 6.1 Figure 19 (pp. 57–59), and Sections 4.1 / 6.2.

| Model | Variant | R@1 | R@5 | R@10 | MRR | Mean Rank | Median Rank | Queries | Videos | Exact Code / Artifact Provenance |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **CLIP (ViT-B/32)** | Zero-Shot Baseline | 33.09% | 59.26% | 69.70% | 45.26% | 23.69 | 3.0 | 27,763 | 670 | `models/CLIP/CLIP_eval_zeroshot.ipynb` (cells 3–6) -> `models/CLIP/clip_zeroshot_results.json`. Base `openai/clip-vit-base-patch32`, 8 uniformly sampled frames via Decord, L2-normalized mean-pooled video embeddings, cosine similarity, query encode latency `0.008984 s`. |
| **CLIP (ViT-B/32)** | Fine-Tuned | 36.64% | 67.92% | 78.67% | 50.67% | 14.13 | 2.0 | 27,763 | 670 | `models/CLIP/CLIP_eval.ipynb` (cells 0–1, `./output_msvd_clip/best.pt` — shown verbatim in Workbook 2 Fig 10 with RunPod GPU query latency `0.002511 s`, `MeanRank = 14.1342`) and `models/CLIP/CLIP_FT_eval.ipynb` (cell 4 -> `models/CLIP/clip_finetuned_results.json`, `MeanRank = 14.13435`, Colab Drive query latency `0.036534 s`). Trained via `models/CLIP/CLIP_FT.ipynb` (InfoNCE loss, 8 uniform frames). |
| **BLIP (ITM-Base)** | Zero-Shot Baseline | 37.57% | 65.49% | 74.12% | 50.16% | 20.92 | 2.0 | 24,033 | 670 | `Salesforce/blip-itm-base-coco`, 3 uniformly sampled frames (`FRAME_COUNT = 3`: begin, middle, end), top-2 frame mean ITM/projection matching (`TOP_K_FRAMES = 2`), 24,033 MSVD test caption queries across 670 videos. Matches `models/BLIP/BLIP_12.ipynb` cell 11 output (`0.375692 / 0.654933 / 0.741189 / 0.501605 / 20.9152 / 2.0`). |
| **BLIP (ITM-Base)** | Fine-Tuned | 40.01% | 68.93% | 78.03% | 53.02% | 15.75 | 2.0 | 24,033 | 670 | Reported in `Workbook 2.pdf` Sec 4.5, Sec 6.1, Sec 6.2.1 (`16.32 s` total eval -> `0.00068 s/query`; fine-tuning train loss `0.7476 -> 0.4890`; auxiliary captioning BLEU `0.2539`, CIDEr `0.3008`). Follows the 3-frame / top-2 ITM training & eval pipeline in `models/BLIP/BLIP_12.ipynb` (note: the committed `BLIP_12.ipynb` cell output shows an adjacent run at `40.13%` R@1 / `15.92` MeanRank, whereas Workbook 2 preserves the canonical `40.01%` / `15.75` run). |
| **Flamingo-Inspired** | Cross-Attn Dual Encoder (MSVD-Only) | 28.56% | 60.68% | 73.62% | 43.17% | 18.20 | 3.0 | 27,763 | 670 | `models/Flamingo/NB4_Retrieval_Demo.ipynb` (cell 6) using model architecture `models/Flamingo/model.py` (`model_config.json`, Perceiver Resampler + projection head over 8 CLIP ViT-L/14 frame embeddings and TinyLlama-1.1B query encoder, trained in `NB3_Training.ipynb`), FAISS inner-product retrieval across 670 MSVD test videos and all 27,763 captions. |
| **Flamingo-Inspired** | Fine-Tuned (MSVD -> MSR-VTT) | 32.92% | 65.46% | 77.37% | 47.56% | 14.92 | 3.0 | 27,763 | 670 | `models/Flamingo/NB7_Eval_Finetuned.ipynb` (cells 5 & 7), evaluating `best_model_msrvtt_ft.pt` produced in `NB6_Finetune_MSRVTT.ipynb` (10 epochs on 8,499 MSR-VTT train + 500 val, MSVD forgetting monitor) under `NB4`'s exact protocol (`+4.36` pp R@1 over MSVD-only). |
| **Spartan-VLM** | Trained | 38.66% | 69.40% | 79.85% | 52.55% | 12.55 | 2.0 | 670 | 670 | `models/SpartanVLM/evaluate.py` (identical to `/SpartanVLM/evaluate.py`) evaluating `Spartan_VRLM.pth.tar` (`sha256: 39a7ca84c1a7976d805d5eebd59e56326003d6d8098cff20c4bc92b7dad146da`; 12-layer SpaceTimeTransformer + 6-layer DistilBERT, 4 frames at 224x224, first non-empty caption per video) -> `models/SpartanVLM/results/spartan_vlm_msvd.json`. |
| **InternVL2 (`InternVideo2-CLIP`)** | Pre-Trained Baseline | 65.82% | 91.04% | 95.52% | 76.72% | 3.02 | 1.0 | 670 | 670 | Recorded in `models/InternVL/results/internvl_baseline_msvd.json` (`baseline_vs_finetuned_checkpoint.json`) and `Workbook 2.pdf` Sec 4.5 / Sec 6.1 Fig 19 & Fig 13. ViT-L/14 dual encoder, 8 uniform frames at 224x224, first caption per video. Note: `Mean Rank = 3.02` appears in Workbook 2 Tables 4.5 & 6.1 (the Fig 13 terminal screenshot prints `3.05`), while `internvl_baseline_msvd.json` omits `Mean Rank`. |
| **InternVL2 (`InternVideo2-CLIP`)** | Fine-Tuned (LoRA) | 65.82% | 91.04% | 95.67% | 76.69% | 3.02 | 1.0 | 670 | 670 | `models/InternVL/results/internvl_finetuned_msvd.json` (and `/InternVideo2_CLIP/results/internvideo2_clip_finetuned_msvd.json`), checkpoint `checkpoints/internvl_finetuned/InternVL_Finetuned.safetensors` (`sha256: d3f3401d5da979587382c29705b6eb260f41b452708b7da2b705bf8f5970c7ea`; LoRA rank `r=8`, `alpha=16` on last 12 ViT blocks + InfoNCE with representation preservation), evaluated via `models/InternVL/evaluate.py` protocol (1 caption per video, 8 uniform frames). |

---

## 2. Canonical MSR-VTT Test Metrics (1k Split)

Source sections in `Workbook 2.pdf`: Section 4.1 Figures 11–13 (pp. 32–35) and Section 6.4 (pp. 72–76).
*(Note: Workbook 2 does not include a CLIP Zero-Shot MSR-VTT evaluation or a Spartan-VLM untrained baseline table.)*

| Model | Variant | R@1 | R@5 | R@10 | MRR | Mean Rank | Median Rank | Queries | Videos | Exact Code / Artifact Provenance |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **CLIP (ViT-B/32)** | Fine-Tuned (Cross-Dataset Transfer) | 34.00% | 58.40% | 68.90% | 45.61% | 27.76 | 3.0 | 1,000 | 1,000 | `models/CLIP/CLIP_FT_eval.ipynb` (cell 7) -> `models/CLIP/clip_finetuned_results.json` (`msrvtt` key). Evaluates the MSVD fine-tuned `best.pt` checkpoint directly on `msrvtt_test_1k.json` without MSR-VTT fine-tuning (`avg_query_latency_sec = 1.023372`). |
| **BLIP (ITM-Base)** | Zero-Shot Baseline | 31.41% | 54.66% | 64.44% | 42.52% | 39.01 | 4.0 | 18,620 | 1,000 | `models/BLIP/BLIP_18.ipynb` (cell 12). Pre-trained `Salesforce/blip-itm-base-coco`, 3 uniform frames, top-2 frame scoring, evaluated on all 18,620 captions from the 1,000 MSR-VTT test videos. |
| **BLIP (ITM-Base)** | Fine-Tuned | 33.82% | 59.07% | 69.10% | 45.69% | 27.08 | 3.0 | 18,620 | 1,000 | `models/BLIP/BLIP_18.ipynb` (cell 12). Fine-tuned on 8,100 videos (val: 900) from `msrvtt_train_9k.json` (`BATCH_SIZE = 64`, `EPOCHS = 3`, `LR = 2e-5`, `ENCODER_LR = 5e-7`), evaluated on all 18,620 test captions across 1,000 videos. |
| **Flamingo-Inspired** | Cross-Attn Dual Encoder (MSVD-Only Zero-Shot) | 11.90% | 28.40% | 39.40% | 20.49% | 82.79 | 18.0 | 1,000 | 1,000 | `models/Flamingo/NB4_Retrieval_Demo.ipynb` (cell 6), querying 1,000 captions from `msrvtt_test_1k.json` against the 1,000-video FAISS index. |
| **Flamingo-Inspired** | Fine-Tuned (MSVD -> MSR-VTT In-Domain) | 25.30% | 54.00% | 67.70% | 38.81% | 24.08 | 5.0 | 1,000 | 1,000 | `models/Flamingo/NB7_Eval_Finetuned.ipynb` (cells 5 & 7), evaluating `best_model_msrvtt_ft.pt` (fine-tuned in `NB6_Finetune_MSRVTT.ipynb` on 8,499 MSR-VTT train videos) across 1,000 `msrvtt_test_1k.json` queries (`+13.40` pp R@1 over `NB4`). |
| **Spartan-VLM** | Trained | 21.60% | 42.10% | 54.40% | 32.12% | 51.69 | 8.0 | 1,000 | 1,000 | `models/SpartanVLM/evaluate.py` evaluating `Spartan_VRLM.pth.tar` (4 uniform frames, 224x224, `msrvtt_test_1k.json`) -> `models/SpartanVLM/results/spartan_vlm_msrvtt.json`. |
| **InternVL2 (`InternVideo2-CLIP`)** | Pre-Trained Baseline | 41.90% | 65.70% | 75.90% | 52.87% | 22.45 | 2.0 | 1,000 | 1,000 | `models/InternVL/results/internvl_baseline_msr_vtt.json` (and `Workbook 2.pdf` Fig 13 screenshot for `Mean Rank = 22.45`), 8 uniform frames, 1,000 queries from `msrvtt_test_1k.json`. |
| **InternVL2 (`InternVideo2-CLIP`)** | Fine-Tuned (LoRA) | 42.00% | 65.80% | 75.30% | 52.95% | 22.30 | 2.0 | 1,000 | 1,000 | `models/InternVL/results/internvl_finetuned_msr_vtt.json` (`checkpoint: InternVL_Finetuned.safetensors`, 8 uniform frames, 1,000 queries on MSR-VTT 1k). |

---

## 3. Reproducibility & Protocol Differences to Note

1. **Caption Protocol Differences Across Workbook 2 Models:**
   - **CLIP & Flamingo (MSVD):** Evaluated over all **27,763** caption queries (multiple captions per video across 670 videos).
   - **BLIP:** Evaluated over **24,033** MSVD caption queries and **18,620** MSR-VTT caption queries (filtered/non-empty multi-caption sets using `3` frames and `top-2` frame aggregation).
   - **Spartan-VLM & InternVL2:** Evaluated using **1 first non-empty caption per video** (`670` MSVD queries, `1,000` MSR-VTT queries).
2. **Local Model Execution Note (`InternVL` / `InternVideo2_CLIP`):**
   - `models/InternVL/evaluate.py` (and `InternVideo2_CLIP/evaluate.py`) expects exported FP16 ONNX models (`iv2clip_vision_fp16.onnx`, `iv2clip_text_fp16.onnx`); in `InternVideo2_CLIP/`, both `evaluate_internvideo2_clip_baseline.py` and `evaluate_internvideo2_clip_finetuned.py` point by default to the same ONNX filenames, so re-running baseline vs. fine-tuned locally requires distinct exported ONNX pairs from the PyTorch/LoRA Colab training pipeline.
   - `models/SpartanVLM/evaluate.py` (`Spartan_VRLM.pth.tar`) is directly reproducible locally on both MSVD (`670` queries: `R@1=38.66%`, `MeanRank=12.55`) and MSR-VTT (`1,000` queries: `R@1=21.60%`, `MeanRank=51.69`).
3. **Removed Non-Workbook-2 Artifacts:**
   - Removed `CLIP (fine_tuned_v2)` (`36.48%` R@1 from `clip_finetuned_v2_results.json`), `CLIP (timestamp_localization)` demo rows (`clip_timestamp_demo_results.json`), stale BLIP subset/smoke/TF-IDF rows (`0.50597`, `0.02597`, `0.848185`, `0.706271`), `SpartanVLM (baseline)` rows (`0.358`, `0.182`), and temporary unified evaluation files (`evaluate_all_models.py`, `evaluation_results/`).
   - Cleared saved cell outputs from superseded experiment notebooks (`CLIP_FT_v2.ipynb`, `CLIP_timestamp_localization.ipynb`, `BLIP_eval.ipynb`, `BLIP_eval - Joseph.ipynb`, `BLIP_finetune_V5.ipynb`) while keeping their source code intact.

---

## 4. Separate Shared Timestamp Evaluation

The video-retrieval records above measure whether a caption retrieves its target video. The separate saved [`temporal_grounding_results.json`](temporal_grounding_results.json) measures whether the first predicted event interval overlaps a known event interval. All five current application model choices received the same nine videos, 40 stitched events, eight manually labelled events in one 335-second natural video, and 18 absent-event descriptions. The stitched-event boundaries were known from clip assembly; the natural-video intervals were manually marked. Mean IoU and Recall@1 at IoU thresholds 0.3, 0.5, and 0.7 were computed with the same rules for each model. The script calls the model-localization adapters directly and does not run the complete search API with query expansion, vector ranking, and result filtering. See the [Chapter 6 evidence note](../docs/reports/chapter_6_system_test_evidence_2026-12-04.md#shared-temporal-localization-test) for the separate stitched and natural-video results. This internal adapter-level timestamp test is distinct from the MSVD and MSR-VTT video-retrieval metrics and does not establish full-search timing accuracy.
