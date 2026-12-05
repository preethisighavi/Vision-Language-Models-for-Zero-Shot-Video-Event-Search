# Vision-Language Models for Zero-Shot Video & Event Search

DATA 298A/298B — San José State University, Department of Applied Data Science
Team 1: Abhinav Vummidichetty, Ariel Hsieh, Joseph Chang, Preethi Sighavi, Vaheedur Rehman Mahmed

## Problem

Searching for a specific moment inside a video is slow and manual. Most systems that make video content searchable need expensive, task-specific labeled training data. This project builds an end-to-end **zero-shot** video and event search system: given a natural-language query, it retrieves the most relevant video segment and an approximate timestamp, without training on labeled examples for that specific content.

## Models

The project contains five vision-language approaches. Their saved retrieval runs use the dataset and query counts shown below; they are not a single identical-protocol comparison.

| Model | Folder | Description |
|---|---|---|
| **CLIP** | `models/CLIP/` | Baseline + fine-tuned zero-shot retrieval (ViT-B/32 frame embeddings + cosine similarity) |
| **BLIP** | `models/BLIP/` | Fine-tuned BLIP image-text retrieval model with image-grounded text matching |
| **Flamingo-inspired** | `models/Flamingo/` | Perceiver Resampler (frozen CLIP + frozen TinyLlama-1.1B) trained with contrastive loss |
| **SpartanVLM** | `models/SpartanVLM/` | Custom SpaceTimeTransformer + DistilBERT dual-encoder, trained from scratch |
| **InternVL-labelled records** | `models/InternVL/` | Saved InternVideo2-CLIP ONNX-backed retrieval runs and adapter experiments |

## Benchmark Results (Workbook 2 Canonical)

All canonical metrics below match `docs/workbooks/Workbook 2.pdf` (Sections 4.5, 6.1, and 6.4) and `results/model_results.csv`. Full data/checkpoint/script provenance is documented in [results/BENCHMARK_PROVENANCE.md](results/BENCHMARK_PROVENANCE.md).

The live application's `internvl` option loads an InternVideo2-CLIP ONNX export. The saved results carrying an InternVL2 label should be read with that identity caveat; see the provenance note before comparing architectures.

### MSVD Test

| Model | Protocol | R@1 | R@5 | R@10 | MRR | Mean Rank | Median Rank |
|---|---|---:|---:|---:|---:|---:|---:|
| CLIP (zero-shot) | 27,763 captions · 670 videos (8 frames) | 33.09% | 59.26% | 69.70% | 45.26% | 23.69 | 3.0 |
| CLIP (fine-tuned) | 27,763 captions · 670 videos (8 frames) | 36.64% | 67.92% | 78.67% | 50.67% | 14.13 | 2.0 |
| BLIP (zero-shot) | 24,033 captions · 670 videos (3 frames, top-2) | 37.57% | 65.49% | 74.12% | 50.16% | 20.92 | 2.0 |
| BLIP (fine-tuned) | 24,033 captions · 670 videos (3 frames, top-2) | 40.01% | 68.93% | 78.03% | 53.02% | 15.75 | 2.0 |
| Flamingo-inspired | 27,763 captions · 670 videos (8 CLIP frames) | 28.56% | 60.68% | 73.62% | 43.17% | 18.20 | 3.0 |
| **SpartanVLM** | 670 first-caption queries · 670 videos (4 frames) | **38.66%** | **69.40%** | **79.85%** | **52.55%** | **12.55** | **2.0** |
| InternVL2 (baseline) | 670 first-caption queries · 670 videos (8 frames) | 65.82% | 91.04% | 95.52% | 76.72% | 3.02 | 1.0 |
| **InternVL2 (fine-tuned)** | 670 first-caption queries · 670 videos (8 frames, LoRA) | **65.82%** | **91.04%** | **95.67%** | **76.69%** | **3.02** | **1.0** |

### MSR-VTT Test (1k Split — 1,000 Videos)

| Model | Protocol | R@1 | R@5 | R@10 | MRR | Mean Rank | Median Rank |
|---|---|---:|---:|---:|---:|---:|---:|
| CLIP (fine-tuned, transfer) | 1,000 videos (MSVD checkpoint) | 34.00% | 58.40% | 68.90% | 45.61% | 27.76 | 3.0 |
| BLIP (zero-shot) | 18,620 captions · 1,000 videos (3 frames, top-2) | 31.41% | 54.66% | 64.44% | 42.52% | 39.01 | 4.0 |
| BLIP (fine-tuned) | 18,620 captions · 1,000 videos (3 frames, top-2) | 33.82% | 59.07% | 69.10% | 45.69% | 27.08 | 3.0 |
| Flamingo-inspired | 1,000 queries · 1,000 videos (8 CLIP frames) | 11.90% | 28.40% | 39.40% | 20.49% | 82.79 | 18.0 |
| **SpartanVLM** | 1,000 queries · 1,000 videos (4 frames) | **21.60%** | **42.10%** | **54.40%** | **32.12%** | **51.69** | **8.0** |
| InternVL2 (baseline) | 1,000 queries · 1,000 videos (8 frames) | 41.90% | 65.70% | 75.90% | 52.87% | 22.45 | 2.0 |
| **InternVL2 (fine-tuned)** | 1,000 queries · 1,000 videos (8 frames, LoRA) | **42.00%** | **65.80%** | **75.30%** | **52.95%** | **22.30** | **2.0** |

Full shared benchmark metrics are tracked in `results/model_results.csv`, provenance in `results/BENCHMARK_PROVENANCE.md`, and IEEE technical reports live in `docs/reports/`.

## Repository Structure

```
.
├── spartan-search/        # Primary web application (FastAPI backend + React/Vite frontend + Docker)
├── models/                # VLM architectures, training/evaluation scripts, notebooks & JSON results
│   ├── BLIP/              # BLIP training & evaluation notebooks
│   ├── CLIP/              # CLIP zero-shot, fine-tuning & localization notebooks + results
│   ├── Flamingo/          # Flamingo Perceiver Resampler model definition & notebooks (NB1–NB4)
│   ├── InternVL/          # Historically labelled InternVL2 evaluation artifacts
│   └── SpartanVLM/        # Custom SpaceTimeTransformer model, training & evaluation scripts
├── data/                  # Datasets, download scripts, sample videos, notebooks & Airflow pipeline
│   ├── notebooks/         # Download_Datasets.ipynb, EDA_Pipeline.ipynb
│   ├── samples/           # Local evaluation video clips (excluded from Git)
│   ├── scripts/           # Dataset preparation scripts
│   └── vlm_pipeline/      # Airflow DAGs, ingestion/filtering/splitting tasks & intermediate outputs
├── analysis/              # Exploratory Data Analysis & model inference artifacts
│   ├── eda/               # Interactive EDA HTML dashboard, scripts & metrics
│   └── inference/         # Inference notebook & exported JSONL predictions
├── docs/                  # Project documentation, workbooks, presentations & technical reports
│   ├── architecture/      # System architecture & data flow documentation
│   ├── presentations/     # Slide decks (.pptx) & PDF exports
│   ├── reports/           # IEEE model reports, training guides & EDA reports
│   └── workbooks/         # Project workbook (.pdf)
├── images/                # Unified, categorized visual assets
│   ├── architecture/      # System & model architecture diagrams
│   ├── benchmarks/        # Evaluation plots, recall curves & metric tables
│   ├── notebooks/         # Extracted figures from EDA_Pipeline, EDA scripts, BLIP & Flamingo notebooks
│   ├── ui_screenshots/    # Web UI use-case screenshots
│   └── workbook_figures/  # Supporting document captures & environment snippets
├── results/               # Shared cross-model benchmark CSV & logging utility
├── legacy/                # Early v1 prototypes (Pinecone pipeline & ChromaDB prototype app)
└── requirements.txt       # Core Python dependencies for notebooks & scripts
```

Model weights, raw and sample videos, ONNX model files, large intermediate data, local tool settings, and optional third-party research checkouts are excluded via `.gitignore`.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Spartan Search Application (Main App)

```bash
cd spartan-search
docker compose up --build
```

For local model scripts:
- **SpartanVLM:** see `models/SpartanVLM/README.md` and `docs/reports/spartan_vlm_training_guide.md`.
- **InternVL:** see `models/InternVL/README.md` and `docs/reports/internvl_ieee_methods_and_results.md`.
- **Airflow Data Pipeline:** see `data/vlm_pipeline/requirements.txt` and `data/vlm_pipeline/docker-compose.yml`.
