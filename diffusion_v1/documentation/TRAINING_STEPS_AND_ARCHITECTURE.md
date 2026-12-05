# Automotive Text-to-Image Flow Matching Architecture & Execution Specification

---

## 1. System Overview

This specification establishes the official architecture, mathematical formulation, and end-to-end execution pipeline for the **Automotive Text-to-Image Generative Flow Matching System** on **Apple Silicon (Metal Performance Shaders - MPS)**.

The system is built upon three foundational research standards:
1. **MIT CSAIL Flow Matching & Diffusion Guide (arXiv:2506.02070)**: Mathematical framework, continuous on-the-fly optimal transport paths, and conditional velocity regression.
2. **Apple DiT-Air (arXiv:2503.10618)**: Single-stream joint attention backbone, 2D RoPE, RMSNorm QK-Norm, and AdaLN-Zero modulation.
3. **Diffusion Training Practical Recipe (arXiv:2512.01252)**: Optimizer dynamics (AdamW, lr=1e-4), 10% CFG null text dropout, and EMA shadow tracking (0.9999).

```mermaid
flowchart TD
    subgraph S1["Stage 1: Representation Pre-Caching"]
        RawImage["Raw Vehicle Imagery"] -->|Stability AI VAE| CleanLatent["Clean Latents x0 (4x32x32)"]
        RawText["Automotive Text Prompts"] -->|OpenAI CLIP Encoder| TextEmbedding["Text Embeddings c (77x512)"]
    end

    subgraph S2["Stage 2: Live Dynamic Flow Training"]
        CleanLatent --> FlowSampler["Dynamic Trajectory Sampler"]
        TextEmbedding --> FlowSampler
        FlowSampler -->|Continuous Interpolation| NoisyState["Noisy Latent xt"]
        FlowSampler -->|Target Velocity Field| TrueVelocity["Target Velocity vt"]

        NoisyState --> DiTBackbone["DiT-Air Transformer (32.7M Parameters)<br>Single-Stream Joint Attention<br>2D RoPE and RMSNorm QK-Norm"]
        TextEmbedding -->|10 Percent CFG Dropout| DiTBackbone

        DiTBackbone -->|Velocity Prediction| PredictedVelocity["Predicted Velocity v_theta"]
        PredictedVelocity --> LossFunction["Flow Matching MSE Loss"]
        TrueVelocity --> LossFunction
        LossFunction -->|AdamW Optimizer| ModelWeights["Model Weights and EMA Shadow"]
    end

    subgraph S3["Stage 3: Inference and Image Generation"]
        GaussianNoise["Gaussian Prior x1 (t=1.0)"] --> ReverseODESolver["25-Step Reverse Euler ODE Solver"]
        ModelWeights -.->|Trained Velocity Field| ReverseODESolver
        ReverseODESolver -->|Reconstructed Latent x0 (t=0.0)| VAEDecoder["Stability AI VAE Decoder"]
        VAEDecoder --> GeneratedImage["256x256 High-Fidelity RGB Vehicle"]
    end

    style S1 fill:#1a3a5c,color:#fff
    style S2 fill:#2d5a27,color:#fff
    style S3 fill:#5a2d10,color:#fff
```

---

## 2. Stage-by-Stage Implementation Pipeline

The pipeline is organized into four distinct engineering stages:

```
+-----------------------------------------------------------------------------------+
| STAGE 1: Offline Representation Pre-Caching (step_1_precache/)                   |
| - Compress raw RGB photos to latent tensors [4, 32, 32] via Stability AI VAE     |
| - Encode text prompts to feature tensors [77, 512] via OpenAI CLIP ViT-B/32       |
| - Store clean paired tensors once on disk to maximize GPU training throughput    |
+-----------------------------------------------------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
| STAGE 2: Generative Backbone Architecture (step_2_dit/)                          |
| - 32.70M Parameter Single-Stream Joint Attention Transformer (DiT-Air)            |
| - 2D Rotary Position Embeddings (2D RoPE) for rigid automotive geometry           |
| - RMSNorm Query-Key Normalization (QK-Norm) to prevent logit explosion            |
| - Adaptive Layer Normalization (AdaLN-Zero) for continuous time conditioning      |
+-----------------------------------------------------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
| STAGE 3: Canonical Dynamic Flow Training Engine (step_3_train/)                  |
| - On-the-fly random noise x1 ~ N(0, I) and continuous time t ~ U(0, 1) sampling  |
| - Straight-line optimal transport flow: xt = (1 - t)x0 + t*x1                     |
| - Constant target velocity: vt = x1 - x0                                          |
| - 10% Classifier-Free Guidance (CFG) conditioning dropout                         |
| - AdamW with linear warmup (500 steps) and half-cosine annealing decay            |
| - Micro-batch 32 with 2 accumulation steps (Effective Batch Size: 64) on MPS      |
+-----------------------------------------------------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
| STAGE 4: Continuous Reverse Euler ODE Sampler (step_5_sample/)                   |
| - Solves dx_t/dt = v_guided from t = 1.0 (pure noise) down to t = 0.0 (latent)    |
| - Classifier-Free Guidance: v_guided = v_null + w * (v_text - v_null) (w in [1.5, 3.5])|
| - Decompresses latent x0 back to 3-channel RGB image via Stability AI VAE decoder|
+-----------------------------------------------------------------------------------+
```

---

## 3. Stage 1: Representation Pre-Caching Specification

### 3.1 Purpose
Evaluating the 34-layer convolutional VAE encoder and the 12-layer CLIP text encoder during training iterations introduces major computational redundancy. Pre-caching encodes every image and caption once offline, storing clean math arrays on persistent storage.

### 3.2 Technical Parameters
- **Image Autoencoder:** Stability AI SD-VAE (`stabilityai/sd-vae-ft-mse`).
- **Latent Dimension:** $[4, 32, 32]$ for $256 \times 256$ input (spatial compression factor $8\times$).
- **Latent Scaling Factor:** $\lambda = 0.18215$, normalizing latent variance to unity:
  $$x_0 = \lambda \cdot \mathcal{E}(\text{Image}_{\text{RGB}})$$
- **Text Encoder:** OpenAI CLIP (`openai/clip-vit-base-patch32`).
- **Text Embedding Dimension:** $[77, 512]$ (penultimate transformer hidden states).

### 3.3 Dataset Partitions
- **Bucket 256 (`data/buckets/bucket_256/`):**
  - Training split: 11,965 paired tensors (`*_latent.pt`, `*_text.pt`).
  - Validation split: 629 paired tensors.
  - Manifest: `manifest.jsonl` indexing ids, relative file paths, and captions.
- **Bucket 512 (`data/buckets/bucket_512/`):**
  - Training split: 106,132 paired tensors ($[4, 64, 64]$ latents).
  - Validation split: 5,585 paired tensors.

---

## 4. Stage 2: DiT-Air Backbone Architecture Specification

### 4.1 Structural Configuration (Apple DiT-Air arXiv:2503.10618)
The model adopts a Single-Stream Joint Attention configuration, projecting text tokens and visual patch tokens into a unified embedding dimension:

| Hyperparameter | Value | Description |
| :--- | :--- | :--- |
| **Model Type** | Dense Transformer | Single-stream joint attention backbone |
| **Patch Size ($p$)** | $2$ | Visual spatial slice: $16 \times 16 = \mathbf{256\text{ visual tokens}}$ |
| **Input Channels** | $4$ | Continuous latent channels from Stability AI VAE |
| **Layers (Depth)** | $12$ | Stacked DiT-Air Transformer blocks |
| **Hidden Dimension ($D$)** | $384$ | Embedding vector width ($d_{\text{model}}$) |
| **Attention Heads** | $6$ | Multi-head self-attention heads ($d_k = 64$ per head) |
| **MLP Expansion Ratio** | $4.0\times$ | Feed-forward dimension: $1,536$ with GELU non-linearity |
| **Positional Encoding** | 2D RoPE | 2D Rotary Position Embeddings preserving spatial alignment |
| **Attention Normalization** | RMSNorm QK-Norm | Pre-attention Query and Key root-mean-square normalization |
| **Conditioning** | AdaLN-Zero | Adaptive Layer Normalization modulated by 256-dim Fourier time vector |
| **Dropout** | Strictly $0.0$ | No artificial feature dropout (prevents velocity field blurring) |
| **Total Parameters** | **32,703,760** | **32.70 Million trainable parameters** |

### 4.2 Joint Sequence Construction
$$\mathbf{Z}_{\text{input}} = \left[ \mathbf{W}_{\text{text}} \mathbf{c} \,;\; \mathbf{W}_{\text{patch}} \text{Patchify}(x_t) \right] \in \mathbb{R}^{B \times (77 + 256) \times 384}$$
Visual tokens and text tokens undergo joint self-attention across all 12 blocks. After the final block, text tokens are discarded, and visual tokens are unpatchified back to latent geometry $[B, 4, 32, 32]$.

---

## 5. Stage 3: Canonical Dynamic Flow Training Engine

### 5.1 Continuous Optimal Transport Formulation (MIT/Oxford arXiv:2506.02070)
Flow Matching defines probability transport from a standard Gaussian prior distribution $p_1 = \mathcal{N}(0, \mathbf{I})$ at $t = 1.0$ to the empirical data distribution $p_0 = p_{\text{data}}$ at $t = 0.0$.

On **every training step**, the engine executes dynamic stochastic sampling:
1. **Continuous Timestep:** Sample $t \sim \mathcal{U}[10^{-5}, 1 - 10^{-5}]$.
2. **Prior Gaussian Noise:** Sample $x_1 \sim \mathcal{N}(0, \mathbf{I})$ with $\sigma = 1.0$.
3. **Straight-Line Interpolation Trajectory:**
   $$x_t = (1 - t) x_0 + t x_1$$
4. **Exact Constant Target Velocity:**
   $$v_t = \frac{d x_t}{d t} = x_1 - x_0$$
5. **Flow Matching Regression Objective:**
   $$\mathcal{L}_{\text{FM}}(\theta) = \mathbb{E}_{x_0 \sim p_{\text{data}}, \, x_1 \sim \mathcal{N}(0, \mathbf{I}), \, t \sim \mathcal{U}(0, 1)} \left[ \| v_\theta(x_t, t, c) - (x_1 - x_0) \|^2 \right]$$

### 5.2 Optimization Mechanics & Hyperparameter Registry

The complete hyperparameter specification across hardware, MIT Flow Matching formulation, DiT-Air backbone, and optimization dynamics is defined below:

| Category | Hyperparameter | Value | Scientific Origin & Purpose |
| :--- | :--- | :--- | :--- |
| **Hardware** | Compute Device | `mps:0` | Apple Silicon Metal Performance Shaders |
| | Micro-Batch Size | `32` | Peak hardware throughput (50.5 samples/second) |
| | Gradient Accumulation | `2` steps | **Effective Batch Size = 64** |
| | CPU DataLoader Workers | `8` | Parallel prefetching across 18 Apple M5 Pro CPU cores |
| **MIT Flow Matching** | Trajectory Formulation | Linear Optimal Transport | Continuous linear probability path: $x_t = (1-t)x_0 + t x_1$ |
| | Velocity Target ($v_t$) | $v_t = x_1 - x_0$ | Constant straight-line velocity vector field |
| | Time Sampling ($t$) | $t \sim \mathcal{U}[10^{-5}, 1 - 10^{-5}]$ | Continuous dynamic time sampling per sample in RAM |
| | Noise Base Prior ($x_1$) | $x_1 \sim \mathcal{N}(0, \mathbf{I})$ | Fresh Gaussian noise drawn on-the-fly |
| | Training Loss Objective | Mean Squared Error (MSE) | Direct regression: $\mathcal{L}_{\text{CFM}} = \|v_\theta(x_t, t, c) - v_t\|_2^2$ |
| **Backbone (DiT-Air)** | Trainable Parameters | **32,703,760** (32.70M) | Parameter-efficient transformer for domain automotive synthesis |
| | Depth (Transformer Layers) | `12` blocks | Deep hierarchical representation (pose $\to$ body $\to$ reflections) |
| | Hidden Dimension ($d$) | `384` | ViT-Small capacity ($d_{\text{model}}$) |
| | Attention Heads | `6` heads (dim 64) | Multi-head self-attention aligned with Metal SIMD lanes |
| | MLP Expansion Ratio | `4.0` ($1,536$ dim) | Dense feed-forward expansion with GELU activation |
| | Spatial Patch Size ($p$) | `2 x 2` | Latent $32 \times 32 \to 16 \times 16 = 256$ visual tokens |
| | Linguistic Conditioning | CLIP ViT-L/14 ($77 \times 512$) | Single-stream joint attention sequence |
| | Positional Embeddings | 2D Rotary (2D RoPE) | Preserves rigid 2D planar automotive spatial geometry |
| | Query-Key Normalization | RMSNorm QK-Norm | Stabilizes pre-attention dot-product magnitudes |
| | Conditioning Modulation | AdaLN-Zero | Time/prompt adaptive layer normalization zero-initialized |
| | Transformer Dropout | `0.0` | Strictly zero; prevents blurred velocity vectors |
| **Optimization** | Optimizer | AdamW | Decoupled weight decay optimization |
| | Peak Learning Rate | **$1 \times 10^{-4}$** ($0.0001$) | Standard optimal rate for Diffusion Transformers |
| | AdamW Betas | $(\beta_1 = 0.9, \beta_2 = 0.999)$ | Standard momentum coefficients |
| | Weight Decay | $1 \times 10^{-2}$ ($0.01$) | Regularization against parameter drift |
| | Linear Warmup | **500 steps** | Stabilizes attention layers against early random gradients |
| | Learning Rate Schedule | Half-Cosine Annealing | Decays smoothly to $5\%$ of peak LR over 100 epochs |
| | Gradient Clipping | `1.0` max $\ell_2$-norm | Prevents gradient explosion on MPS |
| | CFG Conditioning Dropout | **10%** ($p = 0.10$) | Random null text replacement for Classifier-Free Guidance |
| | Exponential Moving Average | $\gamma = 0.9999$ | High-fidelity shadow weights maintained in CPU RAM |

- **Hardware Execution Batching:** Physical micro-batch $32$ with $2$ gradient accumulation steps, yielding an effective batch size of $64$ samples per parameter update on Apple Silicon MPS.
- **Worker Allocation:** $8$ persistent CPU DataLoader workers prefetching in RAM ahead of MPS GPU execution.

---

## 6. Stage 4: Continuous Reverse Euler ODE Sampler

### 6.1 Reverse Flow Solver
Generation is formulated as integrating the continuous Ordinary Differential Equation backwards in time from $t = 1.0$ to $t = 0.0$:
$$\frac{d x_t}{d t} = v_\theta(x_t, t, c)$$

Using an explicit Euler discretization with $N = 25$ steps ($\Delta t = \frac{1.0}{N} = 0.04$):
1. Initialize latent state with pure standard Gaussian noise: $x_{1.0} \sim \mathcal{N}(0, \mathbf{I})$.
2. For integration steps $k = 0, \dots, N-1$ at time $t = 1.0 - k \cdot \Delta t$:
   - Evaluate conditional velocity: $v_{\text{cond}} = v_\theta(x_t, t, c)$
   - Evaluate unconditional velocity: $v_{\text{uncond}} = v_\theta(x_t, t, c_{\text{null}})$
   - Extrapolate guided velocity with guidance scale $w \in [1.5, 3.5]$:
     $$v_{\text{guided}} = v_{\text{uncond}} + w \cdot (v_{\text{cond}} - v_{\text{uncond}})$$
   - Step backwards in time:
     $$x_{t - \Delta t} = x_t - \Delta t \cdot v_{\text{guided}}$$
3. At $t = 0.0$, $x_0 \in \mathbb{R}^{4 \times 32 \times 32}$ is the generated clean latent representation.

### 6.2 Visual Decoding
The clean latent is unscaled and passed through the Stability AI VAE decoder:
$$z = \frac{x_0}{0.18215}$$
$$\text{Output}_{\text{RGB}} = \text{clamp}\left(\frac{\mathcal{D}_{\text{VAE}}(z) + 1.0}{2.0}, \, 0.0, \, 1.0\right) \in \mathbb{R}^{3 \times 256 \times 256}$$

---

## 7. Model Training Execution Command
To launch Stage 3 canonical dynamic flow training on Apple Silicon MPS:
```bash
python3 -u step_3_train/train.py \
  --bucket_dir data/buckets/bucket_256 \
  --epochs 100 \
  --micro_batch_size 32 \
  --grad_accum_steps 2 \
  --num_workers 6 \
  --learning_rate 1e-4 \
  --warmup_steps 500 \
  --cfg_dropout_prob 0.10 \
  --ema_decay 0.9999 \
  2>&1 | tee logs/train.log
```
