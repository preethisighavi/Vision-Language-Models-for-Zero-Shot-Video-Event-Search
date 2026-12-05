# Video Generative Model Evaluation Metrics & Benchmarks

**Model Evaluated:** `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` (1.3 Billion parameters, `FlowMatchEulerDiscreteScheduler(shift=3.0)`, `832×480`)
**Primary Paper:** *Wan: Open and Advanced Large-Scale Video Generative Models* ([`arXiv:2503.20314`](https://arxiv.org/abs/2503.20314))
**Benchmark Paper:** *VBench: Comprehensive Benchmark Suite for Video Generative Models* ([`arXiv:2311.17982`](https://arxiv.org/abs/2311.17982))

---

## 1. Datasets Used for Evaluation

* **What the Research Paper Used:**
  * **VBench Prompt Suite (`arXiv:2311.17982`):** 946 standardized text prompts (5 videos per prompt = 4,730 generated videos) covering 16 quality and text-alignment dimensions.
  * **Wan-Bench (`arXiv:2503.20314`):** Alibaba's internal evaluation prompt suite (not publicly released).
* **What We Are Using (Step 0 Baseline & After Dataset Pull):**
  * **Step 0 Baseline Prompts (Pre-Training Check):** Two local test prompts at `832×480`, 17 frames (`"A red sports car driving smoothly down a wet city street at sunset, cinematic lighting"` and `"Ocean waves crashing gently onto a sandy beach at golden hour, realistic"`).
  * **After Dataset Pull (Distribution Comparison):** Real video-caption test sets from **OpenVid-1M** (300+ clips), **MSVD**, and **MSR-VTT** for computing **FVD** and **FID** against real footage.

---

## 2. All Evaluation Metrics (Paper, Meaning, Paper Benchmark vs. Our Step 0 Findings)

### 1. Subject Consistency
* **Paper:** *VBench* ([`arXiv:2311.17982`](https://arxiv.org/abs/2311.17982)), powered by **DINO ViT-B/16** (*Caron et al., [`arXiv:2104.14294`](https://arxiv.org/abs/2104.14294)*).
* **What It Is & What It Tells Us:** Checks whether the main object (like a car) stays the *same* object across all frames without morphing. Scale is `0.0` to `1.0` (**higher is better**).
* **Paper Benchmark (`Wan2.1-T2V-1.3B`):** Part of Wan2.1's **85.30%** VBench Quality Score.
* **Our Step 0 Finding (`832×480`):** **`0.9894`** (`car_driving`) | **`0.9807`** (`ocean_waves`).

---

### 2. Background Consistency
* **Paper:** *VBench* ([`arXiv:2311.17982`](https://arxiv.org/abs/2311.17982)), powered by **CLIP ViT-B/32** (*Radford et al., [`arXiv:2103.00020`](https://arxiv.org/abs/2103.00020)*).
* **What It Is & What It Tells Us:** Checks whether the background scene (street, buildings, sky, beach) stays stable across frames without suddenly shifting. Scale is `0.0` to `1.0` (**higher is better**).
* **Paper Benchmark (`Wan2.1-T2V-1.3B`):** Part of Wan2.1's **85.30%** VBench Quality Score.
* **Our Step 0 Finding (`832×480`):** **`0.9966`** (`car_driving`) | **`0.9989`** (`ocean_waves`).

---

### 3. Temporal Flickering
* **Paper:** *VBench* ([`arXiv:2311.17982`](https://arxiv.org/abs/2311.17982)).
* **What It Is & What It Tells Us:** Measures frame-to-frame pixel stability (`1 - mean_abs_diff`) to detect strobing or shimmer between consecutive frames. Scale is `0.0` to `1.0` (**higher is better**).
* **Paper Benchmark (`Wan2.1-T2V-1.3B`):** Part of Wan2.1's **85.30%** VBench Quality Score.
* **Our Step 0 Finding (`832×480`):** **`0.9741`** (`car_driving`) | **`0.9720`** (`ocean_waves`).

---

### 4. Motion Smoothness
* **Paper:** *VBench* ([`arXiv:2311.17982`](https://arxiv.org/abs/2311.17982)), powered by **RAFT Optical Flow** (*Teed & Deng, [`arXiv:2003.12039`](https://arxiv.org/abs/2003.12039)*).
* **What It Is & What It Tells Us:** Measures whether motion flows smoothly like real camera movement rather than stuttering. Scale is `0.0` to `1.0` (**higher is better**).
* **Paper Benchmark (`Wan2.1-T2V-1.3B`):** Part of Wan2.1's **85.30%** VBench Quality Score.
* **Our Step 0 Finding (`832×480`):** **`0.4201`** (`car_driving`, fast moving car) | **`0.7149`** (`ocean_waves`).

---

### 5. Dynamic Degree
* **Paper:** *VBench* ([`arXiv:2311.17982`](https://arxiv.org/abs/2311.17982)), powered by **RAFT Optical Flow** (*Teed & Deng, [`arXiv:2003.12039`](https://arxiv.org/abs/2003.12039)*).
* **What It Is & What It Tells Us:** Measures how much real movement happens so the model cannot cheat with a frozen static picture (**higher = more movement; `0.0` = frozen**).
* **Paper Benchmark (`Wan2.1-T2V-1.3B`):** Part of Wan2.1's **85.30%** VBench Quality Score.
* **Our Step 0 Finding (`832×480`):** **`4.8893`** (`car_driving`, strong motion!) | **`1.1248`** (`ocean_waves`).

---

### 6. CLIPScore (Text-to-Video Alignment)
* **Paper:** *CLIPScore: A Reference-free Evaluation Metric for Image Captioning* (*Hessel et al., EMNLP 2021, [`arXiv:2104.08718`](https://arxiv.org/abs/2104.08718)*); also used in *VBench* (`arXiv:2311.17982`) and *EvalCrafter* (`arXiv:2310.11440`).
* **What It Is & What It Tells Us:** Measures how accurately the video matches the words in your text prompt (**higher is better**).
* **Paper Benchmark (`Wan2.1-T2V-1.3B`):** **80.09%** VBench Semantic Score.
* **Our Step 0 Finding (`832×480`):** **`0.8149`** (`car_driving`) | **`0.6775`** (`ocean_waves`).

---

### 7. Inception Score (IS)
* **Paper:** *Improved Techniques for Training GANs* (*Salimans et al., NeurIPS 2016, [`arXiv:1606.03498`](https://arxiv.org/abs/1606.03498)*), powered by **Inception-v3**.
* **What It Is & What It Tells Us:** Measures object clarity and diversity across frames (**higher is better**; on a single 17-frame clip of one scene, IS stays near `1.0–1.5`).
* **Our Step 0 Finding (`832×480`):** **`1.0106`** (`car_driving`) | **`1.0514`** (`ocean_waves`).

---

### 8. Aesthetic Quality & Imaging Quality
* **Paper:** *VBench* ([`arXiv:2311.17982`](https://arxiv.org/abs/2311.17982)), powered by **LAION Aesthetic Predictor** and **MUSIQ** (*Ke et al., ICCV 2021, [`arXiv:2108.05997`](https://arxiv.org/abs/2108.05997)*).
* **What They Are & What They Tell Us:** Aesthetic Quality scores framing/beauty (`0–10`); Imaging Quality scores technical sharpness/absence of blur (`0–100`).
* **Paper Benchmark (`Wan2.1-T2V-1.3B`):** Part of Wan2.1's **84.26%** Total VBench Score.

---

### 9. FVD (Fréchet Video Distance) & FID (Fréchet Inception Distance)
* **Papers:** *FVD* (*Unterthiner et al., [`arXiv:1812.01717`](https://arxiv.org/abs/1812.01717)*, using **I3D**); *FID* (*Heusel et al., [`arXiv:1706.08500`](https://arxiv.org/abs/1706.08500)*, using **Inception-v3**).
* **What They Are & What They Tell Us:** Compare a batch of generated videos/frames directly against a batch of **real videos** (**lower is better**).
* **Status:** Will be computed against our real reference datasets (**OpenVid-1M**, **MSVD**, **MSR-VTT**).

---

### 10. Prompt-Specific VBench Dimensions (8–15)
* **Paper:** *VBench* ([`arXiv:2311.17982`](https://arxiv.org/abs/2311.17982)).
* **Metrics:** **Object Class**, **Multiple Objects**, **Human Action**, **Color**, **Spatial Relationship**, **Scene**, **Appearance Style**, and **Temporal Style** — verify that specific words in a prompt appear accurately in the generated video.
