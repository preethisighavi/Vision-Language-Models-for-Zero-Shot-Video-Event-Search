# Exploratory Data Analysis (EDA): Automotive Diffusion Datasets

This document provides a comprehensive exploratory analysis of the four image-text datasets prepared for diffusion model training on Apple Silicon.

---

## 1. Executive Summary Table

| Metric | `car_images_extracted` | `fine_t2i_ml` | `stanford_cars_ml` | `flux_ml` (Legacy) / `flux_cars_bg` (In-Progress) |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Domain** | Synthetic/Studio Cars | General Visuals | Real-World Cars | Rich Text / Aesthetics (Filtered to Cars) |
| **Disk Size** | **3.85 GB** | **3.02 GB** | **1.07 GB** | **~3.0 GB** target (was 201.95 GB) |
| **Exact Count** | **63,652 images** | **40,000 images** | **8,144 images** | **40,000 images** (target subset) |
| **Format** | `.jpg` + `metadata.jsonl` | `.jpg` + `metadata.jsonl` | `.jpg` + `metadata.jsonl` | `.jpg` + `metadata.jsonl` |
| **Native Resolution** | 1024×1024 | 512×512 (shrink-on-load) | Variable (300–2800px) | 512×512 (shrink-on-load) |
| **Square Aspect Ratio** | 100.0% | 100.0% | 0.7% (98.8% Landscape) | 100.0% |
| **Car Relevance** | 100.0% (Dedicated) | 1.8% (General) | 100.0% (Dedicated) | 100.0% (Regex Filtered) |
| **Median Caption Length** | 52 words | 38 words | 7 words | ~45 words |
| **Solid Border Corners** | 100.0% (Studio Renders) | 12.8% | 16.6% | 23.2% |

---

## 2. Dataset Deep Dives

### A. `car_images_extracted` (High-Quality 3D Rendered & Studio Cars)
- **Path:** `./data/car_images_extracted`
- **Total Images:** 63,652 (62,027 train / 1,625 test)
- **Disk Size:** 3.85 GB
- **Image Characteristics:**
  - 100% square aspect ratio (`512x512` / `1024x1024`).
  - 99.5% with `min(w, h) >= 512`.
  - **100% solid/uniform corner patches:** Images are studio 3D renders with clean white/grey/black infinity-cove studio backdrops.
- **Caption Quality:**
  - **Median Word Count:** 52 words (rich, highly detailed vehicular descriptions).
  - **Non-ASCII Characters:** 27.1% (accented car names like *coupé*, German/Italian brand nomenclature, panel specifications).
  - **Sample Captions:**
    > *"A 3D rendered image. High-angle 3/4 front view of a red Mazda 3 hatchback. Sleek, flowing body shape with a low-slung profile. Prominent grille with mesh detailing. Slim LED headlights & taillights. Dark grey, multi-spoke alloy wheels. Glossy paint finish, subtle reflections. Black roof & window trim."*
    >
    > *"Alfa Romeo 145 (1994-2000) 3-door hatchback, metallic copper red. Low front 3/4 view. Black plastic bumper & grille w/ central Alfa Romeo badge & '145' script. Clear headlight clusters, fog lamps. Silver alloy wheels. Distinctive cut-off dashboard visible through glass."*

---

### B. `fine_t2i_ml` (General Visual Concept Regularization)
- **Path:** `./data/fine_t2i_ml`
- **Total Images:** 40,000 (standardized 512×512)
- **Disk Size:** 3.02 GB
- **Image Characteristics:**
  - 100% square (`512x512`, Lanczos shrink-on-load).
  - 0% under 256px.
  - Uniform corner patches: 12.8% (typical photographic vignetting or solid skies).
- **Caption Quality:**
  - **Car Relevance:** 1.8% automotive terms (functions as an excellent negative/regularization distribution against catastrophic forgetting).
  - **Median Word Count:** 38 words.
  - **Max Word Count:** 129 words.
  - **Non-ASCII Characters:** 0.9% (clean English text).
  - **Sample Captions:**
    > *"A close-up, long-exposure photograph of a river cascading over large, smooth rocks. The water is blurred, creating a silky texture and vibrant blue hues, contrasting with the dark, rugged rocks."*
    >
    > *"A stunning night sky illuminated by the vibrant green aurora borealis, with a mountain range in the foreground, partially covered in snow, and a still lake reflecting the celestial display."*

---

### C. `stanford_cars_ml` (Real-World Fine-Grained Photography)
- **Path:** `./data/stanford_cars_ml`
- **Total Images:** 8,144 (7,737 train / 407 val)
- **Disk Size:** 1.07 GB
- **Image Characteristics:**
  - **98.8% Landscape Aspect Ratio** (standard camera aspect ratio ~1.5:1).
  - 22.1% low-resolution raw images (`min(w, h) < 256`), 28.9% `min(w, h) >= 512`.
  - Corner standard deviation < 10 in only 16.6% (real-world textured outdoor backgrounds, parking lots, streets).
- **Caption Quality:**
  - **Median Word Count:** 7 words (short BLIP captions).
  - **Format:** Descriptive natural scene summaries (e.g., *"a red car parked in front of a building"*).
  - **Car Relevance:** 100% automotive.

---

### D. `flux_cars_bg` (In-Progress: FLUX-Reason-6M Automotive Subset)
- **Path:** `./data/flux_cars_bg`
- **Target Size:** 40,000 images (~3.0 GB)
- **Replacement Reason:** Replaced the legacy uncurated 202 GB `flux_ml` (which contained 1M general web images with low car density) with a high-density, column-projected car subset.
- **Filtering Rules:**
  - Strict inclusion of 40+ vehicle terms (supercar, coupe, roadster, widebody, specific makes).
  - Exclusion of non-photographic artifacts (cartoons, watercolor, toy cars, cable cars).
  - High-resolution shrink-on-load to `512x512` JPEGs with prioritized multi-layer English captions (`caption_entity` → `caption_composition` → `caption_detail`).

---

## 3. Training Strategy & Dataset Balancing Recommendations

1. **Curriculum Mixing Ratio:**
   - **60% `car_images_extracted`:** Dominant source for pristine car geometry, reflection physics, and clean studio rendering.
   - **25% `flux_cars_bg`:** Crucial for diverse outdoor environments, high-dynamic-range lighting, and complex road scenes.
   - **10% `stanford_cars_ml`:** Real-world fine-grained makes and vintage models.
   - **5% `fine_t2i_ml`:** Prior-preservation regularization (prevents the diffusion backbone from collapsing all text tokens into cars).

2. **Resolution & Aspect Bucketing:**
   - All processed subsets (`car_images`, `fine_t2i`, and `flux_cars_bg`) are pre-cropped and standardized to square `512x512`, eliminating the need for expensive dynamic aspect ratio padding during batch collating on Apple Silicon unified memory.
