# Spartan Search

Type what happens in a video ("a man is cooking pasta") and get a ranked list of videos, each opened at the seconds that match. Users can upload their own videos, compare two models side by side, and see benchmark results.

DATA 298B, Team 1, San José State University. Linear: 298-20 (Website), 298-46 (Search API), 298-47 (Search website). 298-49 (Ensemble ranker) plugs in through `ModelAdapter.fuse` / a new adapter; 298-48 and 298-50 (deploy) are not done yet.

For local testing, Search and Compare use Spartan VLM and the `internvl` option backed by an InternVideo2-CLIP ONNX export. Uploaded videos are the only dataset shown in the UI. The benchmark page still shows the saved research evaluation results.

## Quick start

**Local run** (needs Python, Node, and ffmpeg):

```bash
# backend
cd spartan-search/backend
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/uvicorn app.main:app --port 8000

# frontend (second terminal)
cd spartan-search/frontend
npm install
npm run dev                                    # http://localhost:5173, proxies /api to :8000
```

Open http://localhost:5173, click **Upload videos**, and select one or more MP4, MOV, or WebM files. Library shows "Waiting to process", "Processing video", or "Ready to search". Search and Compare use those uploaded files. Without `REDIS_URL`, uploads are processed inside the API process.

The Spartan source is read from `models/SpartanVLM/` in the repository, with an older sibling-folder layout supported as a fallback. Checkpoint weights and InternVideo2-CLIP ONNX exports are excluded from Git. Set `SPARTAN_MODEL_DIR`, `SPARTAN_CHECKPOINT`, `INTERNVL_VISION_ONNX`, `INTERNVL_TEXT_ONNX`, and `INTERNVL_TOKENIZER_DIR` to their local paths before running the real models. The InternVideo2-CLIP `.safetensors` fine-tuned checkpoint is separate and is not used by this ONNX inference path. The Docker configuration does not mount local model folders by default.

**Tests**

```bash
cd backend && .venv/bin/python -m pytest -q    # 19 tests, incl. the plug-in boundary test
cd frontend && npm test && npm run typecheck   # 12 tests
```

## Layout

```
spartan-search/
├─ backend/
│  ├─ app/
│  │  ├─ api/        catalog (health, models, collections), search, videos (stream, thumbnail),
│  │  │              uploads (POST /videos, jobs), explore (localize, compare, benchmarks, feedback), admin
│  │  ├─ models/     ← the model layer: base.py (ModelAdapter), registry.py, local_models.py
│  │  ├─ index/      VectorIndex protocol, numpy_index.py (default), chroma/pinecone stubs
│  │  ├─ store/      feature_store.py (per-window frame features), media_store.py (videos, thumbnails)
│  │  ├─ services/   search, localize, ingest, compare, benchmarks, library import, ffmpeg helpers
│  │  ├─ db/         SQLModel tables (Postgres-compatible), session
│  │  └─ worker/     RQ tasks + queue fallback
│  ├─ models.yaml    model registry
│  ├─ benchmarks_meta.yaml   protocol/notes for rows in results/model_results.csv
│  ├─ seed/          python -m seed
│  └─ tests/
├─ frontend/         React 18 + TypeScript + Vite + Tailwind + TanStack Query
│  └─ src/{app,pages,components,hooks,api,lib,styles}
├─ docker-compose.yml
└─ .env.example
```

## How to plug in a model

The frontend never knows which model runs, and the API only talks to models through `ModelAdapter` (`backend/app/models/base.py`). The platform does decoding, frame sampling, windowing, indexing, grouping and logging. An adapter only does the maths:

| Method | Called when | Returns |
| --- | --- | --- |
| `load()` | first use (or startup if `PRELOAD_MODELS=true`) | – |
| `encode_text(texts)` | every search | `TextEncoding`: L2-normalised embedding (+ optional token states) |
| `encode_window(frames, times, context=None)` | indexing; `frames` is `(T, 224, 224, 3)` uint8 RGB | `WindowEncoding`: embedding for the index + per-frame features |
| `rerank(text, candidates)` | search, if `supports_rerank` | one score per candidate |
| `localize(text, frame_features, frame_times)` | search / video detail, if `supports_localize` | spans + per-frame saliency |
| `fuse(stage1, rerank)` | every result | 0–1 display score |

Steps:

1. Implement a class matching `ModelAdapter`; `local_models.py` contains the two current adapters.
2. Add or enable it in `backend/models.yaml`. `params` are passed to its constructor.
3. Upload videos in the UI; ingestion builds an index for each enabled model.

Each `(model, collection)` gets its own index, so models never mix. Until a model's index is built, searching it returns `409 index_not_ready`, and the UI shows a banner.

**Score fusion / ensemble (298-49):** an ensemble can be written as one more adapter that wraps several others and combines their scores in `rerank` / `fuse`. No other code changes are needed.

## Adding a real video library

Video libraries are just collections. Two ways to fill one:

- **Seed folder:** put clips in `DATA_DIR/seed/<collection-id>/`, optionally with a `metadata.csv` (`video_id, title, collection, source, license, captions`), and run `python -m seed`. Clips that are already indexed are skipped; use `--force` to redo them.
- **Admin API:** `POST /api/v1/admin/collections` `{id, name, description}` creates a collection, then `POST /api/v1/admin/import` `{collection, path}` indexes a folder on the server in the background. Poll `GET /api/v1/jobs/{job_id}`.

`captions` (separated by `|`) are optional ground truth. When a Compare query exactly matches a caption, that video gets the "Correct" badge.

## API

All endpoints are under `/api/v1`. The OpenAPI spec is at `/openapi.json`, and the frontend types in `frontend/src/api/schema.d.ts` are generated from it with `npm run gen:api`. Errors are always `{"error": {"code", "message"}}`.

`GET /health` · `GET /models` · `GET /collections` · `POST /search` · `POST /search/compare` · `GET /videos` · `GET /videos/{id}` · `GET /videos/{id}/stream` (Range, 206) · `GET /videos/{id}/thumbnail?t=` · `POST /videos/{id}/localize` · `POST /videos` (upload, 202) · `GET /jobs/{id}` · `DELETE /videos/{id}` · `GET /benchmarks` · `POST /feedback` · `POST /admin/reindex` · `GET /admin/stats` · `POST /admin/collections` · `POST /admin/import`

Admin endpoints need `X-Admin-Key`. Uploads need `X-Upload-Key` if `DEMO_UPLOAD_KEY` is set. Search is limited to 60 requests per minute per IP, and local uploads to 100 per hour per IP. `SITE_PASSWORD` turns on basic auth for the whole API.

## Decisions where the spec left room

- **`encode_window` takes an optional `context`** (video id, window id, title). Real models should ignore it; the mock needs titles to produce sensible orderings without reading pixels.
- **Two local models are enabled** (`spartan-vlm`, `internvl`). The mock and CLIP stubs remain in the codebase for development but are not registered in the app.
- **Benchmarks:** `results/model_results.csv` has no `protocol`/`notes` columns yet, so they come from `benchmarks_meta.yaml`, or from those columns if they are added later. Top-1/Top-5 accuracy duplicate R@1/R@5 and are dropped; `avg_query_latency_sec` is shown as `latency_ms`.
- **Upload windows** use the default model's `window_seconds`/`window_stride`. Library clips of 60 s or less are one window.
- **Saliency** is resampled to 1 value per second over the whole video.
- **Rate limits** are kept in memory. That is fine for one API process; move them to Redis if the API is scaled out.
- **Uploads are shared**: they are visible to everyone in the `uploads` collection. `videos.owner_session` exists for private uploads later.

## Not done yet

- A production model packaging and deployment path, plus the Chroma and Pinecone index backends (stubs).
- Deployment (298-48 API, 298-50 website). The API image is CPU-only and has a health check; the frontend has a static `prod` build target (`docker build --target prod`).
- Dark mode is in the nav (moon / sun). It follows the system setting until you pick one, then remembers the choice.
- Lighthouse has not been run yet.
