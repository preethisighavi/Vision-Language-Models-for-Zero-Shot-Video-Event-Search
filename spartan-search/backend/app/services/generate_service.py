"""Wan 2.1 text-to-video generation service (standard quality preset)."""

from __future__ import annotations

import gc
import json
import logging
import os
import random
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import BackgroundTasks
from sqlmodel import Session, select

from app.config import get_settings
from app.db.tables import Job, Video
from app.errors import ApiError
from app.models.registry import get_registry
from app.observability import GENERATION_DURATION, GENERATION_REQUESTS
from app.schemas.api import GenerateAccepted, GeneratedVideo, UploadAccepted
from app.services import media
from app.services.ingest_service import UPLOADS, new_id, update_job
from app.store.media_store import MediaStore
from app.worker import tasks
from app.worker.queue import enqueue

log = logging.getLogger(__name__)

WAN_MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
WAN_MODEL_KEY = "wan2.1-t2v-1.3b"
WAN_MODEL_LABEL = "Wan 2.1 (T2V-1.3B)"
STANDARD_QUALITY = "standard"
STANDARD_QUALITY_LABEL = "Standard (480p · 17 frames)"
STANDARD_WIDTH = 832
STANDARD_HEIGHT = 480
STANDARD_NUM_FRAMES = 17
STANDARD_FPS = 8
STANDARD_STEPS = 25
STANDARD_GUIDANCE = 5.0
STANDARD_SHIFT = 3.0

DEFAULT_NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, "
    "images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, "
    "incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, "
    "misshapen limbs, fused fingers, still picture, messy background, three legs, many people "
    "in the background, walking backwards"
)

_META_LOCK = threading.Lock()
_PIPELINE_LOCK = threading.Lock()
_PIPELINE: Any = None
_PIPELINE_DEVICE: str | None = None
_CUSTOM_RUNNER: Callable[[str, str, int, Callable[[int, int], None]], Any] | None = None


def set_runner_for_tests(runner: Callable[[str, str, int, Callable[[int, int], None]], Any] | None) -> None:
    """Override Wan 2.1 inference during tests without loading weights."""
    global _CUSTOM_RUNNER
    _CUSTOM_RUNNER = runner


def _gen_dir() -> Path:
    root = get_settings().media_dir / "generated"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _meta_path(gen_id: str) -> Path:
    return _gen_dir() / f"{gen_id}.json"


def video_file_path(gen_id: str) -> Path:
    return _gen_dir() / f"{gen_id}.mp4"


def thumb_file_path(gen_id: str) -> Path:
    return _gen_dir() / f"{gen_id}.jpg"


def _write_meta(gen_id: str, data: dict[str, Any]) -> None:
    path = _meta_path(gen_id)
    tmp = path.parent / f".{path.name}.tmp"
    with _META_LOCK:
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(path)


def _read_meta(gen_id: str) -> dict[str, Any] | None:
    path = _meta_path(gen_id)
    if not path.exists():
        return None
    with _META_LOCK:
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            log.warning("corrupt generated metadata %s", path)
            return None


def _update_meta(gen_id: str, **fields: Any) -> dict[str, Any] | None:
    path = _meta_path(gen_id)
    with _META_LOCK:
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        data.update(fields)
        tmp = path.parent / f".{path.name}.tmp"
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(path)
        return data


def _to_schema(data: dict[str, Any]) -> GeneratedVideo:
    gen_id = data["id"]
    ready = data.get("status") == "ready" and video_file_path(gen_id).exists()
    has_thumb = ready and thumb_file_path(gen_id).exists()
    prefix = "/api/v1"
    return GeneratedVideo(
        id=gen_id,
        job_id=data["job_id"],
        prompt=data["prompt"],
        negative_prompt=data.get("negative_prompt") or DEFAULT_NEGATIVE_PROMPT,
        seed=int(data.get("seed", 0)),
        model=data.get("model", WAN_MODEL_KEY),
        model_label=data.get("model_label", WAN_MODEL_LABEL),
        quality=data.get("quality", STANDARD_QUALITY),
        quality_label=data.get("quality_label", STANDARD_QUALITY_LABEL),
        width=int(data.get("width", STANDARD_WIDTH)),
        height=int(data.get("height", STANDARD_HEIGHT)),
        num_frames=int(data.get("num_frames", STANDARD_NUM_FRAMES)),
        fps=int(data.get("fps", STANDARD_FPS)),
        steps=int(data.get("steps", STANDARD_STEPS)),
        guidance_scale=float(data.get("guidance_scale", STANDARD_GUIDANCE)),
        duration=round(float(data.get("duration", STANDARD_NUM_FRAMES / STANDARD_FPS)), 2),
        status=data.get("status", "queued"),
        progress=float(data.get("progress", 0.0)),
        step_detail=data.get("step_detail", ""),
        error=data.get("error"),
        video_url=f"{prefix}/generate/{gen_id}/video" if ready else None,
        download_url=f"{prefix}/generate/{gen_id}/video?download=true" if ready else None,
        thumbnail_url=f"{prefix}/generate/{gen_id}/thumbnail" if has_thumb else None,
        library_video_id=data.get("library_video_id"),
        generation_time_sec=data.get("generation_time_sec"),
        created_at=datetime.fromisoformat(data["created_at"]),
    )


def create_generation(
    prompt: str,
    negative_prompt: str | None,
    seed: int | None,
    session: Session,
) -> GenerateAccepted:
    clean_prompt = prompt.strip()
    if len(clean_prompt) < 3:
        raise ApiError(422, "validation_error", "Describe the scene with at least 3 characters.")
    clean_neg = (negative_prompt or "").strip() or DEFAULT_NEGATIVE_PROMPT
    chosen_seed = seed if seed is not None else random.randint(0, 2_147_483_647)

    gen_id = new_id("gen")
    job_id = new_id("job")
    now_iso = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()

    record = {
        "id": gen_id,
        "job_id": job_id,
        "prompt": clean_prompt,
        "negative_prompt": clean_neg,
        "seed": chosen_seed,
        "model": WAN_MODEL_KEY,
        "model_label": WAN_MODEL_LABEL,
        "quality": STANDARD_QUALITY,
        "quality_label": STANDARD_QUALITY_LABEL,
        "width": STANDARD_WIDTH,
        "height": STANDARD_HEIGHT,
        "num_frames": STANDARD_NUM_FRAMES,
        "fps": STANDARD_FPS,
        "steps": STANDARD_STEPS,
        "guidance_scale": STANDARD_GUIDANCE,
        "duration": round(STANDARD_NUM_FRAMES / STANDARD_FPS, 2),
        "status": "queued",
        "progress": 0.05,
        "step_detail": "Queued for Wan 2.1 generation",
        "error": None,
        "library_video_id": None,
        "generation_time_sec": None,
        "created_at": now_iso,
    }
    _write_meta(gen_id, record)

    session.add(Job(
        id=job_id,
        video_id=None,
        kind="generate",
        status="queued",
        progress=0.05,
        step_detail="Queued for Wan 2.1 generation",
    ))
    session.commit()
    return GenerateAccepted(gen_id=gen_id, job_id=job_id, model=WAN_MODEL_KEY, quality=STANDARD_QUALITY)


def list_generated() -> list[GeneratedVideo]:
    items: list[GeneratedVideo] = []
    for path in _gen_dir().glob("gen_*.json"):
        data = _read_meta(path.stem)
        if data:
            items.append(_to_schema(data))
    items.sort(key=lambda item: item.created_at, reverse=True)
    return items


def get_generated(gen_id: str) -> GeneratedVideo:
    data = _read_meta(gen_id)
    if data is None:
        raise ApiError(404, "not_found", f"Generated video '{gen_id}' was not found.")
    return _to_schema(data)


def delete_generated(gen_id: str) -> None:
    data = _read_meta(gen_id)
    if data is None:
        raise ApiError(404, "not_found", f"Generated video '{gen_id}' was not found.")
    if data.get("status") in {"queued", "generating"}:
        raise ApiError(409, "generation_active", "Wait until generation finishes before deleting this clip.")
    for target in (video_file_path(gen_id), thumb_file_path(gen_id), _meta_path(gen_id)):
        target.unlink(missing_ok=True)


def _load_wan_pipeline() -> tuple[Any, str]:
    """Lazy-load Wan 2.1 T2V 1.3B pipeline using cached local weights when available."""
    global _PIPELINE, _PIPELINE_DEVICE
    if _PIPELINE is not None and _PIPELINE_DEVICE is not None:
        return _PIPELINE, _PIPELINE_DEVICE

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    import torch
    from diffusers import AutoencoderKLWan, FlowMatchEulerDiscreteScheduler, WanPipeline

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device != "cpu" else torch.float32

    def _from_pretrained(local_only: bool):
        vae = AutoencoderKLWan.from_pretrained(
            WAN_MODEL_ID,
            subfolder="vae",
            torch_dtype=torch.float32,
            local_files_only=local_only,
        )
        return WanPipeline.from_pretrained(
            WAN_MODEL_ID,
            vae=vae,
            torch_dtype=dtype,
            local_files_only=local_only,
        )

    try:
        pipe = _from_pretrained(local_only=True)
    except Exception:
        log.info("Wan 2.1 local cache incomplete; loading from Hugging Face Hub")
        pipe = _from_pretrained(local_only=False)

    pipe.scheduler = FlowMatchEulerDiscreteScheduler(shift=STANDARD_SHIFT)
    if device in {"mps", "cuda"}:
        pipe.enable_model_cpu_offload(device=device)
    _PIPELINE = pipe
    _PIPELINE_DEVICE = device
    return _PIPELINE, _PIPELINE_DEVICE


def _run_wan21(
    prompt: str,
    negative_prompt: str,
    seed: int,
    on_step: Callable[[int, int], None],
) -> Any:
    import torch

    pipe, device = _load_wan_pipeline()
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def _callback(_pipe: Any, step: int, _timestep: Any, callback_kwargs: dict[str, Any] | None = None):
        on_step(step + 1, STANDARD_STEPS)
        return callback_kwargs or {}

    try:
        output = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            height=STANDARD_HEIGHT,
            width=STANDARD_WIDTH,
            num_frames=STANDARD_NUM_FRAMES,
            num_inference_steps=STANDARD_STEPS,
            guidance_scale=STANDARD_GUIDANCE,
            generator=generator,
            callback_on_step_end=_callback,
        )
        return output.frames[0]
    finally:
        gc.collect()
        if device == "mps" and hasattr(torch, "mps"):
            try:
                torch.mps.empty_cache()
            except Exception:
                pass
        elif device == "cuda":
            torch.cuda.empty_cache()


def _normalize_rgb_frames(raw_frames: Any) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    for frame in raw_frames:
        arr = np.asarray(frame)
        if np.issubdtype(arr.dtype, np.floating):
            arr = (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8)
        elif arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        frames.append(np.ascontiguousarray(arr[..., :3]))
    if not frames:
        raise media.MediaError("Wan 2.1 produced zero video frames.")
    return frames


def _write_frames_mp4(raw_frames: Any, dest: Path, fps: int = STANDARD_FPS) -> None:
    """Encode RGB frames to seekable H.264 MP4 with yuv420p and +faststart."""
    frames = _normalize_rgb_frames(raw_frames)
    height, width = frames[0].shape[:2]
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp.mp4")

    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(fps),
        "-i", "pipe:0",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(tmp),
    ]
    payload = b"".join(frame.tobytes() for frame in frames)
    try:
        proc = subprocess.run(cmd, input=payload, capture_output=True, timeout=180, check=False)
    except FileNotFoundError as exc:
        raise media.MediaError("ffmpeg is not installed") from exc
    except subprocess.TimeoutExpired as exc:
        tmp.unlink(missing_ok=True)
        raise media.MediaError("MP4 encoding timed out") from exc
    if proc.returncode != 0:
        tmp.unlink(missing_ok=True)
        tail = proc.stderr.decode("utf-8", "ignore").strip().splitlines()[-1:] or ["ffmpeg failed"]
        raise media.MediaError(tail[0])
    tmp.replace(dest)


def run_generation(gen_id: str, job_id: str) -> None:
    """Background worker entrypoint that generates an MP4 clip with Wan 2.1."""
    record = _read_meta(gen_id)
    if record is None:
        update_job(job_id, status="failed", error="Generation record missing", step_detail="Failed")
        return

    t0 = time.perf_counter()

    def _sync(status: str, progress: float, detail: str) -> None:
        update_job(job_id, status=status, progress=round(progress, 3), step_detail=detail)
        _update_meta(gen_id, status="generating" if status == "generating" else status,
                     progress=round(progress, 3), step_detail=detail)

    try:
        _sync("generating", 0.08, "Waiting for Wan 2.1 GPU/MPS lock")
        with _PIPELINE_LOCK:
            _sync("generating", 0.14, "Loading Wan 2.1 model")

            def _on_step(step_num: int, total_steps: int) -> None:
                frac = 0.18 + 0.74 * (step_num / max(total_steps, 1))
                _sync("generating", frac, f"Denoising step {step_num}/{total_steps}")

            runner = _CUSTOM_RUNNER or _run_wan21
            frames = runner(record["prompt"], record["negative_prompt"], int(record["seed"]), _on_step)

        _sync("generating", 0.94, "Encoding playable MP4 video")
        out_mp4 = video_file_path(gen_id)
        _write_frames_mp4(frames, out_mp4, fps=STANDARD_FPS)
        info = media.probe(out_mp4)
        try:
            thumb_t = min(info.duration * 0.25, max(info.duration - 0.1, 0.0))
            media.extract_thumbnail(out_mp4, thumb_t, thumb_file_path(gen_id), width=480)
        except media.MediaError:
            log.warning("thumbnail extraction failed for %s", gen_id)

        elapsed = round(time.perf_counter() - t0, 1)
        _update_meta(
            gen_id,
            status="ready",
            progress=1.0,
            step_detail="Video ready",
            duration=round(info.duration, 2),
            width=info.width or STANDARD_WIDTH,
            height=info.height or STANDARD_HEIGHT,
            generation_time_sec=elapsed,
            error=None,
        )
        update_job(job_id, status="indexed", progress=1.0, step_detail="Video ready")
        GENERATION_REQUESTS.labels(status="ready").inc()
        GENERATION_DURATION.observe(elapsed)
    except Exception as exc:
        log.exception("Wan 2.1 generation failed for %s", gen_id)
        message = str(exc) or "Generation failed."
        _update_meta(gen_id, status="failed", progress=0.0, step_detail="Failed", error=message[:300])
        update_job(job_id, status="failed", error=message[:300], step_detail="Failed")
        GENERATION_REQUESTS.labels(status="failed").inc()
        raise


def save_generated_to_library(gen_id: str, background: BackgroundTasks, session: Session) -> UploadAccepted:
    """Copy a ready Wan 2.1 clip into uploaded Library videos and queue search indexing."""
    record = _read_meta(gen_id)
    if record is None:
        raise ApiError(404, "not_found", f"Generated video '{gen_id}' was not found.")
    mp4 = video_file_path(gen_id)
    if record.get("status") != "ready" or not mp4.exists():
        raise ApiError(409, "generation_not_ready", "Wait until the generated video is ready before saving.")

    existing_vid = record.get("library_video_id")
    if existing_vid:
        existing_video = session.get(Video, existing_vid)
        if existing_video is not None and existing_video.status != "failed":
            existing_job = session.exec(
                select(Job).where(Job.video_id == existing_vid).order_by(Job.created_at.desc())
            ).first()
            return UploadAccepted(video_id=existing_vid, job_id=existing_job.id if existing_job else new_id("job"))

    selected_model = get_registry().default_id
    if not selected_model or not get_registry().has(selected_model):
        raise ApiError(404, "unknown_model", "No default search model is configured.")

    info = media.probe(mp4)
    video_id = new_id("up")
    job_id = new_id("job")
    dest = MediaStore().upload_path(video_id, ".mp4")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(mp4, dest)

    session.add(Video(
        id=video_id,
        collection=UPLOADS,
        title=record["prompt"][:120],
        duration=info.duration,
        width=info.width or STANDARD_WIDTH,
        height=info.height or STANDARD_HEIGHT,
        source="Wan 2.1 generated",
        license="Generated locally with Wan 2.1",
        status="queued",
    ))
    session.add(Job(
        id=job_id,
        video_id=video_id,
        kind="ingest",
        status="queued",
        progress=0.05,
        step_detail="Waiting for search indexing",
    ))
    session.commit()
    _update_meta(gen_id, library_video_id=video_id)
    enqueue(background, tasks.ingest_video, video_id, str(dest), job_id, selected_model)
    return UploadAccepted(video_id=video_id, job_id=job_id)
