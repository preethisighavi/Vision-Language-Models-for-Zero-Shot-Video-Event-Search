"""Turns a registered video into playback media, windows, vectors and features."""

import logging
import uuid
from pathlib import Path

import numpy as np
from sqlmodel import select

from app.config import get_settings
from app.db.session import session_scope
from app.db.tables import Job, Video, Window, utcnow
from app.index.factory import get_index
from app.models.base import WindowContext, l2_normalize
from app.models.registry import get_registry
from app.observability import INGEST_JOBS
from app.services import media
from app.store.feature_store import FeatureStore
from app.store.media_store import MediaStore

log = logging.getLogger(__name__)

UPLOADS = "uploads"
TRIMMED_CLIP_MAX_SECONDS = 60.0


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def update_job(job_id: str | None, **fields) -> None:
    if not job_id:
        return
    with session_scope() as s:
        job = s.get(Job, job_id)
        if job is None:
            return
        for key, value in fields.items():
            setattr(job, key, value)
        job.updated_at = utcnow()
        s.add(job)
        s.commit()


def _set_video(video_id: str, **fields) -> None:
    with session_scope() as s:
        video = s.get(Video, video_id)
        if video is None:
            return
        for key, value in fields.items():
            setattr(video, key, value)
        s.add(video)
        s.commit()


def _window_settings() -> tuple[float, float]:
    registry = get_registry()
    adapter = registry.peek(registry.default_id) if registry.default_id else None
    if adapter is None:
        return 10.0, 5.0
    return float(adapter.window_seconds), float(adapter.window_stride)


def prepare_media(video_id: str, source: Path, job_id: str | None = None) -> list[Window]:
    """Transcode, probe, make posters and compute windows. Returns the windows."""
    store = MediaStore()
    update_job(job_id, status="decoding", progress=0.15, step_detail="Decoding and transcoding")
    playback = store.video_path(video_id)
    media.transcode_playback(source, playback)
    info = media.probe(playback)

    with session_scope() as s:
        video = s.get(Video, video_id)
        collection = video.collection if video else UPLOADS
        if video:
            video.duration, video.width, video.height = info.duration, info.width, info.height
            video.status = "processing"
            s.add(video)
            s.commit()

    try:
        media.extract_thumbnail(playback, min(info.duration * 0.25, max(info.duration - 0.1, 0)), store.poster_path(video_id))
        media.extract_sprite(playback, info.duration, store.sprite_path(video_id))
    except media.MediaError:
        log.warning("poster/sprite failed for %s", video_id)

    whole_clip = collection != UPLOADS and info.duration <= TRIMMED_CLIP_MAX_SECONDS
    window_seconds, stride = _window_settings()
    spans = media.compute_windows(info.duration, window_seconds, stride, whole_clip, video_path=playback)

    with session_scope() as s:
        for old in s.exec(select(Window).where(Window.video_id == video_id)).all():
            s.delete(old)
        s.commit()
        windows = [Window(id=f"{video_id}_w{i:03d}", video_id=video_id, start=a, end=b) for i, (a, b) in enumerate(spans)]
        s.add_all(windows)
        s.commit()
    update_job(job_id, progress=0.3, step_detail=f"{len(windows)} window(s)")
    return windows


def _frames_from_timeline(timeline_frames: np.ndarray | None, timeline_times: np.ndarray | None,
                          playback: Path, start: float, end: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    if timeline_frames is not None and timeline_times is not None:
        mask = (timeline_times >= start) & (timeline_times <= end)
        sub_f, sub_t = timeline_frames[mask], timeline_times[mask]
        if len(sub_f) >= 2:
            idx = np.clip(np.round(np.linspace(0, len(sub_f) - 1, n)).astype(int), 0, len(sub_f) - 1)
            return sub_f[idx], sub_t[idx]
    times = media.segment_times(start, end, n)
    return media.sample_window_frames(playback, start, end, n), times


def _embed_subclips(adapter, index, features: FeatureStore, model_id: str, collection: str, title: str,
                    video_id: str, windows: list[Window], duration: float, subclip_sec: float,
                    timeline_frames: np.ndarray | None, timeline_times: np.ndarray | None,
                    playback: Path, job_id: str | None, progress_range: tuple[float, float],
                    done_offset: int, total_work: int) -> int:
    """Encodes non-overlapping sub-clips once per video and maps them back onto each window."""
    n = int(adapter.frames_per_window)
    batch_encode = getattr(adapter, "encode_windows", None)
    eff_duration = max(float(duration), max((w.end for w in windows), default=0.0))

    sub_ranges: list[tuple[float, float]] = []
    t = 0.0
    while t < eff_duration - 0.1 or not sub_ranges:
        s_t = round(t, 3)
        e_t = round(min(eff_duration, t + subclip_sec), 3)
        if e_t - s_t < 0.25 and sub_ranges:
            break
        sub_ranges.append((s_t, max(e_t, s_t + 0.1)))
        t += subclip_sec

    sub_inputs = [
        _frames_from_timeline(timeline_frames, timeline_times, playback, s_t, e_t, n)
        for s_t, e_t in sub_ranges
    ]
    sub_embs: list[np.ndarray] = []
    sub_mids: list[float] = [round((s_t + e_t) / 2.0, 3) for s_t, e_t in sub_ranges]
    batch_size = 16
    for start_i in range(0, len(sub_inputs), batch_size):
        chunk = sub_inputs[start_i:start_i + batch_size]
        contexts = [
            WindowContext(video_id=video_id, window_id=f"{video_id}_sub{start_i + j}", title=title,
                          start=sub_ranges[start_i + j][0], end=sub_ranges[start_i + j][1])
            for j in range(len(chunk))
        ]
        if callable(batch_encode):
            encs = batch_encode([f for f, _ in chunk], [tm for _, tm in chunk], contexts)
        else:
            encs = [adapter.encode_window(f, tm, ctx) for (f, tm), ctx in zip(chunk, contexts)]
        sub_embs.extend(enc.embedding for enc in encs)
        lo, hi = progress_range
        frac = (done_offset + min(len(windows), int(round(len(windows) * (start_i + len(chunk)) / max(len(sub_inputs), 1))))) / total_work
        update_job(job_id, progress=round(lo + (hi - lo) * frac, 3),
                   step_detail=f"Encoding sub-clips with {model_id} ({start_i + len(chunk)}/{len(sub_inputs)})")

    sub_mat = np.stack(sub_embs).astype(np.float32)
    mids_arr = np.asarray(sub_mids, dtype=np.float32)
    win_vecs: list[np.ndarray] = []
    win_metas: list[dict] = []
    for w in windows:
        mask = (mids_arr >= w.start) & (mids_arr <= w.end)
        if not np.any(mask):
            nearest = int(np.argmin(np.abs(mids_arr - (w.start + w.end) / 2.0)))
            mask = np.zeros(len(mids_arr), dtype=bool)
            mask[nearest] = True
        feats = sub_mat[mask]
        times = mids_arr[mask]
        pooled = l2_normalize(feats.mean(axis=0))
        win_vecs.append(pooled)
        win_metas.append({"video_id": video_id, "start": w.start, "end": w.end})
        features.put(model_id, w.id, feats.astype(np.float16), times)

    index.upsert([w.id for w in windows], np.stack(win_vecs), win_metas)
    return done_offset + len(windows)


def embed_video(video_id: str, model_ids: list[str] | None = None, job_id: str | None = None,
                progress_range: tuple[float, float] = (0.35, 0.95)) -> None:
    """Encodes every window of a video with each model and writes vectors + features."""
    registry = get_registry()
    model_ids = model_ids or registry.enabled_ids()
    store, features = MediaStore(), FeatureStore()
    with session_scope() as s:
        video = s.get(Video, video_id)
        if video is None:
            raise ValueError(f"unknown video {video_id}")
        windows = s.exec(select(Window).where(Window.video_id == video_id).order_by(Window.start)).all()
        collection, title, duration = video.collection, video.title, video.duration
    playback = store.video_path(video_id)
    update_job(job_id, status="embedding", progress=progress_range[0], step_detail="Encoding windows")

    need_timeline = len(windows) > 2 or any(getattr(registry.get(m), "subclip_seconds", None) for m in model_ids)
    timeline_frames = timeline_times = None
    if need_timeline and duration > 0:
        try:
            tf, tt = media.extract_timeline_frames(playback, fps=2.0)
            if len(tf) > 0:
                timeline_frames, timeline_times = tf, tt
        except media.MediaError:
            timeline_frames = timeline_times = None

    frame_cache: dict[tuple[str, int], tuple] = {}
    total = max(len(model_ids) * len(windows), 1)
    done = 0
    batch_size = 16
    for model_id in model_ids:
        adapter = registry.get(model_id)
        index = get_index(model_id, collection)
        subclip_sec = getattr(adapter, "subclip_seconds", None)
        if subclip_sec is not None and subclip_sec > 0 and max(float(duration), max((w.end for w in windows), default=0.0)) > subclip_sec:
            done = _embed_subclips(
                adapter, index, features, model_id, collection, title, video_id, windows,
                duration, float(subclip_sec), timeline_frames, timeline_times, playback,
                job_id, progress_range, done, total,
            )
            continue

        n = int(adapter.frames_per_window)
        batch_encode = getattr(adapter, "encode_windows", None)

        prepared: list[tuple[Window, np.ndarray, np.ndarray]] = []
        for w in windows:
            key = (w.id, n)
            if key not in frame_cache:
                frame_cache[key] = _frames_from_timeline(timeline_frames, timeline_times, playback, w.start, w.end, n)
            frames, times = frame_cache[key]
            prepared.append((w, frames, times))

        for start_i in range(0, len(prepared), batch_size):
            chunk = prepared[start_i:start_i + batch_size]
            contexts = [
                WindowContext(video_id=video_id, window_id=w.id, title=title, start=w.start, end=w.end)
                for w, _, _ in chunk
            ]
            if callable(batch_encode):
                encs = batch_encode([f for _, f, _ in chunk], [t for _, _, t in chunk], contexts)
            else:
                encs = [adapter.encode_window(f, t, ctx) for (_, f, t), ctx in zip(chunk, contexts)]
            index.upsert(
                [w.id for w, _, _ in chunk],
                np.stack([enc.embedding for enc in encs]),
                [{"video_id": video_id, "start": w.start, "end": w.end} for w, _, _ in chunk],
            )
            for (w, _, _), enc in zip(chunk, encs):
                features.put(model_id, w.id, enc.frame_features, enc.frame_times)
            done += len(chunk)
            lo, hi = progress_range
            update_job(job_id, progress=round(lo + (hi - lo) * done / total, 3),
                       step_detail=f"Encoding with {model_id} ({done}/{total})")


def remove_vectors(video_id: str, model_ids: list[str] | None = None) -> None:
    registry = get_registry()
    with session_scope() as s:
        video = s.get(Video, video_id)
        windows = s.exec(select(Window).where(Window.video_id == video_id)).all()
        collection = video.collection if video else UPLOADS
    ids = [w.id for w in windows]
    for model_id in model_ids or registry.enabled_ids():
        get_index(model_id, collection).delete(ids)
        FeatureStore().delete(model_id, ids)


def ingest_video(video_id: str, source_path: str, job_id: str | None = None,
                 model_id: str | None = None) -> None:
    """Full pipeline for a newly registered video. Safe to run in a worker process."""
    try:
        update_job(job_id, status="uploaded", progress=0.1, step_detail="File received")
        prepare_media(video_id, Path(source_path), job_id)
        selected_model = model_id or get_registry().default_id
        if not selected_model:
            raise ValueError("No search model is configured")
        embed_video(video_id, [selected_model], job_id=job_id)
        if get_settings().enable_prompt_discovery:
            from app.services.prompt_service import ensure_video_prompts
            ensure_video_prompts(video_id, selected_model)
        _set_video(video_id, status="ready")
        update_job(job_id, status="indexed", progress=1.0, step_detail="Searchable now")
        INGEST_JOBS.labels(status="ready").inc()
    except Exception as exc:
        log.exception("ingest failed for %s", video_id)
        try:
            remove_vectors(video_id)
        except Exception:
            log.exception("cleanup failed for %s", video_id)
        _set_video(video_id, status="failed")
        message = str(exc) if isinstance(exc, media.MediaError) else "Processing failed. Try another file."
        update_job(job_id, status="failed", error=message, step_detail="Failed")
        INGEST_JOBS.labels(status="failed").inc()
        raise
    finally:
        upload_copy = Path(source_path)
        if upload_copy.parent.name == "uploads" and upload_copy.exists():
            upload_copy.unlink(missing_ok=True)


def index_video_model(video_id: str, model_id: str, job_id: str) -> None:
    """Prepare one already uploaded video for one selected model."""
    try:
        embed_video(video_id, [model_id], job_id=job_id)
        update_job(job_id, status="indexed", progress=1.0, step_detail="Ready to search")
    except Exception as exc:
        log.exception("index failed for %s with %s", video_id, model_id)
        try:
            remove_vectors(video_id, [model_id])
        except Exception:
            log.exception("index cleanup failed for %s with %s", video_id, model_id)
        update_job(job_id, status="failed", error=str(exc), step_detail="Could not prepare this model")
        raise


def reindex_collection(model_id: str, collection_id: str, job_id: str | None = None) -> None:
    with session_scope() as s:
        ids = [v.id for v in s.exec(
            select(Video).where(Video.collection == collection_id, Video.status == "ready")
        ).all()]
    try:
        update_job(job_id, status="embedding", progress=0.0, step_detail=f"0/{len(ids)} videos")
        for i, video_id in enumerate(ids, start=1):
            embed_video(video_id, [model_id])
            update_job(job_id, progress=round(i / max(len(ids), 1), 3), step_detail=f"{i}/{len(ids)} videos")
        update_job(job_id, status="indexed", progress=1.0, step_detail=f"Reindexed {len(ids)} videos")
    except Exception as exc:
        log.exception("reindex failed")
        update_job(job_id, status="failed", error=str(exc), step_detail="Failed")
        raise
