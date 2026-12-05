"""MomentFlow Video Temporal Retrieval & Grounding Engine.

Executes MomentFlow's two-stage retrieval pipeline:
  Stage 1: Continuous temporal trajectory similarity scan across video frames.
  Stage 2: Temporal peak detection with non-maximum distance suppression,
           moment boundary regression, and model candidate verification.

Operates with all registered vision-language models:
  - Spartan VLM
  - InternVL
  - BLIP
  - CLIP
  - Flamingo
"""
from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from sqlmodel import Session, func, select

from app.db.tables import Video, Window
from app.errors import ApiError
from app.models.base import Candidate, ModelAdapter, TextEncoding, l2_normalize
from app.schemas.api import Latency, SearchRequest, SearchResponse, SearchResult, Span
from app.services import catalog
from app.store.feature_store import FeatureStore
from app.store.media_store import MediaStore

logger = logging.getLogger("spartan.retrieval.momentflow")

# In-memory frame feature cache for instant responses across repeated queries
# Key: (model_id, video_id) -> { "times": np.ndarray, "features": np.ndarray, "duration": float }
_FEATURE_CACHE: Dict[Tuple[str, str], Dict] = {}


def thumbnail_url(video_id: str, t: float) -> str:
    return f"/api/v1/videos/{video_id}/thumbnail?t={max(t, 0):.1f}"


def stream_url(video_id: str) -> str:
    return f"/api/v1/videos/{video_id}/stream"


def _extract_video_frames_trajectory(
    adapter: ModelAdapter,
    video_id: str,
    video_path: Path,
    sample_fps: float = 1.0,
) -> Dict:
    """Extract frames and compute model embeddings along the temporal trajectory."""
    cache_key = (adapter.id, video_id)
    if cache_key in _FEATURE_CACHE:
        return _FEATURE_CACHE[cache_key]

    if not video_path.exists():
        raise ApiError(404, "video_not_found", f"Video file not found at {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total_frames / fps if fps > 0 else 0.0

    step_frames = max(1, int(round(fps / max(0.1, sample_fps))))
    timestamps: list[float] = []
    frame_arrays: list[np.ndarray] = []

    curr_frame = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if curr_frame % step_frames == 0:
            t_sec = curr_frame / fps
            timestamps.append(t_sec)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_arrays.append(rgb)
        curr_frame += 1
    cap.release()

    if not frame_arrays:
        raise ApiError(400, "video_decode_error", f"Could not decode frames from {video_path}")

    # Encode frames with selected model adapter
    # If adapter has encode_window, process in chunks; otherwise encode directly
    chunk_size = getattr(adapter, "frames_per_window", 8)
    all_features = []
    all_times = []

    for i in range(0, len(frame_arrays), chunk_size):
        chunk_frames = np.array(frame_arrays[i:i + chunk_size])
        chunk_t = np.array(timestamps[i:i + chunk_size], dtype=np.float32)
        try:
            w_enc = adapter.encode_window(chunk_frames, chunk_t)
            if w_enc.frame_features is not None and len(w_enc.frame_features) > 0:
                ff = np.asarray(w_enc.frame_features, dtype=np.float32)
                if ff.ndim == 1:
                    ff = ff[None, :]
                all_features.append(ff)
                all_times.append(chunk_t[:len(ff)])
            else:
                emb = np.asarray(w_enc.embedding, dtype=np.float32)[None, :]
                all_features.append(emb)
                all_times.append(np.array([float(np.mean(chunk_t))], dtype=np.float32))
        except Exception as e:
            logger.warning("Error encoding chunk for model %s: %s", adapter.id, e)

    if all_features:
        stacked_features = np.vstack(all_features)
        stacked_times = np.concatenate(all_times)
    else:
        stacked_features = np.zeros((len(timestamps), adapter.embedding_dim), dtype=np.float32)
        stacked_times = np.array(timestamps, dtype=np.float32)

    stacked_features = l2_normalize(stacked_features, axis=-1)
    entry = {
        "times": stacked_times,
        "features": stacked_features,
        "duration": duration,
    }
    _FEATURE_CACHE[cache_key] = entry
    return entry


def get_trajectory_for_video(
    session: Session,
    adapter: ModelAdapter,
    video: Video,
) -> Dict:
    """Retrieve trajectory features from FeatureStore or dynamically decode video."""
    cache_key = (adapter.id, video.id)
    if cache_key in _FEATURE_CACHE:
        return _FEATURE_CACHE[cache_key]

    # Check if FeatureStore has pre-computed window features
    windows = session.exec(select(Window).where(Window.video_id == video.id).order_by(Window.start)).all()
    fs = FeatureStore()
    if windows and all(fs.has(adapter.id, w.id) for w in windows):
        times_list = []
        feats_list = []
        for w in windows:
            item = fs.get(adapter.id, w.id)
            if item is not None:
                f, t = item
                feats_list.append(np.asarray(f, dtype=np.float32))
                times_list.append(np.asarray(t, dtype=np.float32))
        if feats_list:
            stacked_features = l2_normalize(np.vstack(feats_list), axis=-1)
            stacked_times = np.concatenate(times_list)
            entry = {
                "times": stacked_times,
                "features": stacked_features,
                "duration": video.duration,
            }
            _FEATURE_CACHE[cache_key] = entry
            return entry

    # Fallback: Dynamic frame extraction from video file
    media_store = MediaStore()
    v_path = media_store.video_path(video.id)
    return _extract_video_frames_trajectory(adapter, video.id, v_path)


def run_momentflow_search(
    session: Session,
    req: SearchRequest,
    log_query: bool = True,
) -> SearchResponse:
    """MomentFlow 2-Stage Retrieval Engine executing over any selected model."""
    t0 = time.perf_counter()
    ms_latencies = {"encode_text": 0, "stage1": 0, "rerank": 0, "localize": 0}

    adapter = catalog.require_model(req.model)
    catalog.require_collection(session, req.collection)

    # Stage 1: Text Query Encoding
    t_enc = time.perf_counter()
    query_str = req.query.strip()
    text_enc = adapter.encode_text([query_str])[0]
    q_vec = np.asarray(text_enc.embedding, dtype=np.float32)
    q_vec = q_vec / np.maximum(np.linalg.norm(q_vec), 1e-12)
    ms_latencies["encode_text"] = int(round((time.perf_counter() - t_enc) * 1000))

    results: list[SearchResult] = []

    # Case A: Scoped Single-Video Search (Home / Search video view)
    if req.video_id:
        video = session.get(Video, req.video_id)
        if not video:
            raise ApiError(404, "video_not_found", f"Video '{req.video_id}' not found.")

        t_s1 = time.perf_counter()
        traj = get_trajectory_for_video(session, adapter, video)
        features = traj["features"]
        times = traj["times"]
        duration = traj["duration"]

        if len(features) == 0:
            sims = np.zeros(1, dtype=np.float32)
            times = np.zeros(1, dtype=np.float32)
        else:
            sims = features @ q_vec
        ms_latencies["stage1"] += int(round((time.perf_counter() - t_s1) * 1000))

        # MomentFlow Peak Selection with Temporal Suppression
        t_loc = time.perf_counter()
        sorted_indices = np.argsort(-sims)
        window_padding = 4.0
        min_dist_sec = window_padding * 1.5

        chosen_indices: list[int] = []
        for idx in sorted_indices:
            cand_t = float(times[idx]) if idx < len(times) else 0.0
            if all(abs(cand_t - float(times[c])) >= min_dist_sec for c in chosen_indices):
                chosen_indices.append(idx)
            if len(chosen_indices) >= req.top_k:
                break
        ms_latencies["localize"] += int(round((time.perf_counter() - t_loc) * 1000))

        # Moment Boundary Regression & Candidate Preparation
        t_ver = time.perf_counter()
        candidates: list[Candidate] = []
        raw_spans: list[Tuple[float, float, float, int]] = []

        for rank, idx in enumerate(chosen_indices, start=1):
            peak_time = float(times[idx]) if idx < len(times) else 0.0
            sim_score = float(sims[idx]) if idx < len(sims) else 0.0
            start_sec = max(0.0, peak_time - window_padding)
            end_sec = min(duration, peak_time + window_padding)
            norm_s1 = max(0.0, min(1.0, (sim_score + 1.0) / 2.0))

            raw_spans.append((start_sec, end_sec, norm_s1, idx))
            candidates.append(Candidate(
                window_id=f"{video.id}_{idx}",
                video_id=video.id,
                start=start_sec,
                end=end_sec,
                stage1_score=sim_score,
                frame_features=features[max(0, idx - 2):min(len(features), idx + 3)],
                frame_times=times[max(0, idx - 2):min(len(times), idx + 3)],
            ))

        # Stage 2: Verification / Reranking with the selected model
        rerank_scores: list[Optional[float]] = [None] * len(candidates)
        if req.rerank and adapter.supports_rerank and candidates:
            try:
                r_out = adapter.rerank(text_enc, candidates)
                rerank_scores = [float(s) for s in r_out]
            except Exception as e:
                logger.warning("Rerank exception for model %s: %s", adapter.id, e)

        spans: list[Span] = []
        best_fused = 0.0
        for (st, en, s1, _), r_score in zip(raw_spans, rerank_scores):
            fused = adapter.fuse(s1, r_score) if r_score is not None else s1
            best_fused = max(best_fused, fused)
            spans.append(Span(start=round(st, 2), end=round(en, 2), score=round(fused, 4)))

        ms_latencies["rerank"] += int(round((time.perf_counter() - t_ver) * 1000))

        # Saliency curve for continuous visual timeline
        saliency_list = [round(float(max(0.0, min(1.0, (s + 1.0) / 2.0))), 3) for s in sims]

        top_span = spans[0] if spans else Span(start=0.0, end=min(duration, 4.0), score=0.0)
        results.append(SearchResult(
            video_id=video.id,
            title=video.title,
            collection=video.collection,
            rank=1,
            score=round(top_span.score, 4),
            stage1_score=round(raw_spans[0][2], 4) if raw_spans else 0.0,
            rerank_score=round(rerank_scores[0], 4) if rerank_scores and rerank_scores[0] is not None else None,
            duration=round(video.duration, 2),
            thumbnail_url=thumbnail_url(video.id, top_span.start),
            stream_url=stream_url(video.id),
            spans=spans,
            saliency=saliency_list,
            saliency_fps=1.0,
        ))

    # Case B: Multi-Video Collection Search
    else:
        ready_videos = session.exec(
            select(Video).where(Video.collection == req.collection, Video.status == "ready")
        ).all()

        video_matches: list[Tuple[Video, float, float, float, list[float]]] = []
        t_s1 = time.perf_counter()

        for v in ready_videos:
            try:
                traj = get_trajectory_for_video(session, adapter, v)
                features = traj["features"]
                times = traj["times"]
                duration = traj["duration"]
                if len(features) == 0:
                    continue
                sims = features @ q_vec
                peak_idx = int(np.argmax(sims))
                peak_sim = float(sims[peak_idx])
                peak_time = float(times[peak_idx])

                window_padding = 4.0
                start_sec = max(0.0, peak_time - window_padding)
                end_sec = min(duration, peak_time + window_padding)
                saliency = [round(float(max(0.0, min(1.0, (s + 1.0) / 2.0))), 3) for s in sims]

                video_matches.append((v, peak_sim, start_sec, end_sec, saliency))
            except Exception as e:
                logger.warning("Error processing video %s in collection: %s", v.id, e)

        ms_latencies["stage1"] += int(round((time.perf_counter() - t_s1) * 1000))

        # Sort videos by peak trajectory match descending
        video_matches.sort(key=lambda x: x[1], reverse=True)
        top_candidates = video_matches[:req.top_k]

        for rank, (v, peak_sim, start_sec, end_sec, saliency) in enumerate(top_candidates, start=1):
            norm_score = max(0.0, min(1.0, (peak_sim + 1.0) / 2.0))
            span = Span(start=round(start_sec, 2), end=round(end_sec, 2), score=round(norm_score, 4))
            results.append(SearchResult(
                video_id=v.id,
                title=v.title,
                collection=v.collection,
                rank=rank,
                score=round(norm_score, 4),
                stage1_score=round(peak_sim, 4),
                rerank_score=None,
                duration=round(v.duration, 2),
                thumbnail_url=thumbnail_url(v.id, span.start),
                stream_url=stream_url(v.id),
                spans=[span],
                saliency=saliency,
                saliency_fps=1.0,
            ))

    total_time = int(round((time.perf_counter() - t0) * 1000))
    latency = Latency(
        encode_text=ms_latencies["encode_text"],
        stage1=ms_latencies["stage1"],
        rerank=ms_latencies["rerank"],
        localize=ms_latencies["localize"],
        total=total_time,
    )

    total_videos = session.exec(
        select(func.count(Video.id)).where(Video.collection == req.collection, Video.status == "ready")
    ).one()

    return SearchResponse(
        query_id=f"q_{uuid.uuid4().hex[:10]}",
        query=req.query,
        model=req.model,
        collection=req.collection,
        total_videos=int(total_videos),
        results=results,
        latency_ms=latency,
    )
