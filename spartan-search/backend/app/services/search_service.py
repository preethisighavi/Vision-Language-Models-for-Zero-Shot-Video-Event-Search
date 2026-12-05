import json
import logging
import time
import uuid

import numpy as np
from sqlmodel import Session, func, select

from app.db.tables import Query, Video, Window
from app.errors import ApiError
from app.index.factory import get_index
from app.models.base import Candidate, ModelAdapter, TextEncoding
from app.observability import observe_search
from app.schemas.api import Latency, SearchRequest, SearchResponse, SearchResult, Span
from app.services import catalog, localize_service
from app.services.localize_service import SALIENCY_FPS
from app.services.spartan_v2 import expand_query, freezad_local_contrast, min_cosine_for_model
from app.store.feature_store import FeatureStore

log = logging.getLogger("spartan.search")

DEFAULT_RERANK_K = 20


class _Timer:
    def __init__(self):
        self.ms: dict[str, int] = {"encode_text": 0, "stage1": 0, "rerank": 0, "localize": 0}
        self._t0 = time.perf_counter()

    def stage(self, name: str):
        timer = self

        class _Ctx:
            def __enter__(self):
                self.t = time.perf_counter()

            def __exit__(self, *exc):
                timer.ms[name] += int(round((time.perf_counter() - self.t) * 1000))

        return _Ctx()

    def total(self) -> int:
        return int(round((time.perf_counter() - self._t0) * 1000))


def thumbnail_url(video_id: str, t: float) -> str:
    return f"/api/v1/videos/{video_id}/thumbnail?t={max(t, 0):.1f}"


def stream_url(video_id: str) -> str:
    return f"/api/v1/videos/{video_id}/stream"


def _window_iou(a: dict, b: dict) -> float:
    start = max(float(a["start"]), float(b["start"]))
    end = min(float(a["end"]), float(b["end"]))
    intersection = max(0.0, end - start)
    union = float(a["end"]) - float(a["start"]) + float(b["end"]) - float(b["start"]) - intersection
    return intersection / union if union > 0 else 0.0


def run_search(session: Session, req: SearchRequest, log_query: bool = True) -> SearchResponse:
    adapter = catalog.require_model(req.model)
    catalog.require_collection(session, req.collection)
    if req.video_id:
        scoped_video = session.get(Video, req.video_id)
        if scoped_video is None or scoped_video.collection != req.collection or scoped_video.status != "ready":
            raise ApiError(404, "video_not_ready", "This video is not ready to search yet. Check its status in Library.")
        window_ids = session.exec(select(Window.id).where(Window.video_id == req.video_id)).all()
        features = FeatureStore()
        if not window_ids or not all(features.has(req.model, window_id) for window_id in window_ids):
            raise ApiError(409, "index_not_ready", "Preparing this video for the selected model. Please wait.")
    catalog.require_index(req.model, req.collection)
    timer = _Timer()

    with timer.stage("encode_text"):
        # Spartan v2: Visual Prompt Expansion & Intent Ensembling
        raw_prompt = req.query.strip()
        text_raw = adapter.encode_text([raw_prompt])[0]
        expanded_prompt = expand_query(raw_prompt)
        if expanded_prompt and expanded_prompt.lower() != raw_prompt.lower():
            text_exp = adapter.encode_text([expanded_prompt])[0]
            ens = 0.4 * np.asarray(text_raw.embedding, dtype=np.float32) + 0.6 * np.asarray(text_exp.embedding, dtype=np.float32)
            ens = ens / np.maximum(np.linalg.norm(ens), 1e-12)
            text = TextEncoding(embedding=ens, token_states=text_raw.token_states)
        else:
            text = text_raw
    results, window_ids = rank(session, adapter, req.model, req.collection, text, req.top_k, req.rerank,
                               req.video_id, timer)
    if req.with_spans and adapter.supports_localize:
        with timer.stage("localize"):
            add_spans(session, adapter, req.model, text, results, window_ids)
        if req.video_id and min_cosine_for_model(req.model) is not None:
            results = [r for r in results if r.spans]

    total_videos = session.exec(
        select(func.count(Video.id)).where(Video.collection == req.collection, Video.status == "ready")
    ).one()
    query_id = f"q_{uuid.uuid4().hex[:10]}"
    latency = Latency(**timer.ms, total=timer.total())
    response = SearchResponse(
        query_id=query_id, query=req.query, model=req.model, collection=req.collection,
        total_videos=int(total_videos), results=results, latency_ms=latency,
    )
    observe_search(req.model, req.collection, latency.model_dump())
    if log_query:
        record_query(session, response, req)
    return response


def rank(session: Session, adapter: ModelAdapter, model_id: str, collection: str, text: TextEncoding,
         top_k: int, rerank: bool, video_id: str | None, timer: _Timer) -> tuple[list[SearchResult], list[str]]:
    """Rank moments within one video, or the best moment per ready video."""
    index = get_index(model_id, collection)
    ready_ids = set(session.exec(
        select(Video.id).where(Video.collection == collection, Video.status == "ready")
    ).all())
    with timer.stage("stage1"):
        count = index.count()
        limit = count if video_id else min(count, max(50, top_k * 5))
        if video_id:
            hits = index.search(text.embedding, k=limit, filter={"video_id": video_id}) if limit else []
            grouped = []
            for window_id, score, meta in hits:
                if meta["video_id"] not in ready_ids:
                    continue
                if any(_window_iou(meta, other[2]) >= 0.3 for other in grouped):
                    continue
                grouped.append((window_id, score, meta))
        else:
            grouped = []
            while limit:
                hits = index.search(text.embedding, k=limit)
                best: dict[str, tuple[str, float, dict]] = {}
                for window_id, score, meta in hits:
                    candidate_id = meta["video_id"]
                    if candidate_id in ready_ids:
                        best.setdefault(candidate_id, (window_id, score, meta))
                grouped = list(best.values())
                if len(grouped) >= min(top_k, len(ready_ids)) or limit >= count:
                    break
                limit = min(count, limit * 2)

    use_rerank = rerank and adapter.supports_rerank
    pool_size = max(int(getattr(adapter, "rerank_k", DEFAULT_RERANK_K)), top_k) if use_rerank else top_k
    pool = grouped[:pool_size]
    rerank_scores: list[float | None] = [None] * len(pool)

    min_cos = min_cosine_for_model(model_id) if video_id else None
    raw_best: float | None = max((float(item[1]) for item in pool), default=None) if pool else None

    # Spartan v2: FreeZAD LogOIC Local Contrast for single-video window ranking
    if video_id and pool:
        feats_dict = FeatureStore().get_many(model_id, [w for w, _, _ in pool])
        if len(feats_dict) >= 3:
            text_emb = np.asarray(text.embedding, dtype=np.float32).reshape(-1)
            text_norm = np.linalg.norm(text_emb)
            if text_norm > 0:
                text_emb = text_emb / text_norm
            valid_items = sorted(
                (item for item in pool if item[0] in feats_dict),
                key=lambda x: float(x[2]["start"]),
            )
            if len(valid_items) >= 3:
                sims_list = []
                raw_frame_peak: float | None = None
                for item in valid_items:
                    raw_feats = np.asarray(feats_dict[item[0]][0], dtype=np.float32)
                    if raw_feats.ndim == 1:
                        raw_feats = raw_feats[None, :]
                    elif raw_feats.ndim > 2:
                        raw_feats = raw_feats.reshape(-1, raw_feats.shape[-1])
                    if raw_feats.size > 0 and raw_feats.shape[1] == text_emb.shape[0]:
                        norms = np.maximum(np.linalg.norm(raw_feats, axis=-1, keepdims=True), 1e-12)
                        frame_sims = (raw_feats / norms) @ text_emb
                        frame_max = float(np.max(frame_sims))
                        raw_frame_peak = frame_max if raw_frame_peak is None else max(raw_frame_peak, frame_max)
                        top_k_frames = min(2, len(frame_sims))
                        sims_list.append(float(np.mean(np.sort(frame_sims)[-top_k_frames:])))
                    else:
                        sims_list.append(float(item[1]))
                if raw_frame_peak is not None:
                    raw_best = raw_frame_peak
                sims = np.asarray(sims_list, dtype=np.float32)
                contrast = freezad_local_contrast(sims, local_window_radius=4)
                relevance = sims + 0.40 * np.maximum(contrast, 0.0)
                pool = [
                    (item[0], float(relevance[i]), item[2])
                    for i, item in enumerate(valid_items)
                ]
                pool.sort(key=lambda x: x[1], reverse=True)

    if min_cos is not None and (raw_best is None or raw_best < min_cos):
        return [], []

    if use_rerank and pool:
        with timer.stage("rerank"):
            feats = FeatureStore().get_many(model_id, [w for w, _, _ in pool])
            candidates = []
            for window_id, score, meta in pool:
                f, t = feats.get(window_id, (None, None))
                candidates.append(Candidate(
                    window_id=window_id, video_id=meta["video_id"], start=float(meta["start"]),
                    end=float(meta["end"]), stage1_score=score, frame_features=f, frame_times=t,
                ))
            rerank_scores = [float(s) for s in adapter.rerank(text, candidates)]

    scored = []
    for (window_id, s1, meta), r in zip(pool, rerank_scores):
        scored.append((adapter.fuse(s1, r), window_id, s1, r, meta))
    scored.sort(key=lambda x: x[0], reverse=True)
    scored = scored[:top_k]

    videos = {v.id: v for v in session.exec(select(Video).where(Video.id.in_([m["video_id"] for *_, m in scored]))).all()}
    results, window_ids = [], []
    for fused, window_id, s1, r, meta in scored:
        video = videos.get(meta["video_id"])
        if video is None:
            continue
        results.append(SearchResult(
            video_id=video.id, title=video.title, collection=video.collection, rank=len(results) + 1,
            score=round(min(max(fused, 0.0), 1.0), 4), stage1_score=round(s1, 4),
            rerank_score=None if r is None else round(r, 4), duration=round(video.duration, 2),
            thumbnail_url=thumbnail_url(video.id, float(meta["start"])), stream_url=stream_url(video.id),
            spans=[Span(start=float(meta["start"]), end=float(meta["end"]), score=round(min(max(fused, 0.0), 1.0), 4))],
            saliency=None, saliency_fps=None,
        ))
        window_ids.append(window_id)
    return results, window_ids


def add_spans(session: Session, adapter: ModelAdapter, model_id: str, text: TextEncoding,
              results: list[SearchResult], window_ids: list[str]) -> None:
    for r, window_id in zip(results, window_ids):
        windows = localize_service.neighbour_windows(session, r.video_id, window_id)
        spans, saliency = localize_service.localize(adapter, model_id, text, windows, r.duration)
        r.spans = [Span(start=s.start, end=s.end, score=s.score) for s in spans]
        r.saliency = saliency
        r.saliency_fps = SALIENCY_FPS if saliency is not None else None
        if r.spans:
            r.thumbnail_url = thumbnail_url(r.video_id, r.spans[0].start)


def record_query(session: Session, response: SearchResponse, req: SearchRequest) -> None:
    session.add(Query(
        id=response.query_id, query=req.query, model=req.model, collection=req.collection, top_k=req.top_k,
        rerank=req.rerank, result_ids_json=json.dumps([r.video_id for r in response.results]),
        latency_json=response.latency_ms.model_dump_json(),
    ))
    session.commit()
    log.info("search", extra={"fields": {
        "query_id": response.query_id, "model": req.model, "collection": req.collection,
        "results": [r.video_id for r in response.results], "latency_ms": response.latency_ms.model_dump(),
    }})

