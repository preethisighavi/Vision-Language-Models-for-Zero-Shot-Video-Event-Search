"""Prometheus metrics & runtime telemetry helpers for Spartan Search and Wan 2.1."""

from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from sqlmodel import Session, func, select
from starlette.responses import Response

from app.config import get_settings
from app.db.tables import Video
from app.services import catalog

SEARCH_REQUESTS = Counter(
    "spartan_search_requests_total",
    "Total zero-shot video search requests",
    ["model", "collection", "status"],
)
SEARCH_STAGE_LATENCY = Histogram(
    "spartan_search_stage_seconds",
    "Per-stage search latency in seconds",
    ["model", "stage"],
    buckets=(0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)
GENERATION_REQUESTS = Counter(
    "spartan_generation_requests_total",
    "Total Wan 2.1 text-to-video generation completions",
    ["status"],
)
GENERATION_DURATION = Histogram(
    "spartan_generation_duration_seconds",
    "End-to-end Wan 2.1 clip generation duration in seconds",
    buckets=(10.0, 30.0, 60.0, 120.0, 180.0, 240.0, 300.0, 420.0),
)
INGEST_JOBS = Counter(
    "spartan_ingest_jobs_total",
    "Completed asynchronous video ingestion jobs",
    ["status"],
)
VECTOR_INDEX_GAUGE = Gauge(
    "spartan_vector_index_vectors",
    "Number of indexed window embeddings per model and collection",
    ["backend", "model", "collection"],
)
CATALOG_VIDEOS_GAUGE = Gauge(
    "spartan_catalog_videos",
    "Number of registered videos per collection and status",
    ["collection", "status"],
)


def observe_search(model: str, collection: str, latency_ms: dict[str, int], *, ok: bool = True) -> None:
    SEARCH_REQUESTS.labels(model=model, collection=collection, status="ok" if ok else "error").inc()
    for stage, ms in latency_ms.items():
        if ms >= 0:
            SEARCH_STAGE_LATENCY.labels(model=model, stage=stage).observe(ms / 1000.0)


def refresh_catalog_gauges(session: Session) -> None:
    backend = get_settings().index_backend.lower()
    for model_id, per_col in catalog.index_sizes(session).items():
        for col_id, count in per_col.items():
            VECTOR_INDEX_GAUGE.labels(backend=backend, model=model_id, collection=col_id).set(count)
    rows = session.exec(select(Video.collection, Video.status, func.count(Video.id)).group_by(Video.collection, Video.status)).all()
    for col_id, status, count in rows:
        CATALOG_VIDEOS_GAUGE.labels(collection=col_id, status=status).set(int(count))


def metrics_response(session: Session) -> Response:
    refresh_catalog_gauges(session)
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
