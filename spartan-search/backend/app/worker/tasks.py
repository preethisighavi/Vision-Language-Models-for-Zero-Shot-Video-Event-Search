"""RQ tasks. Each task re-initialises the DB so it can run in a separate process."""

from app.db.session import init_db
from app.services import generate_service, ingest_service


def ingest_video(video_id: str, source_path: str, job_id: str, model_id: str | None = None) -> None:
    init_db()
    ingest_service.ingest_video(video_id, source_path, job_id, model_id)


def index_video_model(video_id: str, model_id: str, job_id: str) -> None:
    init_db()
    ingest_service.index_video_model(video_id, model_id, job_id)


def reindex(model_id: str, collection_id: str, job_id: str) -> None:
    init_db()
    ingest_service.reindex_collection(model_id, collection_id, job_id)


def generate_video(gen_id: str, job_id: str) -> None:
    init_db()
    generate_service.run_generation(gen_id, job_id)
