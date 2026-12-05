"""Apache Parquet repository exporter for catalog metadata, windows, and vector index manifests."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from sqlmodel import Session, select

from app.config import get_settings
from app.db.tables import Video, Window
from app.services import catalog


def export_catalog_parquet(session: Session, output_dir: Path | None = None) -> dict[str, Path]:
    """Export relational video metadata, window spans, and active vector counts to Apache Parquet."""
    settings = get_settings()
    dest = Path(output_dir or (settings.data_dir / "parquet"))
    dest.mkdir(parents=True, exist_ok=True)

    videos = session.exec(select(Video).order_by(Video.collection, Video.id)).all()
    windows = session.exec(select(Window).order_by(Window.video_id, Window.start)).all()
    sizes = catalog.index_sizes(session)

    videos_table = pa.table({
        "id": [v.id for v in videos],
        "collection": [v.collection for v in videos],
        "title": [v.title for v in videos],
        "duration": [float(v.duration) for v in videos],
        "width": [int(v.width) for v in videos],
        "height": [int(v.height) for v in videos],
        "status": [v.status for v in videos],
        "source": [v.source for v in videos],
        "created_at": [v.created_at.isoformat() for v in videos],
    })
    windows_table = pa.table({
        "id": [w.id for w in windows],
        "video_id": [w.video_id for w in windows],
        "start": [float(w.start) for w in windows],
        "end": [float(w.end) for w in windows],
    })
    manifest_rows = [
        (settings.index_backend.lower(), model_id, col_id, int(count))
        for model_id, by_col in sizes.items()
        for col_id, count in by_col.items()
    ]
    manifest_table = pa.table({
        "backend": [r[0] for r in manifest_rows],
        "model_id": [r[1] for r in manifest_rows],
        "collection_id": [r[2] for r in manifest_rows],
        "vector_count": [r[3] for r in manifest_rows],
    })

    paths = {
        "videos": dest / "videos.parquet",
        "windows": dest / "windows.parquet",
        "index_manifest": dest / "index_manifest.parquet",
    }
    pq.write_table(videos_table, paths["videos"])
    pq.write_table(windows_table, paths["windows"])
    pq.write_table(manifest_table, paths["index_manifest"])
    return paths
