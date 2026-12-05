"""Synchronize existing NumPy vector shards into the persistent ChromaDB HNSW store."""

from __future__ import annotations

from app.config import get_settings
from app.index.chroma_index import ChromaIndex
from app.index.numpy_index import NumpyIndex


def sync_numpy_to_chroma(
    *,
    chroma_host: str = "",
    chroma_port: int = 8001,
) -> dict[tuple[str, str], int]:
    settings = get_settings()
    root = settings.index_dir
    if not root.exists():
        return {}
    migrated: dict[tuple[str, str], int] = {}
    for model_dir in sorted(p for p in root.iterdir() if p.is_dir() and p.name not in {"chroma"}):
        for col_dir in sorted(p for p in model_dir.iterdir() if p.is_dir()):
            np_idx = NumpyIndex(col_dir)
            n = np_idx.count()
            if n == 0:
                continue
            chroma_idx = ChromaIndex(
                settings.index_dir / "chroma",
                f"{model_dir.name}__{col_dir.name}",
                host=chroma_host or settings.chroma_host,
                port=chroma_port or settings.chroma_port,
            )
            chroma_idx.upsert(np_idx._ids, np_idx._vectors, np_idx._meta)
            migrated[(model_dir.name, col_dir.name)] = chroma_idx.count()
    return migrated
