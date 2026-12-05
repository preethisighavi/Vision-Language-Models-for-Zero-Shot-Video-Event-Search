"""ChromaDB implementation of VectorIndex. Select with INDEX_BACKEND=chroma."""

from __future__ import annotations

import os
import re
import threading
from pathlib import Path
from typing import Any, Sequence

import chromadb
import numpy as np

from app.index.base import Hit

_BATCH = 4000


def _sanitize_collection_name(name: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9._-]", "_", name).strip("._-")
    if len(clean) < 3:
        clean = f"col_{clean}"
    return clean[:512]


def _normalize_where(filter: dict[str, Any] | None) -> dict[str, Any] | None:
    if not filter:
        return None
    if len(filter) == 1:
        k, v = next(iter(filter.items()))
        return {k: v}
    return {"$and": [{k: v} for k, v in filter.items()]}


class ChromaIndex:
    """Persistent or HTTP-server ChromaDB HNSW cosine vector index per (model, collection)."""

    def __init__(
        self,
        directory: Path,
        collection_name: str,
        *,
        host: str = "",
        port: int = 8001,
    ):
        self.directory = Path(directory)
        self.collection_name = _sanitize_collection_name(collection_name)
        self._lock = threading.RLock()

        chroma_host = host or os.getenv("CHROMA_HOST", "")
        chroma_port = int(os.getenv("CHROMA_PORT", str(port)) or port)
        if chroma_host:
            self._client = chromadb.HttpClient(host=chroma_host, port=chroma_port)
        else:
            self.directory.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self.directory))

        self._col = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(self, ids: Sequence[str], vectors: np.ndarray, metadata: Sequence[dict[str, Any]]) -> None:
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        id_list = [str(i) for i in ids]
        meta_list = [
            {str(k): (v if isinstance(v, (str, int, float, bool)) else str(v)) for k, v in dict(m).items()}
            for m in metadata
        ]
        if not id_list:
            return
        with self._lock:
            for start in range(0, len(id_list), _BATCH):
                end = start + _BATCH
                self._col.upsert(
                    ids=id_list[start:end],
                    embeddings=arr[start:end].tolist(),
                    metadatas=meta_list[start:end],
                )

    def search(self, vector: np.ndarray, k: int, filter: dict[str, Any] | None = None) -> list[Hit]:
        if k <= 0:
            return []
        q_vec = np.asarray(vector, dtype=np.float32).reshape(-1).tolist()
        where = _normalize_where(filter)
        with self._lock:
            total = self._col.count()
            if total == 0:
                return []
            n_results = min(k, total)
            res = self._col.query(
                query_embeddings=[q_vec],
                n_results=n_results,
                where=where,
                include=["distances", "metadatas"],
            )
        hit_ids = (res.get("ids") or [[]])[0]
        distances = (res.get("distances") or [[]])[0]
        metadatas = (res.get("metadatas") or [[]])[0]
        out: list[Hit] = []
        for wid, dist, meta in zip(hit_ids, distances, metadatas):
            score = float(1.0 - dist)
            out.append((str(wid), score, dict(meta or {})))
        out.sort(key=lambda item: item[1], reverse=True)
        return out

    def delete(self, ids: Sequence[str]) -> None:
        id_list = [str(i) for i in ids]
        if not id_list:
            return
        with self._lock:
            for start in range(0, len(id_list), _BATCH):
                self._col.delete(ids=id_list[start:start + _BATCH])

    def count(self) -> int:
        with self._lock:
            return int(self._col.count())

    def has_ids(self, ids: Sequence[str]) -> bool:
        id_list = list(dict.fromkeys(str(i) for i in ids))
        if not id_list:
            return True
        with self._lock:
            got = self._col.get(ids=id_list, include=[])
        present = set(got.get("ids") or [])
        return len(present) == len(id_list)
