"""FAISS vector store for fast similarity retrieval of resume embeddings."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List, Optional, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import faiss
import numpy as np


class VectorStore:
    """In-memory and disk-persisted FAISS cosine similarity index (via L2-normalised inner product)."""

    def __init__(self, dim: Optional[int] = None) -> None:
        self.dim = dim
        self.index: Optional[faiss.IndexFlatIP] = faiss.IndexFlatIP(dim) if dim else None
        self.ids: List[str] = []

    def add(self, ids: List[str], vectors: np.ndarray) -> None:
        """Add (ids, vectors) to the index. Vectors are L2-normalised automatically."""
        if not ids:
            return
        vecs = np.asarray(vectors, dtype=np.float32)
        if vecs.ndim == 1:
            vecs = vecs.reshape(1, -1)
        if vecs.shape[0] != len(ids):
            raise ValueError(f"Expected {len(ids)} vectors, got {vecs.shape[0]}")

        vecs = vecs.copy()
        faiss.normalize_L2(vecs)

        if self.index is None:
            self.dim = vecs.shape[1]
            self.index = faiss.IndexFlatIP(self.dim)
        elif vecs.shape[1] != self.dim:
            raise ValueError(f"Vector dim {vecs.shape[1]} does not match index dim {self.dim}")

        self.index.add(vecs)
        self.ids.extend(ids)

    def search(self, query_vector: np.ndarray, k: int = 50) -> List[Tuple[str, float]]:
        """Return top-k (id, cosine_score) pairs sorted descending."""
        if self.index is None or not self.ids or k <= 0:
            return []

        q = np.asarray(query_vector, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        q = q.copy()
        faiss.normalize_L2(q)

        top_k = min(k, len(self.ids))
        scores, indices = self.index.search(q, top_k)
        results: List[Tuple[str, float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if idx >= 0:
                results.append((self.ids[idx], float(score)))
        return results

    def save(self, path: str | Path) -> None:
        """Persist the FAISS index and ID list under directory *path*."""
        if self.index is None:
            raise ValueError("Cannot save an empty VectorStore.")
        target = Path(path)
        target.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(target / "index.faiss"))
        (target / "ids.json").write_text(json.dumps(self.ids), encoding="utf-8")

    def load(self, path: str | Path) -> "VectorStore":
        """Load the FAISS index and ID list from directory *path*."""
        source = Path(path)
        self.index = faiss.read_index(str(source / "index.faiss"))
        self.ids = json.loads((source / "ids.json").read_text(encoding="utf-8"))
        self.dim = self.index.d
        return self

    def __len__(self) -> int:
        return len(self.ids)
