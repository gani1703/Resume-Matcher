"""Step 3: semantic similarity. Uses Sentence-BERT (+ FAISS index), or TF-IDF fallback."""
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import config


def chunk_text(text: str, size: int = config.CHUNK_WORDS) -> list:
    words = text.split()
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size)] or [""]


class Embedder:
    def __init__(self, model_name: str = config.EMBEDDING_MODEL, force_tfidf: bool = False):
        self.model = None
        self._resume_vecs: Dict[str, np.ndarray] = {}
        self._store = None
        self._indexed_keys: Tuple[Tuple[str, str], ...] = ()

        if not force_tfidf:
            try:
                from sentence_transformers import SentenceTransformer

                self.model = SentenceTransformer(model_name)
            except Exception as exc:  # not installed, or no internet to download the model
                print(f"[Embedder] Falling back to TF-IDF ({exc.__class__.__name__})")

    @property
    def backend(self) -> str:
        return "sbert" if self.model is not None else "tfidf"

    def encode_resume(self, text: str) -> np.ndarray:
        """Compute one L2-normalised embedding vector for a resume from its chunks."""
        if text in self._resume_vecs:
            return self._resume_vecs[text]

        chunk_vecs = self.model.encode(chunk_text(text), normalize_embeddings=True)
        pooled = np.mean(chunk_vecs, axis=0).astype(np.float32)
        norm = np.linalg.norm(pooled)
        if norm > 0:
            pooled = pooled / norm
        self._resume_vecs[text] = pooled
        return pooled

    def _get_or_build_store(self, resumes: Dict[str, str]):
        """Ensure a FAISS VectorStore is built for the current *resumes* dict (computed once per text)."""
        from .vector_store import VectorStore

        sig = tuple((name, resumes[name]) for name in sorted(resumes))
        if self._store is not None and self._indexed_keys == sig:
            return self._store

        names = list(resumes.keys())
        vectors = np.vstack([self.encode_resume(resumes[n]) for n in names]).astype(np.float32)
        store = VectorStore(dim=vectors.shape[1])
        store.add(names, vectors)
        self._store = store
        self._indexed_keys = sig
        return store

    def search(self, jd_text: str, resumes: Dict[str, str], top_k: int = config.FAISS_TOP_K) -> List[Tuple[str, float]]:
        """Retrieve top_k (name, semantic_score) candidates via FAISS for SBERT backend."""
        if not resumes or self.model is None:
            return []
        store = self._get_or_build_store(resumes)
        jd_vec = self.model.encode([jd_text], normalize_embeddings=True)[0].astype(np.float32)
        return store.search(jd_vec, k=top_k)

    def similarity(self, jd_text: str, resume_texts: list) -> np.ndarray:
        if not resume_texts:
            return np.array([])
        if self.model is None:
            return self._tfidf(jd_text, resume_texts)
        return self._sbert(jd_text, resume_texts)

    def _sbert(self, jd_text, resume_texts):
        jd_vec = self.model.encode([jd_text], normalize_embeddings=True)[0]
        scores = []
        for text in resume_texts:
            vecs = self.model.encode(chunk_text(text), normalize_embeddings=True)
            sims = np.sort(vecs @ jd_vec)[::-1][: config.TOP_CHUNKS]
            scores.append(float(sims.mean()))
        return np.array(scores)

    @staticmethod
    def _tfidf(jd_text, resume_texts):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        matrix = TfidfVectorizer(stop_words="english", ngram_range=(1, 2)).fit_transform(
            [jd_text] + list(resume_texts)
        )
        return cosine_similarity(matrix[0], matrix[1:])[0]
