"""Optional cross-encoder reranker using sentence-transformers CrossEncoder."""
from __future__ import annotations

from dataclasses import replace
from typing import Dict, List

import numpy as np

from . import config


class Reranker:
    """
    Reranks top candidates against the job description using a CrossEncoder.
    Off by default (RERANKER_ENABLED = False) and skipped safely if the model cannot load.
    """

    def __init__(
        self,
        model_name: str = config.RERANKER_MODEL,
        enabled: bool = config.RERANKER_ENABLED,
        weight: float = config.RERANKER_WEIGHT,
    ) -> None:
        self.model_name = model_name
        self.enabled = enabled
        self.weight = float(np.clip(weight, 0.0, 1.0))
        self.model = None

        if self.enabled:
            try:
                from sentence_transformers import CrossEncoder

                self.model = CrossEncoder(model_name)
            except Exception as exc:
                print(f"[Reranker] Skipping reranker ({exc.__class__.__name__}: {exc})")
                self.model = None
                self.enabled = False

    @property
    def available(self) -> bool:
        return bool(self.enabled and self.model is not None)

    def rerank(self, jd_text: str, results: list, resumes: Dict[str, str], top_k: int = config.FAISS_TOP_K) -> list:
        """Rerank top_k MatchResult entries and blend cross-encoder score using self.weight."""
        if not self.available or not results:
            return results

        head = results[:top_k]
        tail = results[top_k:]

        pairs = [(jd_text, resumes[r.name]) for r in head]
        raw_scores = np.asarray(self.model.predict(pairs), dtype=np.float32)
        # Convert logits to 0-100 scale via sigmoid
        ce_scores = 100.0 / (1.0 + np.exp(-np.clip(raw_scores, -20.0, 20.0)))

        reranked: List = []
        for r, ce in zip(head, ce_scores):
            blended = (1.0 - self.weight) * r.score + self.weight * float(ce)
            reranked.append(replace(r, score=round(float(np.clip(blended, 0.0, 100.0)), 1)))

        reranked.sort(key=lambda r: r.score, reverse=True)
        return reranked + tail
