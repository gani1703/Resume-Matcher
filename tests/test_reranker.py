"""Tests for optional cross-encoder reranker."""
import numpy as np

from app import config
from app.embedder import Embedder
from app.ranker import MatchResult, rank_candidates
from app.reranker import Reranker


def test_reranker_off_by_default():
    assert config.RERANKER_ENABLED is False
    rr = Reranker()
    assert rr.available is False

    sample = [
        MatchResult("a.txt", 70.0, 0.7, 0.7, 1.0, 1.0, 3.0, ["python"], []),
        MatchResult("b.txt", 50.0, 0.5, 0.5, 1.0, 1.0, 2.0, [], ["python"]),
    ]
    out = rr.rerank("Python developer", sample, {"a.txt": "Python", "b.txt": "Java"})
    assert out == sample


def test_reranker_skips_when_model_fails_to_load(monkeypatch):
    import sentence_transformers

    def _boom(*args, **kwargs):
        raise OSError("Model unavailable offline")

    monkeypatch.setattr(sentence_transformers, "CrossEncoder", _boom)
    rr = Reranker(model_name="nonexistent-invalid-model-xyz/does-not-exist", enabled=True)
    assert rr.available is False
    assert rr.enabled is False


def test_reranker_blends_scores_and_reranks():
    class DummyCrossEncoder:
        def predict(self, pairs):
            # Score based on text content so reranker boosts the relevant resume
            return np.array([5.0 if "pytorch" in doc.lower() else -5.0 for _, doc in pairs], dtype=np.float32)

    rr = Reranker(enabled=False, weight=0.6)
    rr.enabled = True
    rr.model = DummyCrossEncoder()

    # Give candidate_b fewer keyword matches in JD ("python" vs "pytorch" synonym/detail),
    # then verify the cross-encoder boosts candidate_b above candidate_a.
    sample = [
        MatchResult("cand_a.txt", 70.0, 0.8, 0.8, 1.0, 1.0, 3.0, ["python"], []),
        MatchResult("cand_b.txt", 60.0, 0.6, 0.6, 1.0, 1.0, 3.0, ["python"], []),
    ]
    resumes = {
        "cand_a.txt": "Python backend developer with 3 years experience",
        "cand_b.txt": "Deep learning PyTorch researcher with 3 years experience",
    }
    reranked = rr.rerank("Looking for PyTorch engineer", sample, resumes)
    assert [r.name for r in reranked] == ["cand_b.txt", "cand_a.txt"]

    # Also verify end-to-end rank_candidates(..., reranker=rr)
    embedder = Embedder(force_tfidf=True)
    e2e = rank_candidates("Looking for PyTorch engineer", resumes, embedder, reranker=rr)
    assert e2e[0].name == "cand_b.txt"
