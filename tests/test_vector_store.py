"""Tests for FAISS VectorStore and Embedder/ranker integration."""
import numpy as np

from app.embedder import Embedder
from app.ranker import rank_candidates
from app.vector_store import VectorStore


def test_vector_store_add_search():
    store = VectorStore()
    ids = ["doc_a", "doc_b", "doc_c"]
    vecs = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.8, 0.6, 0.0],
    ], dtype=np.float32)
    store.add(ids, vecs)

    assert len(store) == 3
    hits = store.search(np.array([1.0, 0.0, 0.0], dtype=np.float32), k=2)
    assert len(hits) == 2
    assert hits[0][0] == "doc_a"
    assert hits[0][1] > 0.99
    assert hits[1][0] == "doc_c"


def test_vector_store_save_and_load(tmp_path):
    store = VectorStore()
    store.add(["x", "y"], np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
    idx_dir = tmp_path / "faiss_idx"
    store.save(idx_dir)

    loaded = VectorStore().load(idx_dir)
    assert len(loaded) == 2
    hits = loaded.search(np.array([0.0, 1.0], dtype=np.float32), k=1)
    assert hits[0][0] == "y"
    assert hits[0][1] > 0.99


def test_vector_store_empty_and_k_clamp():
    store = VectorStore()
    assert store.search(np.array([1.0, 0.0], dtype=np.float32), k=5) == []

    store.add(["only"], np.array([[1.0, 0.0]], dtype=np.float32))
    hits = store.search(np.array([1.0, 0.0], dtype=np.float32), k=50)
    assert len(hits) == 1
    assert hits[0][0] == "only"


def test_tfidf_fallback_works_without_faiss():
    embedder = Embedder(force_tfidf=True)
    assert embedder.backend == "tfidf"
    resumes = {
        "ml.txt": "Python PyTorch machine learning engineer 3 years",
        "fe.txt": "HTML CSS React frontend developer 2 years",
    }
    results = rank_candidates("Looking for Python PyTorch ML engineer", resumes, embedder)
    assert len(results) == 2
    assert results[0].name == "ml.txt"


def test_sbert_vector_store_computes_once_and_limits_top50(monkeypatch):
    """Verify SBERT uses VectorStore, computes resume embeddings once, and limits retrieval to 50."""
    class DummyModel:
        def __init__(self):
            self.encode_calls = []

        def encode(self, texts, normalize_embeddings=True):
            self.encode_calls.append(list(texts))
            vecs = []
            for t in texts:
                if "python" in t.lower():
                    vecs.append([1.0, 0.0, 0.0, 0.0])
                else:
                    vecs.append([0.0, 1.0, 0.0, 0.0])
            return np.array(vecs, dtype=np.float32)

    embedder = Embedder(force_tfidf=True)
    dummy = DummyModel()
    embedder.model = dummy  # activate SBERT path with deterministic model

    resumes = {f"cand_{i}.txt": f"Resume {i} with Python" for i in range(60)}
    results1 = rank_candidates("Python developer", resumes, embedder)
    assert len(results1) == 50  # retrieved top 50 before hybrid scoring

    calls_after_first = len(dummy.encode_calls)
    # Second query against same resumes should only encode the JD, not re-encode all 60 resumes
    results2 = rank_candidates("Python engineer", resumes, embedder)
    assert len(results2) == 50
    assert len(dummy.encode_calls) == calls_after_first + 1
