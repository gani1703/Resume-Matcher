"""Compare ranking strategies with Precision@K and NDCG@K.  Run: python evaluate.py"""
import json
import math
from pathlib import Path

from app.embedder import Embedder
from app.parser import clean_text
from app.ranker import rank_candidates

K = 3


def precision_at_k(ranked, relevant, k):
    return sum(1 for name in ranked[:k] if name in relevant) / k


def _dcg(gains):
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg_at_k(ranked, labels, k):
    ideal = _dcg(sorted(labels.values(), reverse=True)[:k])
    return _dcg([labels.get(n, 0) for n in ranked[:k]]) / ideal if ideal else 0.0


def main():
    data = Path("data")
    jd = (data / "sample_jd.txt").read_text()
    labels = json.loads((data / "labels.json").read_text())
    resumes = {p.name: clean_text(p.read_text()) for p in sorted((data / "resumes").glob("*.txt"))}
    relevant = {name for name, rel in labels.items() if rel >= 2}

    only_semantic = {"semantic": 1, "skills": 0, "experience": 0, "education": 0}
    tfidf = Embedder(force_tfidf=True)
    runs = {
        "TF-IDF only": (tfidf, only_semantic),
        "Hybrid (TF-IDF)": (tfidf, None),
    }
    sbert = Embedder()
    if sbert.backend == "sbert":
        runs["SBERT only"] = (sbert, only_semantic)
        runs["Hybrid (SBERT)"] = (sbert, None)

    print(f"{'Method':<18}{'P@' + str(K):>8}{'NDCG@' + str(K):>10}   Ranking")
    for label, (embedder, weights) in runs.items():
        ranked = [r.name for r in rank_candidates(jd, resumes, embedder, weights)]
        print(f"{label:<18}{precision_at_k(ranked, relevant, K):>8.2f}"
              f"{ndcg_at_k(ranked, labels, K):>10.2f}   {ranked}")


if __name__ == "__main__":
    main()
