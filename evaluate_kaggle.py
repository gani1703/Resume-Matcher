"""
Phase 2 & Phase 5 Kaggle evaluation script.
Requires data/Resume.csv (ID, Resume_str, Resume_html, Category).
Skips cleanly if data/Resume.csv is not present.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd

from app.embedder import Embedder
from app.parser import clean_text
from app.ranker import rank_candidates
from app.reranker import Reranker
from evaluate import ndcg_at_k, precision_at_k

DATA_PATH = Path("data/Resume.csv")
RESULTS_DIR = Path("results")
SAMPLE_PER_CATEGORY = 30
K = 10

CATEGORIES = [
    "Data Science",
    "Java Developer",
    "Python Developer",
    "DevOps Engineer",
    "Database",
]

JOB_DESCRIPTIONS = {
    "Data Science": (
        "Data Scientist with 3+ years of experience in Python, machine learning, "
        "deep learning, scikit-learn, pandas, SQL, TensorFlow or PyTorch, and statistics. "
        "Bachelor's or Master's degree in Computer Science or Statistics required."
    ),
    "Java Developer": (
        "Senior Java Developer with 4+ years of experience building REST APIs and "
        "microservices using Java, Spring Boot, Hibernate, MySQL, Docker, and Git. "
        "Bachelor's degree in Computer Science required."
    ),
    "Python Developer": (
        "Python Backend Engineer with 3+ years of experience in Python, Django, Flask, "
        "FastAPI, PostgreSQL, REST APIs, Docker, and pytest. Bachelor's degree required."
    ),
    "DevOps Engineer": (
        "DevOps Engineer with 4+ years of experience with AWS, Docker, Kubernetes, "
        "Terraform, CI/CD, GitHub Actions, Jenkins, Linux, and Bash scripting. "
        "Bachelor's degree required."
    ),
    "Database": (
        "Database Engineer / DBA with 3+ years of experience in SQL, PostgreSQL, "
        "MySQL, MongoDB, ETL, query optimisation, and data modelling. Bachelor's degree required."
    ),
}


def main() -> None:
    if not DATA_PATH.exists():
        print(f"[SKIP] {DATA_PATH} not found. Place Kaggle Resume.csv there to run Kaggle evaluation.")
        return

    df = pd.read_csv(DATA_PATH)
    df.columns = [c.strip() for c in df.columns]

    frames = []
    for cat in CATEGORIES:
        sub = df[df["Category"].astype(str).str.strip() == cat]
        if not sub.empty:
            frames.append(sub.sample(min(SAMPLE_PER_CATEGORY, len(sub)), random_state=42))
    sampled = pd.concat(frames, ignore_index=True)

    resumes = {str(row["ID"]): clean_text(str(row["Resume_str"])) for _, row in sampled.iterrows()}
    only_semantic = {"semantic": 1.0, "skills": 0.0, "experience": 0.0, "education": 0.0}

    tfidf = Embedder(force_tfidf=True)
    sbert = Embedder()
    reranker = Reranker(enabled=True)

    configs = [
        ("TF-IDF only", tfidf, only_semantic, None),
        ("Sentence-BERT only", sbert, only_semantic, None),
        ("Hybrid", sbert, None, None),
        ("Hybrid + reranker", sbert, None, reranker if reranker.available else None),
    ]

    rows = []
    for label, emb, weights, rr in configs:
        if label == "Hybrid + reranker" and rr is None:
            print(f"[SKIP] {label} (cross-encoder model unavailable)")
            continue

        p_scores, n_scores = [], []
        for cat in CATEGORIES:
            jd = JOB_DESCRIPTIONS[cat]
            relevant = {
                str(r["ID"]) for _, r in sampled.iterrows()
                if str(r["Category"]).strip() == cat
            }
            binary_labels = {cid: (1 if cid in relevant else 0) for cid in resumes}
            ranked = [r.name for r in rank_candidates(jd, resumes, emb, weights, reranker=rr)]
            p_scores.append(precision_at_k(ranked, relevant, K))
            n_scores.append(ndcg_at_k(ranked, binary_labels, K))

        row = {
            "Method": label,
            "Precision@10": round(float(np.mean(p_scores)), 4),
            "NDCG@10": round(float(np.mean(n_scores)), 4),
        }
        rows.append(row)
        print(f"{label:<22} P@10={row['Precision@10']:.4f}  NDCG@10={row['NDCG@10']:.4f}")

    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["Method", "Precision@10", "NDCG@10"])
        writer.writeheader()
        writer.writerows(rows)

    md_lines = [
        "# Kaggle Evaluation Results",
        "",
        "| Method | Precision@10 | NDCG@10 |",
        "|--------|-------------|---------|",
        *[f"| {r['Method']} | {r['Precision@10']:.4f} | {r['NDCG@10']:.4f} |" for r in rows],
    ]
    (RESULTS_DIR / "metrics.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
