---
title: Resume Screening and Job Matching System
emoji: 🔍
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: "1.68.0"
app_file: streamlit_app.py
python_version: "3.11"
pinned: false
---

# Resume Screening & Job Matching System

An end-to-end NLP and information-retrieval pipeline (final-year BE project) that parses multi-format resumes, anonymises contact details, extracts structured skills, experience, and education signals, retrieves candidates using Sentence-BERT + FAISS (with a lightweight TF-IDF fallback), and ranks candidates with an explainable hybrid score.

---

## Problem Statement

Recruiters frequently receive hundreds of resumes for a single role. Manual first-pass screening is time-consuming, inconsistent across reviewers, and susceptible to unconscious bias from personal contact details. This system automates initial candidate shortlisting with transparent, inspectable sub-scores (`semantic`, `skills`, `experience`, `education`) and matched/missing skill explanations.

---

## Architecture

```mermaid
flowchart LR
    A["Resumes (PDF / DOCX / TXT)"] --> B["Parser & Anonymiser\n(app/parser.py)"]
    B --> C["Feature Extractor\n(app/extractor.py, app/skills.py)"]
    B --> D{"Embedding Backend\n(app/embedder.py)"}
    D -->|Sentence-BERT| E["FAISS Index (Top-50)\n(app/vector_store.py)"]
    D -->|Fallback| F["TF-IDF Cosine\n(scikit-learn)"]
    E --> G["Hybrid Ranker\n(app/ranker.py)"]
    F --> G
    C --> G
    G -->|Optional| H["Cross-Encoder Reranker\n(app/reranker.py)"]
    H --> I["Ranked Results + Explanations"]
    I --> J["FastAPI Backend\n(app/api.py)"]
    I --> K["Streamlit Dashboard\n(streamlit_app.py)"]
```

---

## Features

- **Multi-Format Parsing**: Extracts text from PDF (`PyMuPDF`), DOCX (`python-docx`, including tables), and TXT uploads.
- **PII Anonymisation**: Masks email addresses (`[email]`) and phone numbers (`[phone]`) before feature extraction and ranking.
- **~167-Skill Normalised Taxonomy**: Maps surface aliases (e.g., `ML` → `machine learning`, `sklearn` → `scikit-learn`, `k8s` → `kubernetes`) across Data Science, Software Engineering, Cloud/DevOps, and Data Engineering.
- **Section-Aware Skill Weighting**: Distinguishes resume sections (`Experience`, `Projects`, `Skills`, `Education`) and weights skills demonstrated in `Experience` (`1.0`) higher than skills listed only under `Skills` (`0.70`).
- **Softened Experience Scoring**: Candidates with `0` years of full-time experience against a multi-year requirement receive partial credit (`0.30`) when relevant internships or projects are detected.
- **Sentence-BERT + FAISS Retrieval**: Uses `sentence-transformers/all-MiniLM-L6-v2` with chunked resume embeddings indexed once in `faiss.IndexFlatIP` to retrieve top-50 candidates before hybrid scoring.
- **Offline TF-IDF Fallback**: Automatically falls back to TF-IDF cosine similarity without requiring FAISS or PyTorch when Sentence-BERT is unavailable.
- **Optional Cross-Encoder Reranker**: Supports `cross-encoder/ms-marco-MiniLM-L-6-v2` (`RERANKER_ENABLED = False` by default) to blend pairwise cross-encoder relevance into the top-50 candidates.
- **Interactive UI & REST API**: Includes both a Streamlit dashboard with adjustable score weights and a FastAPI service (`/health`, `/resumes`, `/match`).

---

## Tech Stack

- **Language**: Python 3.11 / 3.12
- **NLP & Retrieval**: `sentence-transformers`, `faiss-cpu`, `scikit-learn`, `numpy`
- **Document Parsing**: `pymupdf`, `python-docx`
- **Backend & UI**: `fastapi`, `uvicorn`, `streamlit`, `pandas`
- **Testing & CI**: `pytest`, `httpx` (FastAPI `TestClient`), GitHub Actions, Docker

---

## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 2. Install runtime dependencies
pip install -r requirements.txt

# 3. (Optional) Install test dependencies
pip install pytest httpx
```

---

## Usage

### Streamlit Dashboard
```bash
streamlit run streamlit_app.py
```
Paste a job description, upload PDF/DOCX/TXT resumes, adjust the hybrid ranking weights in the sidebar, and inspect per-candidate matched/missing skills.

### FastAPI Service
```bash
uvicorn app.api:app --reload
```
Interactive API documentation is available at `http://localhost:8000/docs`.

- `GET /health` — service status, uploaded resume count, active embedding backend
- `POST /resumes` — upload one or more PDF/DOCX/TXT files
- `DELETE /resumes` — clear stored resumes
- `POST /match` — rank uploaded resumes against `job_description`

---

## Evaluation Results

Measured on the bundled benchmark (`python evaluate.py`, `data/sample_jd.txt` + `data/resumes/`, cutoff `k = 3`):

| Method | Precision@3 | NDCG@3 | Top-3 Ranking |
|---|---:|---:|---|
| TF-IDF only | 0.67 | 0.97 | `ml_engineer.txt`, `data_analyst.txt`, `nlp_fresher.txt` |
| Hybrid (TF-IDF) | 0.67 | 1.00 | `ml_engineer.txt`, `nlp_fresher.txt`, `data_analyst.txt` |
| SBERT only | 0.67 | 1.00 | `ml_engineer.txt`, `nlp_fresher.txt`, `data_analyst.txt` |
| Hybrid (SBERT) | 0.67 | 1.00 | `ml_engineer.txt`, `nlp_fresher.txt`, `data_analyst.txt` |

> **Kaggle Dataset Evaluation**: `results/metrics.md` is not included because `data/Resume.csv` was not present during this run. Place the Kaggle dataset at `data/Resume.csv` and run `python evaluate_kaggle.py` to generate `results/metrics.csv` and `results/metrics.md`.

---

## Screenshots

| Streamlit Dashboard | FastAPI Swagger UI (`/docs`) |
|---|---|
| *(Add screenshot of Streamlit ranking table & skill breakdown here)* | *(Add screenshot of FastAPI `/docs` here)* |

---

## Limitations

- **No OCR for scanned PDFs**: Image-only PDFs return empty text because `PyMuPDF` extracts embedded text only.
- **Regex-based skill & date heuristics**: Custom or niche skill phrasing outside `SKILL_ALIASES` (~167 canonical skills) and non-standard date formats may be missed.
- **In-memory storage in API**: `app/api.py` stores parsed resumes in an in-memory dictionary (`RESUMES`); production deployments should back this with persistent storage.
- **Cross-encoder latency**: Enabling `RERANKER_ENABLED` adds cross-encoder inference overhead on top-50 candidates.

---

## Fairness & Bias Notes

- **Contact Anonymisation**: `clean_text()` in `app/parser.py` automatically masks email addresses (`[email]`) and phone numbers (`[phone]`) before embedding and feature extraction to avoid leaking personal contact or regional identifiers.
- **Early-Career Fairness**: Zero-year candidates with relevant internships or projects receive partial experience credit (`0.30`) rather than `0.0`, preventing strict year-count filters from eliminating strong freshers.
- **Human-in-the-Loop**: Scores are decision-support signals, not automated hiring decisions. Matched and missing skills are surfaced explicitly so recruiters can audit every ranking.

---

## Future Work

- OCR pipeline (Tesseract / PaddleOCR) for scanned PDF resumes
- Persistent database + disk-backed FAISS index synchronization for multi-user API deployments
- Large-scale evaluation and weight tuning once `data/Resume.csv` is supplied (`evaluate_kaggle.py`, `tune_weights.py`)
- Bias auditing across demographic proxies and skill calibration
