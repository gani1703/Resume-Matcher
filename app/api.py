"""Step 5: FastAPI backend.  Run: uvicorn app.api:app --reload  (docs at /docs)"""
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .embedder import Embedder
from .parser import clean_text, extract_text
from .ranker import rank_candidates

app = FastAPI(title="Resume Screening and Job Matching API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

INDEX_HTML = Path(__file__).resolve().parent.parent / "index.html"
RESUMES: dict = {}   # in-memory store; swap for PostgreSQL + a vector DB later
_embedder = None


def get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        _embedder = Embedder()
    return _embedder


class MatchRequest(BaseModel):
    job_description: str
    top_k: int = 10
    weights: Optional[dict[str, float]] = None


@app.get("/")
def root():
    if not INDEX_HTML.exists():
        raise HTTPException(404, "index.html not found")
    return FileResponse(INDEX_HTML)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "resumes": len(RESUMES),
        "names": list(RESUMES.keys()),
        "backend": get_embedder().backend,
    }


@app.get("/resumes")
def list_resumes():
    return {"resumes": list(RESUMES.keys()), "total": len(RESUMES)}


@app.post("/resumes")
async def upload_resumes(files: list[UploadFile] = File(...)):
    saved, errors = [], {}
    for f in files:
        try:
            RESUMES[f.filename] = clean_text(extract_text(await f.read(), f.filename))
            saved.append(f.filename)
        except Exception as exc:
            errors[f.filename] = str(exc)
    return {
        "saved": saved,
        "errors": errors,
        "total": len(RESUMES),
        "all_resumes": list(RESUMES.keys()),
    }


@app.delete("/resumes")
def clear_resumes():
    RESUMES.clear()
    return {"total": 0}


@app.post("/match")
def match(req: MatchRequest):
    if not RESUMES:
        raise HTTPException(400, "Upload resumes first via POST /resumes")
    results = rank_candidates(req.job_description, RESUMES, get_embedder(), weights=req.weights)
    return [asdict(r) for r in results[: req.top_k]]
