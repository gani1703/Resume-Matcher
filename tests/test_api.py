"""FastAPI endpoint tests using TestClient (PDF + DOCX upload -> /match)."""
import io

import fitz
import pytest
from docx import Document
from fastapi.testclient import TestClient

from app import api
from app.embedder import Embedder


@pytest.fixture(autouse=True)
def reset_api_state(monkeypatch):
    api.RESUMES.clear()
    monkeypatch.setattr(api, "_embedder", Embedder(force_tfidf=True))
    yield
    api.RESUMES.clear()


def _make_pdf_bytes(text: str) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def _make_docx_bytes(text: str) -> bytes:
    doc = Document()
    doc.add_paragraph(text)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_root_serves_html():
    client = TestClient(api.app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "")
    assert "Resume Screening" in resp.text


def test_health_endpoint():
    client = TestClient(api.app)
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["resumes"] == 0
    assert body["backend"] in {"sbert", "tfidf"}


def test_upload_pdf_and_docx_then_match():
    client = TestClient(api.app)

    pdf_bytes = _make_pdf_bytes(
        "Senior Machine Learning Engineer with 4 years of experience. B.Tech in Computer Science.\n"
        "EXPERIENCE\nBuilt NLP systems in Python, PyTorch, Transformers, FastAPI, and Docker."
    )
    docx_bytes = _make_docx_bytes(
        "Frontend Web Developer with 2 years of experience. Diploma in Web Design.\n"
        "EXPERIENCE\nBuilt UI apps with React, JavaScript, HTML, and CSS."
    )

    upload_resp = client.post(
        "/resumes",
        files=[
            ("files", ("ml_candidate.pdf", pdf_bytes, "application/pdf")),
            (
                "files",
                (
                    "web_candidate.docx",
                    docx_bytes,
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                ),
            ),
        ],
    )
    assert upload_resp.status_code == 200
    upload_data = upload_resp.json()
    assert upload_data["errors"] == {}
    assert set(upload_data["saved"]) == {"ml_candidate.pdf", "web_candidate.docx"}
    assert set(upload_data["all_resumes"]) == {"ml_candidate.pdf", "web_candidate.docx"}
    assert upload_data["total"] == 2

    list_resp = client.get("/resumes")
    assert list_resp.status_code == 200
    assert list_resp.json()["total"] == 2

    match_resp = client.post(
        "/match",
        json={
            "job_description": (
                "Looking for an ML Engineer with 3+ years of experience in Python, "
                "PyTorch, Transformers, FastAPI, and Docker. Bachelor's degree required."
            ),
            "top_k": 5,
            "weights": {"semantic": 0.4, "skills": 0.4, "experience": 0.1, "education": 0.1},
        },
    )
    assert match_resp.status_code == 200
    ranked = match_resp.json()
    assert len(ranked) == 2
    assert ranked[0]["name"] == "ml_candidate.pdf"
    assert ranked[0]["score"] > ranked[1]["score"]
    assert "pytorch" in ranked[0]["matched_skills"]


def test_clear_resumes_and_empty_match_returns_400():
    client = TestClient(api.app)
    del_resp = client.delete("/resumes")
    assert del_resp.status_code == 200
    assert del_resp.json()["total"] == 0

    match_resp = client.post("/match", json={"job_description": "Python developer"})
    assert match_resp.status_code == 400
