from pathlib import Path

from app.embedder import Embedder
from app.extractor import build_profile, extract_education, extract_years
from app.parser import clean_text
from app.ranker import rank_candidates
from app.skills import extract_skills

DATA = Path(__file__).resolve().parent.parent / "data"


def test_skill_normalisation():
    found = extract_skills("Worked on ML, sklearn and C++ plus JavaScript.")
    assert {"machine learning", "scikit-learn", "c++", "javascript"} <= found
    assert "java" not in found  # must not match inside "JavaScript"


def test_years_and_education():
    assert extract_years("I have 3 years and 5 yrs of work", "candidate") == 5
    assert extract_years("Need 2-4 years of experience", "job") == 2
    assert extract_education("B.Tech in CSE") == 2
    assert extract_education("Final year BE student") == 2
    assert extract_education("M.Tech Data Science") == 3


def test_anonymise():
    out = clean_text("Mail me at jane@x.com or 98765 43210. Worked 2019-2023.")
    assert "jane@x.com" not in out and "98765" not in out
    assert "2019-2023" in out


def test_ranking_prefers_relevant_candidate():
    jd = (DATA / "sample_jd.txt").read_text()
    resumes = {p.name: clean_text(p.read_text()) for p in (DATA / "resumes").glob("*.txt")}
    results = rank_candidates(jd, resumes, Embedder(force_tfidf=True))
    assert results[0].name == "ml_engineer.txt"
    assert results[-1].name == "web_developer.txt"
    assert "pytorch" in results[0].matched_skills
