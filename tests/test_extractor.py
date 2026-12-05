"""Unit tests for Phase 6 improvements: expanded skills, section weighting, softened experience."""
from app.embedder import Embedder
from app.extractor import build_profile, extract_skill_weights, split_sections
from app.ranker import rank_candidates
from app.skills import SKILL_ALIASES, extract_skills


def test_skill_aliases_expanded_to_around_150():
    assert len(SKILL_ALIASES) >= 140


def test_expanded_domain_skills_extracted():
    text = (
        "Built ETL pipelines with Apache Airflow, dbt, and PySpark on Snowflake and BigQuery. "
        "Deployed FastAPI microservices with Terraform, Helm, Prometheus, and XGBoost."
    )
    found = extract_skills(text)
    expected = {
        "etl", "airflow", "dbt", "spark", "snowflake", "bigquery",
        "fastapi", "microservices", "terraform", "helm", "prometheus", "xgboost",
    }
    assert expected <= found


def test_section_detection_and_experience_weight_higher_than_skills():
    resume_exp = """
SKILLS
SQL

EXPERIENCE
Software Engineer (2021 - 2024)
Built backend APIs in Python and Docker.
"""
    resume_skills_only = """
SKILLS
Python, Docker, SQL

EDUCATION
B.Tech Computer Science
"""
    sections = split_sections(resume_exp)
    assert "skills" in sections and "experience" in sections

    w_exp = extract_skill_weights(resume_exp)
    w_sk = extract_skill_weights(resume_skills_only)
    assert w_exp["python"] > w_sk["python"]
    assert w_exp["docker"] > w_sk["docker"]

    jd = "Looking for an engineer with Python and Docker."
    emb = Embedder(force_tfidf=True)
    res = rank_candidates(
        jd,
        {"exp_cand": resume_exp, "skills_only_cand": resume_skills_only},
        emb,
        weights={"semantic": 0.0, "skills": 1.0, "experience": 0.0, "education": 0.0},
    )
    assert res[0].name == "exp_cand"
    assert res[0].skills > res[1].skills


def test_softened_experience_score_for_zero_years_with_internships_or_projects():
    fresher_with_proj = """
EDUCATION
B.Tech in Computer Science

PROJECTS
Built a RAG chatbot with Python and FastAPI.
Internship: 6 months as ML Intern.
"""
    fresher_without_proj = """
EDUCATION
B.Tech in Computer Science
Skills: Python, FastAPI
"""
    p_proj = build_profile(fresher_with_proj)
    p_plain = build_profile(fresher_without_proj)
    assert p_proj.years == 0.0 and p_proj.has_internship and p_proj.has_projects
    assert p_plain.years == 0.0 and not p_plain.has_internship and not p_plain.has_projects

    jd = "ML Engineer with 2 years of experience in Python and FastAPI. B.Tech required."
    emb = Embedder(force_tfidf=True)
    results = {
        r.name: r
        for r in rank_candidates(
            jd,
            {"with_proj": fresher_with_proj, "no_proj": fresher_without_proj},
            emb,
        )
    }
    assert results["with_proj"].experience == 0.3
    assert results["no_proj"].experience == 0.0
