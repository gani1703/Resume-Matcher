"""Step 4: hybrid ranking = semantic + skills + experience + education, with explanations."""
from dataclasses import dataclass

import numpy as np

from . import config
from .extractor import build_profile
from .reranker import Reranker


@dataclass
class MatchResult:
    name: str
    score: float
    semantic: float
    skills: float
    experience: float
    education: float
    years: float
    matched_skills: list
    missing_skills: list


def _experience_score(cand_years: float, jd_years: float, has_internship: bool, has_projects: bool) -> float:
    if jd_years <= 0:
        return 1.0
    if cand_years > 0:
        return min(cand_years / jd_years, 1.0)
    if has_internship or has_projects:
        return config.EXPERIENCE_ZERO_PARTIAL
    return 0.0


def rank_candidates(
    jd_text: str,
    resumes: dict,
    embedder,
    weights: dict = None,
    reranker: Reranker | None = None,
) -> list:
    """resumes: {candidate_name: resume_text}. Returns results sorted best-first (score 0-100)."""
    if not resumes:
        return []

    w = {**config.DEFAULT_WEIGHTS, **(weights or {})}
    total = sum(w.values()) or 1.0

    jd = build_profile(jd_text, kind="job")

    if embedder.backend == "sbert":
        # Compute resume embeddings once in FAISS and retrieve top-50 candidates before hybrid scoring
        retrieved = embedder.search(jd_text, resumes, top_k=config.FAISS_TOP_K)
        names = [name for name, _ in retrieved]
        semantic = [score for _, score in retrieved]
    else:
        # TF-IDF fallback works directly without FAISS
        names = list(resumes)
        semantic = embedder.similarity(jd_text, [resumes[n] for n in names])

    results = []
    for name, sem in zip(names, semantic):
        cand = build_profile(resumes[name])
        matched = sorted(jd.skills & cand.skills)
        missing = sorted(jd.skills - cand.skills)

        if jd.skills:
            weighted_hits = sum(cand.skill_weights.get(s, 1.0) for s in matched)
            skill_score = min(weighted_hits / len(jd.skills), 1.0)
        else:
            skill_score = 0.0

        exp_score = _experience_score(cand.years, jd.years, cand.has_internship, cand.has_projects)
        edu_score = min(cand.education / jd.education, 1.0) if jd.education > 0 else 1.0
        sem_score = float(np.clip(sem, 0.0, 1.0))

        final = 100 * (
            w["semantic"] * sem_score
            + w["skills"] * skill_score
            + w["experience"] * exp_score
            + w["education"] * edu_score
        ) / total

        results.append(MatchResult(
            name=name, score=round(final, 1), semantic=round(sem_score, 3),
            skills=round(skill_score, 3), experience=round(exp_score, 3),
            education=round(edu_score, 3), years=cand.years,
            matched_skills=matched, missing_skills=missing,
        ))

    ranked = sorted(results, key=lambda r: r.score, reverse=True)

    active_reranker = reranker
    if active_reranker is None and config.RERANKER_ENABLED:
        active_reranker = Reranker(enabled=True)
    if active_reranker is not None and active_reranker.available:
        ranked = active_reranker.rerank(jd_text, ranked, resumes, top_k=config.FAISS_TOP_K)

    return ranked
