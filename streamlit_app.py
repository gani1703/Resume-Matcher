"""Dashboard.  Run: streamlit run streamlit_app.py"""
import pandas as pd
import streamlit as st

from app import config
from app.embedder import Embedder
from app.parser import clean_text, extract_text
from app.ranker import rank_candidates

st.set_page_config(page_title="Resume Matcher", layout="wide")


@st.cache_resource
def load_embedder():
    return Embedder()


embedder = load_embedder()
st.title("Resume Screening and Job Matching")
st.caption(f"Embedding backend: {embedder.backend}")

with st.sidebar:
    st.header("Score weights")
    weights = {k: st.slider(k.capitalize(), 0.0, 1.0, float(v), 0.05)
               for k, v in config.DEFAULT_WEIGHTS.items()}

jd = st.text_area("Job description", height=220, placeholder="Paste the job description here")
files = st.file_uploader("Upload resumes", type=["pdf", "docx", "txt"], accept_multiple_files=True)

if st.button("Rank candidates", type="primary"):
    if not jd.strip() or not files:
        st.warning("Add a job description and at least one resume.")
        st.stop()

    resumes = {}
    for f in files:
        try:
            resumes[f.name] = clean_text(extract_text(f.getvalue(), f.name))
        except Exception as exc:
            st.error(f"Could not read {f.name}: {exc}")

    results = rank_candidates(jd, resumes, embedder, weights)
    st.subheader("Ranked candidates")
    st.dataframe(pd.DataFrame([{
        "Candidate": r.name, "Score": r.score, "Semantic": r.semantic, "Skills": r.skills,
        "Experience": r.experience, "Education": r.education,
    } for r in results]), hide_index=True)

    for r in results:
        with st.expander(f"{r.name}  |  score {r.score}"):
            st.write("Matched skills:", ", ".join(r.matched_skills) or "none")
            st.write("Missing skills:", ", ".join(r.missing_skills) or "none")
            st.write(f"Years of experience detected: {r.years:g}")
