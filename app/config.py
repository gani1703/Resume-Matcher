EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Weights for the hybrid score (normalised automatically, so they need not sum to 1)
DEFAULT_WEIGHTS = {
    "semantic": 0.45,
    "skills": 0.35,
    "experience": 0.10,
    "education": 0.10,
}

# MiniLM reads about 256 tokens only, so long resumes are split into chunks
CHUNK_WORDS = 120
TOP_CHUNKS = 3

# FAISS retrieval cutoff before hybrid scoring
FAISS_TOP_K = 50

# Cross-encoder reranker (optional, off by default)
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANKER_ENABLED = False
RERANKER_WEIGHT = 0.20

# Partial experience credit when candidate has 0 years but has internships or projects
EXPERIENCE_ZERO_PARTIAL = 0.30



