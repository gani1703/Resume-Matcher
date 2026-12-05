"""Pytest configuration: load FAISS before OpenBLAS/numpy thread pools initialise on Windows."""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

try:
    import faiss  # noqa: F401
except Exception:
    pass
