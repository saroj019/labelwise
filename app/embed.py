"""Lazy-loaded sentence-transformers embedding helper."""
from functools import lru_cache

MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME)


def embed(texts: list[str]) -> list[list[float]]:
    """Embed a list of strings into L2-normalized 384-dim float vectors."""
    if not texts:
        return []
    vectors = _model().encode(texts, normalize_embeddings=True)
    return [v.tolist() for v in vectors]
