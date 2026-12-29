"""Hybrid search combining NumPy cosine similarity and MongoDB text search."""
import numpy as np
from app.embed import embed


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion (RRF): merge ranked document ID lists.

    Why RRF? Cosine similarity and MongoDB textScore live on completely
    different numeric scales. RRF only uses *rank positions* (1 / (k + rank)),
    so chunks appearing near the top of BOTH lists naturally float to the top.
    """
    scores = rrf_scores(rankings, k=k)
    return sorted(scores, key=scores.get, reverse=True)


def rrf_scores(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """Return RRF score map {doc_id: score}."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        seen: set[int] = set()
        for rank, item in enumerate(ranking):
            if item in seen:
                continue
            seen.add(item)
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank + 1)
    return scores


def _vector_search(db, query_vec: list[float], drug_filter: dict, candidates: int) -> list[int]:
    """Rank matching chunks by cosine similarity in Python using NumPy."""
    docs = list(
        db.chunks.find(
            drug_filter,
            {"_id": 0, "id": 1, "embedding": 1},
        )
    )
    if not docs:
        return []

    q = np.asarray(query_vec, dtype=np.float32)
    q_norm = np.linalg.norm(q)
    if q_norm == 0.0:
        return []
    q = q / q_norm

    valid_ids: list[int] = []
    valid_vecs: list[list[float]] = []
    for doc in docs:
        vec = doc.get("embedding")
        if vec:
            valid_ids.append(doc["id"])
            valid_vecs.append(vec)
    if not valid_ids:
        return []

    matrix = np.asarray(valid_vecs, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1)
    norms[norms == 0.0] = 1.0
    sims = (matrix @ q) / norms

    limit = min(candidates, len(valid_ids))
    top_idx = np.argsort(-sims)[:limit]
    return [valid_ids[int(i)] for i in top_idx]


def _keyword_search(db, query: str, drug_filter: dict, candidates: int) -> list[int]:
    """Rank matching chunks using MongoDB full-text ($text) search."""
    text_query = query.strip()
    if not text_query:
        return []
    mongo_filter = {**drug_filter, "$text": {"$search": text_query}}
    projection = {"_id": 0, "id": 1, "score": {"$meta": "textScore"}}
    cursor = (
        db.chunks.find(mongo_filter, projection)
        .sort([("score", {"$meta": "textScore"})])
        .limit(candidates)
    )
    return [doc["id"] for doc in cursor]


def hybrid_search(
    db,
    query: str,
    drug: str | None = None,
    top: int = 5,
    candidates: int = 20,
) -> list[dict]:
    """Run vector + keyword search and return the top fused chunks."""
    drug_norm = drug.strip().lower() if drug else None
    drug_filter = {"drug": drug_norm} if drug_norm else {}
    vector = embed([query])[0]

    by_vector = _vector_search(db, vector, drug_filter, candidates)
    by_keyword = _keyword_search(db, query, drug_filter, candidates)

    scores = rrf_scores([by_vector, by_keyword])
    ids = sorted(scores, key=scores.get, reverse=True)[:top]
    if not ids:
        return []

    rows = db.chunks.find(
        {"id": {"$in": ids}},
        {"_id": 0, "id": 1, "drug": 1, "section": 1, "url": 1, "content": 1},
    )
    found = {r["id"]: r for r in rows}

    return [
        {
            "id": found[i]["id"],
            "drug": found[i]["drug"],
            "section": found[i]["section"],
            "url": found[i]["url"],
            "text": found[i]["content"],
            "score": round(scores[i], 5),
        }
        for i in ids
        if i in found
    ]
