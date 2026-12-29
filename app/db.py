"""MongoDB connection, indexes, atomic integer IDs, and audit log helpers."""
from datetime import datetime, timezone
from threading import Lock

from app.config import get_database_name, get_database_url

_client = None
_client_uri = None
_initialized_keys: set[tuple[str, str]] = set()
_lock = Lock()


class _PooledDB:
    """Thin context-manager wrapper around a shared PyMongo Database handle.

    Supports both ``with connect() as db:`` and direct ``db = connect()`` usage
    without tearing down the underlying pooled MongoClient per request.
    """

    def __init__(self, db):
        self._db = db

    def __enter__(self):
        return self._db

    def __exit__(self, *args):
        return False

    def __getattr__(self, name):
        return getattr(self._db, name)


def _ensure_indexes(db) -> None:
    db.chunks.create_index("id", unique=True)
    db.chunks.create_index("drug")
    db.chunks.create_index([("content", "text")], name="idx_chunks_text")

    db.query_logs.create_index("id", unique=True)
    db.query_logs.create_index([("status", 1), ("created", -1)], name="idx_query_logs_status")


def connect():
    """Return a pooled MongoDB database handle with required indexes ensured."""
    from pymongo import MongoClient

    global _client, _client_uri
    uri = get_database_url()
    db_name = get_database_name()

    with _lock:
        if _client is None or _client_uri != uri:
            if _client is not None:
                _client.close()
            _client = MongoClient(uri, serverSelectionTimeoutMS=5000)
            _client_uri = uri
            _initialized_keys.clear()

        db = _client[db_name]
        key = (uri, db_name)
        if key not in _initialized_keys:
            _ensure_indexes(db)
            _initialized_keys.add(key)

    return _PooledDB(db)


def next_seq(db, name: str) -> int:
    """Atomically allocate and return the next integer ID for a collection."""
    from pymongo import ReturnDocument

    doc = db.counters.find_one_and_update(
        {"_id": name},
        {"$inc": {"seq": 1}},
        upsert=True,
        return_document=ReturnDocument.AFTER,
    )
    return int(doc["seq"])


def next_seq_block(db, name: str, count: int) -> list[int]:
    """Atomically allocate ``count`` contiguous integer IDs."""
    from pymongo import ReturnDocument

    if count <= 0:
        return []
    doc = db.counters.find_one_and_update(
        {"_id": name},
        {"$inc": {"seq": count}},
        upsert=True,
        return_document=ReturnDocument.AFTER,
    )
    end = int(doc["seq"])
    return list(range(end - count + 1, end + 1))


def log_query(db, question: str, result: dict, latency_ms: int) -> int:
    """Persist an audit log entry and return its integer id."""
    log_id = next_seq(db, "query_logs")
    source_ids = [s["id"] for s in result.get("sources", [])]
    db.query_logs.insert_one(
        {
            "id": log_id,
            "question": question,
            "answer": result["answer"],
            "sources": source_ids,
            "tool_calls": result.get("tool_calls", []),
            "status": result["status"],
            "review_reason": result.get("review_reason"),
            "review_note": None,
            "reviewed_by": None,
            "reviewed_at": None,
            "latency_ms": latency_ms,
            "prompt_tokens": result.get("prompt_tokens", 0),
            "completion_tokens": result.get("completion_tokens", 0),
            "tokens": result.get("tokens", 0),
            "cost_usd": result.get("cost_usd", 0.0),
            "created": datetime.now(timezone.utc),
        }
    )
    return log_id


def fetch_sources_by_ids(db, ids: list[int]) -> list[dict]:
    """Hydrate chunk details for a list of chunk IDs, preserving order."""
    if not ids:
        return []
    docs = db.chunks.find(
        {"id": {"$in": ids}},
        {"_id": 0, "id": 1, "drug": 1, "section": 1, "url": 1, "content": 1},
    )
    by_id = {
        d["id"]: {
            "id": d["id"],
            "drug": d["drug"],
            "section": d["section"],
            "url": d["url"],
            "text": d["content"],
        }
        for d in docs
    }
    return [by_id[i] for i in ids if i in by_id]
