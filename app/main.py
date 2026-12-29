"""FastAPI backend for LabelWise (serves API + React frontend)."""
import hmac
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.agent import answer_question
from app.config import get_rate_limit_per_min, get_review_key
from app.db import connect, fetch_sources_by_ids, log_query
from app.guardrails import DISCLAIMER

STATIC_INDEX = Path(__file__).resolve().parent.parent / "static" / "index.html"

app = FastAPI(
    title="LabelWise",
    description="Grounded drug-label Q&A assistant with citations, guardrails, and audit trails.",
    version="1.0.0",
)

# Simple in-memory sliding-window rate limiter (resets on restart; use Redis for multi-instance).
_hits: dict[str, deque[float]] = defaultdict(deque)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class ReviewRequest(BaseModel):
    approve: bool
    note: str = Field(default="", max_length=500)
    reviewer: str = Field(default="reviewer", max_length=100)


def _require_reviewer(provided_key: str) -> None:
    expected = get_review_key()
    if not expected or not hmac.compare_digest(provided_key, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing X-Review-Key header.")


def _check_rate_limit(client_host: str) -> None:
    limit = get_rate_limit_per_min()
    now = time.time()
    q = _hits[client_host]
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= limit:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded ({limit} requests/min). Please wait a minute.",
        )
    q.append(now)


@app.get("/")
def home():
    return FileResponse(STATIC_INDEX)


@app.get("/health")
def health():
    try:
        with connect() as db:
            db.command("ping")
            chunk_count = db.chunks.count_documents({})
        return {"status": "ok", "database": "connected", "chunks": chunk_count}
    except Exception as exc:
        return {"status": "degraded", "database": str(exc), "chunks": 0}


@app.get("/drugs")
def list_drugs():
    with connect() as db:
        rows = list(
            db.chunks.aggregate(
                [
                    {
                        "$group": {
                            "_id": "$drug",
                            "chunks": {"$sum": 1},
                            "url": {"$min": "$url"},
                        }
                    },
                    {"$sort": {"_id": 1}},
                ]
            )
        )
    return [
        {"drug": r["_id"], "chunks": r["chunks"], "url": r["url"]}
        for r in rows
    ]


_DRUG_GROUPS = [
    ("uses", "What it's used for", ["indications_and_usage"]),
    ("side_effects", "Side effects", ["adverse_reactions"]),
    ("warnings", "Warnings & precautions", ["boxed_warning", "warnings", "warnings_and_cautions", "do_not_use", "stop_use", "ask_doctor"]),
    ("contraindications", "Who should not use it", ["contraindications"]),
    ("interactions", "Drug interactions", ["drug_interactions"]),
    ("pregnancy", "Pregnancy & special groups", ["pregnancy", "pregnancy_or_breast_feeding", "use_in_specific_populations"]),
    ("dosage", "Label dosing & overdose info", ["dosage_and_administration", "overdosage"]),
]


def _make_preview(text: str, limit: int = 210) -> str:
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= limit:
        return cleaned
    cut = cleaned.rfind(". ", 0, limit)
    if cut > limit // 2:
        return cleaned[: cut + 1]
    return cleaned[:limit].rstrip() + "..."


@app.get("/drugs/{drug}")
def get_drug_detail(drug: str):
    drug_norm = drug.strip().lower()
    with connect() as db:
        docs = list(
            db.chunks.find(
                {"drug": drug_norm},
                {"_id": 0, "id": 1, "drug": 1, "section": 1, "url": 1, "content": 1},
            ).sort("id", 1)
        )
    if not docs:
        raise HTTPException(status_code=404, detail=f"Drug '{drug_norm}' not found.")

    by_section: dict[str, list[str]] = defaultdict(list)
    for d in docs:
        by_section[d["section"]].append(d["content"])

    sections = []
    for key, label, raw_names in _DRUG_GROUPS:
        parts: list[str] = []
        for raw_name in raw_names:
            parts.extend(by_section.get(raw_name, []))
        if not parts:
            continue
        full_text = "\n\n".join(parts)
        sections.append(
            {
                "key": key,
                "label": label,
                "preview": _make_preview(parts[0]),
                "text": full_text,
                "chunk_count": len(parts),
            }
        )

    return {
        "drug": drug_norm,
        "url": docs[0]["url"],
        "chunks": len(docs),
        "sections": sections,
    }


@app.post("/ask")
def ask(body: AskRequest, request: Request):
    client_host = request.client.host if request.client else "unknown"
    _check_rate_limit(client_host)

    started = time.time()
    with connect() as db:
        result = answer_question(db, body.question)
        latency_ms = int((time.time() - started) * 1000)
        log_id = log_query(db, body.question, result, latency_ms)

    payload = {
        "log_id": log_id,
        "status": result["status"],
        "latency_ms": latency_ms,
        "tokens": result["tokens"],
        "cost_usd": result["cost_usd"],
        "tool_calls": result["tool_calls"],
        "disclaimer": DISCLAIMER,
    }
    if result["status"] == "needs_review":
        return {
            **payload,
            "answer": (
                "This answer was flagged for human review before being shown "
                f"(reason: {result['review_reason']})."
            ),
            "sources": [],
            "review_reason": result["review_reason"],
        }
    return {
        **payload,
        "answer": result["answer"],
        "sources": result["sources"],
        "review_reason": None,
    }


@app.get("/reviews")
def list_reviews(
    status: str = Query(default="needs_review"),
    x_review_key: str = Header(default=""),
):
    _require_reviewer(x_review_key)
    allowed = {"needs_review", "approved", "rejected"}
    if status not in allowed:
        raise HTTPException(status_code=400, detail=f"status must be one of {sorted(allowed)}")

    with connect() as db:
        rows = list(
            db.query_logs.find(
                {"status": status},
                {
                    "_id": 0,
                    "id": 1,
                    "question": 1,
                    "answer": 1,
                    "sources": 1,
                    "status": 1,
                    "review_reason": 1,
                    "review_note": 1,
                    "reviewed_by": 1,
                    "latency_ms": 1,
                    "tokens": 1,
                    "cost_usd": 1,
                    "created": 1,
                },
            )
            .sort("created", -1)
            .limit(100)
        )

        items = []
        for r in rows:
            source_ids = r.get("sources") if isinstance(r.get("sources"), list) else []
            hydrated = fetch_sources_by_ids(db, source_ids)
            created = r.get("created")
            items.append(
                {
                    "id": r["id"],
                    "question": r["question"],
                    "answer": r["answer"],
                    "sources": hydrated,
                    "status": r["status"],
                    "review_reason": r.get("review_reason"),
                    "review_note": r.get("review_note"),
                    "reviewed_by": r.get("reviewed_by"),
                    "latency_ms": r.get("latency_ms", 0),
                    "tokens": r.get("tokens", 0),
                    "cost_usd": r.get("cost_usd", 0.0),
                    "created": created.isoformat() if created else None,
                }
            )
    return items


@app.post("/reviews/{log_id}")
def submit_review(
    log_id: int,
    body: ReviewRequest,
    x_review_key: str = Header(default=""),
):
    _require_reviewer(x_review_key)
    from pymongo import ReturnDocument

    new_status = "approved" if body.approve else "rejected"
    with connect() as db:
        updated = db.query_logs.find_one_and_update(
            {"id": log_id, "status": "needs_review"},
            {
                "$set": {
                    "status": new_status,
                    "review_note": body.note.strip(),
                    "reviewed_by": body.reviewer.strip() or "reviewer",
                    "reviewed_at": datetime.now(timezone.utc),
                }
            },
            projection={"_id": 0, "id": 1, "status": 1},
            return_document=ReturnDocument.AFTER,
        )
    if not updated:
        raise HTTPException(
            status_code=404,
            detail="Pending review item not found (it may already be reviewed).",
        )
    return {"ok": True, "id": updated["id"], "status": updated["status"]}


@app.get("/logs")
def get_logs(
    limit: int = Query(default=50, ge=1, le=200),
    status: str | None = Query(default=None),
    x_review_key: str = Header(default=""),
):
    _require_reviewer(x_review_key)
    with connect() as db:
        stats_list = list(
            db.query_logs.aggregate(
                [
                    {
                        "$group": {
                            "_id": None,
                            "total_queries": {"$sum": 1},
                            "avg_latency_ms": {"$avg": "$latency_ms"},
                            "total_tokens": {"$sum": "$tokens"},
                            "total_cost_usd": {"$sum": "$cost_usd"},
                            "pending_reviews": {
                                "$sum": {
                                    "$cond": [{"$eq": ["$status", "needs_review"]}, 1, 0]
                                }
                            },
                        }
                    }
                ]
            )
        )
        stats = stats_list[0] if stats_list else {}

        query_filter = {"status": status} if status else {}
        rows = list(
            db.query_logs.find(
                query_filter,
                {
                    "_id": 0,
                    "id": 1,
                    "question": 1,
                    "status": 1,
                    "review_reason": 1,
                    "latency_ms": 1,
                    "tokens": 1,
                    "cost_usd": 1,
                    "tool_calls": 1,
                    "created": 1,
                },
            )
            .sort("created", -1)
            .limit(limit)
        )

    return {
        "summary": {
            "total_queries": stats.get("total_queries", 0),
            "avg_latency_ms": round(float(stats.get("avg_latency_ms") or 0), 1),
            "total_tokens": int(stats.get("total_tokens") or 0),
            "total_cost_usd": round(float(stats.get("total_cost_usd") or 0), 6),
            "pending_reviews": int(stats.get("pending_reviews") or 0),
        },
        "items": [
            {
                "id": r["id"],
                "question": r["question"],
                "status": r["status"],
                "review_reason": r.get("review_reason"),
                "latency_ms": r.get("latency_ms", 0),
                "tokens": r.get("tokens", 0),
                "cost_usd": r.get("cost_usd", 0.0),
                "tool_calls": r.get("tool_calls", []),
                "created": r["created"].isoformat() if r.get("created") else None,
            }
            for r in rows
        ],
    }
