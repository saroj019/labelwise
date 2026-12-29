# LabelWise

Official FDA / DailyMed drug-label Q&A assistant (**100 medicines, 2,928 indexed label chunks**) with inline citations, tool calling, guardrails, human review queue, audit trails, an interactive Drug Quick-View modal, and a 50-question evaluation suite.

> **Disclaimer:** Informational only. LabelWise summarizes official public FDA/DailyMed label text. It is **not** medical advice and refuses personal medical questions with topic-aware, safe guidance.

---

## Architecture

```text
React UI (Ask / Drug Quick-View / Review / Logs)  [static/index.html]
        |
FastAPI backend (auth, rate limit, API)           [app/main.py]
        |
Agent / RAG service (tools + guardrails)          [app/agent.py, app/guardrails.py]
        |                   |
LLM API (Groq/Gemini)   Hybrid Retriever          [app/retriever.py]
                            |
                     MongoDB / Atlas              [app/db.py]
                  (chunks, query_logs, counters)
                            ^
                   Ingestion script (100 drugs)   [app/ingest.py]
                   openFDA -> DailyMed URLs
```

One well-organized backend — no microservices. For this scale, splitting into services would add deployment and debugging overhead without real benefit.

---

## Run it locally (macOS)

```bash
cd ~/Desktop/labelwise

# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables
cp .env.example .env
# Edit .env and set:
#   DATABASE_URL (local MongoDB or MongoDB Atlas mongodb+srv://...)
#   LLM_BASE_URL, LLM_API_KEY, LLM_MODEL (e.g. Groq openai/gpt-oss-120b)
#   REVIEW_KEY (generate with: openssl rand -hex 32)

# 4. Start local MongoDB (optional if using MongoDB Atlas)
docker compose up -d

# 5. Quick smoke test of openFDA fetching (no DB needed)
python -m app.ingest --limit 5 --dry-run

# 6. Load drug labels (100 drugs, skips already ingested drugs with --skip-existing)
python -m app.ingest --skip-existing

# 7. Run unit + API tests (21 tests)
python -m pytest -q

# 8. Start the server (serves both API and React UI)
uvicorn app.main:app --reload
# Open http://localhost:8000 (or http://localhost:8000/docs for Swagger UI)

# 9. Run the evaluation suite (use --limit 10 on free-tier LLM rate limits)
python evaluate.py --limit 10 --output eval_report.json
```

---

## API endpoints

| Method | Path | Auth | Purpose |
|---|---|---|---|
| `GET` | `/` | Public | Serves the React UI (Ask, Drug Quick-View, Review Queue, Audit Logs) |
| `GET` | `/health` | Public | MongoDB ping connectivity and loaded chunk count |
| `GET` | `/drugs` | Public | List of 100 ingested drugs with chunk counts and DailyMed links |
| `GET` | `/drugs/{drug}` | Public | Instant structured overview (uses, side effects, warnings, contraindications, interactions) |
| `POST` | `/ask` | Rate-limited | Run guardrails -> tool loop -> hybrid search -> citation check -> audit log |
| `GET` | `/reviews?status=needs_review` | `X-Review-Key` | View flagged/approved/rejected answers with hydrated source chunks |
| `POST` | `/reviews/{log_id}` | `X-Review-Key` | Approve or reject a flagged answer with optional note and reviewer name |
| `GET` | `/logs?limit=50` | `X-Review-Key` | Audit log rows + summary KPIs (latency, tokens, cost, pending reviews) |

---

## Key features

- **Hybrid RAG (zero external vector DB):** Combines dense `all-MiniLM-L6-v2` (384-dim) NumPy cosine similarity with MongoDB `$text` search merged via **Reciprocal Rank Fusion (RRF)**.
- **3-tool LLM loop:** `search_labels`, `get_drug_info`, and `compare_drugs` capped by `MAX_TOOL_LOOPS` to prevent runaway token spend.
- **Unicode citation normalization:** Normalizes model-specific lenticular brackets (e.g. `【100】` -> `[100]`) before deterministic citation verification so valid answers are not falsely flagged.
- **Topic-aware safety guardrails:** Refuses personal medical questions (allergy re-exposure, fever/symptoms, pregnancy, pediatric, dosing) with concise, safe doctor-prep checklists instead of robotic dead-ends.
- **Interactive UI:** Calm mist-teal healthcare palette, XSS-safe markdown rendering (`**bold**`, lists, headings, clickable `[id]` pills), searchable medicine list with everyday/brand aliases (e.g. *Paracetamol / Dolo*, *Advil / Brufen*, *Zyrtec*, *Allegra*), and a Drug Quick-View modal with side effects, warnings, interactions, and comparison shortcuts.
- **Human-in-the-loop compliance:** Review Queue (`X-Review-Key` constant-time auth) and MongoDB audit logs (`query_logs`).

---

## Project structure

```text
labelwise/
├── app/
│   ├── config.py       # .env loader, DB name resolver & USD cost estimator
│   ├── chunking.py     # HTML/whitespace cleaner & overlapping word chunker
│   ├── embed.py        # Lazy-loaded all-MiniLM-L6-v2 (384-dim)
│   ├── db.py           # Pooled MongoDB client, indexes, atomic integer IDs & log helpers
│   ├── retriever.py    # NumPy cosine similarity + MongoDB $text merged via RRF
│   ├── guardrails.py   # Topic-aware personal advice filter, citation normalization & review checks
│   ├── agent.py        # Tool-calling loop (search_labels, get_drug_info, compare_drugs)
│   ├── ingest.py       # openFDA downloader for 100 common generic drugs (--skip-existing)
│   └── main.py         # FastAPI endpoints + serves static React UI
├── static/index.html   # Zero-build React 18 UI (Ask, Drug Quick-View, Review, Logs)
├── tests/test_core.py  # 21 unit & API tests (mocked LLM & MongoDB)
├── evaluate.py         # 50-question evaluation harness with JSON report export
├── Dockerfile
├── docker-compose.yml  # mongo:7
├── .github/workflows/ci.yml
├── .env.example
└── requirements.txt
```

---

## Design choices & trade-offs

| Choice | Why | Trade-off |
|---|---|---|
| Section-based, 180-word chunks (30-word overlap) | Keeps FDA topics together and fits `all-MiniLM-L6-v2`'s 256-token window without silent truncation | Very long warning paragraphs split across multiple chunks |
| MongoDB Atlas + NumPy cosine + `$text` (RRF) | Works on any local/free-tier MongoDB with zero Atlas index setup; fast at ~3k chunks (~2–5 MB of vectors) | At millions of chunks, migrate to native MongoDB Atlas `$vectorSearch` or a dedicated vector DB |
| Atomic integer IDs (`counters` collection) | Keeps `[12]` citations compact, readable, and consistent with guardrails and UI | Extra `counters` collection lookup on insert (batched per drug via `next_seq_block`) |
| OpenAI-compatible tool-calling schema | Switch between Groq and Gemini by changing `.env` only | Provider quirks (e.g. `【id】` brackets, extra Pydantic fields) require normalization & explicit serialization |
| Max 3 tool loops (`MAX_TOOL_LOOPS`) | Hard cap prevents runaway token spend | Complex multi-hop comparisons may stop early |
| Regex input guardrail + deterministic citation check | Fast, free, auditable, and unit-testable | Regex can miss paraphrased personal questions; citation ID check verifies *existence*, not semantic *entailment* |
| Constant-time `X-Review-Key` auth | Keeps reviewer endpoints simple with no OAuth/session overhead | Shared secret rather than per-user RBAC accounts |
| In-memory sliding-window rate limit | Zero extra infra | Resets on restart and does not share state across replicas (use Redis in prod) |
| FastAPI serves static React 18 page | Single deployment unit, no CORS/build pipeline split | No bundler/TypeScript for a larger frontend team |

---

## Honest assumptions & limits

- One openFDA label is fetched per generic drug (`limit=1`); real products differ by manufacturer and strength, so this is a learning/demo project, not a clinical tool.
- `verify_citations` checks that every `[id]` exists in the retrieved chunks. It does **not** prove the chunk entails the exact claim — adding an LLM-as-judge or NLI entailment check is the natural next upgrade.
- Before putting evaluation numbers on your resume, run `python evaluate.py --output eval_report.json` against a real database and LLM API key and use your own measured numbers.
