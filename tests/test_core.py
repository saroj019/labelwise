"""Unit and API tests for LabelWise (run with: python -m pytest -q)."""
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import main as main_mod
from app.agent import answer_question, run_tool
from app.chunking import chunk_text, clean_text
from app.config import estimate_cost_usd
from app.guardrails import (
    NOT_FOUND,
    check_input,
    check_review_needed,
    normalize_citations,
    verify_citations,
)
from app.retriever import hybrid_search, rrf, rrf_scores
import evaluate


def _make_reply(content="", tool_calls=None, prompt_tokens=100, completion_tokens=20):
    msg = SimpleNamespace(content=content, tool_calls=tool_calls or [])
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)


def _make_tool_call(call_id, name, args_dict):
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=json.dumps(args_dict)),
    )


class FakeLLM:
    def __init__(self, replies):
        self._replies = list(replies)
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        reply = self._replies[self.calls]
        self.calls += 1
        return reply


class _FakeCursor(list):
    def sort(self, *args, **kwargs):
        return self

    def limit(self, n):
        return _FakeCursor(self[:n])


class _FakeChunksCollection:
    def __init__(self, docs=None):
        self.docs = list(docs or [])

    def count_documents(self, flt):
        return 42 if not self.docs else len(self.docs)

    def aggregate(self, pipeline):
        return [
            {"_id": "ibuprofen", "chunks": 12, "url": "https://dailymed.nlm.nih.gov/a"}
        ]

    def find(self, flt=None, proj=None):
        flt = flt or {}
        if "$text" in flt:
            term = flt["$text"]["$search"].lower()
            out = [
                {"id": d["id"], "score": 1.0}
                for d in self.docs
                if term in d.get("content", "").lower()
                and ("drug" not in flt or d.get("drug") == flt["drug"])
            ]
            return _FakeCursor(out)
        if "id" in flt and isinstance(flt["id"], dict) and "$in" in flt["id"]:
            ids = set(flt["id"]["$in"])
            return _FakeCursor([d for d in self.docs if d["id"] in ids])
        if "drug" in flt:
            return _FakeCursor([d for d in self.docs if d.get("drug") == flt["drug"]])
        return _FakeCursor(self.docs)


class _FakeCountersCollection:
    def __init__(self):
        self._seqs = {}

    def find_one_and_update(self, flt, update, upsert=False, return_document=None):
        key = flt["_id"]
        inc = update["$inc"]["seq"]
        self._seqs[key] = self._seqs.get(key, 0) + inc
        return {"_id": key, "seq": self._seqs[key]}


class _FakeQueryLogsCollection:
    def __init__(self):
        self.logged = []
        self.updated = None

    def insert_one(self, doc):
        self.logged.append(doc)
        return SimpleNamespace(inserted_id=doc["id"])

    def find(self, flt=None, proj=None):
        return _FakeCursor([])

    def find_one_and_update(self, flt, update, projection=None, return_document=None):
        self.updated = (flt, update)
        return {"id": flt["id"], "status": update["$set"]["status"]}

    def aggregate(self, pipeline):
        return []


class FakeDB:
    """Minimal stand-in for PyMongo Database handle in API & retriever tests."""

    def __init__(self, chunk_docs=None):
        self.chunks = _FakeChunksCollection(chunk_docs)
        self.counters = _FakeCountersCollection()
        self.query_logs = _FakeQueryLogsCollection()
        self.logged = self.query_logs.logged

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def command(self, name):
        return {"ok": 1}


class LabelWiseCoreTests(unittest.TestCase):
    def test_clean_text_strips_html_and_whitespace(self):
        raw = "<p>Warnings:\n\t  Do not   exceed\x00 dose.</p>"
        self.assertEqual(clean_text(raw), "Warnings: Do not exceed dose.")

    def test_chunks_overlap_and_cover_text(self):
        text = " ".join(str(i) for i in range(400))
        chunks = chunk_text(text, size=180, overlap=30)
        self.assertEqual(chunks[0].split()[-30:], chunks[1].split()[:30])
        self.assertTrue(chunks[-1].endswith("399"))
        self.assertEqual(chunk_text("   "), [])

    def test_chunk_text_validates_args(self):
        with self.assertRaises(ValueError):
            chunk_text("hello", size=0)
        with self.assertRaises(ValueError):
            chunk_text("hello", size=10, overlap=10)

    def test_personal_advice_guardrail(self):
        self.assertIsNotNone(check_input("Can I take ibuprofen?"))
        self.assertIsNotNone(check_input("Should I double my dose tonight?"))
        self.assertIsNotNone(check_input("I am pregnant and have a fever."))
        self.assertIsNotNone(check_input("My child has an earache; what dose?"))
        self.assertIsNone(check_input("What are the warnings for ibuprofen?"))
        self.assertIsNone(
            check_input("What does the label say about pregnancy for lisinopril?")
        )

    def test_topic_aware_refusal_guidance(self):
        allergy_msg = check_input(
            "i used to have allergy to banana 2 years ago can i try eating it now"
        )
        self.assertIsNotNone(allergy_msg)
        self.assertIn("allergist", allergy_msg.lower())
        self.assertIn("supervised testing", allergy_msg.lower())
        self.assertNotIn("try eating it once", allergy_msg.lower())

        fever_msg = check_input("i have fever symptoms what to do")
        self.assertIsNotNone(fever_msg)
        self.assertIn("temperature", fever_msg.lower())
        self.assertIn("acetaminophen", fever_msg.lower())

        preg_msg = check_input("I am pregnant and have a fever.")
        self.assertIsNotNone(preg_msg)
        self.assertIn("trimester", preg_msg.lower())

        child_msg = check_input("My child has an earache; what dose?")
        self.assertIsNotNone(child_msg)
        self.assertIn("pediatrician", child_msg.lower())

    def test_citation_verification(self):
        sources = [{"id": 10}, {"id": 12}]
        self.assertTrue(verify_citations("Causes dizziness [10].", sources))
        self.assertTrue(verify_citations("See [10][12].", sources))
        self.assertEqual(normalize_citations("See 【10】【12】."), "See [10][12].")
        self.assertTrue(verify_citations(normalize_citations("Causes dizziness 【10】."), sources))
        self.assertFalse(verify_citations("Made up [99].", sources))
        self.assertFalse(verify_citations("No citation at all.", sources))

    def test_review_routing_rules(self):
        sources = [{"id": 1, "score": 0.03}]
        self.assertEqual(
            check_review_needed("Warnings?", "Text [1]", sources, 0), "no_tool_called"
        )
        self.assertEqual(
            check_review_needed("Warnings?", "Text", sources, 1), "missing_citations"
        )
        self.assertEqual(
            check_review_needed("Warnings?", "Text [99]", sources, 1),
            "invalid_citation_id",
        )
        self.assertEqual(
            check_review_needed("Overdose symptoms?", "Text [1]", sources, 1),
            "high_risk_topic",
        )
        weak = [{"id": 1, "score": 0.005}]
        self.assertEqual(
            check_review_needed("Warnings?", "Text [1]", weak, 1),
            "low_retrieval_confidence",
        )
        self.assertIsNone(
            check_review_needed("What are the warnings?", "Text [1]", sources, 1)
        )

    def test_rrf_prefers_items_in_both_lists(self):
        ranked = rrf([[1, 2, 4], [3, 2, 5]])
        self.assertEqual(ranked[0], 2)
        scores = rrf_scores([[1, 1, 2]])  # duplicate id ignored inside one list
        self.assertGreater(scores[1], scores[2])

    def test_hybrid_search_fuses_vector_and_text_mongo(self):
        docs = [
            {
                "id": 1,
                "drug": "ibuprofen",
                "section": "warnings",
                "url": "https://dailymed.nlm.nih.gov/1",
                "content": "May cause stomach bleeding.",
                "embedding": [1.0, 0.0],
            },
            {
                "id": 2,
                "drug": "ibuprofen",
                "section": "indications",
                "url": "https://dailymed.nlm.nih.gov/2",
                "content": "Used for fever reduction.",
                "embedding": [0.0, 1.0],
            },
        ]
        db = FakeDB(chunk_docs=docs)
        with patch("app.retriever.embed", return_value=[[1.0, 0.0]]):
            results = hybrid_search(db, "stomach", drug="Ibuprofen", top=2)
        self.assertEqual(results[0]["id"], 1)
        self.assertEqual(results[0]["text"], "May cause stomach bleeding.")
        self.assertIn("score", results[0])

    def test_cost_estimator_uses_env_rates(self):
        with patch.dict(
            os.environ,
            {"LLM_INPUT_COST_PER_1M": "1.0", "LLM_OUTPUT_COST_PER_1M": "2.0"},
        ):
            self.assertAlmostEqual(estimate_cost_usd(1000, 500), 0.002, places=6)

    def test_agent_refuses_personal_advice_without_calling_llm(self):
        llm = FakeLLM([])
        res = answer_question(None, "Can I take ibuprofen with milk?", client=llm, model="m")
        self.assertEqual(res["status"], "refused")
        self.assertEqual(res["tokens"], 0)
        self.assertEqual(llm.calls, 0)

    def test_agent_tool_call_and_valid_citation(self):
        chunk = {
            "id": 5,
            "drug": "ibuprofen",
            "section": "warnings",
            "url": "https://dailymed.nlm.nih.gov/x",
            "text": "May cause stomach bleeding.",
            "score": 0.032,
        }
        llm = FakeLLM(
            [
                _make_reply(
                    tool_calls=[
                        _make_tool_call(
                            "c1",
                            "get_drug_info",
                            {"drug": "ibuprofen", "query": "warnings"},
                        )
                    ]
                ),
                _make_reply(content="Ibuprofen may cause stomach bleeding [5]."),
            ]
        )
        with patch("app.agent.hybrid_search", return_value=[chunk]):
            res = answer_question(
                conn=None,
                question="What are the warnings for ibuprofen?",
                client=llm,
                model="test-model",
            )
        self.assertEqual(res["status"], "answered")
        self.assertEqual(res["sources"][0]["id"], 5)
        self.assertEqual(res["tool_calls"][0]["name"], "get_drug_info")
        self.assertEqual(res["tokens"], 240)

    def test_agent_handles_not_found(self):
        llm = FakeLLM(
            [
                _make_reply(
                    tool_calls=[
                        _make_tool_call("c1", "search_labels", {"query": "price"})
                    ]
                ),
                _make_reply(content=NOT_FOUND),
            ]
        )
        with patch("app.agent.hybrid_search", return_value=[]):
            res = answer_question(None, "Price of ibuprofen?", client=llm, model="m")
        self.assertEqual(res["status"], "not_found")

    def test_agent_flags_missing_citations_for_review(self):
        chunk = {
            "id": 5, "drug": "ibuprofen", "section": "warnings",
            "url": "https://dailymed.nlm.nih.gov/x", "text": "Stomach bleeding.",
            "score": 0.03,
        }
        llm = FakeLLM(
            [
                _make_reply(
                    tool_calls=[_make_tool_call("c1", "search_labels", {"query": "w"})]
                ),
                _make_reply(content="Uncited claim."),
            ]
        )
        with patch("app.agent.hybrid_search", return_value=[chunk]):
            res = answer_question(None, "Warnings for ibuprofen?", client=llm, model="m")
        self.assertEqual(res["status"], "needs_review")
        self.assertEqual(res["review_reason"], "missing_citations")

    def test_compare_drugs_calls_hybrid_search_twice(self):
        calls = []

        def fake_hs(conn, query, drug=None, top=5):
            calls.append((query, drug, top))
            return [{"id": len(calls), "drug": drug}]

        with patch("app.agent.hybrid_search", side_effect=fake_hs):
            out = run_tool(
                None,
                "compare_drugs",
                {"drug_a": "ibuprofen", "drug_b": "acetaminophen", "query": "warnings"},
            )
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(out), 2)
        self.assertEqual(calls[0][1], "ibuprofen")
        self.assertEqual(calls[1][1], "acetaminophen")

    def test_evaluate_has_50_cases(self):
        self.assertEqual(len(evaluate.CASES), 50)


class LabelWiseApiTests(unittest.TestCase):
    def setUp(self):
        main_mod._hits.clear()
        self.client = TestClient(main_mod.app)
        self.conn = FakeDB()

    def test_health_and_drugs(self):
        with patch("app.main.connect", return_value=self.conn):
            r = self.client.get("/health")
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["chunks"], 42)
            d = self.client.get("/drugs")
            self.assertEqual(d.status_code, 200)
            self.assertEqual(d.json()[0]["drug"], "ibuprofen")

    def test_drug_detail_endpoint(self):
        docs = [
            {
                "id": 1,
                "drug": "ibuprofen",
                "section": "indications_and_usage",
                "url": "https://dailymed.nlm.nih.gov/a",
                "content": "Temporarily relieves minor aches and pains.",
            },
            {
                "id": 2,
                "drug": "ibuprofen",
                "section": "adverse_reactions",
                "url": "https://dailymed.nlm.nih.gov/a",
                "content": "May cause upset stomach or dizziness.",
            },
        ]
        db = FakeDB(chunk_docs=docs)
        with patch("app.main.connect", return_value=db):
            ok = self.client.get("/drugs/ibuprofen")
            self.assertEqual(ok.status_code, 200)
            body = ok.json()
            self.assertEqual(body["drug"], "ibuprofen")
            keys = [s["key"] for s in body["sections"]]
            self.assertIn("uses", keys)
            self.assertIn("side_effects", keys)
            missing = self.client.get("/drugs/unknownmed")
            self.assertEqual(missing.status_code, 404)

    def test_ask_hides_unreviewed_answer(self):
        flagged = {
            "answer": "Uncited claim",
            "sources": [{"id": 1}],
            "tool_calls": [],
            "status": "needs_review",
            "review_reason": "missing_citations",
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "tokens": 15,
            "cost_usd": 0.0,
        }
        with patch("app.main.connect", return_value=self.conn), \
             patch("app.main.answer_question", return_value=flagged):
            r = self.client.post("/ask", json={"question": "Warnings for ibuprofen?"})
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["status"], "needs_review")
        self.assertEqual(body["sources"], [])
        self.assertNotIn("Uncited claim", body["answer"])

    def test_ask_rate_limit(self):
        ok_res = {
            "answer": "Refused.", "sources": [], "tool_calls": [],
            "status": "refused", "review_reason": None,
            "prompt_tokens": 0, "completion_tokens": 0, "tokens": 0, "cost_usd": 0.0,
        }
        with patch.dict(os.environ, {"RATE_LIMIT_PER_MIN": "2"}), \
             patch("app.main.connect", return_value=self.conn), \
             patch("app.main.answer_question", return_value=ok_res):
            self.assertEqual(
                self.client.post("/ask", json={"question": "Can I take it?"}).status_code, 200
            )
            self.assertEqual(
                self.client.post("/ask", json={"question": "Can I take it?"}).status_code, 200
            )
            self.assertEqual(
                self.client.post("/ask", json={"question": "Can I take it?"}).status_code, 429
            )

    def test_reviews_require_valid_key(self):
        with patch.dict(os.environ, {"REVIEW_KEY": "secret"}):
            self.assertEqual(self.client.get("/reviews").status_code, 401)
            with patch("app.main.connect", return_value=self.conn):
                r = self.client.get("/reviews", headers={"X-Review-Key": "secret"})
                self.assertEqual(r.status_code, 200)
                p = self.client.post(
                    "/reviews/7",
                    json={"approve": True, "note": "Looks grounded", "reviewer": "alex"},
                    headers={"X-Review-Key": "secret"},
                )
                self.assertEqual(p.status_code, 200)
                self.assertEqual(p.json()["status"], "approved")


if __name__ == "__main__":
    unittest.main()
