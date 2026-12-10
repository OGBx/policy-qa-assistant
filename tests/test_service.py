"""Offline tests: citation verification and the API contract, with a stubbed LLM."""

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.citations import normalize, verify_citations
from app.config import Settings
from app.documents import load_chunks
from app.main import create_app
from app.qa import PolicyQA

SETTINGS = Settings(llm_api_key="test-key")
CHUNKS = load_chunks(SETTINGS.policies_dir)


class StubRetriever:
    def search(self, query, top_k):
        return [(c, 1.0) for c in CHUNKS[:top_k]]


class StubLLM:
    """Mimics openai.OpenAI().chat.completions.create returning a fixed JSON payload."""

    def __init__(self, payload=None, exc=None):
        self.payload, self.exc = payload, exc
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        if self.exc:
            raise self.exc
        msg = SimpleNamespace(content=json.dumps(self.payload))
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def client_with(payload=None, exc=None):
    qa = PolicyQA(SETTINGS, llm_client=StubLLM(payload, exc), retriever=StubRetriever())
    return TestClient(create_app(qa))


# --- citation verification ---------------------------------------------------------

def test_normalize_ignores_markdown_and_spaces():
    assert normalize("- Domestic hotels:  maximum **NGN 80,000 per night**.") == "Domestic hotels: maximum NGN 80,000 per night"


def test_exact_quote_is_kept():
    out = verify_citations([{"doc_id": "04_business_travel_policy", "section": "4",
                             "quote": "Domestic hotels: maximum **NGN 80,000 per night**."}], CHUNKS)
    assert out == [{"doc_id": "04_business_travel_policy", "section": "4",
                    "quote": "Domestic hotels: maximum **NGN 80,000 per night**."}]


def test_quote_without_markdown_is_mapped_to_source_line():
    out = verify_citations([{"doc_id": "04_business_travel_policy", "section": "4",
                             "quote": "maximum NGN 80,000 per night"}], CHUNKS)
    assert out[0]["quote"] == "Domestic hotels: maximum **NGN 80,000 per night**."


def test_wrong_section_is_relabelled():
    out = verify_citations([{"doc_id": "04_business_travel_policy", "section": "2",
                             "quote": "Domestic hotels: maximum NGN 80,000 per night."}], CHUNKS)
    assert (out[0]["doc_id"], out[0]["section"]) == ("04_business_travel_policy", "4")


def test_invented_quote_is_dropped():
    out = verify_citations([{"doc_id": "01_annual_leave_policy", "section": "3",
                             "quote": "The company contributes 10% of salary to your pension."}], CHUNKS)
    assert out == []


# --- API contract --------------------------------------------------------------------

def test_health():
    with client_with({}) as c:
        r = c.get("/health")
        assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_answered_response_shape():
    payload = {"answered": True, "answer": "You get 10 working days.", "citations": [
        {"doc_id": "08_parental_leave_policy", "section": "2",
         "quote": "Fathers and partners receive **10 working days** of paternity leave at full pay."}]}
    with client_with(payload) as c:
        q = "How much paternity leave do I get?"
        body = c.post("/ask", json={"question": q}).json()
        assert body["question"] == q and body["answered"] is True
        assert set(body) == {"question", "answered", "answer", "citations"}
        assert body["citations"][0]["section"] == "2"


def test_refusal_has_empty_citations():
    payload = {"answered": False, "answer": "Not covered.", "citations": [
        {"doc_id": "01_annual_leave_policy", "section": "1", "quote": "x"}]}
    with client_with(payload) as c:
        body = c.post("/ask", json={"question": "Can I bring my dog?"}).json()
        assert body["answered"] is False and body["citations"] == []


def test_answer_without_verifiable_citation_becomes_refusal():
    payload = {"answered": True, "answer": "Pension is 10%.", "citations": [
        {"doc_id": "01_annual_leave_policy", "section": "3", "quote": "Pension is 10% of salary."}]}
    with client_with(payload) as c:
        body = c.post("/ask", json={"question": "Pension?"}).json()
        assert body["answered"] is False and body["citations"] == []


@pytest.mark.parametrize("body", [{}, {"question": ""}, {"question": "   "}, {"question": "x" * 1001}, {"question": 5}])
def test_invalid_requests_return_422(body):
    with client_with({}) as c:
        r = c.post("/ask", json=body)
        assert r.status_code == 422 and "error" in r.json()


def test_non_json_body_returns_422():
    with client_with({}) as c:
        r = c.post("/ask", content="hello", headers={"Content-Type": "application/json"})
        assert r.status_code == 422 and "error" in r.json()


def test_provider_failure_returns_500_not_refusal():
    with client_with(exc=RuntimeError("down")) as c:
        r = c.post("/ask", json={"question": "How much paternity leave do I get?"})
        assert r.status_code == 500 and "error" in r.json()
