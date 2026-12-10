"""Question answering pipeline: retrieve -> generate (JSON) -> verify citations -> respond."""

import json
import logging

from openai import OpenAI

from .citations import verify_citations
from .config import Settings
from .documents import Chunk, load_chunks
from .retriever import HybridRetriever

log = logging.getLogger("policy_qa")

REFUSAL_ANSWER = "The policy documents do not contain information about this."

SYSTEM_PROMPT = """You are the Kestrel Nova Ltd policy assistant. You answer employee questions using ONLY the policy excerpts provided in the user message. You have no other knowledge of this company.

Rules:
1. Use only facts stated in the excerpts. Never use general knowledge, typical company practice, or the law of any country to fill gaps. Do not guess.
2. If the excerpts do not contain the information needed to answer the question, set "answered" to false and "citations" to []. A topic merely appearing nearby (e.g. salary is mentioned, but not pensions) does NOT count as an answer.
3. If the question has several parts and only some are covered, answer the covered parts, say plainly which part the policies do not cover, and set "answered" to true.
4. When a question involves a specific situation (amounts, durations, dates), apply the policy rules to it and state the conclusion (e.g. "NGN 70,000 is within the NGN 80,000 limit"). Show simple arithmetic when you calculate.
5. Every fact in your answer must be supported by a citation. Cite each document you use. Cite only the excerpts your answer actually relies on.
6. A citation "quote" must be copied character for character from ONE excerpt (a full sentence or bullet line is best). Do not paraphrase, shorten words, or merge lines in a quote. "doc_id" and "section" must be exactly the values shown in that excerpt's header.
7. Write the answer in plain, friendly language for an employee, in 1-4 sentences. Do not mention "excerpts" or "context".

Respond with a single JSON object and nothing else, in this format:
{"answered": true, "answer": "...", "citations": [{"doc_id": "04_business_travel_policy", "section": "4", "quote": "Domestic hotels: maximum **NGN 80,000 per night**."}]}
or, when the policies do not cover the question:
{"answered": false, "answer": "The policy documents do not contain information about this.", "citations": []}"""


UNICODE_FIXES = str.maketrans({
    " ": " ", " ": " ", " ": " ", " ": " ", " ": " ",  # odd spaces
    "‐": "-", "‑": "-",                                                # odd hyphens
    "‘": "'", "’": "'", "“": '"', "”": '"',
})


def clean_text(text: str) -> str:
    """Replace non-breaking spaces/hyphens etc. that some models emit with plain ASCII."""
    return " ".join(text.translate(UNICODE_FIXES).split())


class LLMError(RuntimeError):
    """The model provider failed or returned unusable output."""


def format_context(results: list[tuple[Chunk, float]]) -> str:
    blocks = []
    for chunk, _ in results:
        blocks.append(
            f'<excerpt doc_id="{chunk.doc_id}" section="{chunk.section}">\n'
            f"{chunk.doc_title} - Section {chunk.section}. {chunk.heading}\n{chunk.body}\n</excerpt>"
        )
    return "\n\n".join(blocks)


class PolicyQA:
    def __init__(self, settings: Settings, llm_client: OpenAI | None = None, retriever=None):
        self.settings = settings
        self.chunks = load_chunks(settings.policies_dir)
        self.retriever = retriever or HybridRetriever(
            self.chunks, settings.embedding_model, settings.embedding_cache
        )
        self.llm = llm_client or OpenAI(
            api_key=settings.llm_api_key or "missing-key",
            base_url=settings.llm_base_url,
            timeout=settings.llm_timeout_s,
            max_retries=3,  # backs off on 429 rate limits (honours Retry-After)
        )

    # -- generation ---------------------------------------------------------------
    def _generate(self, question: str, context: str) -> dict:
        if not self.settings.llm_api_key:
            raise LLMError("LLM_API_KEY is not set")
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Policy excerpts:\n\n{context}\n\nEmployee question: {question}\n\nReturn JSON only."},
        ]
        last_err: Exception | None = None
        for _ in range(2):  # one retry on malformed JSON
            try:
                resp = self.llm.chat.completions.create(
                    model=self.settings.llm_model,
                    messages=messages,
                    temperature=0,
                    max_tokens=3000,
                    response_format={"type": "json_object"},
                )
            except Exception as e:  # provider down, auth error, timeout ...
                raise LLMError(f"model provider error: {type(e).__name__}") from e
            content = resp.choices[0].message.content or ""
            try:
                data = json.loads(content)
                if isinstance(data, dict):
                    return data
            except json.JSONDecodeError as e:
                last_err = e
        raise LLMError("model returned invalid JSON") from last_err

    # -- public API ---------------------------------------------------------------
    def ask(self, question: str) -> dict:
        results = self.retriever.search(question, self.settings.top_k)
        log.info("retrieved: %s", [c.key for c, _ in results])
        data = self._generate(question, format_context(results))

        answered = data.get("answered") is True
        answer = clean_text(str(data.get("answer") or ""))
        citations = verify_citations(data.get("citations") or [], self.chunks) if answered else []

        # Guardrail: an answer we cannot ground in a verbatim quote is not returned.
        if not answered or not citations or not answer:
            if answered:
                log.warning("answer dropped: no verifiable citation (raw=%s)", data.get("citations"))
            return {"question": question, "answered": False, "answer": REFUSAL_ANSWER, "citations": []}

        return {"question": question, "answered": True, "answer": answer, "citations": citations}
