"""Run the 15 test questions against the running service and write results.csv.

Usage (service must be running):
    python eval/run_eval.py [--url http://localhost:8000] [--out results.csv]

Each response is graded automatically against eval/expected.json (a hand-written
key: required facts, required documents, and whether the question should be
refused). Citation quotes are also checked word for word against the source
files using the contract's normalisation. Automatic outcomes are then reviewed by
hand; manual judgements go in eval/manual_review.json and override the automatic
outcome and notes.
"""

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
FIELDS = ["id", "question", "answered", "answer", "citations", "outcome", "notes"]


def norm(text: str) -> str:
    """Contract normalisation: ignore **, #, - and extra spaces."""
    text = re.sub(r"\*\*|#|(?<!\w)-|-(?!\w)", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_sources() -> dict[str, str]:
    return {p.stem: norm(p.read_text(encoding="utf-8")) for p in (ROOT / "policies").glob("*.md")}


def section_exists(doc_text_raw: str, section: str) -> bool:
    return re.search(rf"^##\s+{re.escape(section)}\.", doc_text_raw, re.M) is not None


def grade(qid: str, resp: dict, key: dict, sources: dict, raw_docs: dict) -> tuple[str, list[str]]:
    notes: list[str] = []
    answered = resp.get("answered") is True
    citations = resp.get("citations") or []

    # contract checks on citations
    for c in citations:
        doc, sec, quote = c.get("doc_id"), str(c.get("section")), c.get("quote", "")
        if doc not in sources:
            notes.append(f"unknown doc_id {doc}")
        elif not section_exists(raw_docs[doc], sec):
            notes.append(f"section {sec} does not exist in {doc}")
        elif norm(quote).rstrip(".") not in sources[doc]:
            notes.append(f"quote not verbatim in {doc}: {quote!r}")

    if key["refuse"]:
        if not answered:
            return "correct_refusal", notes
        return "missed_refusal", notes + ["answered a question the documents do not cover"]
    if not answered:
        return "wrong_refusal", notes + ["refused although the answer is in the documents"]

    answer = resp.get("answer", "")
    missing = [alts[0] for alts in key["facts"]
               if not any(re.search(a, answer, re.I) for a in alts)]
    cited_docs = {c.get("doc_id") for c in citations}
    missing_docs = [d for d in key["docs"] if d not in cited_docs]
    if missing:
        notes.append(f"missing expected fact(s): {missing}")
    if missing_docs:
        notes.append(f"did not cite {missing_docs}")

    bad_cites = any("quote not verbatim" in n or "does not exist" in n or "unknown" in n for n in notes)
    if not missing and not missing_docs and not bad_cites:
        return "correct", notes
    if len(missing) < len(key["facts"]):
        return "partially_correct", notes
    return "incorrect", notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--questions", default=str(ROOT / "test_questions.csv"))
    ap.add_argument("--out", default=str(ROOT / "results.csv"))
    ap.add_argument("--pause", type=float, default=6.0, help="seconds between questions")
    args = ap.parse_args()

    expected = json.loads((ROOT / "eval" / "expected.json").read_text())
    review_path = ROOT / "eval" / "manual_review.json"
    manual = json.loads(review_path.read_text()) if review_path.exists() else {}
    sources = load_sources()
    raw_docs = {p.stem: p.read_text(encoding="utf-8") for p in (ROOT / "policies").glob("*.md")}

    with open(args.questions, newline="", encoding="utf-8") as f:
        questions = list(csv.DictReader(f))

    rows, counts = [], {}
    with httpx.Client(base_url=args.url, timeout=60) as client:
        client.get("/health").raise_for_status()
        for q in questions:
            qid, text = q["id"], q["question"]
            t0 = time.time()
            r = client.post("/ask", json={"question": text})
            elapsed = time.time() - t0
            if r.status_code != 200:
                resp = {"answered": False, "answer": f"HTTP {r.status_code}: {r.text}", "citations": []}
                outcome, notes = "incorrect", [f"request failed with HTTP {r.status_code}"]
            else:
                resp = r.json()
                outcome, notes = grade(qid, resp, expected[qid], sources, raw_docs)
            if qid in manual:
                outcome = manual[qid].get("outcome", outcome)
                notes = [manual[qid]["notes"]] if manual[qid].get("notes") else notes
            counts[outcome] = counts.get(outcome, 0) + 1
            rows.append({
                "id": qid,
                "question": text,
                "answered": str(resp.get("answered") is True).lower(),
                "answer": resp.get("answer", ""),
                "citations": ";".join(f"{c['doc_id']}#{c['section']}" for c in resp.get("citations", [])),
                "outcome": outcome,
                "notes": "; ".join(notes),
            })
            print(f"[{qid:>2}] {outcome:<17} {elapsed:4.1f}s  {rows[-1]['citations'] or '-'}")
            time.sleep(args.pause)  # stay inside free-tier rate limits

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    correct = counts.get("correct", 0)
    refusals = counts.get("correct_refusal", 0)
    print(f"\nCorrect answers: {correct}  Correct refusals: {refusals}  "
          f"Failures: {len(rows) - correct - refusals}  ({counts})")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
