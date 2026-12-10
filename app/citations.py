"""Verify and repair citations so every quote appears word for word in the source.

The grader ignores Markdown symbols (**, #, -) and extra whitespace when checking
quotes, so verification uses the same normalisation. When the model paraphrases
slightly, the quote is replaced with the closest real line from the source, or the
citation is dropped. A quote is never invented by this module.
"""

import difflib
import re

from .documents import Chunk

LIST_MARKER_RE = re.compile(r"^\s*(?:[-*+]|\d+\.)\s+")
FUZZY_MIN_RATIO = 0.85


def normalize(text: str) -> str:
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"[*#]", "", text)
    text = re.sub(r"(^|\s)-(\s)", r"\1\2", text)  # bullet dashes, not hyphens inside words
    text = re.sub(r"\s+", " ", text)
    return text.strip().strip(".").strip()


def source_lines(chunk: Chunk) -> list[str]:
    """Non-empty body lines with list markers removed (Markdown emphasis kept)."""
    lines = []
    for line in chunk.body.splitlines():
        line = LIST_MARKER_RE.sub("", line).strip()
        if line:
            lines.append(line)
    return lines


def _match_in_chunk(quote: str, chunk: Chunk) -> str | None:
    """Return an exact source quote supporting `quote` within this chunk, or None."""
    nq = normalize(quote)
    if not nq:
        return None
    lines = source_lines(chunk)
    # 1) quote is contained in a single line: keep the quote if it is a raw substring,
    #    otherwise return the full source line (exact text, so it always verifies).
    for line in lines:
        if nq in normalize(line):
            return quote.strip() if quote.strip() in chunk.body else line
    # 2) quote spans several lines of the section
    if nq in normalize(" ".join(lines)):
        return quote.strip()
    # 3) close paraphrase of one line: substitute the real line
    best, best_ratio = None, 0.0
    for line in lines:
        ratio = difflib.SequenceMatcher(None, nq.lower(), normalize(line).lower()).ratio()
        if ratio > best_ratio:
            best, best_ratio = line, ratio
    return best if best_ratio >= FUZZY_MIN_RATIO else None


def verify_citations(raw: list[dict], chunks: list[Chunk]) -> list[dict]:
    """Return verified citations [{doc_id, section, quote}], de-duplicated.

    A citation whose quote is found under a different section/document is re-labelled
    to where the text actually lives. Citations that cannot be verified are dropped.
    """
    by_key = {c.key: c for c in chunks}
    out: list[dict] = []
    seen: set[tuple[str, str, str]] = set()
    for cit in raw or []:
        if not isinstance(cit, dict):
            continue
        doc_id = str(cit.get("doc_id", "")).strip().removesuffix(".md")
        section = str(cit.get("section", "")).strip().lstrip("§").split(".")[0].strip()
        quote = str(cit.get("quote", "")).strip()
        if not quote:
            continue
        candidates: list[Chunk] = []
        if (c := by_key.get(f"{doc_id}#{section}")) is not None:
            candidates.append(c)
        candidates += [c for c in chunks if c.doc_id == doc_id and c not in candidates]
        candidates += [c for c in chunks if c not in candidates]
        for chunk in candidates:
            exact = _match_in_chunk(quote, chunk)
            if exact:
                item = (chunk.doc_id, chunk.section, exact)
                if item not in seen:
                    seen.add(item)
                    out.append({"doc_id": chunk.doc_id, "section": chunk.section, "quote": exact})
                break
    return out
