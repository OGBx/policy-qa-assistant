"""Load policy Markdown files and split them into one chunk per top-level section.

Each policy is short and organised as `## N. Heading` sections. A section is the
unit the API must cite (doc_id + section number), so chunking on section
boundaries means every retrieved chunk maps to exactly one valid citation.
"""

import re
from dataclasses import dataclass
from pathlib import Path

SECTION_RE = re.compile(r"^##\s+(\d+)\.\s*(.+?)\s*$")
TITLE_RE = re.compile(r"^#\s+(.+?)\s*$")


@dataclass(frozen=True)
class Chunk:
    doc_id: str          # file name without .md, e.g. "04_business_travel_policy"
    doc_title: str       # e.g. "Business Travel Policy"
    section: str         # top-level section number as a string, e.g. "4"
    heading: str         # e.g. "Accommodation"
    body: str            # raw Markdown of the section (without the heading line)

    @property
    def key(self) -> str:
        return f"{self.doc_id}#{self.section}"

    def search_text(self) -> str:
        """Text used for embedding / BM25: title and heading give each chunk its topic."""
        return f"{self.doc_title} - {self.heading}\n{self.body}"


def load_chunks(policies_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    files = sorted(Path(policies_dir).glob("*.md"))
    if not files:
        raise RuntimeError(f"No policy .md files found in {policies_dir}")
    for path in files:
        chunks.extend(split_document(path.stem, path.read_text(encoding="utf-8")))
    return chunks


def split_document(doc_id: str, text: str) -> list[Chunk]:
    title = doc_id
    chunks: list[Chunk] = []
    current: tuple[str, str] | None = None
    body: list[str] = []

    def flush():
        if current is not None:
            chunks.append(Chunk(doc_id, title, current[0], current[1], "\n".join(body).strip()))

    for line in text.splitlines():
        if m := TITLE_RE.match(line):
            title = m.group(1)
            continue
        if m := SECTION_RE.match(line):
            flush()
            current, body = (m.group(1), m.group(2)), []
            continue
        if current is not None:
            body.append(line)
    flush()
    return chunks
