"""Hybrid retriever: dense embeddings (bge-small via fastembed) + BM25, fused with RRF.

Dense retrieval handles paraphrase ("training and courses" -> "learning budget");
BM25 handles exact terms the embedding model may blur (amounts, "NGN", "paternity").
Reciprocal Rank Fusion combines the two rankings without having to calibrate scores.
"""

import re

import numpy as np
from fastembed import TextEmbedding
from rank_bm25 import BM25Okapi

from .documents import Chunk

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "a", "an", "the", "is", "are", "am", "do", "does", "i", "my", "me", "to", "of", "in",
    "on", "for", "and", "or", "what", "how", "when", "which", "who", "can", "be", "it",
    "that", "this", "with", "at", "by", "if", "much", "many", "need", "get", "have", "from",
}
RRF_K = 60  # standard RRF constant


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], model_name: str, cache_dir: str):
        self.chunks = chunks
        self.model = TextEmbedding(model_name, cache_dir=cache_dir)
        texts = [c.search_text() for c in chunks]
        self.doc_vecs = self._normalize(np.array(list(self.model.passage_embed(texts))))
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])

    @staticmethod
    def _normalize(m: np.ndarray) -> np.ndarray:
        return m / np.linalg.norm(m, axis=-1, keepdims=True)

    def dense_scores(self, query: str) -> np.ndarray:
        q = self._normalize(np.array(list(self.model.query_embed(query)))[0])
        return self.doc_vecs @ q

    def search(self, query: str, top_k: int) -> list[tuple[Chunk, float]]:
        dense = self.dense_scores(query)
        sparse = self.bm25.get_scores(tokenize(query))
        fused = np.zeros(len(self.chunks))
        for scores in (dense, sparse):
            for rank, idx in enumerate(np.argsort(-scores)):
                fused[idx] += 1.0 / (RRF_K + rank + 1)
        order = np.argsort(-fused)[:top_k]
        return [(self.chunks[i], float(fused[i])) for i in order]
