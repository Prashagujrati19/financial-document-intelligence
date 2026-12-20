"""Hybrid retrieval over report pages: BM25 + dense embeddings, fused with RRF.

Pages are split into overlapping word windows; every chunk keeps its report and
printed page number, which is what citations point to. Dense vectors are stored
in Qdrant (embedded mode, no server) so the same index serves the API.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

DEFAULT_EMBEDDER = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CHUNK_WORDS = 220
OVERLAP_WORDS = 40
RRF_K = 60
TOKEN = re.compile(r"[a-z0-9]+")


@dataclass
class Chunk:
    chunk_id: int
    doc_id: str
    page_no: int
    printed_page: int | None
    text: str


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def chunk_pages(pages: list[dict], words: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS) -> list[Chunk]:
    chunks: list[Chunk] = []
    for p in pages:
        tokens = p["text"].split()
        if len(tokens) < 15:
            continue
        step = words - overlap
        for start in range(0, max(1, len(tokens) - overlap), step):
            piece = " ".join(tokens[start:start + words])
            chunks.append(Chunk(len(chunks), p["doc_id"], p["page_no"], p.get("printed_page"), piece))
            if start + words >= len(tokens):
                break
    return chunks


def rrf(rankings: list[list[int]], k: int = RRF_K) -> list[int]:
    """Reciprocal rank fusion of several ranked id lists."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)


class HybridIndex:
    def __init__(self, chunks: list[Chunk], embedder: str = DEFAULT_EMBEDDER, device: str | None = None,
                 qdrant_path: Path | None = None, collection: str = "pages", vectors: np.ndarray | None = None,
                 model=None):
        """vectors: precomputed chunk vectors, in chunk order; model: an already loaded embedder."""
        from sentence_transformers import SentenceTransformer

        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])
        self.model = model or SentenceTransformer(embedder, device=device)
        if vectors is None:
            vectors = self.model.encode([c.text for c in chunks], batch_size=64, normalize_embeddings=True,
                                        show_progress_bar=False, convert_to_numpy=True)
        self.vectors = vectors
        self.qdrant = None
        if qdrant_path is not None:
            self._store(qdrant_path, collection)

    def _store(self, path: Path, collection: str) -> None:
        from qdrant_client import QdrantClient, models

        self.qdrant, self.collection = QdrantClient(path=str(path)), collection
        if self.qdrant.collection_exists(collection):
            self.qdrant.delete_collection(collection)
        self.qdrant.create_collection(collection, vectors_config=models.VectorParams(
            size=self.vectors.shape[1], distance=models.Distance.COSINE))
        self.qdrant.upload_points(collection, [
            models.PointStruct(id=c.chunk_id, vector=v.tolist(),
                               payload={"doc_id": c.doc_id, "page_no": c.page_no, "printed_page": c.printed_page})
            for c, v in zip(self.chunks, self.vectors)])

    # ------------------------------------------------------------------ search
    def _mask(self, doc_ids: set[str] | None) -> np.ndarray:
        if not doc_ids:
            return np.ones(len(self.chunks), dtype=bool)
        return np.array([c.doc_id in doc_ids for c in self.chunks])

    def bm25_search(self, query: str, k: int, doc_ids: set[str] | None = None) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query))
        scores = np.where(self._mask(doc_ids), scores, -np.inf)
        return [int(i) for i in np.argsort(-scores)[:k] if np.isfinite(scores[i])]

    def dense_search(self, query: str, k: int, doc_ids: set[str] | None = None) -> list[int]:
        q = self.model.encode([QUERY_PREFIX + query], normalize_embeddings=True, convert_to_numpy=True)[0]
        scores = np.where(self._mask(doc_ids), self.vectors @ q, -np.inf)
        return [int(i) for i in np.argsort(-scores)[:k] if np.isfinite(scores[i])]

    def search(self, query: str, k: int = 10, mode: str = "hybrid", doc_ids: set[str] | None = None,
               depth: int = 50) -> list[Chunk]:
        if mode == "bm25":
            ids = self.bm25_search(query, k, doc_ids)
        elif mode == "dense":
            ids = self.dense_search(query, k, doc_ids)
        else:
            ids = rrf([self.bm25_search(query, depth, doc_ids), self.dense_search(query, depth, doc_ids)])[:k]
        return [self.chunks[i] for i in ids]


def load_pages(pages_dir: Path, doc_ids: list[str] | None = None) -> list[dict]:
    pages = []
    for path in sorted(pages_dir.glob("*.jsonl")):
        if doc_ids and path.stem not in doc_ids:
            continue
        pages += [json.loads(line) for line in path.open(encoding="utf-8")]
    return pages
