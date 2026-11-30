"""Hybrid retrieval: dense (ChromaDB) + BM25, fused with Reciprocal Rank Fusion.

Why hybrid: Kubernetes docs are full of exact identifiers (maxSurge,
terminationGracePeriodSeconds, ClusterIP). Dense models blur those; BM25 nails them.
The *refusal gate* uses the best dense cosine similarity because RRF scores are
rank-based and not comparable across queries.
"""
from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass, field

from rank_bm25 import BM25Okapi

from .config import Settings
from .errors import IndexNotReady, VectorStoreError

log = logging.getLogger(__name__)

DENSE_N = 30
BM25_N = 30
RRF_K = 60
STOP = {
    "a", "an", "the", "is", "are", "was", "were", "be", "do", "does", "did", "how", "what", "which",
    "of", "to", "in", "on", "for", "and", "or", "i", "my", "can", "with", "it", "this", "that",
}


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


@dataclass
class Hit:
    chunk_id: str
    document: str
    url: str
    title: str
    section: str
    anchor: str
    score: float  # fused RRF score
    dense_sim: float | None  # cosine similarity (None if only BM25 found it)

    @property
    def link(self) -> str:
        return f"{self.url}#{self.anchor}" if self.anchor else self.url


@dataclass
class SearchResult:
    hits: list[Hit] = field(default_factory=list)
    top_similarity: float = 0.0  # best dense similarity across the whole corpus


class Retriever:
    def __init__(self, collection, embedder, settings: Settings):
        self.collection = collection
        self.embedder = embedder
        self.settings = settings
        self._lock = threading.Lock()
        self._version = None
        self._ids: list[str] = []
        self._docs: dict[str, str] = {}
        self._meta: dict[str, dict] = {}
        self._bm25: BM25Okapi | None = None

    # ---- corpus cache (rebuilt when the indexer touches the marker file) ----
    def _current_version(self):
        marker = self.settings.index_marker
        mtime = marker.stat().st_mtime if marker.exists() else 0
        try:
            return (mtime, self.collection.count())
        except Exception as e:  # noqa: BLE001
            raise VectorStoreError(f"vector database error: {e}") from e

    def _ensure_corpus(self) -> None:
        version = self._current_version()
        if version == self._version:
            return
        with self._lock:
            try:
                data = self.collection.get(include=["documents", "metadatas"])
            except Exception as e:  # noqa: BLE001
                raise VectorStoreError(f"vector database error: {e}") from e
            self._ids = list(data["ids"])
            self._docs = dict(zip(data["ids"], data["documents"]))
            self._meta = dict(zip(data["ids"], data["metadatas"]))
            self._bm25 = BM25Okapi([tokenize(self._docs[i]) for i in self._ids]) if self._ids else None
            self._version = version
            log.info("retriever corpus loaded: %d chunks", len(self._ids))

    def count(self) -> int:
        self._ensure_corpus()
        return len(self._ids)

    # ---- search ----------------------------------------------------------
    def search(self, query: str, k: int | None = None) -> SearchResult:
        k = k or self.settings.top_k
        self._ensure_corpus()
        if not self._ids or self._bm25 is None:
            raise IndexNotReady("The index is empty. Run `python -m app.cli run` first.")

        qvec = self.embedder.embed_query(query)
        try:
            res = self.collection.query(
                query_embeddings=[qvec], n_results=min(DENSE_N, len(self._ids)), include=["distances"]
            )
        except Exception as e:  # noqa: BLE001
            raise VectorStoreError(f"vector database error: {e}") from e
        dense_ids = res["ids"][0]
        sims = {i: 1.0 - d for i, d in zip(dense_ids, res["distances"][0])}

        scores = self._bm25.get_scores(tokenize(query))
        order = sorted(range(len(self._ids)), key=lambda i: scores[i], reverse=True)[:BM25_N]
        bm_ids = [self._ids[i] for i in order if scores[i] > 0]

        fused: dict[str, float] = {}
        for ranking in (dense_ids, bm_ids):
            for rank, cid in enumerate(ranking):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)

        hits = []
        for cid, score in sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:k]:
            m = self._meta[cid]
            hits.append(
                Hit(cid, self._docs[cid], m["url"], m["title"], m["section"], m.get("anchor", ""), score, sims.get(cid))
            )
        return SearchResult(hits=hits, top_similarity=max(sims.values(), default=0.0))
