"""ChromaDB collection + idempotent indexing."""
from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, field

import chromadb

from .chunking import CHUNK_VERSION, build_chunks
from .config import Settings
from .errors import VectorStoreError
from .parsing import Page

log = logging.getLogger(__name__)
BATCH = 64


def get_collection(settings: Settings):
    try:
        settings.chroma_dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(settings.chroma_dir))
        return client.get_or_create_collection(settings.collection, metadata={"hnsw:space": "cosine"})
    except Exception as e:  # noqa: BLE001
        raise VectorStoreError(f"could not open vector database: {e}") from e


@dataclass
class IndexReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    total_chunks: int = 0


def page_signature(page: Page, settings: Settings) -> str:
    """Changes whenever content, chunking or the embedding model changes."""
    raw = f"{page.content_hash}|{settings.chunk_max_chars}|{settings.embed_model}|{CHUNK_VERSION}"
    return hashlib.sha256(raw.encode()).hexdigest()


def index_pages(pages: list[Page], collection, embedder, settings: Settings, prune: bool = True) -> IndexReport:
    report = IndexReport()
    for page in pages:
        chunks = build_chunks(page, settings.chunk_max_chars)
        sig = page_signature(page, settings)
        existing = collection.get(where={"url": page.url}, include=["metadatas"])
        old_ids = set(existing["ids"])
        old_sigs = {m.get("page_sig") for m in existing["metadatas"]}
        new_ids = [c.chunk_id for c in chunks]

        if old_ids and old_sigs == {sig} and old_ids == set(new_ids):
            report.unchanged.append(page.url)
            continue

        for i in range(0, len(chunks), BATCH):
            batch = chunks[i : i + BATCH]
            vectors = embedder.embed_passages([c.document for c in batch])
            collection.upsert(
                ids=[c.chunk_id for c in batch],
                embeddings=vectors,
                documents=[c.document for c in batch],
                metadatas=[
                    {
                        "url": c.url,
                        "title": c.title,
                        "section": c.section,
                        "anchor": c.anchor,
                        "chunk_index": c.index,
                        "has_code": c.has_code,
                        "page_sig": sig,
                    }
                    for c in batch
                ],
            )
        stale = sorted(old_ids - set(new_ids))  # old chunks of a changed page are replaced
        if stale:
            collection.delete(ids=stale)
        (report.updated if old_ids else report.added).append(page.url)
        log.info("indexed %s (%d chunks, %d stale removed)", page.url, len(chunks), len(stale))

    if prune:
        keep = {p.url for p in pages}
        all_meta = collection.get(include=["metadatas"])["metadatas"]
        for url in sorted({m["url"] for m in all_meta} - keep):
            collection.delete(where={"url": url})
            report.removed.append(url)
            log.info("pruned pages no longer in url list: %s", url)

    report.total_chunks = collection.count()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.index_marker.write_text(str(time.time()))  # tells running API to reload
    return report
