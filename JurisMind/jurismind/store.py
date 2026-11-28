"""PassageStore: a tiny "search engine" over text chunks.

What it is for: we download the FULL text of a few court opinions, but the LLM can only
read a small amount (free-tier token limits). So we chop each opinion into chunks, store
them here, and ask: "which chunks are most relevant to this legal question?" Only those
few chunks are sent to the writer.

Two backends, same interface:
  1. Chroma (a real vector database with semantic embeddings) - used when it works.
  2. Keyword fallback (plain Python TF-IDF-style scoring) - used automatically if Chroma
     is not installed or fails (for example a SQLite problem on some hosts).
"""
from __future__ import annotations

import math
import re
import threading
import uuid
from dataclasses import dataclass, field
from typing import Optional

from jurismind.textutil import normalize_ws

# Chroma's default embedding model is downloaded on first use. Several researcher threads
# may start at once, so we take turns to avoid two threads downloading the same file.
_CHROMA_LOCK = threading.Lock()

_STOPWORDS = set(
    "a an and are as at be been but by for from had has have if in into is it its of on or "
    "such that the their then there these they this to was were which will with not no".split()
)


@dataclass
class Chunk:
    text: str
    meta: dict = field(default_factory=dict)  # e.g. {"evidence_id": "cl-123"}


def split_text(text: str, size: int = 700, overlap: int = 100) -> list[str]:
    """Cut text into ~`size`-character chunks that overlap a little, breaking at spaces."""
    text = normalize_ws(text)
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            space = text.rfind(" ", start + size // 2, end)
            end = space if space != -1 else end
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if len(c) > 40]


def _terms(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS and len(t) > 1]


class PassageStore:
    def __init__(self, use_chroma: bool = True):
        self._chunks: list[Chunk] = []           # we always keep a plain copy (for the fallback)
        self._collection = None
        self._client = None
        self.backend = "keyword"
        self.backend_note = ""
        if use_chroma:
            try:
                import chromadb  # noqa: WPS433  (imported here so a missing package is not fatal)

                self._client = chromadb.EphemeralClient()  # lives in memory only
                self._name = f"jurismind-{uuid.uuid4().hex[:10]}"
                self._collection = self._client.get_or_create_collection(self._name)
                self.backend = "chroma"
            except Exception as exc:  # not installed, SQLite too old, ...
                self.backend_note = f"Chroma unavailable ({type(exc).__name__}); using keyword search."

    # ---- writing -----------------------------------------------------------------
    def add(self, chunks: list[Chunk]) -> None:
        start = len(self._chunks)
        self._chunks.extend(chunks)
        if self.backend != "chroma" or not chunks:
            return
        try:
            with _CHROMA_LOCK:
                self._collection.add(
                    ids=[f"c{start + i}" for i in range(len(chunks))],
                    documents=[c.text for c in chunks],
                    metadatas=[_clean_meta(c.meta) for c in chunks],
                )
        except Exception as exc:
            self._fall_back(exc)

    # ---- reading -----------------------------------------------------------------
    def query(self, text: str, k: int = 3, where: Optional[dict] = None) -> list[Chunk]:
        """Return the k most relevant chunks. `where` filters on metadata, e.g.
        {"evidence_id": "cl-123"} to search inside one case only."""
        if not self._chunks:
            return []
        if self.backend == "chroma":
            try:
                with _CHROMA_LOCK:
                    res = self._collection.query(query_texts=[text], n_results=min(k, len(self._chunks)),
                                                 where=where or None)
                docs = (res.get("documents") or [[]])[0]
                metas = (res.get("metadatas") or [[]])[0]
                return [Chunk(d, m or {}) for d, m in zip(docs, metas)]
            except Exception as exc:
                self._fall_back(exc)
        return self._keyword_query(text, k, where)

    def close(self) -> None:
        if self.backend == "chroma":
            try:
                self._client.delete_collection(self._name)
            except Exception:
                pass

    # ---- internals ---------------------------------------------------------------
    def _fall_back(self, exc: Exception) -> None:
        self.backend = "keyword"
        self.backend_note = f"Chroma failed ({type(exc).__name__}: {str(exc)[:80]}); using keyword search."

    def _keyword_query(self, text: str, k: int, where: Optional[dict]) -> list[Chunk]:
        pool = [c for c in self._chunks if not where or all(c.meta.get(a) == b for a, b in where.items())]
        if not pool:
            return []
        query_terms = set(_terms(text))
        doc_terms = [_terms(c.text) for c in pool]
        n = len(pool)
        df = {t: sum(1 for d in doc_terms if t in d) for t in query_terms}
        scored = []
        for chunk, terms in zip(pool, doc_terms):
            score = 0.0
            for t in query_terms:
                tf = terms.count(t)
                if tf:
                    score += (1 + math.log(tf)) * (math.log((n + 1) / (df[t] + 0.5)) + 1)
            scored.append((score, chunk))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [c for s, c in scored[:k]]


def _clean_meta(meta: dict) -> dict:
    """Chroma only accepts str/int/float/bool metadata values."""
    return {k: (v if isinstance(v, (str, int, float, bool)) else str(v)) for k, v in meta.items() if v is not None}


def make_store() -> PassageStore:
    return PassageStore(use_chroma=True)
