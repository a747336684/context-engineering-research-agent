"""Local ChromaDB + BM25 document store supporting dense, sparse, and hybrid retrieval."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import chromadb
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", re.IGNORECASE)


def tokenize_for_bm25(text: str) -> list[str]:
    """Lowercase tokenizer preserving hyphenated and underscored identifiers."""
    if not text:
        return []
    tokens = _TOKEN_RE.findall(text.lower())
    expanded: list[str] = []
    for tok in tokens:
        expanded.append(tok)
        if "-" in tok or "_" in tok:
            for part in re.split(r"[-_]", tok):
                if part and part != tok:
                    expanded.append(part)
    return expanded


class CorpusDocument(BaseModel):
    """Single document stored in the local research corpus."""

    docid: str
    text: str
    url: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class LocalCorpusStore:
    """Manages persistent ChromaDB dense index and BM25 sparse index over local documents."""

    def __init__(
        self,
        chroma_dir: Path | str,
        collection_name: str = "browsecomp_slice",
        embedding_function: Any | None = None,
        in_memory: bool = False,
    ) -> None:
        self.chroma_dir = Path(chroma_dir)
        self.collection_name = collection_name
        if embedding_function is None:
            from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

            embedding_function = ONNXMiniLM_L6_V2()
        self.embedding_function = embedding_function

        if in_memory:
            self.client = chromadb.Client()
        else:
            self.chroma_dir.mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(path=str(self.chroma_dir))

        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self.embedding_function,
            metadata={"hnsw:space": "cosine"},
        )
        self._docs_by_id: dict[str, CorpusDocument] = {}
        self._bm25_docids: list[str] = []
        self._bm25: BM25Okapi | None = None
        self._load_bm25_from_collection()

    def _load_bm25_from_collection(self) -> None:
        count = self.collection.count()
        if count == 0:
            self._docs_by_id = {}
            self._bm25_docids = []
            self._bm25 = None
            return
        res = self.collection.get(include=["documents", "metadatas"])
        ids = res.get("ids") or []
        docs = res.get("documents") or []
        metas = res.get("metadatas") or []

        self._docs_by_id = {}
        self._bm25_docids = []
        tokenized_corpus: list[list[str]] = []
        for docid, text, meta in zip(ids, docs, metas):
            meta_dict = dict(meta or {})
            url = str(meta_dict.pop("url", ""))
            doc = CorpusDocument(docid=str(docid), text=text or "", url=url, metadata=meta_dict)
            self._docs_by_id[doc.docid] = doc
            self._bm25_docids.append(doc.docid)
            tokenized_corpus.append(tokenize_for_bm25(doc.text))
        self._bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

    def upsert_documents(self, documents: list[CorpusDocument], batch_size: int = 32) -> int:
        """Index documents into ChromaDB (truncating embedding text if needed) and rebuild BM25."""
        if not documents:
            return 0
        # Deduplicate preserving order
        unique: dict[str, CorpusDocument] = {}
        for d in documents:
            unique[d.docid] = d
        docs_list = list(unique.values())

        for start in range(0, len(docs_list), batch_size):
            batch = docs_list[start : start + batch_size]
            ids = [d.docid for d in batch]
            texts = [d.text for d in batch]
            metadatas = []
            for d in batch:
                flat_meta: dict[str, Any] = {"url": d.url}
                for k, v in d.metadata.items():
                    if isinstance(v, (str, int, float, bool)):
                        flat_meta[k] = v
                    else:
                        flat_meta[k] = json.dumps(v, ensure_ascii=False)
                metadatas.append(flat_meta)
            self.collection.upsert(ids=ids, documents=texts, metadatas=metadatas)

        self._load_bm25_from_collection()
        return len(docs_list)

    def count(self) -> int:
        return len(self._docs_by_id)

    def get_document(self, docid: str) -> CorpusDocument | None:
        return self._docs_by_id.get(docid)

    def dense_search(self, query: str, n_candidates: int = 20) -> list[tuple[str, float]]:
        """Return [(docid, similarity_score)] ordered by dense cosine similarity."""
        if self.count() == 0:
            return []
        k = min(max(1, n_candidates), self.count())
        res = self.collection.query(query_texts=[query], n_results=k, include=["distances"])
        ids = (res.get("ids") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        return [(str(docid), round(1.0 - float(dist), 6)) for docid, dist in zip(ids, dists)]

    def sparse_search(self, query: str, n_candidates: int = 20) -> list[tuple[str, float]]:
        """Return [(docid, bm25_score)] ordered by BM25 score descending."""
        if self._bm25 is None or not self._bm25_docids:
            return []
        tokens = tokenize_for_bm25(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked_indices = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)
        out: list[tuple[str, float]] = []
        for idx in ranked_indices[:n_candidates]:
            sc = float(scores[idx])
            if sc > 0.0:
                out.append((self._bm25_docids[idx], round(sc, 6)))
        return out

    def search_within_document(self, docid: str, pattern: str, max_matches: int = 5) -> list[dict[str, Any]]:
        """Regex/keyword scan inside a single document returning local windows."""
        doc = self.get_document(docid)
        if doc is None:
            return []
        try:
            rx = re.compile(pattern, re.IGNORECASE)
        except re.error:
            rx = re.compile(re.escape(pattern), re.IGNORECASE)
        matches: list[dict[str, Any]] = []
        for m in rx.finditer(doc.text):
            start = max(0, m.start() - 180)
            end = min(len(doc.text), m.end() + 260)
            matches.append(
                {
                    "offset": m.start(),
                    "matched_text": m.group(0),
                    "snippet": doc.text[start:end].strip(),
                }
            )
            if len(matches) >= max_matches:
                break
        return matches
