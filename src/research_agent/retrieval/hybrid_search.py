"""Weighted Reciprocal Rank Fusion (RRF) hybrid search engine over LocalCorpusStore."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from .store import LocalCorpusStore


class SearchHit(BaseModel):
    """Single retrieved document hit with rank and score provenance."""

    docid: str
    rrf_score: float
    dense_rank: int | None = None
    sparse_rank: int | None = None
    dense_score: float | None = None
    sparse_score: float | None = None
    url: str = ""
    text: str = ""
    metadata: dict = Field(default_factory=dict)


class HybridSearchEngine:
    """Executes dense, sparse, or weighted-RRF hybrid search over LocalCorpusStore."""

    def __init__(self, store: LocalCorpusStore, rrf_k: int = 60) -> None:
        self.store = store
        self.rrf_k = rrf_k

    def search(
        self,
        *,
        dense_query: str = "",
        sparse_query: str = "",
        mode: Literal["dense", "sparse", "hybrid"] = "hybrid",
        dense_weight: float = 1.0,
        sparse_weight: float = 1.0,
        n_results: int = 5,
        n_candidates: int = 20,
    ) -> list[SearchHit]:
        if mode == "dense":
            dense_weight, sparse_weight = 1.0, 0.0
        elif mode == "sparse":
            dense_weight, sparse_weight = 0.0, 1.0

        dense_hits = self.store.dense_search(dense_query or sparse_query, n_candidates=n_candidates) if dense_weight > 0 else []
        sparse_hits = self.store.sparse_search(sparse_query or dense_query, n_candidates=n_candidates) if sparse_weight > 0 else []

        scores: dict[str, float] = {}
        dense_rank_map: dict[str, tuple[int, float]] = {}
        sparse_rank_map: dict[str, tuple[int, float]] = {}

        for rank, (docid, sc) in enumerate(dense_hits):
            dense_rank_map[docid] = (rank, sc)
            scores[docid] = scores.get(docid, 0.0) + (dense_weight / (self.rrf_k + rank + 1))

        for rank, (docid, sc) in enumerate(sparse_hits):
            sparse_rank_map[docid] = (rank, sc)
            scores[docid] = scores.get(docid, 0.0) + (sparse_weight / (self.rrf_k + rank + 1))

        ranked_ids = sorted(scores.keys(), key=lambda d: scores[d], reverse=True)[:n_results]
        results: list[SearchHit] = []
        for docid in ranked_ids:
            doc = self.store.get_document(docid)
            if doc is None:
                continue
            dr = dense_rank_map.get(docid)
            sr = sparse_rank_map.get(docid)
            results.append(
                SearchHit(
                    docid=docid,
                    rrf_score=round(scores[docid], 6),
                    dense_rank=dr[0] if dr else None,
                    sparse_rank=sr[0] if sr else None,
                    dense_score=dr[1] if dr else None,
                    sparse_score=sr[1] if sr else None,
                    url=doc.url,
                    text=doc.text,
                    metadata=doc.metadata,
                )
            )
        return results
