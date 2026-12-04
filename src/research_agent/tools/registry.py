"""Dynamic Tool Registry supporting semantic/lexical tool discovery and on-demand binding."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

from ..retrieval.store import tokenize_for_bm25
from .catalog import BaseTool


class _DiscoverToolsInput(BaseModel):
    task_query: str = Field(description="Describe the research or verification action you need a tool for.")
    top_k: int = Field(default=4, description="Number of matching tools to discover and bind.")


class DiscoverToolsTool(BaseTool):
    """Meta-tool exposed to the agent when use_tool_registry=True."""

    name = "discover_tools"
    description = (
        "Search the Tool Registry for relevant specialized tools (e.g., search, document reader, "
        "date extraction, citation verifier, scratchpad, memory) and bind them into your active toolset."
    )
    category = "meta"
    input_model = _DiscoverToolsInput

    def __init__(self, registry: ToolRegistry, default_top_k: int = 4) -> None:
        self._registry = registry
        self._default_top_k = default_top_k

    def _execute(self, params: _DiscoverToolsInput) -> dict[str, Any]:
        k = max(1, min(10, int(params.top_k or self._default_top_k)))
        matches = self._registry.search_tools(params.task_query, k=k, activate=True)
        return {
            "discovered_count": len(matches),
            "newly_bound_tools": [
                {"name": t.name, "category": t.category, "description": t.description}
                for t in matches
            ],
            "note": "Discovered tools are now bound and callable on your next turn.",
        }


class ToolRegistry:
    """Indexes tool definitions separately from corpus documents and supports dynamic binding."""

    def __init__(self, tools: list[BaseTool] | None = None, embedding_function: Any | None = None) -> None:
        self._tools: dict[str, BaseTool] = {}
        self._active_names: set[str] = set()
        self._embedding_function = embedding_function
        self._tool_names_ordered: list[str] = []
        self._bm25: BM25Okapi | None = None
        self._dense_vectors: list[list[float]] | None = None
        if tools:
            for t in tools:
                self.register(t)
            self.build_index()

    def register(self, tool: BaseTool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> BaseTool | None:
        return self._tools.get(name)

    def all_tools(self) -> list[BaseTool]:
        return list(self._tools.values())

    def build_index(self) -> None:
        """Index 'Name: <name>. Description: <description>' using BM25 + optional dense embeddings."""
        self._tool_names_ordered = list(self._tools.keys())
        docs = [f"Name: {t.name}. Description: {t.description}" for t in self._tools.values()]
        tokenized = [tokenize_for_bm25(d) for d in docs]
        self._bm25 = BM25Okapi(tokenized) if tokenized else None
        if self._embedding_function is not None and docs:
            vecs = self._embedding_function(docs)
            self._dense_vectors = [[float(x) for x in v] for v in vecs]
        else:
            self._dense_vectors = None

    @staticmethod
    def _cosine_sim(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = sum(x * x for x in a) ** 0.5
        nb = sum(y * y for y in b) ** 0.5
        return dot / (na * nb) if na > 0 and nb > 0 else 0.0

    def search_tools(self, task_query: str, k: int = 4, activate: bool = False) -> list[BaseTool]:
        """Rank registered tools by RRF fusion of BM25 (+ dense if configured)."""
        if not self._tool_names_ordered:
            return []
        scores: dict[str, float] = {name: 0.0 for name in self._tool_names_ordered}
        rrf_k = 20

        if self._bm25 is not None:
            q_toks = tokenize_for_bm25(task_query)
            if q_toks:
                bm25_scores = self._bm25.get_scores(q_toks)
                ranked = sorted(range(len(bm25_scores)), key=lambda i: float(bm25_scores[i]), reverse=True)
                for rank, idx in enumerate(ranked):
                    if bm25_scores[idx] > 0:
                        name = self._tool_names_ordered[idx]
                        scores[name] += 1.0 / (rrf_k + rank + 1)

        if self._dense_vectors is not None and self._embedding_function is not None:
            q_vec = [float(x) for x in self._embedding_function([task_query])[0]]
            sims = [(idx, self._cosine_sim(q_vec, vec)) for idx, vec in enumerate(self._dense_vectors)]
            sims.sort(key=lambda item: item[1], reverse=True)
            for rank, (idx, _) in enumerate(sims):
                name = self._tool_names_ordered[idx]
                scores[name] += 1.0 / (rrf_k + rank + 1)

        ordered = sorted(self._tool_names_ordered, key=lambda n: scores[n], reverse=True)[:k]
        found = [self._tools[n] for n in ordered]
        if activate:
            self._active_names.update(ordered)
        return found

    def reset_active(self, initial_names: list[str] | None = None) -> None:
        self._active_names = set(initial_names or [])

    def activate(self, names: list[str]) -> None:
        for n in names:
            if n in self._tools:
                self._active_names.add(n)

    def active_tool_schemas(self, *, use_registry: bool, meta_tool: DiscoverToolsTool | None = None) -> list[dict[str, Any]]:
        if not use_registry:
            return [t.to_json_schema() for t in self._tools.values()]
        schemas: list[dict[str, Any]] = []
        if meta_tool is not None:
            schemas.append(meta_tool.to_json_schema())
        for name in sorted(self._active_names):
            tool = self._tools.get(name)
            if tool is not None:
                schemas.append(tool.to_json_schema())
        return schemas
