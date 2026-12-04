"""Tests for Hybrid Search (RRF) and Dynamic Tool Registry."""

from __future__ import annotations

import hashlib

from research_agent.config import ExperimentConfig
from research_agent.retrieval.hybrid_search import HybridSearchEngine
from research_agent.retrieval.store import CorpusDocument, LocalCorpusStore
from research_agent.token_tracker import count_tokens
from research_agent.tools.catalog import build_tool_catalog
from research_agent.tools.registry import DiscoverToolsTool, ToolRegistry


class _HashEmbeddingFn:
    """Deterministic 32-dim local embedder compatible with ChromaDB 1.5+ EmbeddingFunction."""

    def name(self) -> str:
        return "test-hash-embedder"

    def is_legacy(self) -> bool:
        return False

    def embed_query(self, input: list[str]) -> list[list[float]]:
        return self.__call__(input)

    def embed_documents(self, input: list[str]) -> list[list[float]]:
        return self.__call__(input)

    def __call__(self, input: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in input:
            vec = [0.0] * 32
            for tok in text.lower().split():
                h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
                vec[h % 32] += 1.0
            norm = sum(x * x for x in vec) ** 0.5 or 1.0
            out.append([x / norm for x in vec])
        return out


def test_hybrid_search_rrf_modes() -> None:
    store = LocalCorpusStore(
        chroma_dir=".",
        collection_name="test_rrf_col",
        embedding_function=_HashEmbeddingFn(),
        in_memory=True,
    )
    docs = [
        CorpusDocument(docid="d1", url="u1", text="Laura Lojo-Rodriguez co-edited a 2018 Routledge volume on short fiction."),
        CorpusDocument(docid="d2", url="u2", text="Annual conference keynote speaker schedule and committee guidelines."),
        CorpusDocument(docid="d3", url="u3", text="2018 Routledge handbook chapter on modernist narrative structures."),
    ]
    store.upsert_documents(docs)
    engine = HybridSearchEngine(store, rrf_k=60)

    sparse_hits = engine.search(sparse_query="Laura Lojo-Rodriguez Routledge", mode="sparse", n_results=2)
    assert sparse_hits[0].docid == "d1"

    hybrid_hits = engine.search(
        dense_query="short fiction 2018 Routledge editor",
        sparse_query="Laura Lojo-Rodriguez 2018",
        mode="hybrid",
        dense_weight=1.0,
        sparse_weight=2.0,
        n_results=2,
    )
    assert hybrid_hits[0].docid == "d1"
    assert hybrid_hits[0].rrf_score > 0


def test_tool_registry_reduces_definition_tokens() -> None:
    store = LocalCorpusStore(
        chroma_dir=".",
        collection_name="test_tools_col",
        embedding_function=_HashEmbeddingFn(),
        in_memory=True,
    )
    engine = HybridSearchEngine(store)
    cfg = ExperimentConfig(include_distractor_tools=True, use_tool_registry=True)
    tools = build_tool_catalog(config=cfg, store=store, search_engine=engine)
    assert len(tools) >= 16

    registry = ToolRegistry(tools=tools, embedding_function=_HashEmbeddingFn())
    meta = DiscoverToolsTool(registry, default_top_k=3)

    full_schemas = registry.active_tool_schemas(use_registry=False)
    registry.reset_active(["hybrid_search"])
    min_schemas = registry.active_tool_schemas(use_registry=True, meta_tool=meta)

    import json

    full_tokens = count_tokens(json.dumps(full_schemas))
    min_tokens = count_tokens(json.dumps(min_schemas))
    assert min_tokens < full_tokens * 0.35

    out = meta.run(task_query="verify citation keywords inside a document", top_k=3)
    bound_names = [t["name"] for t in out["newly_bound_tools"]]
    assert "verify_citation" in bound_names


def test_search_mode_tool_isolation() -> None:
    from research_agent.config import PRESET_EXPERIMENTS

    store = LocalCorpusStore(
        chroma_dir=".",
        collection_name="test_iso_col",
        embedding_function=_HashEmbeddingFn(),
        in_memory=True,
    )
    engine = HybridSearchEngine(store)

    dense_names = {t.name for t in build_tool_catalog(config=PRESET_EXPERIMENTS["E3_dense_only"], store=store, search_engine=engine)}
    assert "dense_search" in dense_names
    assert "hybrid_search" not in dense_names
    assert "sparse_search" not in dense_names

    sparse_names = {t.name for t in build_tool_catalog(config=PRESET_EXPERIMENTS["E3_sparse_only"], store=store, search_engine=engine)}
    assert "sparse_search" in sparse_names
    assert "hybrid_search" not in sparse_names
    assert "dense_search" not in sparse_names


def test_all_tool_schemas_gemini_compatible() -> None:
    from research_agent.config import PRESET_EXPERIMENTS

    store = LocalCorpusStore(
        chroma_dir=".",
        collection_name="test_schema_col",
        embedding_function=_HashEmbeddingFn(),
        in_memory=True,
    )
    engine = HybridSearchEngine(store)
    cfg = PRESET_EXPERIMENTS["E0_baseline"].model_copy(
        update={"enable_scratchpad": True, "memory_mode": "read_write_conflict_aware", "include_distractor_tools": True}
    )
    tools = build_tool_catalog(
        config=cfg,
        store=store,
        search_engine=engine,
        scratchpad_reader=lambda s, p: {},
        scratchpad_updater=lambda u: {},
        memory_search_fn=lambda q, n: {},
        memory_save_fn=lambda c, t, s: {},
    )
    assert len(tools) == 20

    def _check_node(node: object) -> None:
        if isinstance(node, list):
            for item in node:
                _check_node(item)
        elif isinstance(node, dict):
            for bad in ("title", "$defs", "default", "additionalProperties"):
                assert bad not in node
            if "properties" in node:
                props = node["properties"]
                assert set(node.get("required", [])).issubset(set(props.keys()))
                for prop_schema in props.values():
                    _check_node(prop_schema)
            for k, v in node.items():
                if k != "properties":
                    _check_node(v)

    for t in tools:
        schema = t.to_json_schema()
        _check_node(schema["parameters"])
