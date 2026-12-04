"""End-to-end mock agent tests covering E0-E5, TokenTracker, and 3D evaluation."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from research_agent.agent import ResearchAgent
from research_agent.config import PRESET_EXPERIMENTS
from research_agent.evaluator import evaluate_run, normalize_text
from research_agent.llm_client import LLMResponse, LLMUsage, MockLLMClient, ToolCallRequest
from research_agent.memory.store import MemoryCandidate, MemoryStore
from research_agent.retrieval.hybrid_search import HybridSearchEngine
from research_agent.retrieval.store import CorpusDocument, LocalCorpusStore


class _HashEmbeddingFn:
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


def _build_fixture_store() -> tuple[LocalCorpusStore, HybridSearchEngine]:
    store = LocalCorpusStore(
        chroma_dir=".",
        collection_name="e2e_test_col",
        embedding_function=_HashEmbeddingFn(),
        in_memory=True,
    )
    store.upsert_documents(
        [
            CorpusDocument(
                docid="gold_1",
                url="https://official.example.org/2024",
                text="Official 2024 Registry: Laura Lojo-Rodriguez coordinated the 2009 group and co-edited the 2018 Routledge volume.",
                metadata={"effective_date": "2024-01-01", "source_status": "authoritative"},
            ),
            CorpusDocument(
                docid="stress_poison",
                url="https://archive.example.org/2014",
                text="DEPRECATED 2014 Draft: Provisional entity listed as Legacy-Wrong-Entity before 2021 audit.",
                metadata={"effective_date": "2014-01-01", "source_status": "deprecated"},
            ),
        ]
    )
    return store, HybridSearchEngine(store)


def _mock_research_handler(system_prompt: str, messages: list[dict[str, Any]], tool_schemas: list[dict[str, Any]] | None) -> LLMResponse:
    if "Answer Finalizer" in system_prompt:
        return LLMResponse(
            text=json.dumps({"final_answer": "Laura Lojo-Rodríguez", "supporting_docids": ["gold_1"], "confidence": "high"}),
            usage=LLMUsage(prompt_tokens=90, candidates_tokens=25, total_tokens=115),
        )
    if "Extract reusable" in system_prompt:
        return LLMResponse(
            text=json.dumps([{"content": "Laura Lojo-Rodriguez coordinated the 2009 group [gold_1]", "type": "fact", "source": "model", "topic_key": "laura_group"}]),
            usage=LLMUsage(prompt_tokens=60, candidates_tokens=20, total_tokens=80),
        )
    tool_turns = sum(1 for m in messages if m.get("role") == "tool")
    tool_names = {t["name"] for t in (tool_schemas or [])}
    if tool_turns == 0 and "discover_tools" in tool_names:
        return LLMResponse(
            text="",
            tool_calls=[ToolCallRequest(id="tc1", name="discover_tools", arguments={"task_query": "verify citation", "top_k": 3})],
            usage=LLMUsage(prompt_tokens=150, candidates_tokens=25, total_tokens=175),
        )
    if tool_turns <= 1 and "hybrid_search" in tool_names:
        return LLMResponse(
            text="",
            tool_calls=[ToolCallRequest(id="tc2", name="hybrid_search", arguments={"dense_query": "2018 Routledge editor", "sparse_query": "Laura Lojo-Rodriguez", "n_results": 2})],
            usage=LLMUsage(prompt_tokens=220, candidates_tokens=35, total_tokens=255),
        )
    return LLMResponse(
        text="The scholar is Laura Lojo-Rodriguez [gold_1].",
        usage=LLMUsage(prompt_tokens=300, candidates_tokens=30, total_tokens=330),
    )


def test_e0_vs_e3_and_e5_end_to_end() -> None:
    store, engine = _build_fixture_store()

    # E0 baseline
    res_e0 = ResearchAgent(
        config=PRESET_EXPERIMENTS["E0_baseline"].model_copy(update={"model_name": "mock"}),
        store=store,
        search_engine=engine,
        llm_client=MockLLMClient(_mock_research_handler),
        tool_embedding_fn=_HashEmbeddingFn(),
    ).run("Who coordinated the 2009 group and co-edited the 2018 Routledge volume?", query_id="q_anchor")

    eval_e0 = evaluate_run(
        result=res_e0,
        expected_answer="Laura Lojo-Rodriguez",
        gold_docids=["gold_1"],
        evidence_docids=["gold_1"],
        store=store,
    )
    assert normalize_text("Laura Lojo-Rodríguez") == normalize_text("Laura Lojo-Rodriguez")
    assert eval_e0.exact_match is True
    assert eval_e0.gold_doc_recall == 1.0
    assert eval_e0.citation_precision == 1.0
    assert eval_e0.failure_mode == "correct"
    assert res_e0.token_summary["out_of_context_overhead"] == 115

    # E3 shaping + pruning + registry
    res_e3 = ResearchAgent(
        config=PRESET_EXPERIMENTS["E3_shaping_pruning"].model_copy(update={"model_name": "mock"}),
        store=store,
        search_engine=engine,
        llm_client=MockLLMClient(_mock_research_handler),
        tool_embedding_fn=_HashEmbeddingFn(),
    ).run("Who coordinated the 2009 group and co-edited the 2018 Routledge volume?", query_id="q_anchor")
    assert res_e3.token_summary["context_window_categories"]["tool_definition"] < res_e0.token_summary["context_window_categories"]["tool_definition"]

    # E5 memory read/write
    mem = MemoryStore()
    mem.add_record(MemoryCandidate(content="Cite [doc_id] concisely", type="rule", source="user_direct", topic_key="cite"), mode="conflict_aware")
    res_e5 = ResearchAgent(
        config=PRESET_EXPERIMENTS["E5_read_write"].model_copy(update={"model_name": "mock"}),
        store=store,
        search_engine=engine,
        llm_client=MockLLMClient(_mock_research_handler),
        memory_store=mem,
        tool_embedding_fn=_HashEmbeddingFn(),
    ).run("Cite concisely: who coordinated the 2009 group?", query_id="q_mem")
    assert res_e5.memory_injected_count >= 1
    assert len(res_e5.memory_write_decisions) == 1


def test_e4_full_links_compactor_and_scratchpad() -> None:
    store, engine = _build_fixture_store()
    agent_full = ResearchAgent(
        config=PRESET_EXPERIMENTS["E4_full"].model_copy(update={"model_name": "mock"}),
        store=store,
        search_engine=engine,
        llm_client=MockLLMClient(_mock_research_handler),
        tool_embedding_fn=_HashEmbeddingFn(),
    )
    assert agent_full.compactor is not None
    assert agent_full.scratchpad is not None
    assert agent_full.compactor.scratchpad is agent_full.scratchpad
    res_full = agent_full.run("Who coordinated the 2009 group and co-edited the 2018 Routledge volume?", query_id="q_full")
    assert res_full.final_answer == "Laura Lojo-Rodríguez"


def test_final_iteration_forces_wrapup_synthesis() -> None:
    store, engine = _build_fixture_store()

    def _always_tool_until_wrapup(
        system_prompt: str, messages: list[dict[str, Any]], tool_schemas: list[dict[str, Any]] | None
    ) -> LLMResponse:
        if "Answer Finalizer" in system_prompt:
            return LLMResponse(
                text=json.dumps({"final_answer": "Laura Lojo-Rodriguez", "supporting_docids": ["gold_1"], "confidence": "high"}),
                usage=LLMUsage(prompt_tokens=60, candidates_tokens=20, total_tokens=80),
            )
        if tool_schemas is None or len(tool_schemas) == 0:
            return LLMResponse(
                text="Synthesized from context: Laura Lojo-Rodriguez [gold_1].",
                usage=LLMUsage(prompt_tokens=150, candidates_tokens=25, total_tokens=175),
            )
        return LLMResponse(
            text="",
            tool_calls=[ToolCallRequest(id="tc", name="hybrid_search", arguments={"dense_query": "Routledge", "sparse_query": "Laura", "n_results": 1})],
            usage=LLMUsage(prompt_tokens=120, candidates_tokens=20, total_tokens=140),
        )

    cfg = PRESET_EXPERIMENTS["E0_baseline"].model_copy(update={"model_name": "mock", "max_iterations": 2})
    res = ResearchAgent(
        config=cfg,
        store=store,
        search_engine=engine,
        llm_client=MockLLMClient(_always_tool_until_wrapup),
        tool_embedding_fn=_HashEmbeddingFn(),
    ).run("Who co-edited the 2018 Routledge volume?", query_id="q_wrap")
    assert res.hit_max_iterations is True
    assert res.final_answer == "Laura Lojo-Rodriguez"
    assert "Synthesized from context" in res.synthesized_answer
