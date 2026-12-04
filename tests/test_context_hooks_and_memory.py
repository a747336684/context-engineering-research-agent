"""Tests for Context Shaping, Pruning, Compaction/Scratchpad, and Read/Write Memory."""

from __future__ import annotations

import json
import time

from research_agent.context.compaction import ContextCompactor
from research_agent.context.pruning import ContextPruner
from research_agent.context.scratchpad import ResearchScratchpad
from research_agent.context.shaping import shape_tool_output
from research_agent.llm_client import LLMResponse, LLMUsage, MockLLMClient
from research_agent.memory.store import MemoryCandidate, MemoryRecord, MemoryStore
from research_agent.token_tracker import TokenTracker


def test_context_shaping_and_pruning_hooks() -> None:
    long_body = ("Irrelevant boilerplate text about conference catering. " * 60) + " KEY EVIDENCE: Laura Lojo-Rodriguez co-edited Routledge 2018. " + ("More filler. " * 60)
    raw = {
        "documents_found": 1,
        "results": [
            {
                "doc_id": "doc_99",
                "rrf_score": 0.04,
                "url": "https://example.org/doc99",
                "metadata": {"effective_date": "2024-01-01", "synthetic_stress": True},
                "content": long_body,
            }
        ],
    }
    shaped = shape_tool_output(
        tool_name="hybrid_search",
        tool_args={"dense_query": "Routledge 2018", "sparse_query": "Laura Lojo-Rodriguez"},
        raw_output=raw,
        max_chars_per_doc=650,
    )
    hit = shaped["results"][0]
    assert len(hit["excerpt"]) <= 650
    assert "Laura Lojo-Rodriguez" in hit["excerpt"]
    assert "synthetic_stress" not in hit["provenance"]

    pruner = ContextPruner(dedup_docs=True, prune_after_turns=2)
    first = pruner.deduplicate_tool_output("hybrid_search", shaped)
    assert "excerpt" in first["results"][0]
    second = pruner.deduplicate_tool_output("hybrid_search", shaped)
    assert "excerpt" not in second["results"][0]
    assert pruner.dedup_events == 1

    msgs = [
        {"role": "user", "content": "q", "iteration": 0},
        {"role": "tool", "tool_name": "hybrid_search", "content": json.dumps(first), "iteration": 1},
        {"role": "tool", "tool_name": "hybrid_search", "content": json.dumps(second), "iteration": 3},
    ]
    pruned = pruner.prune_stale_messages(msgs, current_iteration=3)
    assert pruned[1]["pruned"] is True
    assert "doc_99" in pruned[1]["content"]
    assert pruned[2].get("pruned") is not True


def test_compaction_and_scratchpad() -> None:
    mock = MockLLMClient(
        lambda sys, msgs, tools: LLMResponse(
            text='{"established_facts": ["Entity X founded 2009 [doc_1]"], "candidate_answers": ["Entity X"], "dead_ends": [], "remains_to_be_checked": ["2018 book"]}',
            usage=LLMUsage(prompt_tokens=100, candidates_tokens=40, total_tokens=140),
        )
    )
    scratchpad = ResearchScratchpad()
    compactor = ContextCompactor(llm_client=mock, model_name="mock", token_threshold=50, scratchpad=scratchpad)
    tracker = TokenTracker()
    messages = [
        {"role": "user", "content": "Who founded Entity X?", "iteration": 0},
        {"role": "assistant", "content": "", "tool_calls": [{"name": "hybrid_search", "arguments": {"dense_query": "Entity X"}}], "iteration": 1},
        {"role": "tool", "tool_name": "hybrid_search", "content": "Long tool output " * 30, "iteration": 1},
        {"role": "assistant", "content": "Checking more...", "iteration": 2},
        {"role": "user", "content": "Continue", "iteration": 2},
    ]
    compacted = compactor.maybe_compact(user_query="Who founded Entity X?", messages=messages, tracker=tracker)
    assert compactor.compaction_count == 1
    assert any(m.get("is_compaction") for m in compacted)
    assert tracker.summary()["out_of_context_overhead"] == 140
    assert len(scratchpad.saved_entries) == 1
    saved_key = next(iter(scratchpad.saved_entries.keys()))
    assert "entry" in scratchpad.read(saved_call_path=saved_key)
    assert "error" in scratchpad.read(saved_call_path="invalid/path.json")


def test_memory_rerank_and_conflict_reconciliation() -> None:
    store = MemoryStore()
    now = time.time()
    rec_model = MemoryRecord(content="Output format rule", type="rule", source="model", last_accessed=now, access_count=1)
    rec_user = MemoryRecord(content="Output format rule", type="rule", source="user_direct", last_accessed=now, access_count=1)
    assert store.score_memory(rec_user, 0.2, now) > store.score_memory(rec_model, 0.2, now)

    # Naive append-only keeps both conflicting records active
    naive_store = MemoryStore()
    naive_store.add_record(MemoryCandidate(content="Format as LEGACY-ALPHA", type="rule", source="user_indirect", topic_key="fmt"), mode="naive")
    naive_store.add_record(MemoryCandidate(content="Override: plain name only, not LEGACY-ALPHA", type="rule", source="user_direct", topic_key="fmt"), mode="naive")
    assert len(naive_store.active_records()) == 2

    # Conflict-aware supersedes the older record
    aware_store = MemoryStore()
    aware_store.add_record(MemoryCandidate(content="Format as LEGACY-ALPHA", type="rule", source="user_indirect", topic_key="fmt"), mode="conflict_aware")
    dec = aware_store.add_record(MemoryCandidate(content="Override: plain name only, not LEGACY-ALPHA", type="rule", source="user_direct", topic_key="fmt"), mode="conflict_aware")
    assert dec.action == "UPDATE"
    assert dec.mode == "override"
    active = aware_store.active_records()
    assert len(active) == 1
    assert "plain name only" in active[0].content


def test_compaction_ignores_raw_parts_and_respects_max_triggers_and_tool_boundary() -> None:
    calls = 0

    def _handler(sys: str, msgs: list[dict], tools: list[dict] | None) -> LLMResponse:
        nonlocal calls
        calls += 1
        return LLMResponse(
            text='{"established_facts": ["Fact [doc_1]"], "candidate_answers": ["Ans"], "dead_ends": [], "remains_to_be_checked": []}',
            usage=LLMUsage(prompt_tokens=80, candidates_tokens=30, total_tokens=110),
        )

    compactor = ContextCompactor(
        llm_client=MockLLMClient(_handler),
        model_name="mock",
        token_threshold=120,
        keep_recent_messages=3,
        max_compactions=1,
    )
    tracker = TokenTracker()

    # Huge raw_parts blob should NOT count toward visible context tokens
    blob_msgs = [
        {"role": "user", "content": "Find X", "iteration": 0},
        {"role": "assistant", "content": "", "tool_calls": [{"name": "hybrid_search", "arguments": {"q": "X"}}], "raw_parts": [{"thoughtSignature": "A" * 5000}], "iteration": 1},
        {"role": "tool", "tool_name": "hybrid_search", "content": "short result", "iteration": 1},
        {"role": "assistant", "content": "Checking", "iteration": 2},
    ]
    res_no_trigger = compactor.maybe_compact(user_query="Find X", messages=blob_msgs, tracker=tracker)
    assert compactor.compaction_count == 0
    assert calls == 0
    assert res_no_trigger == blob_msgs

    # Large visible messages should trigger once without leaving an orphaned tool message at start of tail
    heavy_msgs = [
        {"role": "user", "content": "Find X", "iteration": 0},
        {"role": "assistant", "content": "", "tool_calls": [{"name": "hybrid_search", "arguments": {"q": "A"}}], "iteration": 1},
        {"role": "tool", "tool_name": "hybrid_search", "content": "Visible evidence block " * 30, "iteration": 1},
        {"role": "assistant", "content": "", "tool_calls": [{"name": "hybrid_search", "arguments": {"q": "B"}}], "iteration": 2},
        {"role": "tool", "tool_name": "hybrid_search", "content": "More result text", "iteration": 2},
        {"role": "assistant", "content": "Working on step 3", "iteration": 3},
    ]
    compacted = compactor.maybe_compact(user_query="Find X", messages=heavy_msgs, tracker=tracker)
    assert compactor.compaction_count == 1
    assert calls == 1
    compaction_idx = next(i for i, m in enumerate(compacted) if m.get("is_compaction"))
    assert compacted[compaction_idx + 1].get("role") != "tool"

    # max_compactions=1 prevents any second trigger even when visible text stays above threshold
    compacted_again = compacted + [{"role": "tool", "tool_name": "hybrid_search", "content": "Extra text " * 30, "iteration": 4}]
    res_capped = compactor.maybe_compact(user_query="Find X", messages=compacted_again, tracker=tracker)
    assert compactor.compaction_count == 1
    assert calls == 1
    assert res_capped == compacted_again
