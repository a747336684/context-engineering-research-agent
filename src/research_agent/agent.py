"""Unified Research Agent implementing the 5-layer Context Engineering harness."""

from __future__ import annotations

import json
import time
from typing import Any

from pydantic import BaseModel, Field

from .config import ExperimentConfig
from .context.compaction import ContextCompactor
from .context.hooks import HookPipeline, RunState
from .context.pruning import ContextPruner
from .context.scratchpad import ResearchScratchpad
from .llm_client import LLMClient
from .memory.store import MemoryStore
from .retrieval.hybrid_search import HybridSearchEngine
from .retrieval.store import LocalCorpusStore
from .token_tracker import TokenTracker, count_tokens
from .tools.catalog import BaseTool, build_tool_catalog
from .tools.registry import DiscoverToolsTool, ToolRegistry

BASE_SYSTEM_PROMPT = """You are a rigorous multi-hop research agent answering complex questions strictly from retrieved documents in the local corpus.
Guidelines:
- Search iteratively and follow clues across multiple documents.
- Cite the exact [doc_id] for every factual claim you make.
- If documents disagree or show different effective dates/statuses (e.g., draft vs official policy, deprecated vs active), prioritize authoritative and current sources over outdated or marketing drafts.
- Avoid repeating identical searches with the same keywords."""

DECOMPOSITION_ADDENDUM = """
Clue-Decomposition Protocol (E1+):
1. Before searching, break the user question into atomic clues (entities, years, roles, publications, locations).
2. Issue targeted hybrid_search queries where dense_query captures the semantic relationship and sparse_query contains exact proper nouns, years, or identifiers.
3. Verify that candidate answers satisfy EVERY clue before stopping."""

REGISTRY_ADDENDUM = """
Tool Registry Protocol (E2+):
- You start with discover_tools and hybrid_search. If you need specialized tools (document section reader, regex scanner, date extractor, claim comparator, citation verifier, scratchpad, or memory), call discover_tools(task_query=...) to bind them."""

FINALIZER_PROMPT = """You are an Answer Finalizer running out-of-context at the end of a research session.
Distill the agent's synthesized answer into a concise final answer without adding any unstated facts.
Return valid JSON only:
{
  "final_answer": "<concise direct answer>",
  "supporting_docids": ["<doc_id_1>", "..."],
  "confidence": "high|medium|low"
}"""


class AgentRunResult(BaseModel):
    query_id: str = ""
    experiment_id: str
    model_name: str
    user_query: str
    final_answer: str = ""
    synthesized_answer: str = ""
    supporting_docids: list[str] = Field(default_factory=list)
    retrieved_docids: list[str] = Field(default_factory=list)
    tool_calls_trace: list[dict[str, Any]] = Field(default_factory=list)
    wrong_tool_calls: list[str] = Field(default_factory=list)
    iterations_used: int = 0
    hit_max_iterations: bool = False
    latency_sec: float = 0.0
    llm_calls_count: int = 0
    shaping_chars_before: int = 0
    shaping_chars_after: int = 0
    dedup_events: int = 0
    pruned_messages_count: int = 0
    compaction_count: int = 0
    memory_injected_count: int = 0
    memory_write_decisions: list[dict[str, Any]] = Field(default_factory=list)
    token_summary: dict[str, Any] = Field(default_factory=dict)


class ResearchAgent:
    """Agent = Model + Harness supporting single-factor Context Engineering ablations."""

    def __init__(
        self,
        *,
        config: ExperimentConfig,
        store: LocalCorpusStore,
        search_engine: HybridSearchEngine,
        llm_client: LLMClient,
        memory_store: MemoryStore | None = None,
        tool_embedding_fn: Any | None = None,
        scratchpad_dir: str | None = None,
    ) -> None:
        self.config = config
        self.store = store
        self.search_engine = search_engine
        self.llm = llm_client
        self.memory_store = memory_store

        self.scratchpad = ResearchScratchpad(scratchpad_dir) if (config.enable_scratchpad or config.enable_compaction) else None
        self.pruner = ContextPruner(dedup_docs=config.dedup_docs, prune_after_turns=config.prune_after_turns)
        self.compactor = (
            ContextCompactor(
                llm_client=llm_client,
                model_name=config.model_name,
                token_threshold=config.compaction_token_threshold,
                scratchpad=self.scratchpad,
                keep_recent_messages=config.compaction_keep_recent_messages,
                max_compactions=config.compaction_max_triggers,
            )
            if config.enable_compaction
            else None
        )
        self.hooks = HookPipeline(
            config=config,
            pruner=self.pruner,
            compactor=self.compactor,
            scratchpad=self.scratchpad,
        )

        tools = build_tool_catalog(
            config=config,
            store=store,
            search_engine=search_engine,
            scratchpad_reader=self.scratchpad.read if self.scratchpad else None,
            scratchpad_updater=self.scratchpad.update if self.scratchpad else None,
            memory_search_fn=self._tool_memory_search if memory_store else None,
            memory_save_fn=self._tool_memory_save if memory_store else None,
        )
        self.registry = ToolRegistry(tools=tools, embedding_function=tool_embedding_fn)
        self.discover_tool = DiscoverToolsTool(self.registry, default_top_k=config.tool_registry_top_k)

    def _tool_memory_search(self, query: str, n_results: int = 3) -> dict[str, Any]:
        if not self.memory_store:
            return {"results": []}
        hits = self.memory_store.search_memory(
            query,
            n_results=n_results,
            max_distance=self.config.memory_max_distance,
            rerank=self.config.use_memory_rerank,
        )
        return {"memories_found": len(hits), "results": hits}

    def _tool_memory_save(self, content: str, memory_type: str = "fact", source: str = "model") -> dict[str, Any]:
        if not self.memory_store:
            return {"status": "disabled"}
        from .memory.store import MemoryCandidate

        mode = "naive" if self.config.memory_mode == "read_write_naive" else "conflict_aware"
        dec = self.memory_store.add_record(
            MemoryCandidate(content=content, type=memory_type, source=source),  # type: ignore[arg-type]
            mode=mode,  # type: ignore[arg-type]
        )
        return dec.model_dump()

    def _primary_search_tool_name(self) -> str:
        if self.config.restrict_search_tool_to_mode:
            if self.config.retrieval_mode == "dense":
                return "dense_search"
            if self.config.retrieval_mode == "sparse":
                return "sparse_search"
        return "hybrid_search"

    def _build_system_prompt(self) -> str:
        parts = [BASE_SYSTEM_PROMPT]
        if self.config.restrict_search_tool_to_mode:
            primary = self._primary_search_tool_name()
            parts.append(
                f"\nSearch Mode Constraint: Your sole corpus search tool for this experiment is `{primary}`."
            )
        if self.config.enable_query_decomposition_prompt:
            parts.append(DECOMPOSITION_ADDENDUM)
        if self.config.use_tool_registry:
            parts.append(REGISTRY_ADDENDUM)
        if self.config.enable_scratchpad:
            parts.append(
                "\nScratchpad Protocol (E4b): Record confirmed facts with [doc_id], open clues, "
                "candidate answers, and dead ends using update_scratchpad."
            )
        if self.config.memory_mode != "none":
            parts.append(
                "\nMemory Protocol (E5): Persistent memories from prior sessions may appear below or via search_memory. "
                "Follow explicit user preferences/rules, and prefer newer verified facts if anything conflicts."
            )
        return "\n".join(parts)

    def _execute_tool(self, name: str, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        if name == self.discover_tool.name:
            return self.discover_tool.run(**args), "meta"
        tool: BaseTool | None = self.registry.get(name)
        if tool is None:
            return {"error": f"Unknown tool '{name}'."}, "unknown"
        try:
            return tool.run(**args), tool.category
        except Exception as exc:
            return {"error": f"Tool '{name}' failed: {exc}"}, tool.category

    def run(self, query: str, *, query_id: str = "", pre_query_memories: bool = True) -> AgentRunResult:
        t0 = time.perf_counter()
        calls_before = self.llm.calls_made
        self.hooks.on_run_start()

        # In Tool Registry mode, start with discover_tools + primary search tool (+ memory/scratchpad if active)
        initial_active = [self._primary_search_tool_name()]
        if self.config.enable_scratchpad:
            initial_active.extend(["read_scratchpad", "update_scratchpad"])
        if self.config.memory_mode != "none":
            initial_active.append("search_memory")
        self.registry.reset_active(initial_active)

        tracker = TokenTracker()
        state = RunState(user_query=query)
        base_sys = self._build_system_prompt()

        memory_context_block = ""
        memory_injected_count = 0
        if self.config.memory_mode != "none" and self.memory_store is not None and pre_query_memories:
            mem_hits = self.memory_store.search_memory(
                query,
                n_results=self.config.memory_top_k,
                max_distance=self.config.memory_max_distance,
                rerank=self.config.use_memory_rerank,
            )
            if mem_hits:
                memory_injected_count = len(mem_hits)
                mem_lines = [f"- ({m['source']}, {m['type']}) {m['content']}" for m in mem_hits]
                memory_context_block = "[Persistent Memory]\n" + "\n".join(mem_lines)

        messages: list[dict[str, Any]] = [{"role": "user", "content": query, "iteration": 0}]
        tool_trace: list[dict[str, Any]] = []
        wrong_tools: list[str] = []
        synthesized_answer = ""
        hit_max = False

        for it in range(1, self.config.max_iterations + 1):
            state.iteration = it
            messages = self.hooks.on_pre_model_call(messages=messages, state=state, tracker=tracker)

            is_final_turn = it == self.config.max_iterations
            if is_final_turn:
                hit_max = True
                messages.append(
                    {
                        "role": "user",
                        "content": "Tool-call budget reached. Synthesize your final answer now strictly from the evidence already retrieved in context, citing exact [doc_id]s.",
                        "iteration": it,
                    }
                )
                tool_schemas: list[dict[str, Any]] = []
            else:
                tool_schemas = self.registry.active_tool_schemas(
                    use_registry=self.config.use_tool_registry,
                    meta_tool=self.discover_tool if self.config.use_tool_registry else None,
                )

            scratchpad_block = self.scratchpad.render_compact() if (self.scratchpad and self.config.enable_scratchpad) else ""
            effective_sys = "\n\n".join(p for p in (base_sys, memory_context_block, scratchpad_block) if p)

            resp = self.llm.generate(
                model=self.config.model_name,
                system_prompt=effective_sys,
                messages=messages,
                tool_schemas=None if is_final_turn else tool_schemas,
                temperature=self.config.temperature,
            )

            tracker.record_iteration(
                iteration=it,
                system_prompt=base_sys,
                tool_schemas=tool_schemas,
                messages=messages,
                scratchpad_text=scratchpad_block,
                memory_text=memory_context_block,
                api_prompt_tokens=resp.usage.prompt_tokens,
                api_candidates_tokens=resp.usage.candidates_tokens,
                api_thoughts_tokens=resp.usage.thoughts_tokens,
                api_total_tokens=resp.usage.total_tokens,
            )

            if not resp.tool_calls:
                synthesized_answer = resp.text
                messages.append({"role": "assistant", "content": resp.text, "iteration": it})
                break

            tc_dicts = [{"id": tc.id, "name": tc.name, "arguments": tc.arguments} for tc in resp.tool_calls]
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": resp.text,
                "tool_calls": tc_dicts,
                "iteration": it,
            }
            if resp.raw_model_parts:
                assistant_msg["raw_parts"] = resp.raw_model_parts
            messages.append(assistant_msg)

            for tc in resp.tool_calls:
                raw_out, cat = self._execute_tool(tc.name, tc.arguments)
                if cat == "distractor":
                    wrong_tools.append(tc.name)
                processed_out = self.hooks.on_post_tool_call(
                    tool_name=tc.name,
                    tool_args=tc.arguments,
                    raw_output=raw_out,
                    state=state,
                    tracker=tracker,
                )
                out_json = json.dumps(processed_out, ensure_ascii=False)
                messages.append(
                    {
                        "role": "tool",
                        "tool_name": tc.name,
                        "tool_call_id": tc.id,
                        "content": out_json,
                        "iteration": it,
                    }
                )
                tool_trace.append(
                    {
                        "iteration": it,
                        "tool": tc.name,
                        "category": cat,
                        "arguments": tc.arguments,
                        "raw_chars": len(json.dumps(raw_out, ensure_ascii=False)),
                        "context_chars": len(out_json),
                    }
                )
        else:
            hit_max = True
            synthesized_answer = "Reached max iterations without producing a final synthesis."

        final_answer = synthesized_answer
        supporting_docids: list[str] = []
        if self.config.use_out_of_context_finalizer:
            fin_payload = (
                f"Question: {query}\n"
                f"Retrieved Doc IDs: {state.retrieved_docids}\n"
                f"Synthesized Answer:\n{synthesized_answer}"
            )
            fin_resp = self.llm.generate(
                model=self.config.model_name,
                system_prompt=FINALIZER_PROMPT,
                messages=[{"role": "user", "content": fin_payload}],
                tool_schemas=None,
                temperature=0.0,
            )
            tracker.record_out_of_context(
                purpose="answer_finalizer",
                prompt_tokens=fin_resp.usage.prompt_tokens or count_tokens(FINALIZER_PROMPT + fin_payload),
                output_tokens=fin_resp.usage.candidates_tokens or count_tokens(fin_resp.text),
                thoughts_tokens=fin_resp.usage.thoughts_tokens,
                total_tokens=fin_resp.usage.total_tokens or None,
            )
            final_answer, supporting_docids = self._parse_finalizer(fin_resp.text, fallback=synthesized_answer)

        memory_decisions: list[dict[str, Any]] = []
        if self.memory_store is not None and self.config.memory_mode in {"read_write_naive", "read_write_conflict_aware"}:
            memory_decisions = self.memory_store.extract_and_write_from_session(
                llm_client=self.llm,
                model_name=self.config.model_name,
                user_query=query,
                final_answer=final_answer,
                messages=messages,
                tracker=tracker,
                reconcile=(self.config.memory_mode == "read_write_conflict_aware"),
            )

        latency = round(time.perf_counter() - t0, 3)
        return AgentRunResult(
            query_id=query_id,
            experiment_id=self.config.experiment_id,
            model_name=self.config.model_name,
            user_query=query,
            final_answer=final_answer,
            synthesized_answer=synthesized_answer,
            supporting_docids=supporting_docids,
            retrieved_docids=state.retrieved_docids,
            tool_calls_trace=tool_trace,
            wrong_tool_calls=wrong_tools,
            iterations_used=state.iteration,
            hit_max_iterations=hit_max,
            latency_sec=latency,
            llm_calls_count=self.llm.calls_made - calls_before,
            shaping_chars_before=state.shaping_chars_before,
            shaping_chars_after=state.shaping_chars_after,
            dedup_events=self.pruner.dedup_events,
            pruned_messages_count=self.pruner.pruned_messages_count,
            compaction_count=self.compactor.compaction_count if self.compactor else 0,
            memory_injected_count=memory_injected_count,
            memory_write_decisions=memory_decisions,
            token_summary=tracker.summary(),
        )

    @staticmethod
    def _parse_finalizer(raw_text: str, fallback: str) -> tuple[str, list[str]]:
        cleaned = raw_text.strip()
        if "```" in cleaned:
            for part in cleaned.split("```"):
                part = part.strip()
                if part.startswith("json"):
                    part = part[4:].strip()
                if part.startswith("{"):
                    cleaned = part
                    break
        try:
            data = json.loads(cleaned)
            ans = str(data.get("final_answer") or fallback).strip()
            docs = [str(d) for d in (data.get("supporting_docids") or []) if d]
            return ans, docs
        except Exception:
            return fallback or raw_text, []
