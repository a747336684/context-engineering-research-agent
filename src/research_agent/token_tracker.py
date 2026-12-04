"""Granular token accounting and Context Window inspection across 6+2 categories."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

import tiktoken
from pydantic import BaseModel, Field

_ENCODER = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Count approximate tokens using tiktoken cl100k_base."""
    if not text:
        return 0
    return len(_ENCODER.encode(text, disallowed_special=()))


class IterationTokenSnapshot(BaseModel):
    """Per-iteration snapshot of Context Window categories + API usage_metadata."""

    iteration: int
    system_messages: int = 0
    tool_definition: int = 0
    user_messages: int = 0
    tool_input: int = 0
    tool_output: int = 0
    scratchpad_context: int = 0
    memory_context: int = 0
    agent_response: int = 0
    api_prompt_tokens: int = 0
    api_candidates_tokens: int = 0
    api_thoughts_tokens: int = 0
    api_total_tokens: int = 0

    @property
    def context_window_total(self) -> int:
        return (
            self.system_messages
            + self.tool_definition
            + self.user_messages
            + self.tool_input
            + self.tool_output
            + self.scratchpad_context
            + self.memory_context
            + self.agent_response
        )


class OutOfContextCall(BaseModel):
    """Tracks isolated helper calls (AnswerFinalizer, Compactor, MemoryWriter)."""

    purpose: str
    prompt_tokens: int = 0
    output_tokens: int = 0
    thoughts_tokens: int = 0
    total_tokens: int = 0


class TokenTracker(BaseModel):
    """Tracks Context Window vs All API Calls and Retrieval Footprint across an agent run."""

    iterations: list[IterationTokenSnapshot] = Field(default_factory=list)
    out_of_context_calls: list[OutOfContextCall] = Field(default_factory=list)
    doc_retrieval_counts: Counter[str] = Field(default_factory=Counter)

    def record_iteration(
        self,
        *,
        iteration: int,
        system_prompt: str,
        tool_schemas: list[dict[str, Any]],
        messages: list[dict[str, Any]],
        scratchpad_text: str = "",
        memory_text: str = "",
        api_prompt_tokens: int = 0,
        api_candidates_tokens: int = 0,
        api_thoughts_tokens: int = 0,
        api_total_tokens: int = 0,
    ) -> IterationTokenSnapshot:
        """Compute local tiktoken breakdown of the exact payload sent on this iteration."""
        sys_toks = count_tokens(system_prompt)
        tool_def_toks = count_tokens(json.dumps(tool_schemas, ensure_ascii=False))
        user_toks = 0
        tool_in_toks = 0
        tool_out_toks = 0
        agent_toks = 0

        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "") or ""
            if role == "user":
                user_toks += count_tokens(content)
            elif role == "assistant":
                agent_toks += count_tokens(content)
                for tc in msg.get("tool_calls", []):
                    tool_in_toks += count_tokens(
                        f"{tc.get('name', '')} {json.dumps(tc.get('arguments', {}), ensure_ascii=False)}"
                    )
            elif role == "tool":
                tool_out_toks += count_tokens(content)

        snap = IterationTokenSnapshot(
            iteration=iteration,
            system_messages=sys_toks,
            tool_definition=tool_def_toks,
            user_messages=user_toks,
            tool_input=tool_in_toks,
            tool_output=tool_out_toks,
            scratchpad_context=count_tokens(scratchpad_text),
            memory_context=count_tokens(memory_text),
            agent_response=agent_toks,
            api_prompt_tokens=api_prompt_tokens,
            api_candidates_tokens=api_candidates_tokens,
            api_thoughts_tokens=api_thoughts_tokens,
            api_total_tokens=api_total_tokens,
        )
        self.iterations.append(snap)
        return snap

    def record_out_of_context(
        self,
        *,
        purpose: str,
        prompt_tokens: int,
        output_tokens: int,
        thoughts_tokens: int = 0,
        total_tokens: int | None = None,
    ) -> None:
        tot = total_tokens if total_tokens is not None else (prompt_tokens + output_tokens + thoughts_tokens)
        self.out_of_context_calls.append(
            OutOfContextCall(
                purpose=purpose,
                prompt_tokens=prompt_tokens,
                output_tokens=output_tokens,
                thoughts_tokens=thoughts_tokens,
                total_tokens=tot,
            )
        )

    def record_retrieved_docs(self, docids: list[str]) -> None:
        for docid in docids:
            self.doc_retrieval_counts[docid] += 1

    def summary(self) -> dict[str, Any]:
        """Return cumulative Context Window + All API Calls + Retrieval Footprint metrics."""
        cw_totals = {
            "system_messages": sum(i.system_messages for i in self.iterations),
            "tool_definition": sum(i.tool_definition for i in self.iterations),
            "user_messages": sum(i.user_messages for i in self.iterations),
            "tool_input": sum(i.tool_input for i in self.iterations),
            "tool_output": sum(i.tool_output for i in self.iterations),
            "scratchpad_context": sum(i.scratchpad_context for i in self.iterations),
            "memory_context": sum(i.memory_context for i in self.iterations),
            "agent_response": sum(i.agent_response for i in self.iterations),
        }
        cw_sum = sum(cw_totals.values())
        ooc_sum = sum(c.total_tokens for c in self.out_of_context_calls)
        api_prompt = sum(i.api_prompt_tokens for i in self.iterations)
        api_cand = sum(i.api_candidates_tokens for i in self.iterations)
        api_thoughts = sum(i.api_thoughts_tokens for i in self.iterations)
        api_loop_total = sum(i.api_total_tokens for i in self.iterations)
        duplicate_retrievals = {k: v for k, v in self.doc_retrieval_counts.items() if v > 1}
        return {
            "num_iterations": len(self.iterations),
            "context_window_categories": cw_totals,
            "context_window_total_estimated": cw_sum,
            "tool_output_share_pct": round((cw_totals["tool_output"] / cw_sum * 100.0), 2) if cw_sum else 0.0,
            "tool_def_share_pct": round((cw_totals["tool_definition"] / cw_sum * 100.0), 2) if cw_sum else 0.0,
            "out_of_context_overhead": ooc_sum,
            "all_calls_estimated_total": cw_sum + ooc_sum,
            "api_loop_prompt_tokens": api_prompt,
            "api_loop_candidates_tokens": api_cand,
            "api_loop_thoughts_tokens": api_thoughts,
            "api_loop_total_tokens": api_loop_total,
            "api_all_calls_total_tokens": api_loop_total + ooc_sum,
            "unique_docs_retrieved": len(self.doc_retrieval_counts),
            "total_doc_retrievals": sum(self.doc_retrieval_counts.values()),
            "duplicate_doc_retrievals": duplicate_retrievals,
            "duplicate_retrieval_events": sum(v - 1 for v in duplicate_retrievals.values()),
            "iterations": [i.model_dump() for i in self.iterations],
        }
