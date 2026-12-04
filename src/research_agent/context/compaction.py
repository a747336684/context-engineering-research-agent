"""Context Compaction: out-of-context structured summarization preserving doc_ids & entities."""

from __future__ import annotations

import json
from typing import Any

from ..llm_client import LLMClient
from ..token_tracker import TokenTracker, count_tokens
from .scratchpad import ResearchScratchpad

COMPACTION_SYSTEM_PROMPT = """You are compacting an ongoing multi-hop research session.
Your output replaces earlier raw tool calls and search history in the agent's context window.
Strict preservation rules:
1. Copy proper names, titles, dates, numbers, and identifiers verbatim.
2. Cite the exact [doc_id] for every established fact.
3. Explicitly list searches that returned empty/irrelevant results under dead_ends so the agent does not repeat them.
4. Explicitly list candidate_answers and any reasons an option was ruled out.
5. Check every part of the original user question and list all remaining unverified clues under remains_to_be_checked.

Return valid JSON only with keys:
{
  "established_facts": ["... [doc_id]"],
  "candidate_answers": ["..."],
  "dead_ends": ["..."],
  "remains_to_be_checked": ["..."]
}"""


class ContextCompactor:
    """Triggers isolated Out-of-Context compaction when payload tokens exceed token_threshold."""

    def __init__(
        self,
        *,
        llm_client: LLMClient,
        model_name: str,
        token_threshold: int = 8000,
        scratchpad: ResearchScratchpad | None = None,
        keep_recent_messages: int = 2,
        max_compactions: int = 99,
    ) -> None:
        self._llm = llm_client
        self._model = model_name
        self.token_threshold = token_threshold
        self.scratchpad = scratchpad
        self.keep_recent_messages = max(2, int(keep_recent_messages))
        self.max_compactions = int(max_compactions)
        self.compaction_count = 0

    def reset(self) -> None:
        self.compaction_count = 0

    @staticmethod
    def _estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
        total = 0
        for m in messages:
            sanitized = {k: v for k, v in m.items() if k != "raw_parts"}
            total += count_tokens(json.dumps(sanitized, ensure_ascii=False))
        return total

    def maybe_compact(
        self,
        *,
        user_query: str,
        messages: list[dict[str, Any]],
        tracker: TokenTracker,
    ) -> list[dict[str, Any]]:
        if len(messages) <= 3 or self.compaction_count >= self.max_compactions:
            return messages
        est = self._estimate_messages_tokens(messages)
        if est < self.token_threshold:
            return messages

        # Keep the initial user message (index 0) and recent turns without splitting assistant tool calls from tool responses.
        split_idx = max(1, len(messages) - self.keep_recent_messages)
        while split_idx > 1 and messages[split_idx].get("role") == "tool":
            split_idx -= 1
        head = messages[:1]
        to_compact = messages[1:split_idx]
        tail = messages[split_idx:]
        if not to_compact:
            return messages

        self.compaction_count += 1

        saved_pointers: list[str] = []
        if self.scratchpad is not None:
            for idx, msg in enumerate(to_compact):
                if msg.get("role") == "tool" and msg.get("tool_name") in {"hybrid_search", "dense_search", "sparse_search"}:
                    path = self.scratchpad.save_evicted_tool_call(
                        compaction_idx=self.compaction_count,
                        call_idx=idx,
                        tool_name=str(msg.get("tool_name", "search")),
                        objective=f"turn_{msg.get('iteration', '?')}",
                        content=str(msg.get("content", "")),
                    )
                    saved_pointers.append(f"{path} (turn {msg.get('iteration', '?')})")

        history_lines = []
        for m in to_compact:
            role = m.get("role", "")
            content = str(m.get("content", ""))[:4000]
            if role == "assistant" and m.get("tool_calls"):
                tc_desc = "; ".join(f"{tc['name']}({json.dumps(tc.get('arguments', {}), ensure_ascii=False)})" for tc in m["tool_calls"])
                history_lines.append(f"ASSISTANT_TOOLS: {tc_desc}")
            elif role == "tool":
                history_lines.append(f"TOOL[{m.get('tool_name')}]: {content}")
            else:
                history_lines.append(f"{role.upper()}: {content}")

        prompt_text = f"Original Question:\n{user_query}\n\nHistory to Compact:\n" + "\n".join(history_lines)
        resp = self._llm.generate(
            model=self._model,
            system_prompt=COMPACTION_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt_text}],
            tool_schemas=None,
            temperature=0.0,
        )
        tracker.record_out_of_context(
            purpose=f"compaction_{self.compaction_count}",
            prompt_tokens=resp.usage.prompt_tokens or count_tokens(COMPACTION_SYSTEM_PROMPT + prompt_text),
            output_tokens=resp.usage.candidates_tokens or count_tokens(resp.text),
            thoughts_tokens=resp.usage.thoughts_tokens,
            total_tokens=resp.usage.total_tokens or None,
        )

        pointer_note = ""
        if saved_pointers:
            pointer_note = "\nSaved full tool outputs (accessible via read_scratchpad(saved_call_path=...)): " + ", ".join(saved_pointers)

        compaction_msg = {
            "role": "user",
            "content": f"<compaction index=\"{self.compaction_count}\">\n{resp.text}{pointer_note}\n</compaction>\nContinue researching remaining clues.",
            "iteration": messages[-1].get("iteration", 0),
            "is_compaction": True,
        }
        return head + [compaction_msg] + tail
