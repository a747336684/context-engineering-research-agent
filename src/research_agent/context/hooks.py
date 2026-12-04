"""Unified Harness Hook pipeline connecting Context Shaping, Pruning, Compaction, and Scratchpad."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..config import ExperimentConfig
from ..token_tracker import TokenTracker
from .compaction import ContextCompactor
from .pruning import ContextPruner
from .scratchpad import ResearchScratchpad
from .shaping import shape_tool_output


@dataclass
class RunState:
    user_query: str
    iteration: int = 0
    shaping_chars_before: int = 0
    shaping_chars_after: int = 0
    retrieved_docids: list[str] = field(default_factory=list)


class HookPipeline:
    """Orchestrates on_run_start, on_post_tool_call, and on_pre_model_call harness hooks."""

    def __init__(
        self,
        *,
        config: ExperimentConfig,
        pruner: ContextPruner | None = None,
        compactor: ContextCompactor | None = None,
        scratchpad: ResearchScratchpad | None = None,
    ) -> None:
        self.config = config
        self.pruner = pruner
        self.compactor = compactor
        self.scratchpad = scratchpad

    def on_run_start(self) -> None:
        if self.pruner:
            self.pruner.reset()
        if self.compactor:
            self.compactor.reset()
        if self.scratchpad:
            self.scratchpad.reset()

    def on_post_tool_call(
        self,
        *,
        tool_name: str,
        tool_args: dict[str, Any],
        raw_output: dict[str, Any],
        state: RunState,
        tracker: TokenTracker,
    ) -> dict[str, Any]:
        # Track retrieved doc_ids for per-session Retrieval Footprint telemetry
        if isinstance(raw_output.get("results"), list):
            docids = [str(r.get("doc_id")) for r in raw_output["results"] if r.get("doc_id")]
            tracker.record_retrieved_docs(docids)
            for d in docids:
                if d not in state.retrieved_docids:
                    state.retrieved_docids.append(d)
        elif raw_output.get("doc_id"):
            docid = str(raw_output["doc_id"])
            tracker.record_retrieved_docs([docid])
            if docid not in state.retrieved_docids:
                state.retrieved_docids.append(docid)

        processed = raw_output
        if self.config.enable_context_shaping and isinstance(raw_output.get("results"), list):
            before = sum(len(str(r.get("content", ""))) for r in raw_output["results"])
            processed = shape_tool_output(
                tool_name=tool_name,
                tool_args=tool_args,
                raw_output=processed,
                max_chars_per_doc=self.config.shaping_max_chars_per_doc,
            )
            after = sum(len(str(r.get("excerpt", ""))) for r in processed.get("results", []))
            state.shaping_chars_before += before
            state.shaping_chars_after += after

        if self.pruner is not None and self.config.dedup_docs:
            processed = self.pruner.deduplicate_tool_output(tool_name, processed)

        return processed

    def on_pre_model_call(
        self,
        *,
        messages: list[dict[str, Any]],
        state: RunState,
        tracker: TokenTracker,
    ) -> list[dict[str, Any]]:
        updated = messages
        if self.pruner is not None and self.config.enable_pruning_hook:
            updated = self.pruner.prune_stale_messages(updated, current_iteration=state.iteration)
        if self.compactor is not None and self.config.enable_compaction:
            updated = self.compactor.maybe_compact(
                user_query=state.user_query,
                messages=updated,
                tracker=tracker,
            )
        return updated
