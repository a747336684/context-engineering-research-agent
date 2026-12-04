"""Context Pruning Hooks: cross-turn doc deduplication and stale tool output folding."""

from __future__ import annotations

import json
from typing import Any


class ContextPruner:
    """Deduplicates repeated documents on post-tool-call and folds stale tool outputs pre-model."""

    def __init__(self, *, dedup_docs: bool = True, prune_after_turns: int = 2) -> None:
        self.dedup_docs = dedup_docs
        self.prune_after_turns = max(1, prune_after_turns)
        self.seen_docids: set[str] = set()
        self.dedup_events: int = 0
        self.pruned_messages_count: int = 0

    def reset(self) -> None:
        self.seen_docids.clear()
        self.dedup_events = 0
        self.pruned_messages_count = 0

    def deduplicate_tool_output(self, tool_name: str, output: dict[str, Any]) -> dict[str, Any]:
        """Replace full text of already-seen doc_ids with a lightweight reference."""
        if not self.dedup_docs or tool_name not in {"hybrid_search", "dense_search", "sparse_search"}:
            return output
        results = output.get("results")
        if not isinstance(results, list):
            return output

        new_results: list[dict[str, Any]] = []
        for item in results:
            docid = str(item.get("doc_id", ""))
            if docid and docid in self.seen_docids:
                self.dedup_events += 1
                dedup_item = dict(item)
                dedup_item.pop("content", None)
                dedup_item.pop("excerpt", None)
                dedup_item["note"] = (
                    f"Already retrieved earlier in this session (doc_id={docid}). "
                    "Use read_document_section if you need to re-inspect it."
                )
                new_results.append(dedup_item)
            else:
                if docid:
                    self.seen_docids.add(docid)
                new_results.append(item)

        updated = dict(output)
        updated["results"] = new_results
        return updated

    def prune_stale_messages(self, messages: list[dict[str, Any]], current_iteration: int) -> list[dict[str, Any]]:
        """Fold raw search tool outputs older than prune_after_turns into doc_id index placeholders."""
        pruned_list: list[dict[str, Any]] = []
        for msg in messages:
            if (
                msg.get("role") == "tool"
                and not msg.get("pruned", False)
                and msg.get("tool_name") in {"hybrid_search", "dense_search", "sparse_search", "read_document_section"}
                and (current_iteration - int(msg.get("iteration", current_iteration))) >= self.prune_after_turns
            ):
                compact_summary = self._summarize_tool_message(msg)
                new_msg = dict(msg)
                new_msg["content"] = compact_summary
                new_msg["pruned"] = True
                self.pruned_messages_count += 1
                pruned_list.append(new_msg)
            else:
                pruned_list.append(msg)
        return pruned_list

    @staticmethod
    def _summarize_tool_message(msg: dict[str, Any]) -> str:
        raw = msg.get("content", "")
        turn = msg.get("iteration", "?")
        tool_name = msg.get("tool_name", "tool")
        try:
            data = json.loads(raw)
        except Exception:
            return json.dumps({"pruned": True, "turn": turn, "tool": tool_name, "note": "Older tool output pruned."})

        doc_ids: list[str] = []
        doc_previews: list[dict[str, str]] = []
        if isinstance(data.get("results"), list):
            for r in data["results"]:
                did = r.get("doc_id")
                if did:
                    doc_ids.append(str(did))
                    if len(doc_previews) < 3:
                        raw_snippet = str(r.get("excerpt") or r.get("content") or "")
                        snippet = " ".join(raw_snippet.split())[:180]
                        if snippet:
                            doc_previews.append({"doc_id": str(did), "preview": snippet})
        elif data.get("doc_id"):
            doc_ids = [str(data["doc_id"])]
            raw_snippet = str(data.get("content") or "")
            snippet = " ".join(raw_snippet.split())[:180]
            if snippet:
                doc_previews.append({"doc_id": str(data["doc_id"]), "preview": snippet})

        return json.dumps(
            {
                "pruned": True,
                "turn": turn,
                "tool": tool_name,
                "doc_ids_returned": doc_ids,
                "doc_previews": doc_previews,
                "note": "Raw text pruned after aging out. Call read_document_section(docid) if needed.",
            },
            ensure_ascii=False,
        )
