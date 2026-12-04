"""External Scratchpad: structured research notebook + verified saved-call pointers."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


class ResearchScratchpad:
    """Persists verified facts, open clues, candidate answers, dead ends, and evicted tool calls."""

    def __init__(self, storage_dir: Path | str | None = None) -> None:
        self.storage_dir = Path(storage_dir) if storage_dir else None
        self.confirmed_facts: list[str] = []
        self.open_clues: list[str] = []
        self.candidate_answers: list[str] = []
        self.dead_ends: list[str] = []
        self.saved_entries: dict[str, dict[str, Any]] = {}

    def reset(self) -> None:
        self.confirmed_facts.clear()
        self.open_clues.clear()
        self.candidate_answers.clear()
        self.dead_ends.clear()
        self.saved_entries.clear()

    def update(self, payload: dict[str, list[str]]) -> dict[str, Any]:
        for fact in payload.get("confirmed_facts", []):
            if fact and fact not in self.confirmed_facts:
                self.confirmed_facts.append(fact)
        if "open_clues" in payload and payload["open_clues"]:
            self.open_clues = list(dict.fromkeys(payload["open_clues"]))
        for cand in payload.get("candidate_answers", []):
            if cand and cand not in self.candidate_answers:
                self.candidate_answers.append(cand)
        for dead in payload.get("dead_ends", []):
            if dead and dead not in self.dead_ends:
                self.dead_ends.append(dead)
        return {
            "status": "updated",
            "counts": {
                "confirmed_facts": len(self.confirmed_facts),
                "open_clues": len(self.open_clues),
                "candidate_answers": len(self.candidate_answers),
                "dead_ends": len(self.dead_ends),
            },
        }

    def save_evicted_tool_call(
        self,
        *,
        compaction_idx: int,
        call_idx: int,
        tool_name: str,
        objective: str,
        content: str,
    ) -> str:
        """Persist an evicted tool output and return a validated relative scratchpad key/path."""
        safe_obj = re.sub(r"[^a-zA-Z0-9_-]+", "_", objective or tool_name)[:36].strip("_") or tool_name
        rel_path = f"compaction_{compaction_idx}/{call_idx:02d}_{safe_obj}.json"
        record = {"tool_name": tool_name, "current_objective": objective, "content": content}
        self.saved_entries[rel_path] = record
        if self.storage_dir is not None:
            target = self.storage_dir / rel_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        return rel_path

    def read(self, section: str = "all", saved_call_path: str = "") -> dict[str, Any]:
        if saved_call_path:
            if saved_call_path not in self.saved_entries:
                return {"error": f"Path '{saved_call_path}' is not a verified scratchpad entry."}
            return {"saved_call_path": saved_call_path, "entry": self.saved_entries[saved_call_path]}

        data = {
            "confirmed_facts": self.confirmed_facts,
            "open_clues": self.open_clues,
            "candidate_answers": self.candidate_answers,
            "dead_ends": self.dead_ends,
            "saved_call_paths": [
                {"path": p, "objective": v["current_objective"]} for p, v in self.saved_entries.items()
            ],
        }
        if section != "all" and section in data:
            return {section: data[section]}
        return data

    def render_compact(self) -> str:
        """Render concise scratchpad digest for working context injection."""
        if not any([self.confirmed_facts, self.open_clues, self.candidate_answers, self.dead_ends, self.saved_entries]):
            return ""
        lines = ["[External Scratchpad]"]
        if self.confirmed_facts:
            lines.append("Confirmed Facts: " + " | ".join(self.confirmed_facts))
        if self.open_clues:
            lines.append("Open Clues: " + " | ".join(self.open_clues))
        if self.candidate_answers:
            lines.append("Candidates: " + ", ".join(self.candidate_answers))
        if self.dead_ends:
            lines.append("Dead Ends: " + " | ".join(self.dead_ends))
        if self.saved_entries:
            ptrs = [f"{p} ({v['current_objective']})" for p, v in self.saved_entries.items()]
            lines.append("Saved Evicted Calls: " + "; ".join(ptrs))
        return "\n".join(lines)
