"""Persistent Agentic Memory with 4-term read reranking and Phase-2 conflict reconciliation."""

from __future__ import annotations

import json
import math
import time
import uuid
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

from ..llm_client import LLMClient
from ..retrieval.store import tokenize_for_bm25
from ..token_tracker import TokenTracker, count_tokens

_SOURCE_WEIGHTS = {
    "user_direct": 1.0,
    "user_indirect": 0.6,
    "model": 0.3,
}


class MemoryRecord(BaseModel):
    id: str = Field(default_factory=lambda: f"mem_{uuid.uuid4().hex[:8]}")
    content: str
    type: Literal["fact", "rule", "artifact"] = "fact"
    source: Literal["user_direct", "user_indirect", "model"] = "model"
    topic_key: str = ""
    status: Literal["active", "superseded"] = "active"
    superseded_by: str | None = None
    time_created: float = Field(default_factory=time.time)
    last_accessed: float = Field(default_factory=time.time)
    access_count: int = 0


class MemoryCandidate(BaseModel):
    content: str
    type: Literal["fact", "rule", "artifact"] = "fact"
    source: Literal["user_direct", "user_indirect", "model"] = "model"
    topic_key: str = ""


class WriteDecision(BaseModel):
    action: Literal["NOOP", "ADD", "UPDATE"]
    mode: Literal["none", "merge", "override"] = "none"
    target_id: str | None = None
    content: str = ""
    reason: str = ""


EXTRACTION_PROMPT = """Extract reusable, standalone long-term memories from this completed research session.
Resolve all pronouns so each memory makes sense on its own.
Classify each memory:
- type: "fact" (semantic fact), "rule" (user preference/instruction), or "artifact" (episodic session outcome)
- source: "user_direct" (explicitly stated by user), "user_indirect" (inferred from user query), or "model" (derived from documents/agent)
- topic_key: short snake_case key grouping related facts/preferences (e.g. "citation_format", "target_entity_xyz")

Return a JSON array of objects: [{"content": "...", "type": "fact|rule|artifact", "source": "user_direct|user_indirect|model", "topic_key": "..."}]
Return [] if nothing reusable should be saved."""


RECONCILE_PROMPT = """Compare the new MemoryCandidate against existing active memories and decide how to persist it.
Precedence rules:
- user_direct > user_indirect > model
- When same source conflicts, the NEWER candidate wins.
- action="NOOP" if the candidate is already covered (rewording alone does not justify UPDATE).
- action="ADD" if it is a genuinely new fact/rule.
- action="UPDATE" with mode="merge" (combines details) or mode="override" (contradicts/supersedes an older memory; specify target_id and revised content).

Return valid JSON only:
{"action": "NOOP|ADD|UPDATE", "mode": "none|merge|override", "target_id": "<id or null>", "content": "<final content>", "reason": "..."}"""


class MemoryStore:
    """Local persistent memory store with 4-term reranking and conflict-aware write reconciliation."""

    def __init__(self, storage_path: Path | str | None = None, embedding_function: Any | None = None) -> None:
        self.storage_path = Path(storage_path) if storage_path else None
        self._embedding_function = embedding_function
        self.records: list[MemoryRecord] = []
        self.write_log: list[dict[str, Any]] = []
        if self.storage_path and self.storage_path.exists():
            self._load()

    def _load(self) -> None:
        assert self.storage_path is not None
        raw = json.loads(self.storage_path.read_text(encoding="utf-8"))
        self.records = [MemoryRecord(**r) for r in raw.get("records", [])]
        self.write_log = raw.get("write_log", [])

    def _save(self) -> None:
        if self.storage_path is None:
            return
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "records": [r.model_dump() for r in self.records],
            "write_log": self.write_log,
        }
        self.storage_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def clear(self) -> None:
        self.records.clear()
        self.write_log.clear()
        self._save()

    def active_records(self) -> list[MemoryRecord]:
        return [r for r in self.records if r.status == "active"]

    @staticmethod
    def _token_jaccard_distance(a: str, b: str) -> float:
        ta = set(tokenize_for_bm25(a))
        tb = set(tokenize_for_bm25(b))
        if not ta or not tb:
            return 1.0
        inter = len(ta & tb)
        union = len(ta | tb)
        return 1.0 - (inter / union)

    def _compute_distances(self, query: str, candidates: list[MemoryRecord]) -> list[float]:
        if not candidates:
            return []
        if self._embedding_function is not None:
            vecs = self._embedding_function([query] + [c.content for c in candidates])
            qv = [float(x) for x in vecs[0]]
            q_norm = sum(x * x for x in qv) ** 0.5
            dists: list[float] = []
            for cv_raw in vecs[1:]:
                cv = [float(x) for x in cv_raw]
                c_norm = sum(x * x for x in cv) ** 0.5
                sim = sum(x * y for x, y in zip(qv, cv)) / (q_norm * c_norm) if q_norm > 0 and c_norm > 0 else 0.0
                dists.append(max(0.0, min(1.0, 1.0 - sim)))
            return dists

        # Fallback: BM25 + token containment/Jaccard distance when no embedding model is injected
        bm25 = BM25Okapi([tokenize_for_bm25(c.content) for c in candidates])
        q_toks = tokenize_for_bm25(query)
        q_set = set(q_toks)
        raw_scores = bm25.get_scores(q_toks) if q_toks else [0.0] * len(candidates)
        max_sc = max((float(s) for s in raw_scores), default=0.0)
        dists = []
        for idx, rec in enumerate(candidates):
            r_set = set(tokenize_for_bm25(rec.content))
            overlap = (len(q_set & r_set) / min(len(q_set), len(r_set))) if (q_set and r_set) else 0.0
            jac_sim = 1.0 - self._token_jaccard_distance(query, rec.content)
            if max_sc > 0:
                bm_sim = float(raw_scores[idx]) / max_sc
                comb = 0.45 * bm_sim + 0.35 * overlap + 0.20 * jac_sim
            else:
                # BM25 IDF is 0 when N <= 2 or term appears in >= half of tiny pool
                comb = 0.75 * overlap + 0.25 * jac_sim
            dists.append(round(max(0.0, min(1.0, 1.0 - comb)), 4))
        return dists

    @staticmethod
    def score_memory(record: MemoryRecord, distance: float, now_ts: float) -> float:
        """4-term reranker: relevance (4.0) + recency (1.0) + reuse (1.0) + source (1.0)."""
        relevance = max(0.0, 1.0 - min(distance, 1.0))
        hours_since = max(0.0, (now_ts - record.last_accessed) / 3600.0)
        recency = 0.99 ** hours_since
        reuse = 1.0 - math.exp(-record.access_count / 5.0)
        source_w = _SOURCE_WEIGHTS.get(record.source, 0.3)
        return round(4.0 * relevance + 1.0 * recency + 1.0 * reuse + 1.0 * source_w, 6)

    def search_memory(
        self,
        query: str,
        *,
        n_results: int = 3,
        max_distance: float = 0.78,
        rerank: bool = True,
        include_superseded: bool = False,
        now_ts: float | None = None,
    ) -> list[dict[str, Any]]:
        pool = self.records if include_superseded else self.active_records()
        if not pool:
            return []
        now = now_ts if now_ts is not None else time.time()
        dists = self._compute_distances(query, pool)
        filtered = [(rec, dist) for rec, dist in zip(pool, dists) if dist <= max_distance]
        if not filtered:
            return []

        if rerank:
            scored = [(rec, dist, self.score_memory(rec, dist, now)) for rec, dist in filtered]
            scored.sort(key=lambda item: item[2], reverse=True)
            top = scored[:n_results]
        else:
            filtered.sort(key=lambda item: item[1])
            top = [(rec, dist, round(1.0 - dist, 6)) for rec, dist in filtered[:n_results]]

        out: list[dict[str, Any]] = []
        for rec, dist, score in top:
            rec.access_count += 1
            rec.last_accessed = now
            out.append(
                {
                    "id": rec.id,
                    "content": rec.content,
                    "type": rec.type,
                    "source": rec.source,
                    "topic_key": rec.topic_key,
                    "status": rec.status,
                    "distance": round(dist, 4),
                    "rerank_score": score,
                }
            )
        self._save()
        return out

    def add_record(self, candidate: MemoryCandidate, *, mode: Literal["naive", "conflict_aware"] = "conflict_aware") -> WriteDecision:
        """Persist a MemoryCandidate directly (e.g., manual save_memory or deterministic reconciliation)."""
        if mode == "naive":
            rec = MemoryRecord(**candidate.model_dump())
            self.records.append(rec)
            decision = WriteDecision(action="ADD", mode="none", target_id=rec.id, content=rec.content, reason="Naive append-only write")
            self.write_log.append({"candidate": candidate.model_dump(), "decision": decision.model_dump()})
            self._save()
            return decision

        # Topic-key or high-similarity conflict check without extra LLM call when exact topic_key collides
        active = self.active_records()
        if candidate.topic_key:
            for existing in active:
                if existing.topic_key == candidate.topic_key:
                    if existing.content.strip().lower() == candidate.content.strip().lower():
                        decision = WriteDecision(action="NOOP", mode="none", target_id=existing.id, content=existing.content, reason="Identical topic_key and content")
                        self.write_log.append({"candidate": candidate.model_dump(), "decision": decision.model_dump()})
                        return decision
                    # Precedence: user_direct >= existing or newer wins for same source
                    if _SOURCE_WEIGHTS[candidate.source] >= _SOURCE_WEIGHTS[existing.source]:
                        new_rec = MemoryRecord(**candidate.model_dump())
                        existing.status = "superseded"
                        existing.superseded_by = new_rec.id
                        self.records.append(new_rec)
                        decision = WriteDecision(
                            action="UPDATE",
                            mode="override",
                            target_id=existing.id,
                            content=new_rec.content,
                            reason=f"Topic '{candidate.topic_key}' superseded by newer/higher-authority memory {new_rec.id}",
                        )
                        self.write_log.append({"candidate": candidate.model_dump(), "decision": decision.model_dump()})
                        self._save()
                        return decision

        # Check near-duplicate content
        dists = self._compute_distances(candidate.content, active)
        for existing, dist in zip(active, dists):
            if dist < 0.15:
                decision = WriteDecision(action="NOOP", mode="none", target_id=existing.id, content=existing.content, reason="Duplicate content")
                self.write_log.append({"candidate": candidate.model_dump(), "decision": decision.model_dump()})
                return decision

        rec = MemoryRecord(**candidate.model_dump())
        self.records.append(rec)
        decision = WriteDecision(action="ADD", mode="none", target_id=rec.id, content=rec.content, reason="New distinct memory")
        self.write_log.append({"candidate": candidate.model_dump(), "decision": decision.model_dump()})
        self._save()
        return decision

    def extract_and_write_from_session(
        self,
        *,
        llm_client: LLMClient,
        model_name: str,
        user_query: str,
        final_answer: str,
        messages: list[dict[str, Any]],
        tracker: TokenTracker,
        reconcile: bool = True,
    ) -> list[dict[str, Any]]:
        """Two-phase out-of-context memory extraction + reconciliation hook."""
        history_snippet = f"User Query: {user_query}\nFinal Answer: {final_answer}\n"
        for m in messages[:6]:
            if m.get("role") in {"user", "assistant"} and m.get("content"):
                history_snippet += f"{m['role'].upper()}: {str(m['content'])[:600]}\n"

        extract_resp = llm_client.generate(
            model=model_name,
            system_prompt=EXTRACTION_PROMPT,
            messages=[{"role": "user", "content": history_snippet}],
            tool_schemas=None,
            temperature=0.0,
        )
        tracker.record_out_of_context(
            purpose="memory_extract",
            prompt_tokens=extract_resp.usage.prompt_tokens or count_tokens(EXTRACTION_PROMPT + history_snippet),
            output_tokens=extract_resp.usage.candidates_tokens or count_tokens(extract_resp.text),
            thoughts_tokens=extract_resp.usage.thoughts_tokens,
            total_tokens=extract_resp.usage.total_tokens or None,
        )

        candidates = self._parse_candidates(extract_resp.text)
        decisions: list[dict[str, Any]] = []
        for cand in candidates:
            if not reconcile:
                dec = self.add_record(cand, mode="naive")
                decisions.append(dec.model_dump())
                continue

            similar = self.search_memory(cand.content, n_results=3, max_distance=0.85, rerank=False)
            if not similar:
                dec = self.add_record(cand, mode="conflict_aware")
                decisions.append(dec.model_dump())
                continue

            rec_prompt = json.dumps(
                {"candidate": cand.model_dump(), "existing_memories": similar},
                ensure_ascii=False,
                indent=2,
            )
            rec_resp = llm_client.generate(
                model=model_name,
                system_prompt=RECONCILE_PROMPT,
                messages=[{"role": "user", "content": rec_prompt}],
                tool_schemas=None,
                temperature=0.0,
            )
            tracker.record_out_of_context(
                purpose="memory_reconcile",
                prompt_tokens=rec_resp.usage.prompt_tokens or count_tokens(RECONCILE_PROMPT + rec_prompt),
                output_tokens=rec_resp.usage.candidates_tokens or count_tokens(rec_resp.text),
                thoughts_tokens=rec_resp.usage.thoughts_tokens,
                total_tokens=rec_resp.usage.total_tokens or None,
            )
            dec = self._apply_reconcile_response(cand, rec_resp.text)
            decisions.append(dec.model_dump())
        return decisions

    def _apply_reconcile_response(self, cand: MemoryCandidate, raw_text: str) -> WriteDecision:
        try:
            cleaned = self._extract_json_block(raw_text)
            data = json.loads(cleaned)
            decision = WriteDecision(**data)
        except Exception:
            return self.add_record(cand, mode="conflict_aware")

        if decision.action == "NOOP":
            self.write_log.append({"candidate": cand.model_dump(), "decision": decision.model_dump()})
            self._save()
            return decision

        if decision.action == "UPDATE" and decision.target_id:
            for existing in self.records:
                if existing.id == decision.target_id and existing.status == "active":
                    new_rec = MemoryRecord(
                        content=decision.content or cand.content,
                        type=cand.type,
                        source=cand.source,
                        topic_key=cand.topic_key or existing.topic_key,
                    )
                    existing.status = "superseded"
                    existing.superseded_by = new_rec.id
                    self.records.append(new_rec)
                    self.write_log.append({"candidate": cand.model_dump(), "decision": decision.model_dump()})
                    self._save()
                    return decision

        return self.add_record(cand, mode="conflict_aware")

    @staticmethod
    def _extract_json_block(text: str) -> str:
        stripped = text.strip()
        if "```" in stripped:
            parts = stripped.split("```")
            for p in parts:
                p = p.strip()
                if p.startswith("json"):
                    p = p[4:].strip()
                if p.startswith("{") or p.startswith("["):
                    return p
        return stripped

    @classmethod
    def _parse_candidates(cls, raw_text: str) -> list[MemoryCandidate]:
        try:
            cleaned = cls._extract_json_block(raw_text)
            arr = json.loads(cleaned)
            if isinstance(arr, list):
                return [MemoryCandidate(**item) for item in arr if isinstance(item, dict) and item.get("content")]
        except Exception:
            pass
        return []
