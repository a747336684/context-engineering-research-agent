"""Context Shaping: query-focused excerpt extraction and metadata header normalization."""

from __future__ import annotations

import json
import re
from typing import Any

from ..retrieval.store import tokenize_for_bm25

_PUBLIC_META_KEYS = ("effective_date", "doc_type", "source_status", "published_year", "authority")


def extract_query_focused_excerpts(text: str, query_text: str, max_chars: int = 1600) -> str:
    """Select highest-signal windows around query terms instead of dumping full 30KB documents."""
    if not text or len(text) <= max_chars:
        return text

    terms = [t for t in tokenize_for_bm25(query_text) if len(t) >= 3]
    if not terms:
        return text[:max_chars].rstrip() + "\n...[truncated]"

    # Score sliding chunks so multi-term evidence clusters stay intact
    window_size = 520
    stride = 260
    windows: list[tuple[int, int, int]] = []
    text_low = text.lower()
    for start in range(0, len(text), stride):
        end = min(len(text), start + window_size)
        chunk_low = text_low[start:end]
        hits = sum(1 for t in set(terms) if t in chunk_low)
        if hits > 0:
            windows.append((hits, start, end))
        if end == len(text):
            break

    if not windows:
        head = text[: max_chars - 60].rstrip()
        return head + "\n...[no exact term window; head excerpt shown]"

    # Pick top non-overlapping windows up to max_chars
    windows.sort(key=lambda w: (-w[0], w[1]))
    chosen: list[tuple[int, int]] = []
    used_chars = 0
    for _, start, end in windows:
        overlaps = any(not (end <= cs or start >= ce) for cs, ce in chosen)
        if overlaps:
            continue
        span_len = end - start
        if used_chars + span_len + 12 > max_chars and chosen:
            continue
        chosen.append((start, end))
        used_chars += span_len + 12
        if used_chars >= max_chars:
            break

    chosen.sort(key=lambda c: c[0])
    snippets = [text[s:e].strip() for s, e in chosen]
    joined = "\n...\n".join(snippets)
    if len(joined) > max_chars:
        joined = joined[: max_chars - 3].rstrip() + "..."
    return joined


def shape_tool_output(
    *,
    tool_name: str,
    tool_args: dict[str, Any],
    raw_output: dict[str, Any],
    max_chars_per_doc: int = 1600,
) -> dict[str, Any]:
    """Normalize search results with public provenance headers and query-focused excerpts."""
    if tool_name not in {"hybrid_search", "dense_search", "sparse_search"}:
        return raw_output
    results = raw_output.get("results")
    if not isinstance(results, list):
        return raw_output

    query_text = " ".join(
        str(tool_args.get(k, ""))
        for k in ("dense_query", "sparse_query", "query", "current_objective")
        if tool_args.get(k)
    )
    shaped_results: list[dict[str, Any]] = []
    for item in results:
        meta = item.get("metadata") or {}
        public_meta = {k: meta[k] for k in _PUBLIC_META_KEYS if k in meta}
        raw_content = str(item.get("content", ""))
        excerpt = extract_query_focused_excerpts(raw_content, query_text, max_chars=max_chars_per_doc)
        shaped_item = {
            "doc_id": item.get("doc_id"),
            "score": item.get("rrf_score", item.get("score")),
            "url": item.get("url", ""),
            "provenance": public_meta,
            "raw_chars": len(raw_content),
            "excerpt": excerpt,
        }
        shaped_results.append(shaped_item)

    shaped = dict(raw_output)
    shaped["results"] = shaped_results
    shaped["shaping_applied"] = True
    return shaped
