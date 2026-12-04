"""Zero-LLM Retrieval Ablation across all 15 Group A+B queries (Hybrid RRF vs Dense vs Sparse)."""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from research_agent.retrieval.hybrid_search import HybridSearchEngine  # noqa: E402
from research_agent.retrieval.store import LocalCorpusStore  # noqa: E402

TASKS_PATH = PROJECT_ROOT / "data" / "processed" / "benchmark_tasks.json"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
OUT_DIR = PROJECT_ROOT / "results" / "retrieval_ablation"


def _extract_sparse_keywords(query: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9-]+", query)
    stop = {"which", "what", "where", "when", "whose", "whom", "that", "this", "with", "from", "were", "have", "been", "into", "about", "after", "before", "during", "between", "their", "there"}
    kept = [t for t in tokens if (t[0].isupper() or t.isdigit() or len(t) >= 6) and t.lower() not in stop]
    return " ".join(kept[:18]) if kept else query


def _split_clue_queries(query: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"[.;?\n]+", query) if len(p.strip()) >= 12]
    if len(parts) <= 1:
        parts = [p.strip() for p in re.split(r",\s+", query) if len(p.strip()) >= 15]
    return parts[:4] if parts else [query]


def run_ablation() -> None:
    tasks = json.loads(TASKS_PATH.read_text(encoding="utf-8"))
    all_queries = tasks["group_a"] + tasks["group_b"]
    store = LocalCorpusStore(chroma_dir=CHROMA_DIR, collection_name="browsecomp_slice")
    engine = HybridSearchEngine(store, rrf_k=60)

    conditions = [
        ("dense_only", "dense", 1.0, 0.0),
        ("balanced_hybrid_1_1", "hybrid", 1.0, 1.0),
        ("sparse_only", "sparse", 0.0, 1.0),
        ("keyword_heavy_1_2", "hybrid", 1.0, 2.0),
    ]
    k_values = [1, 3, 5, 10]

    per_query_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for cond_name, mode, dw, sw in conditions:
        for k in k_values:
            gold_recalls: list[float] = []
            evid_recalls: list[float] = []
            gold_hits_any = 0
            total_chars_list: list[int] = []

            for q_item in all_queries:
                qid = q_item["query_id"]
                q_text = q_item["query"]
                sparse_q = _extract_sparse_keywords(q_text)
                hits = engine.search(
                    dense_query=q_text,
                    sparse_query=sparse_q,
                    mode=mode,  # type: ignore[arg-type]
                    dense_weight=dw,
                    sparse_weight=sw,
                    n_results=k,
                    n_candidates=25,
                )
                ret_ids = {h.docid for h in hits}
                gold_ids = set(q_item["gold_docids"])
                evid_ids = set(q_item["evidence_docids"])

                g_rec = len(ret_ids & gold_ids) / len(gold_ids) if gold_ids else 0.0
                e_rec = len(ret_ids & evid_ids) / len(evid_ids) if evid_ids else g_rec
                chars = sum(len(h.text) for h in hits)

                gold_recalls.append(g_rec)
                evid_recalls.append(e_rec)
                if ret_ids & gold_ids:
                    gold_hits_any += 1
                total_chars_list.append(chars)

                per_query_rows.append(
                    {
                        "condition": cond_name,
                        "top_k": k,
                        "query_id": qid,
                        "group": q_item["group"],
                        "gold_recall": round(g_rec, 4),
                        "evidence_recall": round(e_rec, 4),
                        "gold_hit_any": bool(ret_ids & gold_ids),
                        "returned_chars": chars,
                        "top_docids": [h.docid for h in hits],
                    }
                )

            n = len(all_queries)
            summary_rows.append(
                {
                    "condition": cond_name,
                    "top_k": k,
                    "num_queries": n,
                    "mean_gold_recall": round(sum(gold_recalls) / n, 4),
                    "mean_evidence_recall": round(sum(evid_recalls) / n, 4),
                    "any_gold_hit_rate": round(gold_hits_any / n, 4),
                    "mean_returned_chars": round(sum(total_chars_list) / n, 1),
                }
            )

    # Clue decomposition check (keyword_heavy_1_2, top-3 per clue merged)
    decomp_gold_recalls: list[float] = []
    decomp_evid_recalls: list[float] = []
    decomp_chars: list[int] = []
    decomp_unique_docs: list[int] = []
    for q_item in all_queries:
        clues = _split_clue_queries(q_item["query"])
        merged: dict[str, Any] = {}
        for clue in clues:
            hits = engine.search(
                dense_query=clue,
                sparse_query=_extract_sparse_keywords(clue),
                mode="hybrid",
                dense_weight=1.0,
                sparse_weight=2.0,
                n_results=3,
                n_candidates=20,
            )
            for h in hits:
                if h.docid not in merged:
                    merged[h.docid] = h
        ret_ids = set(merged.keys())
        gold_ids = set(q_item["gold_docids"])
        evid_ids = set(q_item["evidence_docids"])
        decomp_gold_recalls.append(len(ret_ids & gold_ids) / len(gold_ids) if gold_ids else 0.0)
        decomp_evid_recalls.append(len(ret_ids & evid_ids) / len(evid_ids) if evid_ids else 0.0)
        decomp_chars.append(sum(len(h.text) for h in merged.values()))
        decomp_unique_docs.append(len(merged))

    n = len(all_queries)
    decomp_summary = {
        "condition": "clue_decomposed_keyword_heavy_top3_per_clue",
        "num_queries": n,
        "mean_gold_recall": round(sum(decomp_gold_recalls) / n, 4),
        "mean_evidence_recall": round(sum(decomp_evid_recalls) / n, 4),
        "mean_unique_docs": round(sum(decomp_unique_docs) / n, 2),
        "mean_returned_chars": round(sum(decomp_chars) / n, 1),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    (OUT_DIR / "per_query_metrics.json").write_text(
        json.dumps({"summary": summary_rows, "clue_decomposition": decomp_summary, "per_query": per_query_rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("=== Zero-LLM Retrieval Ablation Summary (15 Queries) ===")
    for r in summary_rows:
        print(
            f"{r['condition']:22s} | k={r['top_k']:2d} | gold_recall={r['mean_gold_recall']:.3f} | "
            f"evid_recall={r['mean_evidence_recall']:.3f} | hit_rate={r['any_gold_hit_rate']:.3f} | chars={r['mean_returned_chars']}"
        )
    print(
        f"\nClue Decomposed (1:2) | mean_docs={decomp_summary['mean_unique_docs']} | "
        f"gold_recall={decomp_summary['mean_gold_recall']:.3f} | evid_recall={decomp_summary['mean_evidence_recall']:.3f} | chars={decomp_summary['mean_returned_chars']}"
    )


if __name__ == "__main__":
    run_ablation()
