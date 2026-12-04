"""Aggregate checkpointed agent JSONL runs into experiment comparison & failure-mode tables."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from research_agent.config import AppSettings, recommended_call_interval  # noqa: E402
from research_agent.llm_client import BudgetExceededError, GeminiClient, QuotaExhaustedError  # noqa: E402

RUNS_DIR = PROJECT_ROOT / "results" / "agent_runs"
DEBUG_DIR = PROJECT_ROOT / "data" / "processed" / "debug_traces"
OUT_DIR = PROJECT_ROOT / "results" / "evaluation"

JUDGE_SYSTEM_PROMPT = """You are a strict research-evaluation judge.
Given a question, expected answer, predicted answer, and whether gold/evidence docs were retrieved:
1. Judge semantic equivalence: "correct", "partial", or "incorrect".
2. Rate evidence faithfulness from 0.0 to 1.0 (1.0 = supported by retrieved doc_ids; 0.0 = fabricated/unsupported).
Return valid JSON only: {"verdict": "correct|partial|incorrect", "faithfulness_score": 0.0}"""


def load_runs(include_dryrun: bool = False) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not RUNS_DIR.exists():
        return rows
    for path in sorted(RUNS_DIR.glob("*.jsonl")):
        if not include_dryrun and path.name.endswith("__dryrun.jsonl"):
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def run_llm_judge(
    *,
    key_slot: int,
    model_name: str,
    max_calls: int,
) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Optional semantic judge reading local gitignored debug_traces (never emits plain-text data)."""
    if not DEBUG_DIR.exists():
        return {}
    settings = AppSettings()
    target_model = model_name or settings.gemini_strong_model
    client = GeminiClient(
        settings.get_api_key(key_slot),
        min_call_interval_sec=recommended_call_interval(target_model, settings.gemini_min_call_interval_sec),
        max_calls=max_calls,
    )
    verdicts: dict[tuple[str, str, str], dict[str, Any]] = {}
    cache_path = DEBUG_DIR / "llm_judge_cache.json"
    if cache_path.exists():
        raw_cache = json.loads(cache_path.read_text(encoding="utf-8"))
        for k_str, v in raw_cache.items():
            exp_id, mdl, qid = k_str.split("||", 2)
            verdicts[(exp_id, mdl, qid)] = v

    try:
        for path in sorted(DEBUG_DIR.glob("*.jsonl")):
            if path.name.endswith("__dryrun.jsonl"):
                continue
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                item = json.loads(line)
                run = item.get("run", {})
                ev = item.get("eval", {})
                key = (run.get("experiment_id", ""), run.get("model_name", ""), run.get("query_id", ""))
                if key in verdicts:
                    continue
                # Only call LLM judge when rule-based exact/contains is False or ambiguous (saves quota!)
                if ev.get("exact_match") or ev.get("contains_match"):
                    verdicts[key] = {"verdict": "correct", "faithfulness_score": 1.0 if ev.get("gold_doc_recall", 0) > 0 else 0.7}
                    continue
                prompt = json.dumps(
                    {
                        "query": run.get("user_query", ""),
                        "expected_answer": ev.get("expected_answer", ""),
                        "predicted_answer": ev.get("predicted_answer", ""),
                        "gold_doc_recall": ev.get("gold_doc_recall", 0.0),
                        "supporting_docids": run.get("supporting_docids", []),
                    },
                    ensure_ascii=False,
                )
                resp = client.generate(
                    model=target_model,
                    system_prompt=JUDGE_SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": prompt}],
                    tool_schemas=None,
                    temperature=0.0,
                )
                cleaned = resp.text.strip().strip("`")
                if cleaned.startswith("json"):
                    cleaned = cleaned[4:].strip()
                try:
                    parsed = json.loads(cleaned)
                    verdicts[key] = {
                        "verdict": parsed.get("verdict", "incorrect"),
                        "faithfulness_score": float(parsed.get("faithfulness_score", 0.0)),
                        "judge_model": target_model,
                    }
                except Exception:
                    verdicts[key] = {"verdict": "incorrect", "faithfulness_score": 0.0, "judge_model": target_model}
    except (QuotaExhaustedError, BudgetExceededError) as exc:
        print(f"[JUDGE CHECKPOINTED] {exc}")
    finally:
        serializable = {f"{k[0]}||{k[1]}||{k[2]}": v for k, v in verdicts.items()}
        cache_path.write_text(json.dumps(serializable, ensure_ascii=False, indent=2), encoding="utf-8")

    return verdicts


def summarize_runs(
    rows: list[dict[str, Any]],
    judge_verdicts: dict[tuple[str, str, str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        grouped[(r["experiment_id"], r["model_name"])].append(r)

    summary_table: list[dict[str, Any]] = []
    failure_taxonomy: dict[str, dict[str, int]] = {}
    sanitized_judge: dict[str, dict[str, Any]] = {}

    for (exp_id, model_name), items in sorted(grouped.items()):
        n = len(items)
        correct = sum(1 for i in items if i.get("failure_mode") == "correct")
        mean_f1 = sum(float(i.get("f1", 0.0)) for i in items) / n
        mean_gold_rec = sum(float(i.get("gold_doc_recall", 0.0)) for i in items) / n
        mean_cit_prec = sum(float(i.get("citation_precision", 0.0)) for i in items) / n
        hallucinations = sum(1 for i in items if i.get("hallucination_flag"))
        wrong_tools = sum(int(i.get("wrong_tool_count", 0)) for i in items)

        ts_list = [i.get("token_summary") or {} for i in items]
        mean_api_tok = sum(int(t.get("api_all_calls_total_tokens", 0)) for t in ts_list) / n
        mean_est_tok = sum(int(t.get("all_calls_estimated_total", 0)) for t in ts_list) / n
        mean_tool_out_pct = sum(float(t.get("tool_output_share_pct", 0.0)) for t in ts_list) / n
        mean_tool_def_pct = sum(float(t.get("tool_def_share_pct", 0.0)) for t in ts_list) / n
        mean_ooc = sum(int(t.get("out_of_context_overhead", 0)) for t in ts_list) / n
        mean_latency = sum(float(i.get("latency_sec", 0.0)) for i in items) / n
        dups = sum(int(t.get("duplicate_retrieval_events", 0)) for t in ts_list)

        # Average Context Window category tokens for stacked bar chart
        cw_keys = (
            "system_messages",
            "tool_definition",
            "user_messages",
            "tool_input",
            "tool_output",
            "scratchpad_context",
            "memory_context",
            "agent_response",
        )
        mean_cw = {
            k: round(sum(int((t.get("context_window_categories") or {}).get(k, 0)) for t in ts_list) / n, 1)
            for k in cw_keys
        }

        group_b = [i for i in items if i.get("group") == "B"]
        group_b_acc = (sum(1 for i in group_b if i.get("failure_mode") == "correct") / len(group_b)) if group_b else None

        judge_acc = None
        mean_faithfulness = None
        if judge_verdicts:
            j_hits = [judge_verdicts[(exp_id, model_name, i["query_id"])] for i in items if (exp_id, model_name, i["query_id"]) in judge_verdicts]
            if len(j_hits) == len(items):
                judge_acc = round(sum(1 for j in j_hits if j["verdict"] == "correct") / len(j_hits), 4)
                mean_faithfulness = round(sum(float(j["faithfulness_score"]) for j in j_hits) / len(j_hits), 4)
            if j_hits:
                for i in items:
                    k = (exp_id, model_name, i["query_id"])
                    if k in judge_verdicts:
                        sanitized_judge[f"{exp_id}__{model_name}__{i['query_id']}"] = judge_verdicts[k]

        fm_counts = Counter(i.get("failure_mode", "unknown") for i in items)
        failure_taxonomy[f"{exp_id}__{model_name}"] = dict(fm_counts)

        summary_table.append(
            {
                "experiment_id": exp_id,
                "model_name": model_name,
                "num_runs": n,
                "accuracy": round(correct / n, 4),
                "judge_accuracy": judge_acc,
                "mean_faithfulness": mean_faithfulness,
                "group_b_stress_accuracy": round(group_b_acc, 4) if group_b_acc is not None else None,
                "mean_f1": round(mean_f1, 4),
                "mean_gold_recall": round(mean_gold_rec, 4),
                "mean_citation_precision": round(mean_cit_prec, 4),
                "hallucination_rate": round(hallucinations / n, 4),
                "wrong_tool_calls": wrong_tools,
                "duplicate_retrievals": dups,
                "mean_api_tokens": round(mean_api_tok, 1),
                "mean_est_tokens": round(mean_est_tok, 1),
                "mean_tool_output_pct": round(mean_tool_out_pct, 2),
                "mean_tool_def_pct": round(mean_tool_def_pct, 2),
                "mean_out_of_context_tokens": round(mean_ooc, 1),
                "mean_latency_sec": round(mean_latency, 2),
                "mean_context_categories": mean_cw,
            }
        )

    return {
        "summary_table": summary_table,
        "failure_taxonomy": failure_taxonomy,
        "llm_judge_models": sorted({str(v.get("judge_model", "")) for v in sanitized_judge.values() if v.get("judge_model")}),
        "llm_judge_verdicts": sanitized_judge,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate and aggregate agent experiment JSONL outputs.")
    parser.add_argument("--include-dryrun", action="store_true")
    parser.add_argument("--llm-judge", action="store_true", help="Run optional LLM semantic judge on non-exact predictions.")
    parser.add_argument("--key-slot", type=int, default=1, choices=[1, 2, 3, 4])
    parser.add_argument("--judge-model", default="", help="Model for --llm-judge (defaults to GEMINI_STRONG_MODEL).")
    parser.add_argument("--max-calls", type=int, default=18)
    args = parser.parse_args()

    rows = load_runs(include_dryrun=args.include_dryrun)
    if not rows:
        print("No experiment runs found in results/agent_runs/.")
        return

    judge_verdicts: dict[tuple[str, str, str], dict[str, Any]] | None = None
    if args.llm_judge:
        judge_verdicts = run_llm_judge(key_slot=args.key_slot, model_name=args.judge_model, max_calls=args.max_calls)
    else:
        cache_path = DEBUG_DIR / "llm_judge_cache.json"
        if cache_path.exists():
            raw_cache = json.loads(cache_path.read_text(encoding="utf-8"))
            judge_verdicts = {}
            for k_str, v in raw_cache.items():
                exp_id, mdl, qid = k_str.split("||", 2)
                judge_verdicts[(exp_id, mdl, qid)] = v

    report = summarize_runs(rows, judge_verdicts=judge_verdicts)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    table = report["summary_table"]
    if table:
        flat_fields = [k for k in table[0].keys() if k != "mean_context_categories"]
        with (OUT_DIR / "summary.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=flat_fields)
            writer.writeheader()
            for row in table:
                writer.writerow({k: row[k] for k in flat_fields})

    print("=== Agent Experiment Evaluation Summary ===")
    for r in table:
        print(
            f"{r['experiment_id']:20s} | {r['model_name']:21s} | n={r['num_runs']:2d} | acc={r['accuracy']:.3f} | "
            f"gold_rec={r['mean_gold_recall']:.3f} | api_tok={r['mean_api_tokens']:7.1f} | "
            f"tool_out%={r['mean_tool_output_pct']:5.1f} | wrong_tools={r['wrong_tool_calls']}"
        )


if __name__ == "__main__":
    main()
