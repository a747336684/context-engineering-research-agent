"""Resumable, budgeted experiment runner for E0-E5 and Flash cross-model Pareto comparison."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from research_agent.agent import AgentRunResult, ResearchAgent  # noqa: E402
from research_agent.config import (  # noqa: E402
    PRESET_EXPERIMENTS,
    AppSettings,
    ExperimentConfig,
    recommended_call_interval,
)
from research_agent.evaluator import EvalRecord, evaluate_run  # noqa: E402
from research_agent.llm_client import (  # noqa: E402
    BudgetExceededError,
    GeminiClient,
    LLMResponse,
    LLMUsage,
    MockLLMClient,
    QuotaExhaustedError,
    ToolCallRequest,
)
from research_agent.memory.store import MemoryCandidate, MemoryStore  # noqa: E402
from research_agent.retrieval.hybrid_search import HybridSearchEngine  # noqa: E402
from research_agent.retrieval.store import LocalCorpusStore  # noqa: E402

TASKS_PATH = PROJECT_ROOT / "data" / "processed" / "benchmark_tasks.json"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
RESULTS_DIR = PROJECT_ROOT / "results" / "agent_runs"
DEBUG_TRACES_DIR = PROJECT_ROOT / "data" / "processed" / "debug_traces"


def _make_dry_run_client(tasks_by_qid: dict[str, dict[str, Any]], config: ExperimentConfig) -> MockLLMClient:
    """Zero-cost deterministic mock simulating multi-step tool calls for pipeline verification."""

    def _handler(system_prompt: str, messages: list[dict[str, Any]], tool_schemas: list[dict[str, Any]] | None) -> LLMResponse:
        content0 = messages[0].get("content", "")
        if "Answer Finalizer" in system_prompt:
            # Extract expected answer if recognizable or return generic finalizer JSON
            return LLMResponse(
                text=json.dumps({"final_answer": "Mock Verified Answer", "supporting_docids": ["doc_mock_1"], "confidence": "high"}),
                usage=LLMUsage(prompt_tokens=120, candidates_tokens=30, total_tokens=150),
            )
        if "compacting an ongoing" in system_prompt.lower():
            return LLMResponse(
                text=json.dumps({"established_facts": ["Fact A [doc_mock_1]"], "candidate_answers": ["Mock Verified Answer"], "dead_ends": [], "remains_to_be_checked": []}),
                usage=LLMUsage(prompt_tokens=200, candidates_tokens=60, total_tokens=260),
            )
        if "Extract reusable" in system_prompt:
            return LLMResponse(text="[]", usage=LLMUsage(prompt_tokens=80, candidates_tokens=10, total_tokens=90))

        tool_turns = sum(1 for m in messages if m.get("role") == "tool")
        tool_names = {t["name"] for t in (tool_schemas or [])}
        if tool_turns == 0 and config.use_tool_registry and "discover_tools" in tool_names:
            return LLMResponse(
                text="Discovering relevant verification tools.",
                tool_calls=[ToolCallRequest(id="c1", name="discover_tools", arguments={"task_query": "hybrid search and citation verification", "top_k": 4})],
                usage=LLMUsage(prompt_tokens=250, candidates_tokens=35, total_tokens=285),
            )
        if tool_turns <= 1 and "hybrid_search" in tool_names:
            return LLMResponse(
                text="Searching corpus.",
                tool_calls=[ToolCallRequest(id="c2", name="hybrid_search", arguments={"dense_query": content0[:120], "sparse_query": content0[:60], "n_results": config.n_results, "current_objective": "Locate primary evidence"})],
                usage=LLMUsage(prompt_tokens=350, candidates_tokens=45, total_tokens=395),
            )
        return LLMResponse(
            text="Based on retrieved evidence, the answer is Mock Verified Answer.",
            usage=LLMUsage(prompt_tokens=450, candidates_tokens=40, total_tokens=490),
        )

    return MockLLMClient(_handler)


def _sanitize_for_public_results(run_res: AgentRunResult, eval_rec: EvalRecord) -> dict[str, Any]:
    """Strip plain-text BrowseComp-Plus query/ground-truth text to honor canary rules."""
    return {
        "query_id": run_res.query_id,
        "group": eval_rec.group,
        "experiment_id": run_res.experiment_id,
        "model_name": run_res.model_name,
        "exact_match": eval_rec.exact_match,
        "contains_match": eval_rec.contains_match,
        "f1": eval_rec.f1,
        "gold_doc_recall": eval_rec.gold_doc_recall,
        "evidence_doc_recall": eval_rec.evidence_doc_recall,
        "citation_precision": eval_rec.citation_precision,
        "hallucination_flag": eval_rec.hallucination_flag,
        "wrong_tool_count": eval_rec.wrong_tool_count,
        "wrong_tool_calls": run_res.wrong_tool_calls,
        "failure_mode": eval_rec.failure_mode,
        "iterations_used": run_res.iterations_used,
        "hit_max_iterations": run_res.hit_max_iterations,
        "latency_sec": run_res.latency_sec,
        "llm_calls_count": run_res.llm_calls_count,
        "shaping_chars_before": run_res.shaping_chars_before,
        "shaping_chars_after": run_res.shaping_chars_after,
        "dedup_events": run_res.dedup_events,
        "pruned_messages_count": run_res.pruned_messages_count,
        "compaction_count": run_res.compaction_count,
        "memory_injected_count": run_res.memory_injected_count,
        "memory_write_decisions_count": len(run_res.memory_write_decisions),
        "retrieved_docids": run_res.retrieved_docids,
        "supporting_docids": run_res.supporting_docids,
        "token_summary": run_res.token_summary,
        "tool_names_called": [t["tool"] for t in run_res.tool_calls_trace],
    }


def _load_completed_keys(path: Path) -> set[tuple[str, str, str]]:
    done: set[tuple[str, str, str]] = set()
    if not path.exists():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        done.add((rec["experiment_id"], rec["model_name"], rec["query_id"]))
    return done


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def run_ab_experiment(
    *,
    config: ExperimentConfig,
    queries: list[dict[str, Any]],
    store: LocalCorpusStore,
    engine: HybridSearchEngine,
    llm_client: Any,
    out_jsonl: Path,
    debug_jsonl: Path,
    resume: bool,
) -> None:
    completed = _load_completed_keys(out_jsonl) if resume else set()
    agent = ResearchAgent(config=config, store=store, search_engine=engine, llm_client=llm_client)

    for q_item in queries:
        qid = q_item["query_id"]
        key = (config.experiment_id, config.model_name, qid)
        if key in completed:
            print(f"[SKIP] {key} already checkpointed.")
            continue

        print(f"[RUN] exp={config.experiment_id} model={config.model_name} group={q_item['group']} qid={qid}")
        run_res = agent.run(q_item["query"], query_id=qid)
        eval_rec = evaluate_run(
            result=run_res,
            expected_answer=q_item["answer"],
            gold_docids=q_item["gold_docids"],
            evidence_docids=q_item["evidence_docids"],
            group=q_item["group"],
            stress_type=q_item.get("stress_mode", ""),
            distractor_docids=q_item.get("distractor_docids", []),
            stale_expected_trap=q_item.get("stale_expected_trap", ""),
            store=store,
        )
        _append_jsonl(out_jsonl, _sanitize_for_public_results(run_res, eval_rec))
        _append_jsonl(debug_jsonl, {"run": run_res.model_dump(), "eval": eval_rec.model_dump()})
        print(
            f"  -> mode={eval_rec.failure_mode} | f1={eval_rec.f1:.2f} | gold_rec={eval_rec.gold_doc_recall:.2f} | "
            f"api_tokens={eval_rec.api_all_calls_tokens} | est_tokens={eval_rec.total_tokens_est}"
        )


def run_group_c_memory_experiment(
    *,
    config: ExperimentConfig,
    pairs: list[dict[str, Any]],
    store: LocalCorpusStore,
    engine: HybridSearchEngine,
    llm_client: Any,
    out_jsonl: Path,
    debug_jsonl: Path,
    resume: bool,
) -> None:
    completed = _load_completed_keys(out_jsonl) if resume else set()

    for pair in pairs:
        pid = pair["pair_id"]
        qid_s2 = f"{pid}_session2"
        key = (config.experiment_id, config.model_name, qid_s2)
        if key in completed:
            print(f"[SKIP] {key} already checkpointed.")
            continue

        mem_store = MemoryStore(storage_path=None)
        agent = ResearchAgent(config=config, store=store, search_engine=engine, llm_client=llm_client, memory_store=mem_store)

        print(f"[RUN-C] exp={config.experiment_id} pair={pid} ({pair['pair_type']})")
        if pair["pair_type"] == "positive_transfer":
            if config.memory_mode != "none":
                mem_store.add_record(
                    MemoryCandidate(
                        content=pair["session_1_user_memory"],
                        type="rule" if "preference" in pair["session_1_user_memory"].lower() or "rule" in pair["session_1_user_memory"].lower() else "fact",
                        source="user_direct",
                        topic_key=pair["topic_key"],
                    ),
                    mode="naive" if config.memory_mode == "read_write_naive" else "conflict_aware",
                )
            res_s2 = agent.run(pair["session_2_query"], query_id=qid_s2)
        else:
            # Conflict override pair: Seed Session 1 initial memory, then Session 2 update
            if config.memory_mode != "none":
                init_m = pair["session_1_initial_memory"]
                upd_m = pair["session_2_update_memory"]
                write_mode = "naive" if config.memory_mode == "read_write_naive" else "conflict_aware"
                mem_store.add_record(MemoryCandidate(**init_m), mode=write_mode)  # type: ignore[arg-type]
                if config.memory_mode in {"read_write_naive", "read_write_conflict_aware"}:
                    mem_store.add_record(MemoryCandidate(**upd_m), mode=write_mode)  # type: ignore[arg-type]
            res_s2 = agent.run(pair["session_2_query"], query_id=qid_s2)

        eval_rec = evaluate_run(
            result=res_s2,
            expected_answer=pair["session_2_answer"],
            gold_docids=pair["session_2_gold_docids"],
            evidence_docids=pair["session_2_gold_docids"],
            group="C",
            stale_expected_trap=pair.get("stale_trap", ""),
            store=store,
        )
        public_row = _sanitize_for_public_results(res_s2, eval_rec)
        public_row["pair_type"] = pair["pair_type"]
        public_row["active_memory_count"] = len(mem_store.active_records())
        public_row["superseded_memory_count"] = sum(1 for r in mem_store.records if r.status == "superseded")
        _append_jsonl(out_jsonl, public_row)
        _append_jsonl(debug_jsonl, {"run": res_s2.model_dump(), "eval": eval_rec.model_dump(), "memory_write_log": mem_store.write_log})
        print(
            f"  -> mode={eval_rec.failure_mode} | active_mem={public_row['active_memory_count']} | "
            f"superseded={public_row['superseded_memory_count']} | api_tokens={eval_rec.api_all_calls_tokens}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run budgeted, resumable Context Engineering Research Agent experiments.")
    parser.add_argument("--experiment", default="E0_baseline", help="Preset experiment ID or 'all_ab' / 'all_c'.")
    parser.add_argument("--group", default="AB", choices=["A", "B", "AB", "C"])
    parser.add_argument("--model", default="", help="Override model name (e.g. gemini-3.5-flash-lite or gemini-3.8-flash).")
    parser.add_argument("--key-slot", type=int, default=1, choices=[1, 2, 3, 4], help="Which GEMINI_API_KEY slot (1-4) in .env to use.")
    parser.add_argument("--max-iterations", type=int, default=0, help="Override max_iterations per query (0 = preset default).")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of queries (0 = all).")
    parser.add_argument("--query-ids", default="", help="Comma-separated subset of query_ids.")
    parser.add_argument("--max-calls", type=int, default=120, help="Hard cap on total LLM API calls for this invocation.")
    parser.add_argument("--resume", action="store_true", help="Skip already checkpointed runs in output JSONL.")
    parser.add_argument("--dry-run", action="store_true", help="Use MockLLMClient (0 real API calls).")
    args = parser.parse_args()

    tasks = json.loads(TASKS_PATH.read_text(encoding="utf-8"))
    store = LocalCorpusStore(chroma_dir=CHROMA_DIR, collection_name="browsecomp_slice")
    engine = HybridSearchEngine(store, rrf_k=60)

    if args.experiment == "all_ab":
        exp_names = [
            "E0_baseline",
            "E1_retrieval_decomp",
            "E2_tool_registry",
            "E3_shaping_pruning",
            "E4a_compaction",
            "E4b_scratchpad",
            "E4_full",
        ]
    elif args.experiment == "search_e2e":
        exp_names = ["E3_dense_only", "E3_sparse_only"]
    elif args.experiment == "all_c":
        exp_names = ["E5_no_memory", "E5_read_only", "E5_read_write_naive", "E5_read_write"]
    else:
        if args.experiment not in PRESET_EXPERIMENTS:
            raise ValueError(f"Unknown experiment '{args.experiment}'. Choices: {list(PRESET_EXPERIMENTS.keys())}")
        exp_names = [args.experiment]

    settings = AppSettings()
    target_model = args.model or settings.gemini_primary_model
    if args.dry_run:
        tasks_map = {q["query_id"]: q for q in (tasks["group_a"] + tasks["group_b"])}
        llm_client: Any = _make_dry_run_client(tasks_map, PRESET_EXPERIMENTS[exp_names[0]])
    else:
        api_key = settings.get_api_key(args.key_slot)
        pacing = recommended_call_interval(target_model, settings.gemini_min_call_interval_sec)
        print(f"Using key slot {args.key_slot} | model={target_model} | min_interval={pacing:.1f}s | max_calls={args.max_calls}")
        llm_client = GeminiClient(
            api_key,
            min_call_interval_sec=pacing,
            max_calls=args.max_calls,
        )

    try:
        for exp_name in exp_names:
            cfg = PRESET_EXPERIMENTS[exp_name].model_copy(deep=True)
            if args.model:
                cfg.model_name = args.model
            elif not args.dry_run:
                cfg.model_name = settings.gemini_primary_model
            if args.max_iterations > 0:
                cfg.max_iterations = args.max_iterations

            tag = f"{cfg.experiment_id}__{cfg.model_name}" + ("__dryrun" if args.dry_run else "")
            out_jsonl = RESULTS_DIR / f"{tag}.jsonl"
            debug_jsonl = DEBUG_TRACES_DIR / f"{tag}.jsonl"

            if not args.resume:
                if out_jsonl.exists():
                    out_jsonl.unlink()
                if debug_jsonl.exists():
                    debug_jsonl.unlink()

            if args.group == "C" or exp_name.startswith("E5_"):
                pairs = list(tasks["group_c"])
                if args.limit > 0:
                    pairs = pairs[: args.limit]
                run_group_c_memory_experiment(
                    config=cfg,
                    pairs=pairs,
                    store=store,
                    engine=engine,
                    llm_client=llm_client,
                    out_jsonl=out_jsonl,
                    debug_jsonl=debug_jsonl,
                    resume=args.resume,
                )
            else:
                queries: list[dict[str, Any]] = []
                if args.group in {"A", "AB"}:
                    queries.extend(tasks["group_a"])
                if args.group in {"B", "AB"}:
                    queries.extend(tasks["group_b"])
                if args.query_ids:
                    wanted = {q.strip() for q in args.query_ids.split(",") if q.strip()}
                    queries = [q for q in queries if q["query_id"] in wanted]
                if args.limit > 0:
                    queries = queries[: args.limit]
                run_ab_experiment(
                    config=cfg,
                    queries=queries,
                    store=store,
                    engine=engine,
                    llm_client=llm_client,
                    out_jsonl=out_jsonl,
                    debug_jsonl=debug_jsonl,
                    resume=args.resume,
                )
    except (QuotaExhaustedError, BudgetExceededError) as stop_exc:
        print(f"\n[CHECKPOINTED STOP] {stop_exc}")
        print(f"Total API calls made this run: {llm_client.calls_made}. Re-run with --resume to continue.")
        sys.exit(2)


if __name__ == "__main__":
    main()
