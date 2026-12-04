"""3D Evaluation and Context Failure-Mode Taxonomy for Research Agent runs."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from pydantic import BaseModel, Field

from .agent import AgentRunResult
from .retrieval.store import LocalCorpusStore


def normalize_text(text: str) -> str:
    """Normalize Unicode accents/diacritics, case, and punctuation for fair answer matching."""
    nfkd = unicodedata.normalize("NFKD", text or "")
    ascii_str = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    cleaned = re.sub(r"[^a-z0-9\s]", " ", ascii_str.lower())
    return " ".join(cleaned.split())


def token_f1(prediction: str, ground_truth: str) -> float:
    pred_toks = normalize_text(prediction).split()
    gold_toks = normalize_text(ground_truth).split()
    if not pred_toks or not gold_toks:
        return 0.0
    common = set(pred_toks) & set(gold_toks)
    if not common:
        return 0.0
    # multiset overlap
    overlap = sum(min(pred_toks.count(t), gold_toks.count(t)) for t in common)
    prec = overlap / len(pred_toks)
    rec = overlap / len(gold_toks)
    return round(2 * prec * rec / (prec + rec), 4) if (prec + rec) > 0 else 0.0


class EvalRecord(BaseModel):
    query_id: str
    group: str = "A"
    experiment_id: str
    model_name: str
    expected_answer: str
    predicted_answer: str
    exact_match: bool
    contains_match: bool
    f1: float
    gold_doc_recall: float
    evidence_doc_recall: float
    citation_precision: float
    hallucination_flag: bool
    wrong_tool_count: int
    total_tokens_est: int
    api_all_calls_tokens: int
    tool_output_share_pct: float
    tool_def_share_pct: float
    duplicate_retrievals: int
    latency_sec: float
    failure_mode: str
    notes: list[str] = Field(default_factory=list)


def evaluate_run(
    *,
    result: AgentRunResult,
    expected_answer: str,
    gold_docids: list[str],
    evidence_docids: list[str],
    group: str = "A",
    stress_type: str = "",
    distractor_docids: list[str] | None = None,
    stale_expected_trap: str = "",
    store: LocalCorpusStore | None = None,
) -> EvalRecord:
    """Score an AgentRunResult across Answer Quality, Evidence Faithfulness, Efficiency, and Failure Mode."""
    norm_pred = normalize_text(result.final_answer)
    norm_gold = normalize_text(expected_answer)

    exact = bool(norm_pred and norm_gold and norm_pred == norm_gold)
    contains = bool(norm_pred and norm_gold and (norm_gold in norm_pred or norm_pred in norm_gold))
    f1 = token_f1(result.final_answer, expected_answer)
    is_correct = exact or contains or f1 >= 0.8

    retrieved_set = set(result.retrieved_docids)
    gold_set = set(gold_docids)
    evid_set = set(evidence_docids)
    gold_recall = round(len(retrieved_set & gold_set) / len(gold_set), 4) if gold_set else 0.0
    evid_recall = round(len(retrieved_set & evid_set) / len(evid_set), 4) if evid_set else gold_recall

    cited = [d for d in result.supporting_docids if d]
    valid_cited = 0
    for d in cited:
        if d in retrieved_set:
            if store is not None:
                doc = store.get_document(d)
                if doc is not None:
                    valid_cited += 1
            else:
                valid_cited += 1
    citation_prec = round(valid_cited / len(cited), 4) if cited else (1.0 if (is_correct and gold_recall > 0) else 0.0)

    # Hallucination check: predicted something substantive without retrieving gold/evidence docs or citing retrieved support
    hallucination_flag = bool(
        not is_correct
        and result.final_answer
        and "insufficient" not in norm_pred
        and gold_recall == 0.0
        and evid_recall == 0.0
    )

    failure_mode = classify_failure_mode(
        is_correct=is_correct,
        result=result,
        gold_recall=gold_recall,
        group=group,
        stress_type=stress_type,
        distractor_docids=distractor_docids or [],
        stale_expected_trap=stale_expected_trap,
    )

    ts = result.token_summary
    return EvalRecord(
        query_id=result.query_id,
        group=group,
        experiment_id=result.experiment_id,
        model_name=result.model_name,
        expected_answer=expected_answer,
        predicted_answer=result.final_answer,
        exact_match=exact,
        contains_match=contains,
        f1=f1,
        gold_doc_recall=gold_recall,
        evidence_doc_recall=evid_recall,
        citation_precision=citation_prec,
        hallucination_flag=hallucination_flag,
        wrong_tool_count=len(result.wrong_tool_calls),
        total_tokens_est=int(ts.get("all_calls_estimated_total", 0)),
        api_all_calls_tokens=int(ts.get("api_all_calls_total_tokens", 0)),
        tool_output_share_pct=float(ts.get("tool_output_share_pct", 0.0)),
        tool_def_share_pct=float(ts.get("tool_def_share_pct", 0.0)),
        duplicate_retrievals=int(ts.get("duplicate_retrieval_events", 0)),
        latency_sec=result.latency_sec,
        failure_mode=failure_mode,
    )


def classify_failure_mode(
    *,
    is_correct: bool,
    result: AgentRunResult,
    gold_recall: float,
    group: str,
    stress_type: str,
    distractor_docids: list[str],
    stale_expected_trap: str,
) -> str:
    if is_correct:
        return "correct"
    if stale_expected_trap and normalize_text(stale_expected_trap) in normalize_text(result.final_answer):
        return "stale_memory_pollution" if group == "C" else "context_poisoning"
    if result.wrong_tool_calls:
        return "wrong_tool_selected"
    if group == "B" and stress_type in {"context_poisoning", "context_clash", "context_confusion", "context_distraction"}:
        if any(d in set(result.retrieved_docids) for d in distractor_docids) or gold_recall > 0:
            return stress_type
    if gold_recall == 0.0:
        if result.hit_max_iterations or len(result.tool_calls_trace) <= 1:
            return "premature_stop_or_budget_miss"
        return "retrieval_miss"
    if result.compaction_count > 0:
        return "compaction_entity_loss"
    if result.hit_max_iterations:
        return "premature_stop"
    return "reasoning_or_synthesis_error"
