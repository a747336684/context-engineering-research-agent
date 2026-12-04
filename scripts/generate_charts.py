"""Generate publication-ready matplotlib charts from retrieval and agent evaluations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RETRIEVAL_JSON = PROJECT_ROOT / "results" / "retrieval_ablation" / "per_query_metrics.json"
EVAL_JSON = PROJECT_ROOT / "results" / "evaluation" / "summary.json"
CHARTS_DIR = PROJECT_ROOT / "results" / "charts"


def plot_retrieval_ablation() -> None:
    if not RETRIEVAL_JSON.exists():
        return
    data = json.loads(RETRIEVAL_JSON.read_text(encoding="utf-8"))
    rows = data.get("summary", [])
    if not rows:
        return

    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for cond in ["dense_only", "balanced_hybrid_1_1", "sparse_only", "keyword_heavy_1_2"]:
        sub = sorted([r for r in rows if r["condition"] == cond], key=lambda x: x["top_k"])
        ks = [r["top_k"] for r in sub]
        ax1.plot(ks, [r["mean_gold_recall"] for r in sub], marker="o", label=cond)
        ax2.plot(ks, [r["mean_returned_chars"] / 1000.0 for r in sub], marker="s", label=cond)

    ax1.set_title("Zero-LLM Retrieval Ablation: Gold Doc Recall@k")
    ax1.set_xlabel("top_k")
    ax1.set_ylabel("Mean Gold Recall")
    ax1.set_ylim(0, 1.05)
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.set_title("Context Volume Proxy: Mean Returned Chars (k)")
    ax2.set_xlabel("top_k")
    ax2.set_ylabel("Returned Characters (Thousands)")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "retrieval_ablation_recall_vs_volume.png", dpi=160)
    plt.close(fig)


def plot_agent_charts() -> None:
    if not EVAL_JSON.exists():
        return
    report = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
    table: list[dict[str, Any]] = report.get("summary_table", [])
    if not table:
        return

    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    ab_order = ["E0_baseline", "E1_retrieval_decomp", "E2_tool_registry", "E3_shaping_pruning", "E4a_compaction", "E4b_scratchpad", "E4_full", "E4_tuned"]
    ab_rows = [r for exp in ab_order for r in table if r["experiment_id"] == exp and "lite" in r["model_name"]]

    # 1. Stacked Token Breakdown (E0 vs Optimized)
    bd_order = ["E0_baseline", "E2_tool_registry", "E3_shaping_pruning", "E4a_compaction", "E4b_scratchpad", "E4_full", "E4_tuned"]
    bd_rows = [r for exp in bd_order for r in ab_rows if r["experiment_id"] == exp]
    if bd_rows:
        fig, ax = plt.subplots(figsize=(10, 5.0))
        labels = [r["experiment_id"].replace("_", "\n") for r in bd_rows]
        xs = list(range(len(bd_rows)))

        def _series(getter: Any) -> list[float]:
            return [float(getter(r)) for r in bd_rows]

        sys_v = _series(lambda r: (r.get("mean_context_categories") or {}).get("system_messages", 0))
        tdef_v = _series(lambda r: (r.get("mean_context_categories") or {}).get("tool_definition", 0))
        tout_v = _series(lambda r: (r.get("mean_context_categories") or {}).get("tool_output", 0))
        ctx_v = _series(
            lambda r: (r.get("mean_context_categories") or {}).get("scratchpad_context", 0)
            + (r.get("mean_context_categories") or {}).get("memory_context", 0)
        )
        other_v = _series(
            lambda r: (r.get("mean_context_categories") or {}).get("user_messages", 0)
            + (r.get("mean_context_categories") or {}).get("tool_input", 0)
            + (r.get("mean_context_categories") or {}).get("agent_response", 0)
        )
        ooc_v = _series(lambda r: r.get("mean_out_of_context_tokens", 0))

        stacks = [
            ("System Messages", sys_v, "#4C78A8"),
            ("Tool Definitions", tdef_v, "#F58518"),
            ("Tool Outputs", tout_v, "#E45756"),
            ("Scratchpad + Memory", ctx_v, "#72B7B2"),
            ("User + Tool Input + Response", other_v, "#54A24B"),
            ("Out-of-Context Overhead", ooc_v, "#B279A2"),
        ]
        bottoms = [0.0] * len(bd_rows)
        for name, vals, color in stacks:
            ax.bar(xs, vals, bottom=bottoms, label=name, color=color, width=0.58)
            bottoms = [b + v for b, v in zip(bottoms, vals)]

        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel("Mean Estimated Tokens per Query")
        ax.set_title("Context Window Breakdown: Eliminating Tool Output & Schema Bloat")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(CHARTS_DIR / "token_breakdown_e0_vs_optimized.png", dpi=160)
        plt.close(fig)

    # 2. Ablation ladder accuracy vs tokens
    if ab_rows:
        fig, ax1 = plt.subplots(figsize=(10, 4.8))
        xs = list(range(len(ab_rows)))
        labels = [r["experiment_id"].replace("_", "\n") for r in ab_rows]
        toks = [r["mean_api_tokens"] or r["mean_est_tokens"] for r in ab_rows]
        accs = [r["accuracy"] * 100.0 for r in ab_rows]

        ax1.bar(xs, toks, color="#4C78A8", alpha=0.8, label="Mean Total Tokens")
        ax1.set_ylabel("Mean Total Tokens per Query", color="#4C78A8")
        ax1.set_xticks(xs)
        ax1.set_xticklabels(labels, fontsize=8)

        ax2 = ax1.twinx()
        ax2.plot(xs, accs, color="#E45756", marker="o", linewidth=2.2, label="Accuracy (%)")
        ax2.set_ylabel("Accuracy (%)", color="#E45756")
        ax2.set_ylim(0, 105)
        ax1.set_title("Ablation Ladder (E0 -> E4_tuned): Token Cost vs. Accuracy")
        fig.tight_layout()
        fig.savefig(CHARTS_DIR / "ablation_ladder_accuracy_vs_tokens.png", dpi=160)
        plt.close(fig)

    # 3. Context Failure Stress (Group B) comparison
    stress_rows = [r for r in ab_rows if r.get("group_b_stress_accuracy") is not None]
    if stress_rows:
        fig, ax = plt.subplots(figsize=(8.5, 4.2))
        ax.bar(
            [r["experiment_id"] for r in stress_rows],
            [float(r["group_b_stress_accuracy"]) * 100.0 for r in stress_rows],
            color="#72B7B2",
        )
        ax.set_ylim(0, 105)
        ax.set_ylabel("Group B Stress Accuracy (%)")
        ax.set_title("Context Failure-Mode Stress Resistance (Group B)")
        ax.tick_params(axis="x", rotation=20, labelsize=8)
        fig.tight_layout()
        fig.savefig(CHARTS_DIR / "context_failure_stress_comparison.png", dpi=160)
        plt.close(fig)

    # 4. Memory E5 comparison
    mem_order = ["E5_no_memory", "E5_read_only", "E5_read_write_naive", "E5_read_write"]
    mem_rows = [r for exp in mem_order for r in table if r["experiment_id"] == exp]
    if mem_rows:
        fig, ax = plt.subplots(figsize=(8, 4.2))
        ax.bar([r["experiment_id"] for r in mem_rows], [r["accuracy"] * 100.0 for r in mem_rows], color="#54A24B")
        ax.set_ylim(0, 105)
        ax.set_ylabel("Group C Session-2 Accuracy (%)")
        ax.set_title("Cross-Session Agentic Memory: Read-Only vs Naive vs Conflict-Aware")
        ax.tick_params(axis="x", rotation=15, labelsize=8)
        fig.tight_layout()
        fig.savefig(CHARTS_DIR / "memory_read_write_comparison.png", dpi=160)
        plt.close(fig)

    # 5. Cross-model Pareto comparison (2-panel: Log-scale Pareto frontier + Cost ranking)
    runs_dir = PROJECT_ROOT / "results" / "agent_runs"
    strong_jsonl = None
    strong_model_name = ""
    for cand_model in ("gemini-3.8-flash", "gemini-3.6-flash", "gemini-3-flash-preview", "gemini-4-hydrogen"):
        cand_path = runs_dir / f"E0_baseline__{cand_model}.jsonl"
        if cand_path.exists() and cand_path.stat().st_size > 0:
            strong_jsonl = cand_path
            strong_model_name = cand_model
            break

    if strong_jsonl is not None:
        from matplotlib.ticker import FuncFormatter

        strong_rows = [json.loads(l) for l in strong_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        matched_qids = sorted(str(r["query_id"]) for r in strong_rows)
        matched_set = set(matched_qids)
        judge_verdicts: dict[str, dict[str, Any]] = report.get("llm_judge_verdicts") or {}

        specs = [
            # (exp_id, model, short_label, marker, size, color, offset_xy, ha, note)
            ("E4_tuned", "gemini-3.5-flash-lite", "E4_tuned (Lite)", "D", 140, "#15803D", (-4, -34), "center", ""),
            ("E3_shaping_pruning", "gemini-3.5-flash-lite", "E3 Shaping+Pruning", "o", 125, "#2563EB", (10, -78), "center", ""),
            ("E4a_compaction", "gemini-3.5-flash-lite", "E4a Compaction", "o", 125, "#0891B2", (30, -122), "left", ""),
            ("E4_full", "gemini-3.5-flash-lite", "E4_full (before fix)", "X", 150, "#DC2626", (22, 0), "left", "entity loss on qid=254"),
            ("E0_baseline", "gemini-3.5-flash-lite", "E0 Baseline (Lite)", "s", 115, "#64748B", (-16, -42), "right", ""),
            ("E0_baseline", strong_model_name, f"E0 Baseline ({strong_model_name})", "*", 240, "#D97706", (-12, -88), "right", ""),
        ]

        pareto_rows: list[dict[str, Any]] = []
        strong_mean_tok = 0.0
        for exp_id, model_n, short_lbl, marker, sz, color, offset_xy, ha, extra_note in specs:
            p = runs_dir / f"{exp_id}__{model_n}.jsonl"
            if not p.exists():
                continue
            sub = [
                json.loads(l)
                for l in p.read_text(encoding="utf-8").splitlines()
                if l.strip() and str(json.loads(l).get("query_id")) in matched_set
            ]
            if not sub:
                continue
            mean_tok = sum((r.get("token_summary") or {}).get("api_all_calls_total_tokens", 0) for r in sub) / len(sub)
            j_correct = 0
            j_total = 0
            for r in sub:
                jv = judge_verdicts.get(f"{exp_id}__{model_n}__{r['query_id']}")
                if jv is not None:
                    j_total += 1
                    if jv.get("verdict") == "correct":
                        j_correct += 1
            if j_total == len(sub) and j_total > 0:
                acc = j_correct / j_total * 100.0
            else:
                acc = sum(1 for r in sub if r.get("failure_mode") == "correct") / len(sub) * 100.0
            if exp_id == "E0_baseline" and model_n == strong_model_name:
                strong_mean_tok = mean_tok
            pareto_rows.append(
                {
                    "exp_id": exp_id,
                    "model_n": model_n,
                    "label": short_lbl,
                    "marker": marker,
                    "size": sz,
                    "color": color,
                    "offset": offset_xy,
                    "ha": ha,
                    "note": extra_note,
                    "mean_tok": mean_tok,
                    "acc": acc,
                }
            )

        if len(pareto_rows) >= 2:
            if strong_mean_tok <= 0:
                strong_mean_tok = max(r["mean_tok"] for r in pareto_rows)
            for r in pareto_rows:
                r["savings_x"] = strong_mean_tok / max(r["mean_tok"], 1.0)

            fig, (ax_sc, ax_bar) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]})

            # Left panel: Log-scale Pareto frontier vs Judge Accuracy
            ax_sc.axvspan(21000, 68000, ymin=0.68, ymax=0.95, color="#DCFCE7", alpha=0.55, zorder=0)
            ax_sc.text(23000, 107.5, "Sweet Spot: High Accuracy + Low Token Cost", fontsize=8.5, fontweight="bold", color="#166534")

            # Slight visual x-offset for the two nearly identical 248.6k / 249.2k baselines so markers stay distinct
            for r in pareto_rows:
                x_plot = r["mean_tok"]
                if r["exp_id"] == "E0_baseline" and "lite" in r["model_n"]:
                    x_plot = r["mean_tok"] * 0.94
                elif r["exp_id"] == "E0_baseline" and r["model_n"] == strong_model_name:
                    x_plot = r["mean_tok"] * 1.06

                ax_sc.scatter(
                    x_plot,
                    r["acc"],
                    s=r["size"],
                    marker=r["marker"],
                    color=r["color"],
                    edgecolors="#0F172A",
                    linewidths=0.8,
                    zorder=4,
                )
                tok_k = f"{r['mean_tok'] / 1000:.1f}k"
                sav_txt = f"{r['savings_x']:.1f}x less" if r["savings_x"] >= 1.2 else "1.0x baseline"
                line2 = f"{tok_k} tok ({sav_txt})"
                if r["note"]:
                    line2 += f"\n({r['note']})"
                ann_text = f"{r['label']}\n{line2}"
                ax_sc.annotate(
                    ann_text,
                    (x_plot, r["acc"]),
                    textcoords="offset points",
                    xytext=r["offset"],
                    ha=r["ha"],
                    va="center",
                    fontsize=8.0,
                    fontweight="bold" if r["exp_id"] in {"E4_tuned", "E0_baseline"} and "lite" not in r["model_n"] else "normal",
                    color="#0F172A",
                    bbox=dict(boxstyle="round,pad=0.25", fc="#FFFFFF", ec=r["color"], alpha=0.92, lw=0.9),
                    arrowprops=dict(arrowstyle="-|>", color="#64748B", lw=0.85, shrinkA=2, shrinkB=6),
                    zorder=5,
                )

            ax_sc.set_xscale("log")
            ax_sc.set_xlim(21000, 360000)
            ax_sc.set_xticks([25000, 50000, 100000, 250000])
            ax_sc.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v / 1000)}k"))
            ax_sc.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
            ax_sc.set_ylim(35, 114)
            ax_sc.set_yticks([40, 50, 60, 80, 100])
            ax_sc.set_xlabel("Mean API Tokens per Query (Log Scale)", fontsize=9.5)
            ax_sc.set_ylabel("Independent Judge Accuracy (%)", fontsize=9.5)
            ax_sc.set_title(f"Pareto Frontier (Matched-{len(matched_qids)}: qid {', '.join(matched_qids)})", fontsize=10.5, pad=8)
            ax_sc.grid(True, which="major", alpha=0.3)
            ax_sc.spines["top"].set_visible(False)
            ax_sc.spines["right"].set_visible(False)

            # Right panel: Horizontal token cost comparison sorted lowest -> highest
            ordered = sorted(pareto_rows, key=lambda r: r["mean_tok"])
            ys = list(range(len(ordered)))
            ax_bar.barh(
                ys,
                [r["mean_tok"] for r in ordered],
                height=0.55,
                color=[r["color"] for r in ordered],
                edgecolor="#1E293B",
                linewidth=0.6,
                alpha=0.88,
            )
            ax_bar.set_yticks(ys)
            ax_bar.set_yticklabels([r["label"] for r in ordered], fontsize=8.8)
            ax_bar.invert_yaxis()
            ax_bar.set_xlim(0, 375000)
            ax_bar.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if v == 0 else f"{int(v / 1000)}k"))
            ax_bar.set_xlabel("Mean Total API Tokens per Query", fontsize=9.5)
            ax_bar.set_title("Token Cost & Compression Factor vs. Strong Baseline", fontsize=10.5, pad=8)
            ax_bar.grid(axis="x", alpha=0.25)
            ax_bar.spines["top"].set_visible(False)
            ax_bar.spines["right"].set_visible(False)

            for idx, r in enumerate(ordered):
                x_val = r["mean_tok"]
                sav_str = f"{r['savings_x']:.1f}x less" if r["savings_x"] >= 1.2 else "1.0x"
                lbl_str = f" {x_val / 1000:.1f}k  ({sav_str} | Judge {r['acc']:.0f}%)"
                ax_bar.text(
                    x_val + 4500,
                    idx,
                    lbl_str,
                    va="center",
                    ha="left",
                    fontsize=8.2,
                    fontweight="bold" if r["exp_id"] == "E4_tuned" else "normal",
                    color="#B91C1C" if r["acc"] < 80 else "#0F172A",
                )

            fig.suptitle(
                f"Cross-Model Efficiency vs. Quality: {strong_model_name} (E0) vs. Optimized Flash-Lite",
                fontsize=12,
                fontweight="bold",
                y=0.98,
            )
            fig.tight_layout(rect=[0, 0, 1, 0.94])
            fig.savefig(CHARTS_DIR / "cross_model_pareto_flash_vs_flash_lite.png", dpi=180)
            plt.close(fig)

    # 6. End-to-End Agent Search Strategy comparison (Dense vs Sparse vs Hybrid)
    search_order = ["E3_dense_only", "E3_sparse_only", "E3_shaping_pruning"]
    search_rows = [r for exp in search_order for r in table if r["experiment_id"] == exp and "lite" in r["model_name"]]
    if len(search_rows) >= 2:
        fig, ax1 = plt.subplots(figsize=(8.5, 4.4))
        xs = list(range(len(search_rows)))
        labels = ["Dense Only\n(semantic_search)", "Sparse Only\n(BM25 lexical)", "Balanced Hybrid\n(1:1 RRF)"][: len(search_rows)]
        width = 0.35
        ax1.bar([x - width / 2 for x in xs], [r["accuracy"] * 100.0 for r in search_rows], width=width, label="Answer Accuracy (%)", color="#4C78A8")
        ax1.bar([x + width / 2 for x in xs], [r["mean_gold_recall"] * 100.0 for r in search_rows], width=width, label="Gold Doc Recall (%)", color="#72B7B2")
        ax1.set_xticks(xs)
        ax1.set_xticklabels(labels, fontsize=9)
        ax1.set_ylim(0, 110)
        ax1.set_ylabel("Percentage (%)")
        ax1.set_title("End-to-End Agent Search Strategy Comparison (E3 Harness)")
        ax1.legend(loc="upper left", fontsize=8)

        ax2 = ax1.twinx()
        ax2.plot(xs, [r["mean_api_tokens"] or r["mean_est_tokens"] for r in search_rows], color="#E45756", marker="o", linewidth=2.0, label="Mean Tokens")
        ax2.set_ylabel("Mean Total Tokens", color="#E45756")
        fig.tight_layout()
        fig.savefig(CHARTS_DIR / "search_strategy_e2e_comparison.png", dpi=160)
        plt.close(fig)


def main() -> None:
    plot_retrieval_ablation()
    plot_agent_charts()
    print(f"Generated charts in {CHARTS_DIR}")


if __name__ == "__main__":
    main()
