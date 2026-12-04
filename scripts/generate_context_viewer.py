"""Generate sanitized per-iteration snowball chart & standalone HTML Context Viewer for case study qid=770."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = PROJECT_ROOT / "results" / "agent_runs"
CHARTS_DIR = PROJECT_ROOT / "results" / "charts"
HTML_OUT = PROJECT_ROOT / "results" / "context_viewer_qid770.html"

TARGET_RUNS = [
    ("E0_baseline", "gemini-3.5-flash-lite", "E0 Baseline (Flash-Lite)"),
    ("E3_shaping_pruning", "gemini-3.5-flash-lite", "E3 Shaping+Pruning (Flash-Lite)"),
    ("E4_full", "gemini-3.5-flash-lite", "E4 Full Stack (Flash-Lite)"),
    ("E4_tuned", "gemini-3.5-flash-lite", "E4 Tuned (Flash-Lite)"),
]


def _detect_strong_model_run(qid: str = "770") -> tuple[str, str, str] | None:
    for candidate in ("gemini-3.8-flash", "gemini-3.6-flash", "gemini-3-flash-preview", "gemini-4-hydrogen"):
        if _load_qid_row("E0_baseline", candidate, qid=qid) is not None:
            return ("E0_baseline", candidate, f"E0 Baseline ({candidate} Strong)")
    return None


def _load_qid_row(exp_id: str, model_name: str, qid: str = "770") -> dict[str, Any] | None:
    path = RUNS_DIR / f"{exp_id}__{model_name}.jsonl"
    if not path.exists():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if str(row.get("query_id")) == qid:
            return row
    return None


def generate_snowball_chart(loaded: list[tuple[str, dict[str, Any]]]) -> None:
    if not loaded:
        return
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    colors = ["#E45756", "#4C78A8", "#54A24B", "#F58518"]
    for idx, (label, row) in enumerate(loaded):
        ts = row.get("token_summary") or {}
        iters = ts.get("iterations") or []
        if not iters:
            continue
        xs = [it["iteration"] for it in iters]
        per_turn_in = [
            it.get("system_messages", 0)
            + it.get("tool_definition", 0)
            + it.get("user_messages", 0)
            + it.get("tool_input", 0)
            + it.get("tool_output", 0)
            + it.get("scratchpad_context", 0)
            + it.get("memory_context", 0)
            + it.get("agent_response", 0)
            for it in iters
        ]
        cum_api = []
        running = 0
        for it in iters:
            running += int(it.get("api_total_tokens") or 0)
            cum_api.append(running)

        c = colors[idx % len(colors)]
        ax1.plot(xs, [v / 1000.0 for v in per_turn_in], marker="o", linewidth=2.0, label=label, color=c)
        ax2.plot(xs, [v / 1000.0 for v in cum_api], marker="s", linewidth=2.0, label=label, color=c)

    ax1.set_title("Case Study qid=770: Per-Turn Context Window Payload (Stateless Resend)")
    ax1.set_xlabel("Iteration")
    ax1.set_ylabel("Estimated Context Window Size (k Tokens)")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.set_title("Case Study qid=770: Cumulative API Tokens Burned")
    ax2.set_xlabel("Iteration")
    ax2.set_ylabel("Cumulative API Tokens (k Tokens)")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "qid770_snowball_e0_vs_e4_full.png", dpi=160)
    plt.close(fig)


def generate_html_viewer(loaded: list[tuple[str, dict[str, Any]]]) -> None:
    if not loaded:
        return
    tabs_html: list[str] = []
    panels_html: list[str] = []

    for idx, (label, row) in enumerate(loaded):
        active_cls = " active" if idx == 0 else ""
        tabs_html.append(
            f'<button class="tab-btn{active_cls}" onclick="showTab({idx})">{html.escape(label)}</button>'
        )
        ts = row.get("token_summary") or {}
        iters = ts.get("iterations") or []
        cw = ts.get("context_window_categories") or {}
        dups = ts.get("duplicate_doc_retrievals") or {}
        tools = row.get("tool_names_called") or []

        iter_rows: list[str] = []
        prev_cw = 0
        for it in iters:
            cur_cw = (
                it.get("system_messages", 0)
                + it.get("tool_definition", 0)
                + it.get("user_messages", 0)
                + it.get("tool_input", 0)
                + it.get("tool_output", 0)
                + it.get("scratchpad_context", 0)
                + it.get("memory_context", 0)
                + it.get("agent_response", 0)
            )
            delta = cur_cw - prev_cw
            prev_cw = cur_cw
            tool_label = tools[it["iteration"] - 1] if it["iteration"] - 1 < len(tools) else "final_synthesis"
            iter_rows.append(
                f"<tr><td>Turn {it['iteration']}</td>"
                f"<td><code>{html.escape(str(tool_label))}</code></td>"
                f"<td>{it.get('tool_definition', 0):,}</td>"
                f"<td>{it.get('tool_output', 0):,}</td>"
                f"<td>{it.get('scratchpad_context', 0):,}</td>"
                f"<td><b>{cur_cw:,}</b> ({delta:+,})</td>"
                f"<td>{it.get('api_total_tokens', 0):,}</td></tr>"
            )

        dup_badges = " ".join(
            f'<span class="badge {"dup" if cnt > 1 else ""}">{html.escape(docid)} (x{cnt})</span>'
            for docid, cnt in sorted(dups.items(), key=lambda kv: -kv[1])
        ) or '<span class="muted">No duplicate retrievals (x1 max per doc)</span>'

        panels_html.append(
            f"""
            <div class="tab-panel{active_cls}" id="panel-{idx}">
              <div class="metrics-grid">
                <div class="card"><div class="k">Result</div><div class="v">{html.escape(str(row.get('failure_mode')))} (F1={row.get('f1', 0):.2f})</div></div>
                <div class="card"><div class="k">Gold Doc Recall</div><div class="v">{row.get('gold_doc_recall', 0):.2f}</div></div>
                <div class="card"><div class="k">API Total Tokens</div><div class="v">{ts.get('api_all_calls_total_tokens', 0):,}</div></div>
                <div class="card"><div class="k">Tool Output Share</div><div class="v">{ts.get('tool_output_share_pct', 0):.1f}%</div></div>
                <div class="card"><div class="k">Out-of-Context</div><div class="v">{ts.get('out_of_context_overhead', 0):,}</div></div>
                <div class="card"><div class="k">Shaping Chars</div><div class="v">{row.get('shaping_chars_before', 0):,} → {row.get('shaping_chars_after', 0):,}</div></div>
              </div>
              <h3>Retrieval Footprint (Duplicate Retrievals Highlighted)</h3>
              <div class="footprint">{dup_badges}</div>
              <h3>Per-Iteration Context Window Breakdown (previous + delta = current)</h3>
              <table>
                <thead><tr><th>Turn</th><th>Action / Tool</th><th>Tool Def</th><th>Tool Output</th><th>Scratchpad</th><th>Context Window (Delta)</th><th>API Tokens</th></tr></thead>
                <tbody>{"".join(iter_rows)}</tbody>
              </table>
              <h3>Cumulative Context Window Categories</h3>
              <p class="muted">System: {cw.get('system_messages',0):,} | ToolDef: {cw.get('tool_definition',0):,} | ToolOut: {cw.get('tool_output',0):,} | Scratchpad: {cw.get('scratchpad_context',0):,} | OutOfContext: {ts.get('out_of_context_overhead',0):,}</p>
            </div>
            """
        )

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>Context Window Viewer — Multi-Hop Case Study qid=770</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 24px auto; max-width: 1120px; padding: 0 16px; color: #1f2937; background: #f8fafc; }}
  h1 {{ margin-bottom: 4px; }}
  .muted {{ color: #64748b; font-size: 14px; }}
  .tabs {{ display: flex; gap: 8px; flex-wrap: wrap; margin: 18px 0; }}
  .tab-btn {{ padding: 10px 16px; border: 1px solid #cbd5e1; background: #fff; border-radius: 8px; cursor: pointer; font-weight: 600; }}
  .tab-btn.active {{ background: #2563eb; color: #fff; border-color: #2563eb; }}
  .tab-panel {{ display: none; background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 20px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }}
  .tab-panel.active {{ display: block; }}
  .metrics-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin-bottom: 18px; }}
  .card {{ background: #f1f5f9; border-radius: 8px; padding: 12px; }}
  .card .k {{ font-size: 12px; color: #475569; }}
  .card .v {{ font-size: 17px; font-weight: 700; margin-top: 4px; }}
  .footprint {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 16px; }}
  .badge {{ padding: 4px 8px; border-radius: 6px; background: #e2e8f0; font-size: 12px; font-family: monospace; }}
  .badge.dup {{ background: #fee2e2; color: #b91c1c; border: 1px solid #fca5a5; font-weight: 700; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 8px; }}
  th, td {{ border-bottom: 1px solid #e2e8f0; padding: 8px 10px; text-align: left; }}
  th {{ background: #f8fafc; }}
</style>
</head>
<body>
  <h1>Context Window Inspector — Multi-Hop Case Study (qid=770)</h1>
  <p class="muted">Sanitized per-iteration telemetry comparing Naive Baseline vs. Context Engineering Stack (no plain-text benchmark data exposed).</p>
  <div class="tabs">{"".join(tabs_html)}</div>
  {"".join(panels_html)}
  <script>
    function showTab(i) {{
      document.querySelectorAll('.tab-btn').forEach((b, idx) => b.classList.toggle('active', idx === i));
      document.querySelectorAll('.tab-panel').forEach((p, idx) => p.classList.toggle('active', idx === i));
    }}
  </script>
</body>
</html>"""
    HTML_OUT.parent.mkdir(parents=True, exist_ok=True)
    HTML_OUT.write_text(doc, encoding="utf-8")


def main() -> None:
    loaded: list[tuple[str, dict[str, Any]]] = []
    runs = list(TARGET_RUNS)
    strong = _detect_strong_model_run(qid="770")
    if strong is not None:
        runs.append(strong)
    for exp_id, model, label in runs:
        row = _load_qid_row(exp_id, model, qid="770")
        if row is not None:
            loaded.append((label, row))
    generate_snowball_chart(loaded)
    generate_html_viewer(loaded)
    print(f"Generated snowball chart and HTML context viewer for {len(loaded)} runs -> {HTML_OUT}")


if __name__ == "__main__":
    main()
