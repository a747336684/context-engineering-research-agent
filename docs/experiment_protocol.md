# Experiment Protocol & Evaluation Methodology

## 1. Core Research Questions
1. **Retrieval vs. Context Volume**: How do dense, sparse (BM25), and weighted RRF hybrid weights across `top_k` affect multi-hop evidence recall and returned character volume?
2. **Tool Schema Overhead**: In a 20-tool catalog containing domain distractors, how much `tool_definition` token overhead and mis-selection risk does dynamic `ToolRegistry` binding eliminate?
3. **Tool Output Bloat & Stress Resistance**: How effectively do query-focused `Context Shaping` (`2,400` chars/doc) and turn-based `Pruning Hooks` (`prune_after_turns=4` + `doc_id` deduplication) curb stateless-resend bloat and defend against 4 context failure modes (`poisoning`, `clash`, `confusion`, `distraction`)?
4. **Long-Horizon Compaction & Tuning**: How do naive/early compaction triggers (`E4a`, `E4_full`) compare against raw-metadata-sanitized, boundary-safe, single-trigger compaction + passive scratchpad offload (`E4_tuned`) on entity fidelity and token budget?
5. **Cross-Session Memory Reconciliation**: Does conflict-aware memory reconciliation (`override`/`superseded`) reduce cross-session tokens while avoiding stale-rule pollution compared with naive append-only persistence?
6. **Harness vs. Raw Model Scaling**: Can a lightweight model (`gemini-3.5-flash-lite`) equipped with Context Engineering match or outperform a stronger Flash model running an unoptimized `E0_baseline` at a fraction of the token budget?

## 2. Dataset Partition (`Tevatron/browsecomp-plus` Slice, `seed=42`)
- **Group A (`10` queries)**: Standard multi-hop research questions (including representative multi-hop case study `query_id=770`).
- **Group B (`5` queries)**: Failure-mode stress suite injecting synthetic adversarial/noisy documents alongside real evidence (`context_poisoning`, `context_clash`, `context_confusion`, `context_distraction`).
- **Group C (`5` dual-session pairs = `10` runs)**: Cross-session transfer (`3` positive rule/fact transfer pairs + `2` rule-conflict override pairs).

## 3. Experiment Matrix
- `E0_baseline`: Balanced Hybrid (`1:1`, `n_results=5`), all 20 tools injected, raw unshaped tool outputs.
- `E1_retrieval_decomp`: `E0` + structured clue-decomposition prompt protocol.
- `E2_tool_registry`: `E1` + dynamic embedding/lexical `ToolRegistry` (`discover_tools`, `top_k=4`).
- `E3_shaping_pruning`: `E2` + query-focused `Context Shaping` (`2,400` chars/doc) + `doc_id` deduplication + stale tool-output pruning (`prune_after_turns=4`).
- `E3_dense_only` / `E3_sparse_only`: Single-channel search-strategy isolations sharing the identical `E3` harness.
- `E4a_compaction`: `E3` + threshold-triggered (`8,000` est. tokens) Out-of-Context structured summarization.
- `E4b_scratchpad`: `E3` + active external `Scratchpad` tools (`read_scratchpad`, `update_scratchpad`).
- `E4_full`: `E3` + active `Compaction` (`8,000` threshold) linked to `Scratchpad`.
- `E4_tuned`: `E3` + visible-token-only compaction (`raw_parts` excluded, `threshold=9,000`, `keep_recent_messages=4`, `max_compactions=1`, boundary-safe split, passive `Scratchpad` auto-offload without extra tool schema bloat).
- `E5_*` (`none`, `read_only`, `read_write_naive`, `read_write`): Cross-session memory ablation on Group C.
- **Cross-Model Baseline**: Unoptimized `E0_baseline` executed on a stronger Flash tier (`gemini-3.6-flash` / `gemini-3.8-flash`) over a matched 5-query subset (`770,254,245,242,985`), audited alongside an independent LLM-Judge (`gemini-3.1-flash-lite`).

## 4. Canary & Secret Compliance
- Plain-text `Tevatron/browsecomp-plus` queries, corpus snippets, and ground-truth answers reside exclusively in `.gitignore`d `data/raw/` and `data/processed/`.
- Public `results/`, `docs/`, charts, and the HTML viewer emit only `query_id`, `docid`, failure taxonomy labels, and aggregated/sanitized metrics.
