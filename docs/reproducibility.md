# Reproducibility Guide

> All experiments support per-query JSONL checkpointing (`results/agent_runs/*.jsonl`) and seamless `--resume` continuation across up to 4 Google AI Studio API keys (`GEMINI_API_KEY` through `GEMINI_API_KEY_4`).

---

## 1. Environment Setup (Windows / PowerShell)

```powershell
# 1. Create and activate Python virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .

# 2. Verify zero-cost unit & mock E2E test suite
.\.venv\Scripts\pytest.exe -v tests
```

## 2. Dataset Slice & Local Hybrid Index Verification

```powershell
# Verify 460-document ChromaDB + BM25 index and A/B/C task groups
.\.venv\Scripts\python.exe scripts\prepare_browsecomp_slice.py --verify

# Run zero-LLM 16-configuration offline retrieval ablation
.\.venv\Scripts\python.exe scripts\run_retrieval_ablation.py
```

## 3. API Key Configuration

```powershell
Copy-Item .env.example .env
# Populate GEMINI_API_KEY (and optional GEMINI_API_KEY_2..4 for parallel/backup slots)
```

- Keys are never printed or logged by any script.
- Quota pacing automatically adjusts per model (`>= 4.5s` for `gemini-3.5-flash-lite`; `>= 13.0s` for `gemini-3.8-flash` / `gemini-3.6-flash`).

## 4. Benchmark Execution Commands

```powershell
# A. Smoke test (1 query baseline vs shaped/pruned)
.\.venv\Scripts\python.exe scripts\run_agent_experiments.py --experiment E0_baseline --group A --limit 1 --max-calls 12 --key-slot 1 --resume

# B. Full Context Engineering ablation ladder (Group A+B, n=15 each)
.\.venv\Scripts\python.exe scripts\run_agent_experiments.py --experiment E0_baseline --group AB --max-calls 150 --key-slot 1 --resume
.\.venv\Scripts\python.exe scripts\run_agent_experiments.py --experiment E1_retrieval_decomp --group AB --max-calls 150 --key-slot 1 --resume
.\.venv\Scripts\python.exe scripts\run_agent_experiments.py --experiment E2_tool_registry --group AB --max-calls 150 --key-slot 2 --resume
.\.venv\Scripts\python.exe scripts\run_agent_experiments.py --experiment E3_shaping_pruning --group AB --max-calls 150 --key-slot 3 --resume
.\.venv\Scripts\python.exe scripts\run_agent_experiments.py --experiment E4a_compaction --group AB --max-calls 150 --key-slot 2 --resume
.\.venv\Scripts\python.exe scripts\run_agent_experiments.py --experiment E4b_scratchpad --group AB --max-calls 150 --key-slot 2 --resume
.\.venv\Scripts\python.exe scripts\run_agent_experiments.py --experiment E4_full --group AB --max-calls 150 --key-slot 4 --resume
.\.venv\Scripts\python.exe scripts\run_agent_experiments.py --experiment E4_tuned --group AB --max-calls 180 --key-slot 4 --resume

# C. End-to-end search strategy isolation under E3 harness (dense-only vs sparse-only)
.\.venv\Scripts\python.exe scripts\run_agent_experiments.py --experiment search_e2e --group AB --max-calls 200 --key-slot 3 --resume

# D. Cross-session agentic memory evaluation (Group C, 5 dual-session pairs x 4 modes)
.\.venv\Scripts\python.exe scripts\run_agent_experiments.py --experiment all_c --group C --max-calls 150 --key-slot 2 --resume

# E. Cross-model Pareto comparison on hard/high-bloat subset (Matched-5)
.\.venv\Scripts\python.exe scripts\run_agent_experiments.py --experiment E0_baseline --model gemini-3.6-flash --query-ids 770,254,245,242,985 --max-iterations 8 --max-calls 18 --key-slot 3 --resume
```

## 5. Evaluation, Independent Judge, Charts & Context Viewer

```powershell
# Aggregate metrics & run incremental LLM-Judge on ambiguous predictions
.\.venv\Scripts\python.exe scripts\evaluate_runs.py --llm-judge --judge-model gemini-3.1-flash-lite --key-slot 1 --max-calls 30

# Regenerate all 8 matplotlib charts and sanitized qid=770 HTML Context Viewer (0 API calls)
.\.venv\Scripts\python.exe scripts\generate_charts.py
.\.venv\Scripts\python.exe scripts\generate_context_viewer.py
```
