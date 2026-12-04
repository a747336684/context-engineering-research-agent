# Context Engineering Research Agent

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-green.svg)](pyproject.toml)

> 面向跨文档深度研究智能体的 **5 层可插拔上下文工程框架（Harness）** 与受控单因素消融基准。面向工程负责人的**源码、脱敏指标与零 API 复现入口**。

- **30 秒在线介绍页（HTML）**：[在线预览 (GitHub Pages)](https://a747336684.github.io/context-engineering-research-agent/) · 源码 [index.html](index.html)（含交互式 `qid=770` 滚雪球对比 Demo）
- **3–5 分钟深度复盘（Notion 版）**：[docs/notion_deep_dive.md](docs/notion_deep_dive.md)（问题约束、关键取舍、踩坑实录 + 默认折叠的完整消融附录）
- **交互式轨迹审计器**：[在线交互版](https://a747336684.github.io/context-engineering-research-agent/results/context_viewer_qid770.html) · 源码 [results/context_viewer_qid770.html](results/context_viewer_qid770.html)

---

## 核心可验证指标速览（172 次实测 + 16 组离线检索消融）

> 原始脱敏每题日志见 [`results/agent_runs/`](results/agent_runs/)，聚合汇总表见 [`results/evaluation/summary.csv`](results/evaluation/summary.csv) 与 [`results/evaluation/summary.json`](results/evaluation/summary.json)。

| 配置 / 模型 | 评测集 | 规则准确率 | 独立裁判准确率 (`3.1-flash-lite`) | Group B 抗噪 | API Token 均值 | 说明与边界 |
|---|---|---:|---:|---:|---:|---|
| `E0_baseline` (`gemini-3.5-flash-lite`) | Group A+B (`n=15`) | 86.67% | 93.33% | 100.0% | 183,080.4 | `tool_output` 占窗口 **91.33%** |
| `E2_tool_registry` (`gemini-3.5-flash-lite`) | Group A+B (`n=15`) | 86.67% | 86.67% | 100.0% | 185,088.0 | `tool_definition` 占比从 `7.19%` 降至 **2.83%** |
| **`E3_shaping_pruning`** (`gemini-3.5-flash-lite`) | Group A+B (`n=15`) | **86.67%** | **93.33%** | 80.0% | **34,669.8** | 零掉点压减 **81.1% Token**，延迟 `-24.1%` |
| `E3_dense_only` (`gemini-3.5-flash-lite`) | Group A+B (`n=15`) | 46.67% | 53.33% | 40.0% | 33,010.5 | 同 Harness 锁死纯向量，**幻觉率升至 20.0%** |
| `E4_full` vs **`E4_tuned`** (`flash-lite`) | Group A+B (`n=15`) | 73.33% → **80.00%** | 73.33% / —* | 100% / **100%** | 40,395.9 → **36,487.4** | 修复 `raw_parts` 误计与边界切片，压缩 `15 → 4` 次 |
| `E0_baseline` (`gemini-3.6-flash`) | `Matched-2` (`770,254`) | 50.00% | 100.0% | — | 249,218.0 | 同子集 `E4_tuned` 仅耗 **`34,137.0`（省 7.30×）** |
| **`E5_read_write`** vs `E5_no_memory` | Group C (`n=5` 对) | 60.00% | 80.00% | — | **24,170.6** vs 38,776.0 | 跨会话省 **37.7%**，冲突对精准 `superseded=1` |

<sub>`*` `E4_tuned` 在 `summary.json` 中已写入前 8/15 条独立裁判核验（含 `qid=254` 判 `correct`、`qid=245` 判 `incorrect`），第 9 题 `qid=811` 因上游 503/代理报错中断（其余 6 题规则全过 `F1=1.0`，共 14/15 题已定性），聚合逻辑强制全量对齐守卫以防虚高。</sub>

---

## 仓库目录结构

```text
context-engineering-research-agent/
├── index.html                        # 30–60s 在线介绍页与交互式 Demo（可直接启用 GitHub Pages）
├── src/research_agent/
│   ├── config.py                     # 单因素实验预设（E0-E5, E4_tuned）
│   ├── llm_client.py                 # Gemini REST 封装（thoughtSignature 透传、限速与退避重试）
│   ├── token_tracker.py              # 6+2 类 Context Window + usageMetadata 账本
│   ├── agent.py                      # ResearchAgent 主循环与 AnswerFinalizer
│   ├── evaluator.py                  # 三维评估与上下文错误分类学
│   ├── retrieval/                    # ChromaDB ONNX + BM25 + Weighted RRF 混合检索
│   ├── tools/                        # 20 工具目录与动态 ToolRegistry
│   ├── context/                      # Shaping, Pruning Hooks, Guarded Compaction & Scratchpad
│   └── memory/                       # 4 因子重排读取 & Phase-2 冲突裁决写入
├── scripts/
│   ├── prepare_browsecomp_slice.py   # 下载/本地解密 1 个 BrowseComp-Plus shard 并建索引
│   ├── run_retrieval_ablation.py     # 零 LLM 16 组离线检索消融
│   ├── run_agent_experiments.py      # 支持 --resume / --max-calls / --key-slot 主评测脚本
│   ├── evaluate_runs.py              # 三维汇总评估与缓存式独立 LLM-Judge
│   ├── generate_charts.py            # 绘制 8 张评测图表
│   ├── generate_context_viewer.py    # 生成脱敏 qid=770 逐轮 HTML Context Viewer
│   └── export_github_bundle.py       # 导出零密钥/零原文的干净 GitHub 上传包
├── docs/
│   ├── notion_deep_dive.md           # Notion 深度复盘文档（含折叠附录 A/B/C/D）
│   ├── architecture.md               # 5 层 Harness 接口与生命周期文档
│   ├── experiment_protocol.md        # 实验矩阵与 Canary 合规规范
│   └── reproducibility.md            # 分步复现命令手册
├── results/                          # 脱敏 JSONL 运行日志、汇总 CSV/JSON、8 张图表与 HTML Viewer
└── tests/                            # 16 项零 API 单元测试与 Mock 端到端测试
```

---

## 本地校验与复现（第 1–2 步零 API 可直跑）

```powershell
# 1. 运行全套 16 项零成本单元测试与 Mock 端到端测试
.\.venv\Scripts\pytest.exe -v tests

# 2. 基于已脱敏结果一键重算汇总指标、重绘 8 张图与 HTML 审计器（0 API 调用）
.\.venv\Scripts\python.exe scripts\evaluate_runs.py
.\.venv\Scripts\python.exe scripts\generate_charts.py
.\.venv\Scripts\python.exe scripts\generate_context_viewer.py

# 3. 完整复现实验：先本地准备数据切片（需联网拉取 1 个公开 shard），再配置 .env 密钥运行
.\.venv\Scripts\python.exe scripts\prepare_browsecomp_slice.py --verify
.\.venv\Scripts\python.exe scripts\run_retrieval_ablation.py
Copy-Item .env.example .env
.\.venv\Scripts\python.exe scripts\run_agent_experiments.py --experiment E4_tuned --group AB --key-slot 1 --resume
```

- **Canary 与密钥合规声明**：所有 `Tevatron/browsecomp-plus` 原始题干、语料原文、答案及本地 `.env` API 密钥均被 `.gitignore` 严格隔离，公开仓库中仅保留 `query_id`、`docid`、错误分类与量化统计指标。完整复现与参数说明见 [docs/reproducibility.md](docs/reproducibility.md)。

---

## References

- **Benchmark Dataset**: Public MIT-licensed `Tevatron/browsecomp-plus` deep-research benchmark (sanitized locally in compliance with dataset canary policies).
- **Context Engineering Methodology**: Hybrid RRF retrieval, dynamic tool registries, context shaping/pruning, guarded compaction, and conflict-aware memory reconciliation draw from open context-engineering and agent-harness engineering practices.
