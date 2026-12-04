# System Architecture — 5-Layer Context Engineering Harness

> **Core Design Principle (`Agent = Model + Harness`)**: In multi-hop research agents, accuracy degradation and token explosion stem primarily from stateless resend of bloated raw tool outputs, unconstrained tool schema injection, single-channel retrieval blind spots, and stale cross-session memory accumulation—rather than model reasoning limits alone.

---

## 1. End-to-End Execution Pipeline

```mermaid
flowchart TD
    User["User Query (Group A / B / C)"] --> MemRead["Layer 5: MemoryStore 4-Factor Rerank<br/>(relevance, recency, reuse, authority)"]
    MemRead --> HookPre["Harness Hooks: on_iteration_start / on_pre_model_call"]
    HookPre -->|Token > Threshold| Compact["Layer 4: Guarded Out-of-Context Compactor<br/>+ Passive Scratchpad Auto-Offload"]
    HookPre -->|Every Turn| Prune["Layer 3: Pruning Hook<br/>Collapse Tool Outputs Older Than 4 Turns"]
    Compact --> LLM["Resilient Gemini REST Client<br/>(thoughtSignature Preservation + Dynamic Schemas)"]
    Prune --> LLM
    LLM -->|Tool Call| Tools["Layer 2: Dynamic Tool Registry<br/>(20-Tool Catalog via discover_tools)"]
    Tools --> Hybrid["Layer 1: ChromaDB ONNX + BM25<br/>Weighted RRF (k=60)"]
    Tools --> HookPost["Harness Hook: on_post_tool_call"]
    HookPost -->|Dedup + Window Extract| Shape["Layer 3: Context Shaping<br/>Query-Focused 2,400-Char Excerpt + Header"]
    Shape --> Tracker["Observability: TokensTracker<br/>6+2 Context Categories + Out-of-Context"]
    Tracker --> HookPre
    LLM -->|Stop / Final Turn| Finalizer["AnswerFinalizer<br/>Isolated Out-of-Context Synthesis"]
    Finalizer --> MemWrite["Layer 5: 2-Phase Memory Write<br/>Extract + Conflict Reconciliation (override/superseded)"]
```

---

## 2. Five Pluggable Harness Layers

| Layer | Core Modules | Mechanism & Engineering Rationale |
|---|---|---|
| **Layer 1: Hybrid RRF Retrieval** | [retrieval/store.py](file:///d:/Work/用AI创造/context-engineering-research-agent/src/research_agent/retrieval/store.py)<br>[retrieval/hybrid_search.py](file:///d:/Work/用AI创造/context-engineering-research-agent/src/research_agent/retrieval/hybrid_search.py) | Combines 384-dim local ONNX `all-MiniLM-L6-v2` dense vector search (ChromaDB) with in-memory BM25 lexical search via Weighted Reciprocal Rank Fusion ($k=60$, balanced `1:1` weights), avoiding cross-encoder latency while preventing semantic or exact-identifier blind spots. |
| **Layer 2: Dynamic Tool Registry** | [tools/catalog.py](file:///d:/Work/用AI创造/context-engineering-research-agent/src/research_agent/tools/catalog.py)<br>[tools/registry.py](file:///d:/Work/用AI创造/context-engineering-research-agent/src/research_agent/tools/registry.py) | Indexes a 20-tool catalog (core search/verification tools + domain distractor tools) into a lightweight embedding/lexical `ToolRegistry`. Exposes `discover_tools(task_query, top_k)` so only relevant tool JSON schemas are bound to each model turn. |
| **Layer 3: Context Shaping & Pruning** | [context/shaping.py](file:///d:/Work/用AI创造/context-engineering-research-agent/src/research_agent/context/shaping.py)<br>[context/pruning.py](file:///d:/Work/用AI创造/context-engineering-research-agent/src/research_agent/context/pruning.py)<br>[context/hooks.py](file:///d:/Work/用AI创造/context-engineering-research-agent/src/research_agent/context/hooks.py) | **Shaping (`on_post_tool_call`)**: extracts query-centered spans up to `shaping_max_chars_per_doc=2400` with standardized provenance headers (`effective_date`, `source_status`). **Pruning (`on_pre_model_call`)**: deduplicates repeated `doc_id` payloads and collapses stale tool outputs older than `prune_after_turns=4` into compact `180`-char placeholders retaining `doc_id` pointers. |
| **Layer 4: Guarded Compaction & Passive Scratchpad** | [context/compaction.py](file:///d:/Work/用AI创造/context-engineering-research-agent/src/research_agent/context/compaction.py)<br>[context/scratchpad.py](file:///d:/Work/用AI创造/context-engineering-research-agent/src/research_agent/context/scratchpad.py) | Estimates visible conversation tokens (stripping opaque `raw_parts` transport blobs) and triggers an isolated out-of-context structured summarization pass (`established_facts`, `candidate_answers`, `dead_ends`, `remains_to_be_checked`) at a safe turn boundary (`while split_idx > 1 and role == "tool"`). Evicted full search outputs are auto-offloaded to `ResearchScratchpad` with file pointers. |
| **Layer 5: Conflict-Aware Cross-Session Memory** | [memory/store.py](file:///d:/Work/用AI创造/context-engineering-research-agent/src/research_agent/memory/store.py) | **Read Reranking**: scores memories via 4 weighted signals (`relevance`, `recency` `0.99^hours`, `reuse` `1 - exp(-count/5)`, and source authority `user_direct > user_indirect > model`). **Phase-2 Write Reconciliation**: before inserting new facts/rules, detects semantic/topic conflicts and explicitly marks stale records as `superseded` (`UPDATE override`) rather than appending blindly. |

---

## 3. Infrastructure, Telemetry & Evaluation

- **Resilient Gemini REST Client** ([llm_client.py](file:///d:/Work/用AI创造/context-engineering-research-agent/src/research_agent/llm_client.py)): Uses `requests.Session()` with `x-goog-api-key`, preserves multi-turn `thoughtSignature` (`raw_parts`), enforces tier-aware RPM pacing (`recommended_call_interval`), retries transient `503`/`500`/`502`/`504`/network/RPM/TPM-`429` errors with exponential backoff + jitter, and aborts cleanly on daily RPD exhaustion so experiments resume without losing completed queries.
- **Granular Token Ledger** ([token_tracker.py](file:///d:/Work/用AI创造/context-engineering-research-agent/src/research_agent/token_tracker.py)): Tracks per-iteration context composition across `6+2` categories (`system_messages`, `tool_definition`, `user_messages`, `tool_input`, `tool_output`, `scratchpad_context`, `memory_context`, `agent_response`), reconciles against API `usageMetadata` (`promptTokenCount`, `candidatesTokenCount`, `thoughtsTokenCount`, `totalTokenCount`), audits duplicate `doc_id` retrievals, and separates out-of-context overhead (`AnswerFinalizer`, `Compactor`, `MemoryExtract`).
- **3D Evaluator & Failure Taxonomy** ([evaluator.py](file:///d:/Work/用AI创造/context-engineering-research-agent/src/research_agent/evaluator.py)): Evaluates **Answer Quality** (Exact/Contains/F1 + optional LLM-Judge), **Evidence Faithfulness** (Gold/Evidence recall, citation precision, hallucination flag), and **Efficiency** (API tokens, latency, duplicate retrievals), classifying failures into `compaction_entity_loss`, `context_poisoning`, `context_clash`, `context_confusion`, `context_distraction`, `wrong_tool_selection`, `retrieval_miss`, `premature_stop`, `premature_stop_or_budget_miss`, or `reasoning_or_synthesis_error`.
