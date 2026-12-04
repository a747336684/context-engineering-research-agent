"""Configuration models and single-factor ablation presets for the Context Engineering harness."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class AppSettings(BaseSettings):
    """Runtime settings loaded from .env without hardcoding or leaking secrets."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_api_key_2: str = Field(default="", alias="GEMINI_API_KEY_2")
    gemini_api_key_3: str = Field(default="", alias="GEMINI_API_KEY_3")
    gemini_api_key_4: str = Field(default="", alias="GEMINI_API_KEY_4")
    gemini_primary_model: str = Field(default="gemini-3.5-flash-lite", alias="GEMINI_PRIMARY_MODEL")
    gemini_strong_model: str = Field(default="gemini-3.8-flash", alias="GEMINI_STRONG_MODEL")
    gemini_min_call_interval_sec: float = Field(default=4.5, alias="GEMINI_MIN_CALL_INTERVAL_SEC")

    def get_api_key(self, slot: int = 1) -> str:
        """Return the explicitly selected key slot (1, 2, 3, or 4) from .env."""
        mapping = {
            1: self.gemini_api_key,
            2: self.gemini_api_key_2,
            3: self.gemini_api_key_3,
            4: self.gemini_api_key_4,
        }
        if slot not in mapping:
            raise ValueError(f"Unsupported key slot {slot}; expected 1, 2, 3, or 4.")
        key = (mapping[slot] or "").strip()
        if not key or "your_google_ai_studio_key" in key:
            raise ValueError(f"GEMINI_API_KEY (slot {slot}) is not configured in .env.")
        return key


def recommended_call_interval(model_name: str, default_interval: float = 4.5) -> float:
    """Enforce safe RPM pacing based on Google AI Studio tier limits (5 RPM strong vs 15 RPM lite)."""
    low = (model_name or "").lower()
    strong_5_rpm_markers = ("3.8-flash", "3.6-flash", "3-flash", "4-hydrogen", "pro")
    if any(m in low for m in strong_5_rpm_markers):
        return max(float(default_interval), 13.0)
    return max(float(default_interval), 4.5)


class ExperimentConfig(BaseModel):
    """Single-factor controllable configuration covering the full ablation ladder (E0-E5)."""

    experiment_id: str = "E0_baseline"
    description: str = "Naive Research Agent baseline"
    model_name: str = "gemini-3.5-flash-lite"
    max_iterations: int = 10
    temperature: float = 0.0

    # Hybrid Search & RRF Weights
    retrieval_mode: Literal["dense", "sparse", "hybrid"] = "hybrid"
    dense_weight: float = 1.0
    sparse_weight: float = 1.0
    n_results: int = 5
    n_candidates: int = 20
    rrf_k: int = 60
    enable_query_decomposition_prompt: bool = False
    restrict_search_tool_to_mode: bool = False

    # Dynamic Tool Registry
    use_tool_registry: bool = False
    tool_registry_top_k: int = 4
    include_distractor_tools: bool = True

    # Context Shaping & Pruning Hooks
    enable_context_shaping: bool = False
    shaping_max_chars_per_doc: int = 2400
    enable_pruning_hook: bool = False
    prune_after_turns: int = 4
    dedup_docs: bool = False

    # Context Compaction & Scratchpads
    enable_compaction: bool = False
    compaction_token_threshold: int = 12000
    compaction_keep_recent_messages: int = 2
    compaction_max_triggers: int = 99
    enable_scratchpad: bool = False
    use_out_of_context_finalizer: bool = True

    # Persistent Agentic Memory
    memory_mode: Literal["none", "read_only", "read_write_naive", "read_write_conflict_aware"] = "none"
    memory_top_k: int = 3
    memory_max_distance: float = 0.72
    use_memory_rerank: bool = True


PRESET_EXPERIMENTS: dict[str, ExperimentConfig] = {
    "E0_baseline": ExperimentConfig(
        experiment_id="E0_baseline",
        description="Naive baseline: balanced hybrid n=5, all 16+ tools injected, raw unshaped tool outputs",
        retrieval_mode="hybrid",
        dense_weight=1.0,
        sparse_weight=1.0,
        n_results=5,
        include_distractor_tools=True,
    ),
    "E1_retrieval_decomp": ExperimentConfig(
        experiment_id="E1_retrieval_decomp",
        description="Hybrid RRF Retrieval: empirical-best balanced hybrid (1:1) + clue decomposition prompt",
        retrieval_mode="hybrid",
        dense_weight=1.0,
        sparse_weight=1.0,
        n_results=5,
        enable_query_decomposition_prompt=True,
        include_distractor_tools=True,
    ),
    "E2_tool_registry": ExperimentConfig(
        experiment_id="E2_tool_registry",
        description="Dynamic Tool Registry: E1 + on-demand ToolRegistry search/binding over 20 tools",
        retrieval_mode="hybrid",
        dense_weight=1.0,
        sparse_weight=1.0,
        n_results=5,
        enable_query_decomposition_prompt=True,
        use_tool_registry=True,
        tool_registry_top_k=4,
        include_distractor_tools=True,
    ),
    "E3_shaping_pruning": ExperimentConfig(
        experiment_id="E3_shaping_pruning",
        description="Context Shaping & Pruning: E2 + query-focused excerpt shaping + doc dedup + turn pruning hooks",
        retrieval_mode="hybrid",
        dense_weight=1.0,
        sparse_weight=1.0,
        n_results=5,
        enable_query_decomposition_prompt=True,
        use_tool_registry=True,
        tool_registry_top_k=4,
        include_distractor_tools=True,
        enable_context_shaping=True,
        shaping_max_chars_per_doc=2400,
        enable_pruning_hook=True,
        prune_after_turns=4,
        dedup_docs=True,
    ),
    "E3_dense_only": ExperimentConfig(
        experiment_id="E3_dense_only",
        description="E2E Search Isolation: E3 harness restricted to dense semantic_search only",
        retrieval_mode="dense",
        dense_weight=1.0,
        sparse_weight=0.0,
        n_results=5,
        enable_query_decomposition_prompt=True,
        restrict_search_tool_to_mode=True,
        use_tool_registry=True,
        tool_registry_top_k=4,
        include_distractor_tools=True,
        enable_context_shaping=True,
        shaping_max_chars_per_doc=2400,
        enable_pruning_hook=True,
        prune_after_turns=4,
        dedup_docs=True,
    ),
    "E3_sparse_only": ExperimentConfig(
        experiment_id="E3_sparse_only",
        description="E2E Search Isolation: E3 harness restricted to BM25 sparse_search only",
        retrieval_mode="sparse",
        dense_weight=0.0,
        sparse_weight=1.0,
        n_results=5,
        enable_query_decomposition_prompt=True,
        restrict_search_tool_to_mode=True,
        use_tool_registry=True,
        tool_registry_top_k=4,
        include_distractor_tools=True,
        enable_context_shaping=True,
        shaping_max_chars_per_doc=2400,
        enable_pruning_hook=True,
        prune_after_turns=4,
        dedup_docs=True,
    ),
    "E4a_compaction": ExperimentConfig(
        experiment_id="E4a_compaction",
        description="Context Compaction: E3 + threshold-triggered Out-of-Context structured summarization",
        retrieval_mode="hybrid",
        dense_weight=1.0,
        sparse_weight=1.0,
        n_results=5,
        enable_query_decomposition_prompt=True,
        use_tool_registry=True,
        tool_registry_top_k=4,
        include_distractor_tools=True,
        enable_context_shaping=True,
        shaping_max_chars_per_doc=2400,
        enable_pruning_hook=True,
        prune_after_turns=4,
        dedup_docs=True,
        enable_compaction=True,
        compaction_token_threshold=8000,
    ),
    "E4b_scratchpad": ExperimentConfig(
        experiment_id="E4b_scratchpad",
        description="External Scratchpad: E3 + active structured external working notebook",
        retrieval_mode="hybrid",
        dense_weight=1.0,
        sparse_weight=1.0,
        n_results=5,
        enable_query_decomposition_prompt=True,
        use_tool_registry=True,
        tool_registry_top_k=4,
        include_distractor_tools=True,
        enable_context_shaping=True,
        shaping_max_chars_per_doc=2400,
        enable_pruning_hook=True,
        prune_after_turns=4,
        dedup_docs=True,
        enable_scratchpad=True,
    ),
    "E4_full": ExperimentConfig(
        experiment_id="E4_full",
        description="Full-Stack Harness: Hybrid RRF + ToolRegistry + Shaping + Pruning + Compaction linked to Scratchpad",
        retrieval_mode="hybrid",
        dense_weight=1.0,
        sparse_weight=1.0,
        n_results=5,
        enable_query_decomposition_prompt=True,
        use_tool_registry=True,
        tool_registry_top_k=4,
        include_distractor_tools=True,
        enable_context_shaping=True,
        shaping_max_chars_per_doc=2400,
        enable_pruning_hook=True,
        prune_after_turns=4,
        dedup_docs=True,
        enable_compaction=True,
        compaction_token_threshold=8000,
        enable_scratchpad=True,
    ),
    "E4_tuned": ExperimentConfig(
        experiment_id="E4_tuned",
        description="Tuned full stack: Hybrid RRF + ToolRegistry + Shaping + Pruning + guarded single-trigger Compaction (threshold=9000, keep 4 msgs, passive Scratchpad auto-offload)",
        retrieval_mode="hybrid",
        dense_weight=1.0,
        sparse_weight=1.0,
        n_results=5,
        enable_query_decomposition_prompt=True,
        use_tool_registry=True,
        tool_registry_top_k=4,
        include_distractor_tools=True,
        enable_context_shaping=True,
        shaping_max_chars_per_doc=2400,
        enable_pruning_hook=True,
        prune_after_turns=4,
        dedup_docs=True,
        enable_compaction=True,
        compaction_token_threshold=9000,
        compaction_keep_recent_messages=4,
        compaction_max_triggers=1,
        enable_scratchpad=False,
    ),
    "E5_no_memory": ExperimentConfig(
        experiment_id="E5_no_memory",
        description="Memory Control: E3 without persistent memory across sessions",
        retrieval_mode="hybrid",
        dense_weight=1.0,
        sparse_weight=1.0,
        n_results=5,
        enable_query_decomposition_prompt=True,
        use_tool_registry=True,
        tool_registry_top_k=4,
        include_distractor_tools=True,
        enable_context_shaping=True,
        enable_pruning_hook=True,
        dedup_docs=True,
        memory_mode="none",
    ),
    "E5_read_only": ExperimentConfig(
        experiment_id="E5_read_only",
        description="Read-Only Memory: E3 + 4-factor reranked cross-session memory retrieval",
        retrieval_mode="hybrid",
        dense_weight=1.0,
        sparse_weight=1.0,
        n_results=5,
        enable_query_decomposition_prompt=True,
        use_tool_registry=True,
        tool_registry_top_k=4,
        include_distractor_tools=True,
        enable_context_shaping=True,
        enable_pruning_hook=True,
        dedup_docs=True,
        memory_mode="read_only",
    ),
    "E5_read_write_naive": ExperimentConfig(
        experiment_id="E5_read_write_naive",
        description="Naive Memory Ablation: E3 + append-only memory write without conflict reconciliation",
        retrieval_mode="hybrid",
        dense_weight=1.0,
        sparse_weight=1.0,
        n_results=5,
        enable_query_decomposition_prompt=True,
        use_tool_registry=True,
        tool_registry_top_k=4,
        include_distractor_tools=True,
        enable_context_shaping=True,
        enable_pruning_hook=True,
        dedup_docs=True,
        memory_mode="read_write_naive",
    ),
    "E5_read_write": ExperimentConfig(
        experiment_id="E5_read_write",
        description="Conflict-Aware Memory: E3 + read/write memory with Phase-2 reconciliation (override/superseded)",
        retrieval_mode="hybrid",
        dense_weight=1.0,
        sparse_weight=1.0,
        n_results=5,
        enable_query_decomposition_prompt=True,
        use_tool_registry=True,
        tool_registry_top_k=4,
        include_distractor_tools=True,
        enable_context_shaping=True,
        enable_pruning_hook=True,
        dedup_docs=True,
        memory_mode="read_write_conflict_aware",
    ),
}
