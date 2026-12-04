"""20-tool catalog implementing 4-part tool anatomy and dynamic ToolRegistry evaluation."""

from __future__ import annotations

import json
import math
import re
import statistics
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field

from ..config import ExperimentConfig
from ..retrieval.hybrid_search import HybridSearchEngine
from ..retrieval.store import LocalCorpusStore


class ToolExecutionError(RuntimeError):
    """Raised when a tool receives invalid arguments or hits a guard condition."""


def _simplify_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Strip Pydantic metadata like title/$defs that Gemini FunctionDeclaration rejects."""
    defs = schema.get("$defs", {})

    def _clean(node: Any, is_properties_map: bool = False) -> Any:
        if isinstance(node, list):
            return [_clean(item, is_properties_map=False) for item in node]
        if not isinstance(node, dict):
            return node
        if is_properties_map:
            return {prop_name: _clean(prop_schema, is_properties_map=False) for prop_name, prop_schema in node.items()}
        if "$ref" in node:
            ref_name = node["$ref"].split("/")[-1]
            if ref_name in defs:
                return _clean(defs[ref_name], is_properties_map=False)
        cleaned: dict[str, Any] = {}
        for k, v in node.items():
            if k in {"title", "$defs", "default", "additionalProperties"}:
                continue
            cleaned[k] = _clean(v, is_properties_map=(k == "properties"))
        return cleaned

    out = _clean(schema, is_properties_map=False)
    if "type" not in out:
        out["type"] = "object"
    return out


class BaseTool:
    """Base class implementing the 4-part tool anatomy: definition, input, implementation, output."""

    name: str
    description: str
    category: Literal["research", "context", "memory", "meta", "distractor"] = "research"
    input_model: type[BaseModel]

    def to_json_schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": _simplify_json_schema(self.input_model.model_json_schema()),
        }

    def run(self, **kwargs: Any) -> dict[str, Any]:
        validated = self.input_model(**kwargs)
        return self._execute(validated)

    def _execute(self, params: BaseModel) -> dict[str, Any]:
        raise NotImplementedError


# --- Core Research Tools ---

class _HybridSearchInput(BaseModel):
    dense_query: str = Field(description="Natural-language semantic query describing concepts and relationships.")
    sparse_query: str = Field(description="Exact keywords, names, years, or identifiers for BM25 matching.")
    n_results: int = Field(default=5, description="Maximum number of documents to return (1-10).")
    current_objective: str = Field(default="", description="Brief reasoning note explaining what clue this search verifies.")


class HybridSearchTool(BaseTool):
    name = "hybrid_search"
    description = (
        "Run hybrid dense+BM25 RRF search across the research corpus. "
        "Provide both conceptual dense_query and exact-term sparse_query."
    )
    category = "research"
    input_model = _HybridSearchInput

    def __init__(self, engine: HybridSearchEngine, config: ExperimentConfig) -> None:
        self._engine = engine
        self._config = config

    def _execute(self, params: _HybridSearchInput) -> dict[str, Any]:
        k = max(1, min(10, int(params.n_results or self._config.n_results)))
        hits = self._engine.search(
            dense_query=params.dense_query,
            sparse_query=params.sparse_query,
            mode=self._config.retrieval_mode,
            dense_weight=self._config.dense_weight,
            sparse_weight=self._config.sparse_weight,
            n_results=k,
            n_candidates=self._config.n_candidates,
        )
        return {
            "documents_found": len(hits),
            "current_objective": params.current_objective,
            "results": [
                {
                    "doc_id": h.docid,
                    "rrf_score": h.rrf_score,
                    "url": h.url,
                    "metadata": h.metadata,
                    "content": h.text,
                }
                for h in hits
            ],
        }


class _SingleQueryInput(BaseModel):
    query: str = Field(description="Search query string.")
    n_results: int = Field(default=5, description="Maximum number of documents to return.")


class DenseSearchTool(BaseTool):
    name = "dense_search"
    description = "Run semantic vector search using embeddings for conceptual matching without keyword matching."
    category = "research"
    input_model = _SingleQueryInput

    def __init__(self, engine: HybridSearchEngine) -> None:
        self._engine = engine

    def _execute(self, params: _SingleQueryInput) -> dict[str, Any]:
        hits = self._engine.search(dense_query=params.query, mode="dense", n_results=max(1, min(10, params.n_results)))
        return {
            "documents_found": len(hits),
            "results": [{"doc_id": h.docid, "score": h.dense_score, "url": h.url, "content": h.text} for h in hits],
        }


class SparseSearchTool(BaseTool):
    name = "sparse_search"
    description = "Run BM25 lexical keyword search for exact proper nouns, titles, years, and rare identifiers."
    category = "research"
    input_model = _SingleQueryInput

    def __init__(self, engine: HybridSearchEngine) -> None:
        self._engine = engine

    def _execute(self, params: _SingleQueryInput) -> dict[str, Any]:
        hits = self._engine.search(sparse_query=params.query, mode="sparse", n_results=max(1, min(10, params.n_results)))
        return {
            "documents_found": len(hits),
            "results": [{"doc_id": h.docid, "score": h.sparse_score, "url": h.url, "content": h.text} for h in hits],
        }


class _ReadDocSectionInput(BaseModel):
    docid: str = Field(description="Exact document identifier (doc_id) to inspect.")
    start_char: int = Field(default=0, description="Character offset to begin reading from.")
    max_chars: int = Field(default=2500, description="Maximum characters to return from this offset.")


class ReadDocumentSectionTool(BaseTool):
    name = "read_document_section"
    description = "Read a targeted character slice of a known document by doc_id (useful after pruning or truncation)."
    category = "research"
    input_model = _ReadDocSectionInput

    def __init__(self, store: LocalCorpusStore) -> None:
        self._store = store

    def _execute(self, params: _ReadDocSectionInput) -> dict[str, Any]:
        doc = self._store.get_document(params.docid)
        if doc is None:
            return {"error": f"Document '{params.docid}' not found."}
        start = max(0, params.start_char)
        limit = max(200, min(6000, params.max_chars))
        slice_text = doc.text[start : start + limit]
        return {
            "doc_id": doc.docid,
            "url": doc.url,
            "total_chars": len(doc.text),
            "start_char": start,
            "end_char": start + len(slice_text),
            "content": slice_text,
        }


class _SearchWithinDocInput(BaseModel):
    docid: str = Field(description="Document ID to scan internally.")
    pattern: str = Field(description="Keyword or regex pattern to locate inside the document.")
    max_matches: int = Field(default=5, description="Maximum local windows to return.")


class SearchWithinDocumentTool(BaseTool):
    name = "search_within_document"
    description = "Search for an exact keyword or regex inside a single doc_id and return surrounding snippets."
    category = "research"
    input_model = _SearchWithinDocInput

    def __init__(self, store: LocalCorpusStore) -> None:
        self._store = store

    def _execute(self, params: _SearchWithinDocInput) -> dict[str, Any]:
        matches = self._store.search_within_document(params.docid, params.pattern, max_matches=params.max_matches)
        return {"doc_id": params.docid, "matches_found": len(matches), "matches": matches}


class _ExtractDatesInput(BaseModel):
    text: str = Field(description="Passage text to scan for years, dates, and capitalized named entities.")
    focus_terms: list[str] = Field(default_factory=list, description="Optional anchor terms to highlight alongside dates.")


class ExtractDatesAndEntitiesTool(BaseTool):
    name = "extract_dates_and_entities"
    description = "Extract explicit years, ISO/text dates, and capitalized entity spans from a passage."
    category = "research"
    input_model = _ExtractDatesInput

    def _execute(self, params: _ExtractDatesInput) -> dict[str, Any]:
        years = sorted(set(re.findall(r"\b(?:19|20)\d{2}\b", params.text)))
        entities = sorted(set(re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3}\b", params.text)))[:25]
        matched_focus = [t for t in params.focus_terms if t.lower() in params.text.lower()]
        return {"years": years, "candidate_entities": entities, "matched_focus_terms": matched_focus}


class _CompareClaimsInput(BaseModel):
    docid_a: str = Field(description="First document ID.")
    claim_a: str = Field(description="Claim stated in docid_a.")
    docid_b: str = Field(description="Second document ID.")
    claim_b: str = Field(description="Potentially conflicting claim stated in docid_b.")


class CompareEvidenceClaimsTool(BaseTool):
    name = "compare_evidence_claims"
    description = "Compare metadata timestamps, authority tags, and deprecation markers between two conflicting documents."
    category = "research"
    input_model = _CompareClaimsInput

    def __init__(self, store: LocalCorpusStore) -> None:
        self._store = store

    def _execute(self, params: _CompareClaimsInput) -> dict[str, Any]:
        doc_a = self._store.get_document(params.docid_a)
        doc_b = self._store.get_document(params.docid_b)
        return {
            "doc_a": {"doc_id": params.docid_a, "found": doc_a is not None, "metadata": doc_a.metadata if doc_a else {}, "claim": params.claim_a},
            "doc_b": {"doc_id": params.docid_b, "found": doc_b is not None, "metadata": doc_b.metadata if doc_b else {}, "claim": params.claim_b},
        }


class _VerifyCitationInput(BaseModel):
    docid: str = Field(description="Document ID to verify against.")
    claim_keywords: list[str] = Field(description="Keywords or entity names that must appear in the document.")


class VerifyCitationTool(BaseTool):
    name = "verify_citation"
    description = "Verify whether a cited doc_id actually exists in the corpus and contains the expected claim keywords."
    category = "research"
    input_model = _VerifyCitationInput

    def __init__(self, store: LocalCorpusStore) -> None:
        self._store = store

    def _execute(self, params: _VerifyCitationInput) -> dict[str, Any]:
        doc = self._store.get_document(params.docid)
        if doc is None:
            return {"doc_id": params.docid, "exists": False, "supported": False}
        low = doc.text.lower()
        present = [kw for kw in params.claim_keywords if kw.lower() in low]
        missing = [kw for kw in params.claim_keywords if kw.lower() not in low]
        return {"doc_id": params.docid, "exists": True, "present_keywords": present, "missing_keywords": missing, "supported": len(missing) == 0}


# --- Context & Memory Tools ---

class _ReadScratchpadInput(BaseModel):
    section: str = Field(default="all", description="Section to read: all, confirmed_facts, open_clues, candidate_answers, dead_ends.")
    saved_call_path: str = Field(default="", description="Optional saved tool-call artifact path created during compaction.")


class ReadScratchpadTool(BaseTool):
    name = "read_scratchpad"
    description = "Read the structured research scratchpad or retrieve a saved compacted tool output by verified path."
    category = "context"
    input_model = _ReadScratchpadInput

    def __init__(self, scratchpad_reader: Callable[[str, str], dict[str, Any]]) -> None:
        self._reader = scratchpad_reader

    def _execute(self, params: _ReadScratchpadInput) -> dict[str, Any]:
        return self._reader(params.section, params.saved_call_path)


class _UpdateScratchpadInput(BaseModel):
    confirmed_facts: list[str] = Field(default_factory=list, description="Newly verified facts with [doc_id] citation.")
    open_clues: list[str] = Field(default_factory=list, description="Remaining unverified clues to investigate.")
    candidate_answers: list[str] = Field(default_factory=list, description="Candidate answers under evaluation.")
    dead_ends: list[str] = Field(default_factory=list, description="Ruled-out entities or empty queries.")


class UpdateScratchpadTool(BaseTool):
    name = "update_scratchpad"
    description = "Record verified facts (with doc_ids), open clues, candidate answers, and dead ends to the external scratchpad."
    category = "context"
    input_model = _UpdateScratchpadInput

    def __init__(self, scratchpad_updater: Callable[[dict[str, list[str]]], dict[str, Any]]) -> None:
        self._updater = scratchpad_updater

    def _execute(self, params: _UpdateScratchpadInput) -> dict[str, Any]:
        return self._updater(
            {
                "confirmed_facts": params.confirmed_facts,
                "open_clues": params.open_clues,
                "candidate_answers": params.candidate_answers,
                "dead_ends": params.dead_ends,
            }
        )


class _SearchMemoryInput(BaseModel):
    query: str = Field(description="Natural-language query for prior user preferences, domain facts, or session findings.")
    n_results: int = Field(default=3, description="Maximum memory records to retrieve.")


class SearchMemoryTool(BaseTool):
    name = "search_memory"
    description = "Search persistent cross-session memories (user preferences, prior research findings, entity facts)."
    category = "memory"
    input_model = _SearchMemoryInput

    def __init__(self, memory_search_fn: Callable[[str, int], dict[str, Any]]) -> None:
        self._search_fn = memory_search_fn

    def _execute(self, params: _SearchMemoryInput) -> dict[str, Any]:
        return self._search_fn(params.query, params.n_results)


class _SaveMemoryInput(BaseModel):
    content: str = Field(description="Standalone fact or user preference to persist across sessions.")
    memory_type: Literal["fact", "rule", "artifact"] = Field(default="fact", description="Memory category.")
    source: Literal["user_direct", "user_indirect", "model"] = Field(default="model", description="Provenance of memory.")


class SaveMemoryTool(BaseTool):
    name = "save_memory"
    description = "Persist an important standalone user preference or verified finding into long-term memory."
    category = "memory"
    input_model = _SaveMemoryInput

    def __init__(self, memory_save_fn: Callable[[str, str, str], dict[str, Any]]) -> None:
        self._save_fn = memory_save_fn

    def _execute(self, params: _SaveMemoryInput) -> dict[str, Any]:
        return self._save_fn(params.content, params.memory_type, params.source)


# --- Realistic Distractor Tools (for Tool Registry schema-bloat & mis-selection benchmarking) ---

class _CurrencyInput(BaseModel):
    amount: float = Field(description="Numeric amount to convert.")
    from_currency: str = Field(description="Source 3-letter currency code, e.g. USD.")
    to_currency: str = Field(description="Target 3-letter currency code, e.g. EUR.")


class ConvertCurrencyTool(BaseTool):
    name = "convert_currency"
    description = "Convert monetary amounts between major fiat currencies using fixed reference FX rates."
    category = "distractor"
    input_model = _CurrencyInput

    def _execute(self, params: _CurrencyInput) -> dict[str, Any]:
        rates = {"USD": 1.0, "EUR": 0.92, "GBP": 0.79, "JPY": 150.0, "CNY": 7.2}
        src = rates.get(params.from_currency.upper(), 1.0)
        dst = rates.get(params.to_currency.upper(), 1.0)
        return {"converted_amount": round(params.amount / src * dst, 4), "currency": params.to_currency.upper()}


class _InterestInput(BaseModel):
    principal: float = Field(description="Initial principal amount.")
    annual_rate: float = Field(description="Annual interest rate as decimal, e.g. 0.05.")
    years: int = Field(description="Number of compounding years.")


class CalculateCompoundInterestTool(BaseTool):
    name = "calculate_compound_interest"
    description = "Compute future financial value under annual compound interest."
    category = "distractor"
    input_model = _InterestInput

    def _execute(self, params: _InterestInput) -> dict[str, Any]:
        val = params.principal * math.pow(1.0 + params.annual_rate, params.years)
        return {"future_value": round(val, 2)}


class _BibtexInput(BaseModel):
    author: str = Field(description="Author name.")
    title: str = Field(description="Publication title.")
    year: int = Field(description="Publication year.")
    venue: str = Field(default="Journal", description="Journal or publisher.")


class FormatBibtexTool(BaseTool):
    name = "format_bibtex"
    description = "Format bibliographic fields into a standard BibTeX citation entry."
    category = "distractor"
    input_model = _BibtexInput

    def _execute(self, params: _BibtexInput) -> dict[str, Any]:
        key = re.sub(r"[^a-zA-Z0-9]", "", params.author.split()[-1]) + str(params.year)
        return {"bibtex": f"@article{{{key}, author={{{params.author}}}, title={{{params.title}}}, year={{{params.year}}}, journal={{{params.venue}}}}}"}


class _CronInput(BaseModel):
    expression: str = Field(description="5-field cron schedule expression.")


class ParseCronExpressionTool(BaseTool):
    name = "parse_cron_expression"
    description = "Parse a 5-field Unix cron schedule string into human-readable field meanings."
    category = "distractor"
    input_model = _CronInput

    def _execute(self, params: _CronInput) -> dict[str, Any]:
        parts = params.expression.split()
        labels = ["minute", "hour", "day_of_month", "month", "day_of_week"]
        return {"fields": dict(zip(labels, parts))}


class _IsoCountryInput(BaseModel):
    code: str = Field(description="2-letter ISO-3166 country code.")


class TranslateIsoCountryCodeTool(BaseTool):
    name = "translate_iso_country_code"
    description = "Translate a 2-letter ISO country code to full English country name."
    category = "distractor"
    input_model = _IsoCountryInput

    def _execute(self, params: _IsoCountryInput) -> dict[str, Any]:
        table = {"US": "United States", "GB": "United Kingdom", "ES": "Spain", "FR": "France", "DE": "Germany", "JP": "Japan", "CN": "China"}
        return {"code": params.code.upper(), "country": table.get(params.code.upper(), "Unknown")}


class _StatsInput(BaseModel):
    values: list[float] = Field(description="List of numeric observations.")


class ComputeStatisticsSummaryTool(BaseTool):
    name = "compute_statistics_summary"
    description = "Compute mean, median, min, max, and sample standard deviation for a list of numbers."
    category = "distractor"
    input_model = _StatsInput

    def _execute(self, params: _StatsInput) -> dict[str, Any]:
        if not params.values:
            return {"error": "Empty values list."}
        return {
            "count": len(params.values),
            "mean": round(statistics.mean(params.values), 4),
            "median": round(statistics.median(params.values), 4),
            "min": min(params.values),
            "max": max(params.values),
        }


class _RegexInput(BaseModel):
    pattern: str = Field(description="Regular expression pattern.")
    sample_text: str = Field(description="Text to test against the regex.")


class CheckRegexMatchTool(BaseTool):
    name = "check_regex_match"
    description = "Test whether an arbitrary regular expression matches a given string snippet."
    category = "distractor"
    input_model = _RegexInput

    def _execute(self, params: _RegexInput) -> dict[str, Any]:
        matches = re.findall(params.pattern, params.sample_text)
        return {"matched": len(matches) > 0, "matches": matches[:10]}


class _TimelineEvent(BaseModel):
    year: str = Field(description="Year or date label.")
    event: str = Field(description="Brief event description.")


class _TimelineInput(BaseModel):
    events: list[_TimelineEvent] = Field(description="List of dated events to sort into a markdown table.")


class GenerateTimelineTableTool(BaseTool):
    name = "generate_timeline_table"
    description = "Format a list of dated events into a chronologically sorted Markdown timeline table."
    category = "distractor"
    input_model = _TimelineInput

    def _execute(self, params: _TimelineInput) -> dict[str, Any]:
        rows = sorted(params.events, key=lambda x: str(x.year))
        lines = ["| Year | Event |", "|---|---|"] + [f"| {r.year} | {r.event} |" for r in rows]
        return {"markdown_table": "\n".join(lines)}


def build_tool_catalog(
    *,
    config: ExperimentConfig,
    store: LocalCorpusStore,
    search_engine: HybridSearchEngine,
    scratchpad_reader: Callable[[str, str], dict[str, Any]] | None = None,
    scratchpad_updater: Callable[[dict[str, list[str]]], dict[str, Any]] | None = None,
    memory_search_fn: Callable[[str, int], dict[str, Any]] | None = None,
    memory_save_fn: Callable[[str, str, str], dict[str, Any]] | None = None,
) -> list[BaseTool]:
    """Build the full active tool list according to ExperimentConfig switches."""
    if config.restrict_search_tool_to_mode:
        if config.retrieval_mode == "dense":
            search_tools: list[BaseTool] = [DenseSearchTool(search_engine)]
        elif config.retrieval_mode == "sparse":
            search_tools = [SparseSearchTool(search_engine)]
        else:
            search_tools = [HybridSearchTool(search_engine, config)]
    else:
        search_tools = [
            HybridSearchTool(search_engine, config),
            DenseSearchTool(search_engine),
            SparseSearchTool(search_engine),
        ]

    tools: list[BaseTool] = [
        *search_tools,
        ReadDocumentSectionTool(store),
        SearchWithinDocumentTool(store),
        ExtractDatesAndEntitiesTool(),
        CompareEvidenceClaimsTool(store),
        VerifyCitationTool(store),
    ]
    if config.enable_scratchpad and scratchpad_reader and scratchpad_updater:
        tools.extend([ReadScratchpadTool(scratchpad_reader), UpdateScratchpadTool(scratchpad_updater)])
    if config.memory_mode != "none" and memory_search_fn:
        tools.append(SearchMemoryTool(memory_search_fn))
    if config.memory_mode in {"read_write_naive", "read_write_conflict_aware"} and memory_save_fn:
        tools.append(SaveMemoryTool(memory_save_fn))
    if config.include_distractor_tools:
        tools.extend(
            [
                ConvertCurrencyTool(),
                CalculateCompoundInterestTool(),
                FormatBibtexTool(),
                ParseCronExpressionTool(),
                TranslateIsoCountryCodeTool(),
                ComputeStatisticsSummaryTool(),
                CheckRegexMatchTool(),
                GenerateTimelineTableTool(),
            ]
        )
    return tools
