"""Strict Pydantic v2 schemas for the dynamic package atlas & MCP server."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


SymbolKind = Literal["module", "class", "config", "function", "method", "constant"]


class AtlasBaseModel(BaseModel):
    """Shared strict base configuration for all Atlas models."""

    model_config = ConfigDict(extra="forbid", frozen=False)


class ConfigFieldSpec(AtlasBaseModel):
    """A single field on a ``.Config`` / dataclass / Fig configuration class."""

    name: str
    annotation: str = ""
    default: str = "<required>"
    required: bool = False
    inherited_from: str = ""
    docstring: str = ""


class MethodSpec(AtlasBaseModel):
    """Public or dunder-call method defined on a class."""

    name: str
    signature: str = "()"
    summary: str = ""
    lineno: int = 0
    decorators: list[str] = Field(default_factory=list)


class SymbolSpec(AtlasBaseModel):
    """Indexed class, function, config, or constant discovered dynamically."""

    package: str
    module: str
    name: str
    qualname: str
    kind: SymbolKind
    import_stmt: str
    file_path: str
    lineno: int = 0
    end_lineno: int = 0
    signature: str = ""
    bases: list[str] = Field(default_factory=list)
    summary: str = ""
    docstring: str = ""
    exported: bool = False
    is_makeable: bool = False
    config_fields: list[ConfigFieldSpec] = Field(default_factory=list)
    methods: list[MethodSpec] = Field(default_factory=list)
    runtime_note: str = ""


class ModuleSpec(AtlasBaseModel):
    """Full metadata and symbol index for a single Python module."""

    package: str
    module: str
    file_path: str
    summary: str = ""
    docstring: str = ""
    is_baseline: bool = False
    all_exports: list[str] = Field(default_factory=list)
    line_count: int = 0
    class_count: int = 0
    function_count: int = 0
    config_class_count: int = 0
    constant_count: int = 0
    symbol_keys: list[str] = Field(default_factory=list)


class ModuleSummary(AtlasBaseModel):
    """Compact module listing entry returned by ``atlas_modules``."""

    module: str
    summary: str = ""
    is_baseline: bool = False
    class_count: int = 0
    function_count: int = 0
    config_class_count: int = 0
    exports_preview: list[str] = Field(default_factory=list)


class PackageOverview(AtlasBaseModel):
    """Dynamic inventory stats for an indexed Python package."""

    package: str
    version: str = ""
    root_path: str
    total_modules: int = 0
    core_modules: int = 0
    baseline_modules: int = 0
    total_classes: int = 0
    total_functions: int = 0
    config_classes: int = 0
    constants: int = 0
    index_seconds: float = 0.0


class PackageIndex(AtlasBaseModel):
    """Complete live index of a package (no hardcoded omissions)."""

    overview: PackageOverview
    max_mtime_ns: int = 0
    modules: dict[str, ModuleSpec] = Field(default_factory=dict)
    symbols: dict[str, SymbolSpec] = Field(default_factory=dict)
    short_name_index: dict[str, list[str]] = Field(default_factory=dict)


class PackagesResult(AtlasBaseModel):
    """Response payload for ``atlas_packages``."""

    packages: list[PackageOverview]
    errors: dict[str, str] = Field(default_factory=dict)


class ModulesResult(AtlasBaseModel):
    """Paginated response payload for ``atlas_modules``."""

    package: str
    prefix: str = ""
    include_baselines: bool = False
    total: int
    offset: int
    limit: int
    has_more: bool
    modules: list[ModuleSummary]


class SearchHit(AtlasBaseModel):
    """Ranked match returned by ``atlas_search``."""

    score: float
    kind: SymbolKind
    package: str
    module: str
    qualname: str
    signature: str = ""
    summary: str = ""
    is_makeable: bool = False
    exported: bool = False
    match_reason: str = ""


class SearchResult(AtlasBaseModel):
    """Response payload for ``atlas_search``."""

    query: str
    package_filter: str = ""
    kind_filter: str = ""
    include_baselines: bool = False
    total_matches: int
    hits: list[SearchHit]


class InspectResult(AtlasBaseModel):
    """Response payload for ``atlas_inspect`` on either a module or a symbol."""

    target: str
    resolved_as: Literal["symbol", "module", "ambiguous", "not_found"]
    module_info: ModuleSpec | None = None
    module_symbols: list[SymbolSpec] = Field(default_factory=list)
    symbol: SymbolSpec | None = None
    candidates: list[SearchHit] = Field(default_factory=list)
    note: str = ""


class SourceResult(AtlasBaseModel):
    """Response payload for ``atlas_source``."""

    target: str
    resolved_target: str = ""
    file_path: str = ""
    start_line: int = 1
    end_line: int = 0
    total_lines: int = 0
    has_more: bool = False
    source: str = ""
    note: str = ""


SourceKind = Literal[
    "local",
    "pypi",
    "npm",
    "crates",
    "go",
    "github",
    "arxiv",
    "doi",
    "pdf",
    "web",
    "huggingface",
    "openapi",
    "vault",
    "custom",
]


class DocChunk(AtlasBaseModel):
    """Line-numbered section chunk extracted from docs, repos, PDFs, or arXiv papers."""

    source: str
    rel_path: str
    abs_path: str
    title: str = ""
    start_line: int = 1
    end_line: int = 1
    text: str


class DocHit(AtlasBaseModel):
    """Ranked text-chunk match returned by ``atlas_docs``."""

    score: float
    source: str
    rel_path: str
    abs_path: str
    title: str = ""
    start_line: int = 1
    end_line: int = 1
    snippet: str = ""


class IndexedSourceInfo(AtlasBaseModel):
    """Summary of one locally or remotely ingested repository, package, PDF, or doc source."""

    source: str
    kind: SourceKind
    root_path: str
    file_count: int = 0
    chunk_count: int = 0
    python_packages: list[str] = Field(default_factory=list)


class IndexSourcesResult(AtlasBaseModel):
    """Response payload for ``atlas_index``."""

    indexed: list[IndexedSourceInfo] = Field(default_factory=list)
    errors: dict[str, str] = Field(default_factory=dict)


class DocsSearchResult(AtlasBaseModel):
    """Response payload for ``atlas_docs`` / ``atlas_hybrid_search``."""

    query: str
    mode: Literal["bm25", "hybrid", "semantic", "hippo", "grep"] = "hybrid"
    source_filter: str = ""
    embedding_provider: str = ""
    reranker: str = ""
    total_matches: int = 0
    hits: list[DocHit] = Field(default_factory=list)


class ExploreResult(AtlasBaseModel):
    """Response payload for ``atlas_explore``."""

    target: str
    root_path: str = ""
    total_files: int = 0
    tree: list[str] = Field(default_factory=list)
    doc_files: list[str] = Field(default_factory=list)
    python_modules: list[str] = Field(default_factory=list)
    non_py_symbols: list[str] = Field(default_factory=list)
    cli_scripts: dict[str, str] = Field(default_factory=dict)
    note: str = ""


class RegistryHit(AtlasBaseModel):
    """Package/repository candidate returned by ``atlas_registry``."""

    ecosystem: Literal["pypi", "npm", "crates", "go", "github"]
    name: str
    version: str = ""
    description: str = ""
    url: str = ""
    index_spec: str
    score: float = 0.0


class RegistrySearchResult(AtlasBaseModel):
    """Response payload for ``atlas_registry``."""

    query: str
    ecosystem: str = "all"
    hits: list[RegistryHit] = Field(default_factory=list)
    errors: dict[str, str] = Field(default_factory=dict)


class ResearchResult(AtlasBaseModel):
    """Cross-source synthesis returned by ``atlas_research``."""

    question: str
    ingested: list[IndexedSourceInfo] = Field(default_factory=list)
    symbol_hits: list[SearchHit] = Field(default_factory=list)
    doc_hits: list[DocHit] = Field(default_factory=list)
    errors: dict[str, str] = Field(default_factory=dict)


class GrepHit(AtlasBaseModel):
    """Exact line-level regex match with surrounding context."""

    source: str
    rel_path: str
    abs_path: str
    lineno: int
    line: str
    context_before: list[str] = Field(default_factory=list)
    context_after: list[str] = Field(default_factory=list)


class GrepResult(AtlasBaseModel):
    """Response payload for ``atlas_grep``."""

    pattern: str
    source_filter: str = ""
    path_glob: str = ""
    total_matches: int = 0
    files_matched: int = 0
    hits: list[GrepHit] = Field(default_factory=list)


EdgeKind = Literal["calls", "imports", "inherits"]


class CodeNode(AtlasBaseModel):
    """AST symbol node indexed by tree-sitter across languages."""

    source: str
    rel_path: str
    abs_path: str = ""
    name: str
    qualname: str
    kind: str
    language: str
    signature: str = ""
    start_line: int
    end_line: int


class CodeEdge(AtlasBaseModel):
    """Directed relationship between two code symbols (call, import, or inheritance)."""

    source: str
    rel_path: str
    src_symbol: str
    dst_name: str
    dst_qualifier: str = ""
    edge_kind: EdgeKind
    lineno: int
    confidence: Literal["resolved", "same_file", "name_match"] = "name_match"


class RepoMapEntry(AtlasBaseModel):
    """One ranked file/symbol slice inside a Personalized PageRank repo map."""

    rank_score: float
    source: str
    rel_path: str
    language: str = ""
    symbols: list[str] = Field(default_factory=list)


class RepoMapResult(AtlasBaseModel):
    """Token-budgeted Personalized PageRank structural map (Aider / RepoGraph style)."""

    focus: list[str] = Field(default_factory=list)
    token_budget: int = 2000
    total_files_ranked: int = 0
    entries: list[RepoMapEntry] = Field(default_factory=list)
    rendered_map: str = ""


class CallersResult(AtlasBaseModel):
    """Response payload for ``atlas_callers`` (callers + callees of a symbol)."""

    symbol: str
    definitions: list[CodeNode] = Field(default_factory=list)
    callers: list[CodeEdge] = Field(default_factory=list)
    callees: list[CodeEdge] = Field(default_factory=list)


class ImpactNode(AtlasBaseModel):
    """One symbol or file transitively affected by editing a target."""

    depth: int
    source: str
    rel_path: str
    symbol: str
    via_edge: str
    lineno: int = 0
    is_test: bool = False


class ImpactResult(AtlasBaseModel):
    """Response payload for ``atlas_impact`` (ripple-effect / blast-radius graph)."""

    target: str
    max_depth: int = 2
    definitions: list[CodeNode] = Field(default_factory=list)
    affected_files: list[str] = Field(default_factory=list)
    affected_tests: list[str] = Field(default_factory=list)
    impact_nodes: list[ImpactNode] = Field(default_factory=list)


MemoryTier = Literal["scratchpad", "episodic", "fact", "procedural", "handoff"]


class MemoryEntry(AtlasBaseModel):
    """Persistent cross-agent memory record stored in local SQLite."""

    id: int = 0
    project: str = "default"
    tier: MemoryTier = "fact"
    title: str = ""
    content: str
    tags: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    agent: str = ""
    created_at: float = 0.0
    expires_at: float | None = None
    score: float = 0.0


class MemorySaveResult(AtlasBaseModel):
    """Response payload for ``atlas_memory_save``."""

    entry: MemoryEntry


class MemorySearchResult(AtlasBaseModel):
    """Response payload for ``atlas_memory_search``."""

    query: str
    project: str = ""
    tier: str = ""
    total_matches: int = 0
    entries: list[MemoryEntry] = Field(default_factory=list)


class HandoffPacket(AtlasBaseModel):
    """Structured cross-agent handoff state shared between Cursor, Claude Code, Codex, and Sagent."""

    id: int = 0
    project: str = "default"
    source_agent: str = ""
    summary: str
    plan: list[str] = Field(default_factory=list)
    edited_files: list[str] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
    next_steps: list[str] = Field(default_factory=list)
    created_at: float = 0.0


class HandoffResult(AtlasBaseModel):
    """Response payload for ``atlas_handoff``."""

    action: Literal["saved", "loaded", "empty"]
    handoff: HandoffPacket | None = None
    history_count: int = 0


class OracleCitation(AtlasBaseModel):
    """Exact line-cited evidence snippet gathered by ``atlas_oracle``."""

    cite_id: str
    origin: Literal["code_symbol", "hybrid_doc", "hippo_ppr", "code_graph", "memory", "web"]
    source: str
    location: str
    score: float = 0.0
    snippet: str = ""


class OracleResult(AtlasBaseModel):
    """Multi-hop deep research evidence tree returned by ``atlas_oracle``."""

    question: str
    sub_queries: list[str] = Field(default_factory=list)
    scope: list[str] = Field(default_factory=list)
    embedding_provider: str = ""
    web_provider: str = ""
    citations: list[OracleCitation] = Field(default_factory=list)
    related_symbols: list[str] = Field(default_factory=list)
    memory_hits: list[MemoryEntry] = Field(default_factory=list)
    synthesis: str = ""
    errors: dict[str, str] = Field(default_factory=dict)


class GitCommitEntry(AtlasBaseModel):
    """One commit summary extracted from local git history."""

    sha: str
    author: str
    date: str
    subject: str
    files_changed: list[str] = Field(default_factory=list)


class GitContextResult(AtlasBaseModel):
    """Recent git history, file diffs, and optional blame returned by ``atlas_git_context``."""

    repo_root: str = ""
    target: str = ""
    branch: str = ""
    commits: list[GitCommitEntry] = Field(default_factory=list)
    blame_excerpt: str = ""
    diff_excerpt: str = ""
    note: str = ""
