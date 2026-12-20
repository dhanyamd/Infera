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


SourceKind = Literal["local", "pypi", "npm", "crates", "github", "arxiv", "pdf", "web"]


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
    """Response payload for ``atlas_docs``."""

    query: str
    mode: Literal["bm25", "grep"] = "bm25"
    source_filter: str = ""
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
