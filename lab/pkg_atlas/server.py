"""Production MCP stdio server exposing the dynamic Pydantic package atlas.

Tool inputs use flat primitive types (``str``, ``int``, ``bool``) validated
internally via Pydantic v2 request/response models. This guarantees ``inputSchema``
contains zero ``$defs`` or ``$ref`` nodes so Gemini, Claude, and sagent accept
every declaration natively while maintaining strict Pydantic validation.
"""

from __future__ import annotations

import argparse
import threading
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from lab.pkg_atlas.indexer import get_atlas
from lab.pkg_atlas.models import (
    AtlasBaseModel,
    CallersResult,
    DocsSearchResult,
    ExploreResult,
    GitContextResult,
    GrepResult,
    HandoffResult,
    ImpactResult,
    IndexSourcesResult,
    InspectResult,
    MemorySaveResult,
    MemorySearchResult,
    MemoryTier,
    ModulesResult,
    OracleResult,
    PackagesResult,
    RegistrySearchResult,
    RepoMapResult,
    ResearchResult,
    SearchResult,
    SourceResult,
)


mcp = MCPServer("pkg-atlas")


class _PackagesArgs(AtlasBaseModel):
    extra_packages: str = Field(default="")


class _IndexArgs(AtlasBaseModel):
    sources: str = Field(min_length=1)
    label: str = Field(default="")
    max_pages: int = Field(default=10, ge=1, le=50)
    refresh: bool = Field(default=False)


class _DocsArgs(AtlasBaseModel):
    query: str = Field(min_length=1)
    source: str = Field(default="")
    mode: str = Field(default="hybrid")
    limit: int = Field(default=10, ge=1, le=50)


class _ExploreArgs(AtlasBaseModel):
    target: str = Field(default="")
    depth: int = Field(default=2, ge=1, le=5)


class _RegistryArgs(AtlasBaseModel):
    query: str = Field(min_length=1)
    ecosystem: str = Field(default="all")
    limit: int = Field(default=10, ge=1, le=25)


class _ResearchArgs(AtlasBaseModel):
    question: str = Field(min_length=1)
    sources: str = Field(default="")
    limit: int = Field(default=8, ge=1, le=25)


class _ModulesArgs(AtlasBaseModel):
    package: str = Field(default="")
    prefix: str = Field(default="")
    include_baselines: bool = Field(default=False)
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=80, ge=1, le=250)


class _SearchArgs(AtlasBaseModel):
    query: str = Field(min_length=1)
    package: str = Field(default="")
    kind: str = Field(default="")
    include_baselines: bool = Field(default=False)
    limit: int = Field(default=25, ge=1, le=100)


class _InspectArgs(AtlasBaseModel):
    target: str = Field(min_length=1)
    include_inherited_config: bool = Field(default=True)
    include_methods: bool = Field(default=True)
    response_format: str = Field(default="markdown")


class _SourceArgs(AtlasBaseModel):
    target: str = Field(min_length=1)
    start_line: int = Field(default=1, ge=1)
    line_count: int = Field(default=120, ge=1, le=300)


class _GrepArgs(AtlasBaseModel):
    pattern: str = Field(min_length=1)
    source: str = Field(default="")
    path_glob: str = Field(default="")
    context_lines: int = Field(default=2, ge=0, le=6)
    case_sensitive: bool = Field(default=False)
    limit: int = Field(default=40, ge=1, le=100)


class _CallersArgs(AtlasBaseModel):
    symbol: str = Field(min_length=1)
    source: str = Field(default="")
    limit: int = Field(default=40, ge=1, le=100)


class _ImpactArgs(AtlasBaseModel):
    target: str = Field(min_length=1)
    max_depth: int = Field(default=2, ge=1, le=5)
    source: str = Field(default="")
    limit: int = Field(default=60, ge=1, le=150)


class _MemorySaveArgs(AtlasBaseModel):
    content: str = Field(min_length=1)
    title: str = Field(default="")
    project: str = Field(default="default")
    tier: MemoryTier = Field(default="fact")
    tags: str = Field(default="")
    citations: str = Field(default="")
    agent: str = Field(default="")
    ttl_seconds: float = Field(default=0.0, ge=0.0)


class _MemorySearchArgs(AtlasBaseModel):
    query: str = Field(default="")
    project: str = Field(default="")
    tier: str = Field(default="")
    limit: int = Field(default=10, ge=1, le=50)


class _HandoffArgs(AtlasBaseModel):
    action: str = Field(default="load")
    project: str = Field(default="default")
    source_agent: str = Field(default="")
    summary: str = Field(default="")
    plan: str = Field(default="")
    edited_files: str = Field(default="")
    open_questions: str = Field(default="")
    next_steps: str = Field(default="")


class _OracleArgs(AtlasBaseModel):
    question: str = Field(min_length=1)
    sources: str = Field(default="")
    project: str = Field(default="")
    include_web: bool = Field(default=False)
    synthesize: bool = Field(default=False)
    max_hops: int = Field(default=3, ge=1, le=5)
    limit: int = Field(default=12, ge=1, le=30)


class _GitContextArgs(AtlasBaseModel):
    target: str = Field(default="")
    repo_path: str = Field(default="")
    limit: int = Field(default=12, ge=1, le=40)
    include_diff: bool = Field(default=True)
    blame_lines: str = Field(default="")


class _RepoMapArgs(AtlasBaseModel):
    focus: str = Field(default="")
    token_budget: int = Field(default=2000, ge=200, le=12000)
    source: str = Field(default="")


def _format_packages(res: PackagesResult) -> str:
    lines = ["# Indexed Python Packages (Dynamic Live Introspection)"]
    for ov in res.packages:
        ver = f" v{ov.version}" if ov.version else ""
        lines.append(
            f"- **{ov.package}{ver}**: {ov.core_modules} core modules, "
            f"{ov.baseline_modules} baseline modules, {ov.total_classes} classes, "
            f"{ov.config_classes} .Config classes, {ov.total_functions} functions, "
            f"{ov.constants} type aliases (indexed in {ov.index_seconds}s)"
        )
        lines.append(f"  root: `{ov.root_path}`")
    if res.errors:
        lines.append("\nErrors:")
        for k, v in res.errors.items():
            lines.append(f"- `{k}`: {v}")
    lines.append(
        "\nWorkflow: call `atlas_modules` -> `atlas_search` -> `atlas_inspect` -> `atlas_source`."
    )
    return "\n".join(lines)


def _format_modules(res: ModulesResult) -> str:
    lines = [
        f"# {res.package} Modules (showing {res.offset + 1}-{res.offset + len(res.modules)} "
        f"of {res.total}, prefix={res.prefix or '*'}, include_baselines={res.include_baselines})"
    ]
    for m in res.modules:
        exp = f" exports=[{', '.join(m.exports_preview)}]" if m.exports_preview else ""
        lines.append(
            f"- `{m.module}` ({m.class_count} cls, {m.config_class_count} cfg, "
            f"{m.function_count} fn) — {m.summary or '(no docstring)'}{exp}"
        )
    if res.has_more:
        lines.append(f"\nMore available: call with `offset={res.offset + len(res.modules)}`.")
    return "\n".join(lines)


def _format_search(res: SearchResult) -> str:
    lines = [
        f"# Search `{res.query}` — {res.total_matches} match(es) "
        f"(showing {len(res.hits)}, include_baselines={res.include_baselines})"
    ]
    for h in res.hits:
        flags = []
        if h.is_makeable:
            flags.append("Config")
        if h.exported:
            flags.append("exported")
        flag_str = f" [{','.join(flags)}]" if flags else ""
        lines.append(
            f"- **[{h.kind}] `{h.module}.{h.qualname}`**{flag_str} "
            f"`{h.signature}` ({h.match_reason})"
        )
        if h.summary:
            lines.append(f"  {h.summary}")
    return "\n".join(lines)


def _format_inspect(res: InspectResult) -> str:
    if res.resolved_as == "symbol" and res.symbol is not None:
        s = res.symbol
        lines = [
            f"# {s.kind}: `{s.module}.{s.qualname}`",
            f"- **Import:** `{s.import_stmt}`",
            f"- **Location:** `{s.file_path}:{s.lineno}-{s.end_lineno}`",
            f"- **Signature:** `{s.qualname}{s.signature}`",
        ]
        if s.bases:
            lines.append(f"- **Bases:** `{', '.join(s.bases)}`")
        if s.runtime_note:
            lines.append(f"- **Note:** {s.runtime_note}")
        if s.docstring:
            lines.append(f"\n## Docstring\n{s.docstring}")
        if s.config_fields:
            lines.append(f"\n## Config Fields ({len(s.config_fields)}) — instantiate via `.Config(...).make()`")
            for cf in s.config_fields:
                inh = f" [from {cf.inherited_from.rsplit('.', 2)[-2]}]" if cf.inherited_from else ""
                doc = f" — {cf.docstring.replace(chr(10), ' ')}" if cf.docstring else ""
                lines.append(
                    f"- `{cf.name}: {cf.annotation or 'Any'} = {cf.default}`{inh}{doc}"
                )
        if s.methods:
            lines.append(f"\n## Methods ({len(s.methods)})")
            for m in s.methods:
                dec = f"@{' @'.join(m.decorators)} " if m.decorators else ""
                doc = f" — {m.summary}" if m.summary else ""
                lines.append(f"- {dec}`{m.name}{m.signature}` (L{m.lineno}){doc}")
        if res.candidates and res.note:
            lines.append(f"\n> {res.note}")
        return "\n".join(lines)

    if res.resolved_as == "module" and res.module_info is not None:
        ms = res.module_info
        lines = [
            f"# Module `{ms.module}` ({ms.line_count} lines)",
            f"- **File:** `{ms.file_path}`",
        ]
        if ms.all_exports:
            lines.append(f"- **`__all__`:** `{', '.join(ms.all_exports)}`")
        if ms.docstring:
            lines.append(f"\n## Module Docstring\n{ms.docstring}")
        lines.append(f"\n## Symbols ({len(res.module_symbols)})")
        for sym in res.module_symbols:
            cfg_tag = " [has .Config]" if sym.is_makeable else ""
            lines.append(
                f"- **[{sym.kind}] `{sym.qualname}{sym.signature}`**{cfg_tag} "
                f"(L{sym.lineno}) — {sym.summary}"
            )
        return "\n".join(lines)

    lines = [f"# Target `{res.target}` -> {res.resolved_as}"]
    if res.note:
        lines.append(res.note)
    for c in res.candidates:
        lines.append(f"- [{c.kind}] `{c.module}.{c.qualname}{c.signature}` — {c.summary}")
    return "\n".join(lines)


def _fence_lang(file_path: str) -> str:
    suf = Path(file_path).suffix.lower().lstrip(".")
    alias = {"pyi": "python", "py": "python", "js": "javascript", "ts": "typescript", "rs": "rust", "yml": "yaml", "md": "markdown"}
    return alias.get(suf, suf or "text")


def _format_source(res: SourceResult) -> str:
    if not res.source:
        return f"Source not found for `{res.target}`: {res.note}"
    more = (
        f"\n... (lines {res.end_line + 1}..{res.total_lines} remain; pass `start_line={res.end_line + 1}`)"
        if res.has_more
        else ""
    )
    lang = _fence_lang(res.file_path)
    return (
        f"# `{res.resolved_target}` (`{res.file_path}` L{res.start_line}-{res.end_line}/{res.total_lines})\n"
        f"```{lang}\n{res.source}\n```{more}"
    )


def _format_index(res: IndexSourcesResult) -> str:
    lines = ["# Indexed Sources (Local, PyPI, GitHub, arXiv/PDF, Web)"]
    for item in res.indexed:
        pkgs = f" python_packages=[{', '.join(item.python_packages)}]" if item.python_packages else ""
        lines.append(
            f"- **`{item.source}`** ({item.kind}): {item.file_count} files, "
            f"{item.chunk_count} searchable chunks{pkgs}"
        )
        lines.append(f"  root: `{item.root_path}`")
    if res.errors:
        lines.append("\nErrors:")
        for k, v in res.errors.items():
            lines.append(f"- `{k}`: {v}")
    lines.append("\nSearch chunks via `atlas_docs`, browse tree via `atlas_explore`, or read lines via `atlas_source`.")
    return "\n".join(lines)


def _format_docs(res: DocsSearchResult) -> str:
    meta = ""
    if res.embedding_provider or res.reranker:
        meta = f" *(embedder=`{res.embedding_provider or 'none'}`, reranker=`{res.reranker or 'none'}`)*"
    lines = [
        f"# Docs/Repo Search `{res.query}` (mode={res.mode}, source={res.source_filter or '*'}) "
        f"— {res.total_matches} match(es){meta}"
    ]
    for hit in res.hits:
        lines.append(
            f"- **`[{hit.source}]` `{hit.rel_path}:L{hit.start_line}-{hit.end_line}`** "
            f"(score={hit.score}, section=`{hit.title}`)\n  ```\n{hit.snippet}\n  ```"
        )
    if not res.hits:
        lines.append("No matching chunks found. Call `atlas_index` to ingest external repos, PyPI packages, PDFs, or arXiv papers.")
    return "\n".join(lines)


def _format_explore(res: ExploreResult) -> str:
    if res.note and not res.root_path:
        return f"# Explore `{res.target}`\n{res.note}"
    lines = [f"# Explore `{res.target}` (`{res.root_path}`, {res.total_files} files)"]
    if res.cli_scripts:
        lines.append("\n## CLI Entrypoints (`pyproject.toml`)")
        for k, v in res.cli_scripts.items():
            lines.append(f"- `{k}` -> `{v}`")
    if res.doc_files:
        lines.append(f"\n## Documentation Files ({len(res.doc_files)})")
        lines.append(", ".join(f"`{d}`" for d in res.doc_files[:25]))
    if res.non_py_symbols:
        lines.append(f"\n## Multi-Language Symbols ({len(res.non_py_symbols)})")
        lines.append("\n".join(f"- `{s}`" for s in res.non_py_symbols[:30]))
    if res.tree:
        lines.append("\n## Directory Tree\n```text\n" + "\n".join(res.tree) + "\n```")
    return "\n".join(lines)


def _format_registry(res: RegistrySearchResult) -> str:
    lines = [
        f"# Registry Discovery `{res.query}` (ecosystem={res.ecosystem}) — {len(res.hits)} candidate(s)"
    ]
    for hit in res.hits:
        ver = f" v{hit.version}" if hit.version else ""
        desc = f" — {hit.description}" if hit.description else ""
        lines.append(
            f"- **[{hit.ecosystem}] `{hit.name}`{ver}** -> index via `{hit.index_spec}`"
            f"{desc}\n  {hit.url}"
        )
    if res.errors:
        lines.append("\nErrors:")
        for k, v in res.errors.items():
            lines.append(f"- `{k}`: {v}")
    if not res.hits:
        lines.append("No matching packages found.")
    return "\n".join(lines)


def _format_research(res: ResearchResult) -> str:
    lines = [f"# Cross-Source Research: {res.question}"]
    if res.ingested:
        lines.append("\n## Newly Indexed Sources")
        for item in res.ingested:
            lines.append(f"- **`{item.source}`** ({item.kind}): {item.file_count} files, {item.chunk_count} chunks")
    if res.symbol_hits:
        lines.append(f"\n## Python AST / Runtime Symbols ({len(res.symbol_hits)})")
        for hit in res.symbol_hits:
            lines.append(f"- `{hit.module}.{hit.qualname}` [{hit.kind}] ({hit.package}): {hit.summary or hit.match_reason}")
    if res.doc_hits:
        lines.append(f"\n## Docs, Multi-Lang Code & Literature Hits ({len(res.doc_hits)})")
        for hit in res.doc_hits:
            lines.append(
                f"- **`[{hit.source}]` `{hit.rel_path}:L{hit.start_line}-{hit.end_line}`** "
                f"(score={hit.score}, section=`{hit.title}`)\n  ```\n{hit.snippet}\n  ```"
            )
    if res.errors:
        lines.append("\n## Ingestion Errors")
        for k, v in res.errors.items():
            lines.append(f"- `{k}`: {v}")
    if not res.symbol_hits and not res.doc_hits:
        lines.append("\nNo matches yet — pass external `sources` or run `atlas_registry` to discover packages.")
    return "\n".join(lines)


@mcp.tool()
def atlas_packages(extra_packages: str = "") -> str:
    """List dynamically indexed packages (auto-discovered, PKG_ATLAS_PACKAGES, & workspace).

    Pass comma-separated package names in ``extra_packages`` (e.g. ``"scipy,rdkit,torch"``)
    to dynamically index and search any Python package across the active runtime,
    ``PYTHONPATH``, and workspace sources with zero hardcoding.
    """
    args = _PackagesArgs(extra_packages=extra_packages)
    res = get_atlas().packages(extra_packages=args.extra_packages)
    return _format_packages(res)


@mcp.tool()
def atlas_modules(
    package: str = "",
    prefix: str = "",
    include_baselines: bool = False,
    offset: int = 0,
    limit: int = 80,
) -> str:
    """List every module inside ``package`` (defaults to first discovered package when empty) with docstrings and exports."""
    args = _ModulesArgs(
        package=package,
        prefix=prefix,
        include_baselines=include_baselines,
        offset=offset,
        limit=limit,
    )
    res = get_atlas().list_modules(
        package=args.package,
        prefix=args.prefix,
        include_baselines=args.include_baselines,
        offset=args.offset,
        limit=args.limit,
    )
    return _format_modules(res)


@mcp.tool()
def atlas_search(
    query: str,
    package: str = "",
    kind: str = "",
    include_baselines: bool = False,
    limit: int = 25,
) -> str:
    """Search all classes, functions, modules, and .Config fields across indexed packages.

    ``kind`` optionally filters to: ``module``, ``class``, ``function``, ``config``,
    ``config_field``, or ``constant``. Leave ``package=""`` to search all indexed packages.
    """
    args = _SearchArgs(
        query=query,
        package=package,
        kind=kind,
        include_baselines=include_baselines,
        limit=limit,
    )
    res = get_atlas().search(
        query=args.query,
        package=args.package,
        kind=args.kind,
        include_baselines=args.include_baselines,
        limit=args.limit,
    )
    return _format_search(res)


@mcp.tool()
def atlas_inspect(
    target: str,
    include_inherited_config: bool = True,
    include_methods: bool = True,
    response_format: str = "markdown",
) -> str:
    """Inspect any module, class, function, or .Config to get full signatures, fields, & docs.

    Accepts dotted targets across any package in the active runtime, ``PYTHONPATH``,
    or local workspace (e.g. ``torch.optim.AdamW``, ``priml.model.MoE``,
    ``sagent.agent.Agent``) or short names (``CompositeOptimizer``, ``Fig``).
    Set ``response_format="json"`` for raw Pydantic JSON output.
    """
    args = _InspectArgs(
        target=target,
        include_inherited_config=include_inherited_config,
        include_methods=include_methods,
        response_format=response_format,
    )
    res = get_atlas().inspect(
        target=args.target,
        include_inherited_config=args.include_inherited_config,
        include_methods=args.include_methods,
    )
    if args.response_format.strip().lower() == "json":
        return res.model_dump_json(indent=2)
    return _format_inspect(res)


@mcp.tool()
def atlas_source(
    target: str,
    start_line: int = 1,
    line_count: int = 120,
) -> str:
    """Read numbered lines for any module, class, function, README, doc, PDF markdown, or repo file."""
    args = _SourceArgs(
        target=target,
        start_line=start_line,
        line_count=line_count,
    )
    res = get_atlas().read_source(
        target=args.target,
        start_line=args.start_line,
        line_count=args.line_count,
    )
    return _format_source(res)


@mcp.tool()
def atlas_index(sources: str, label: str = "", max_pages: int = 10, refresh: bool = False) -> str:
    """Concurrently ingest & index PyPI, npm, crates.io, Go, GitHub repos, HF, OpenAPI, vaults, arXiv/DOI/PDFs, archives, web docs, or local paths.

    Pass comma-separated specs in ``sources``. Set ``refresh=True`` to bypass the 24h remote cache TTL and check live GitHub HEAD SHAs / web docs immediately.
    Zero code is executed when unpacking packages; discovered Python packages are searchable via ``atlas_inspect``.
    """
    args = _IndexArgs(sources=sources, label=label, max_pages=max_pages, refresh=refresh)
    res = get_atlas().index_sources(args.sources, label=args.label, max_pages=args.max_pages, refresh=args.refresh)
    return _format_index(res)


@mcp.tool()
def atlas_docs(
    query: str,
    source: str = "",
    mode: str = "hybrid",
    limit: int = 10,
) -> str:
    """Search READMEs, markdown docs, PDF/arXiv/DOI papers, OpenAPI/HF specs, vaults, datasets, and code chunks.

    Supports ``mode="hybrid"`` (default: BM25 + Dense Vector + RRF + Rerank), ``"hippo"`` (HippoRAG 2 Dual-Node
    Associative Personalized PageRank for multi-hop cross-document bridges), ``"semantic"``, ``"bm25"``, or ``"grep"``.
    Filter by ``source`` substring (e.g. ``"arxiv:2410"``, ``"doi:"``, ``"pypi:rdkit"``, ``"hf:"``, ``"vault:"``).
    """
    args = _DocsArgs(query=query, source=source, mode=mode, limit=limit)
    m_raw = args.mode.strip().lower()
    mode_norm = m_raw if m_raw in ("hybrid", "hippo", "semantic", "bm25", "grep") else "hybrid"
    res = get_atlas().search_docs(
        query=args.query,
        source=args.source,
        mode=mode_norm,
        limit=args.limit,
    )
    return _format_docs(res)


@mcp.tool()
def atlas_hybrid_search(
    query: str,
    source: str = "",
    limit: int = 10,
) -> str:
    """Hybrid semantic vector + BM25 + RRF + reranked search across all indexed repos, packages, papers, and docs."""
    args = _DocsArgs(query=query, source=source, mode="hybrid", limit=limit)
    res = get_atlas().search_docs(
        query=args.query,
        source=args.source,
        mode="hybrid",
        limit=args.limit,
    )
    hdr = f"*(embedder=`{res.embedding_provider}`, reranker=`{res.reranker}`)*\n"
    return hdr + _format_docs(res)


def _format_grep(res: GrepResult) -> str:
    lines = [
        f"# Regex Grep: `{res.pattern}` ({res.total_matches} matches across {res.files_matched} files)",
    ]
    if not res.hits:
        lines.append("No matching lines found.")
        return "\n".join(lines)
    for h in res.hits:
        lines.append(f"- **`[{h.source}]` `{h.rel_path}:L{h.lineno}`**")
        block: list[str] = []
        for offset, ctx in enumerate(h.context_before, start=-len(h.context_before)):
            block.append(f"  {h.lineno + offset:>5d} | {ctx}")
        block.append(f"> {h.lineno:>5d} | {h.line}")
        for offset, ctx in enumerate(h.context_after, start=1):
            block.append(f"  {h.lineno + offset:>5d} | {ctx}")
        lines.append("  ```\n" + "\n".join(block) + "\n  ```")
    return "\n".join(lines)


def _format_callers(res: CallersResult) -> str:
    lines = [f"# Code Graph: `{res.symbol}`"]
    if res.definitions:
        lines.append(f"\n## Definitions ({len(res.definitions)})")
        for d in res.definitions:
            lines.append(f"- `{d.qualname}` [{d.kind}, {d.language}] in `[{d.source}]` `{d.rel_path}:L{d.start_line}-L{d.end_line}`")
    if res.callers:
        lines.append(f"\n## Inbound Callers / Importers ({len(res.callers)})")
        for e in res.callers:
            lines.append(f"- `{e.src_symbol}` --{e.edge_kind}--> `{e.dst_name}` (`[{e.source}]` `{e.rel_path}:L{e.lineno}`)")
    if res.callees:
        lines.append(f"\n## Outbound Callees / Dependencies ({len(res.callees)})")
        for e in res.callees:
            lines.append(f"- `{e.src_symbol}` --{e.edge_kind}--> `{e.dst_name}` (`{e.rel_path}:L{e.lineno}`)")
    if not res.definitions and not res.callers and not res.callees:
        lines.append("\nNo code-graph nodes or edges found for this symbol yet.")
    return "\n".join(lines)


def _format_impact(res: ImpactResult) -> str:
    lines = [
        f"# Ripple-Effect Impact Analysis: `{res.target}` (max_depth={res.max_depth})",
        f"- **Affected files:** {len(res.affected_files)} | **Affected tests:** {len(res.affected_tests)}",
    ]
    if res.affected_tests:
        lines.append("\n## Impacted Tests")
        for t in res.affected_tests[:25]:
            lines.append(f"- `{t}`")
    if res.impact_nodes:
        lines.append(f"\n## Dependency Blast Radius ({len(res.impact_nodes)} nodes)")
        for n in res.impact_nodes[:40]:
            tag = " [TEST]" if n.is_test else ""
            lines.append(f"- [depth {n.depth}]{tag} `{n.symbol}` via `{n.via_edge}` in `[{n.source}]` `{n.rel_path}:L{n.lineno}`")
    else:
        lines.append("\nNo downstream dependents found.")
    return "\n".join(lines)


def _format_memory_save(res: MemorySaveResult) -> str:
    e = res.entry
    return f"Saved memory #{e.id} (`{e.project}/{e.tier}`): **{e.title or '(untitled)'}** — {e.content[:220]}"


def _format_memory_search(res: MemorySearchResult) -> str:
    lines = [f"# Agent Memory Search: `{res.query or '*all*'}` ({res.total_matches} matches)"]
    if not res.entries:
        lines.append("No matching memories stored.")
        return "\n".join(lines)
    for e in res.entries:
        tags = f" tags={e.tags}" if e.tags else ""
        cites = f" cites={e.citations}" if e.citations else ""
        lines.append(f"- **#{e.id} `[{e.project}/{e.tier}]` {e.title or '(note)'}** (score={e.score}{tags}{cites})\n  {e.content[:400]}")
    return "\n".join(lines)


def _format_handoff(res: HandoffResult) -> str:
    if res.handoff is None:
        return "No handoff packet found for this project yet."
    h = res.handoff
    lines = [
        f"# Cross-Agent Handoff ({res.action}, #{h.id}, project=`{h.project}`, from=`{h.source_agent or 'agent'}`)",
        f"**Summary:** {h.summary}",
    ]
    if h.plan:
        lines.append("\n## Plan\n" + "\n".join(f"- {p}" for p in h.plan))
    if h.edited_files:
        lines.append("\n## Edited Files\n" + "\n".join(f"- `{f}`" for f in h.edited_files))
    if h.open_questions:
        lines.append("\n## Open Questions\n" + "\n".join(f"- {q}" for q in h.open_questions))
    if h.next_steps:
        lines.append("\n## Next Steps\n" + "\n".join(f"- {s}" for s in h.next_steps))
    return "\n".join(lines)


def _format_oracle(res: OracleResult) -> str:
    lines = [
        f"# Oracle Multi-Hop Research: `{res.question}`",
        f"- Sub-queries: {res.sub_queries} | Embedder: `{res.embedding_provider}`"
        + (f" | Web: `{res.web_provider}`" if res.web_provider else ""),
    ]
    if res.synthesis:
        lines.append(f"\n## Grounded Synthesis\n{res.synthesis}")
    if res.citations:
        lines.append(f"\n## Cited Evidence ({len(res.citations)})")
        for c in res.citations:
            lines.append(
                f"- **`[{c.cite_id}]` ({c.origin} | `{c.source}` | `{c.location}`)** score={c.score}\n"
                f"  ```\n{c.snippet[:550]}\n  ```"
            )
    if res.errors:
        lines.append("\n## Notes / Errors")
        for k, v in res.errors.items():
            lines.append(f"- `{k}`: {v}")
    return "\n".join(lines)


@mcp.tool()
def atlas_grep(
    pattern: str,
    source: str = "",
    path_glob: str = "",
    context_lines: int = 2,
    case_sensitive: bool = False,
    limit: int = 40,
) -> str:
    """Exact line-level regex grep across all indexed repos, packages, OpenAPI specs, vaults, and papers."""
    args = _GrepArgs(
        pattern=pattern,
        source=source,
        path_glob=path_glob,
        context_lines=context_lines,
        case_sensitive=case_sensitive,
        limit=limit,
    )
    res = get_atlas().grep_lines(
        args.pattern,
        source=args.source,
        path_glob=args.path_glob,
        context_lines=args.context_lines,
        case_sensitive=args.case_sensitive,
        limit=args.limit,
    )
    return _format_grep(res)


@mcp.tool()
def atlas_callers(symbol: str, source: str = "", limit: int = 40) -> str:
    """Query the persistent multi-language tree-sitter call & import graph: who calls ``symbol`` and what does it call?"""
    args = _CallersArgs(symbol=symbol, source=source, limit=limit)
    res = get_atlas().find_callers(args.symbol, source=args.source, limit=args.limit)
    return _format_callers(res)


@mcp.tool()
def atlas_impact(target: str, max_depth: int = 2, source: str = "", limit: int = 60) -> str:
    """Compute import-resolved BFS ripple-effect / blast-radius: which symbols, files, and tests are impacted by editing ``target``?"""
    args = _ImpactArgs(target=target, max_depth=max_depth, source=source, limit=limit)
    res = get_atlas().compute_impact(args.target, max_depth=args.max_depth, source=args.source, limit=args.limit)
    return _format_impact(res)


@mcp.tool()
def atlas_repomap(focus: str = "", token_budget: int = 2000, source: str = "") -> str:
    """Generate a Personalized PageRank structural signature map (Aider/RepoGraph style) within ``token_budget``.

    Pass comma-separated active files or symbols in ``focus`` (e.g. ``"auth.py,charge_invoice"``) to bias
    PageRank toward the most structurally relevant code signatures without dumping whole files.
    """
    args = _RepoMapArgs(focus=focus, token_budget=token_budget, source=source)
    focus_items = [x.strip() for x in args.focus.split(",") if x.strip()]
    res: RepoMapResult = get_atlas().build_repomap(
        focus=focus_items, token_budget=args.token_budget, source=args.source,
    )
    return res.rendered_map


@mcp.tool()
def atlas_memory_save(
    content: str,
    title: str = "",
    project: str = "default",
    tier: str = "fact",
    tags: str = "",
    citations: str = "",
    agent: str = "",
    ttl_seconds: float = 0.0,
) -> str:
    """Save a persistent cross-agent memory (tiers: ``scratchpad``, ``episodic``, ``fact``, ``procedural``, ``handoff``)."""
    norm_tier: MemoryTier = tier.strip().lower() if tier.strip().lower() in ("scratchpad", "episodic", "fact", "procedural", "handoff") else "fact"  # type: ignore[assignment]
    args = _MemorySaveArgs(
        content=content,
        title=title,
        project=project,
        tier=norm_tier,
        tags=tags,
        citations=citations,
        agent=agent,
        ttl_seconds=ttl_seconds,
    )
    res = get_atlas().memory.save_memory(
        content=args.content,
        title=args.title,
        project=args.project,
        tier=args.tier,
        tags=[t.strip() for t in args.tags.split(",") if t.strip()],
        citations=[c.strip() for c in args.citations.split(",") if c.strip()],
        agent=args.agent,
        ttl_seconds=args.ttl_seconds if args.ttl_seconds > 0 else None,
    )
    return _format_memory_save(res)


@mcp.tool()
def atlas_memory_search(
    query: str = "",
    project: str = "",
    tier: str = "",
    limit: int = 10,
) -> str:
    """Hybrid FTS5 + Vector search across persistent cross-agent memory entries."""
    args = _MemorySearchArgs(query=query, project=project, tier=tier, limit=limit)
    res = get_atlas().memory.search_memories(
        query=args.query, project=args.project, tier=args.tier, limit=args.limit,
    )
    return _format_memory_search(res)


@mcp.tool()
def atlas_handoff(
    action: str = "load",
    project: str = "default",
    source_agent: str = "",
    summary: str = "",
    plan: str = "",
    edited_files: str = "",
    open_questions: str = "",
    next_steps: str = "",
) -> str:
    """Save (``action="save"``) or load (``action="load"``) a structured cross-agent handoff packet across Cursor/Claude/Codex/Sagent.

    Pass semicolon- or newline-separated items for ``plan``, ``edited_files``, ``open_questions``, and ``next_steps``.
    """
    args = _HandoffArgs(
        action=action,
        project=project,
        source_agent=source_agent,
        summary=summary,
        plan=plan,
        edited_files=edited_files,
        open_questions=open_questions,
        next_steps=next_steps,
    )

    def _split_items(raw: str) -> list[str]:
        parts = [p.strip() for chunk in raw.splitlines() for p in chunk.split(";")]
        return [p for p in parts if p]

    if args.action.strip().lower() == "save":
        if not args.summary.strip():
            raise ValueError("Handoff save requires a non-empty summary.")
        res = get_atlas().memory.save_handoff(
            project=args.project,
            source_agent=args.source_agent,
            summary=args.summary,
            plan=_split_items(args.plan),
            edited_files=_split_items(args.edited_files),
            open_questions=_split_items(args.open_questions),
            next_steps=_split_items(args.next_steps),
        )
        return _format_handoff(res)
    res = get_atlas().memory.load_latest_handoff(project=args.project)
    return _format_handoff(res)


def _format_git_context(res: GitContextResult) -> str:
    if res.note:
        return res.note
    lines = [f"# Git Context: `{res.target or res.repo_root}` (branch=`{res.branch}`)"]
    if res.commits:
        lines.append(f"\n## Recent Commits ({len(res.commits)})")
        for c in res.commits:
            files = f" [{', '.join(c.files_changed[:4])}]" if c.files_changed else ""
            lines.append(f"- `{c.sha}` ({c.date}, {c.author}): {c.subject}{files}")
    if res.blame_excerpt:
        lines.append(f"\n## Git Blame\n```\n{res.blame_excerpt}\n```")
    if res.diff_excerpt:
        lines.append(f"\n## Latest Diff / Stat\n```diff\n{res.diff_excerpt}\n```")
    return "\n".join(lines)


@mcp.tool()
def atlas_git_context(
    target: str = "",
    repo_path: str = "",
    limit: int = 12,
    include_diff: bool = True,
    blame_lines: str = "",
) -> str:
    """Inspect recent git history, diffs, and optional line-range blame (e.g. ``blame_lines="10,30"``) for any repo or file."""
    args = _GitContextArgs(
        target=target,
        repo_path=repo_path,
        limit=limit,
        include_diff=include_diff,
        blame_lines=blame_lines,
    )
    res = get_atlas().git_context(
        target=args.target,
        repo_path=args.repo_path,
        limit=args.limit,
        include_diff=args.include_diff,
        blame_lines=args.blame_lines,
    )
    return _format_git_context(res)


@mcp.tool()
def atlas_oracle(
    question: str,
    sources: str = "",
    project: str = "",
    include_web: bool = False,
    synthesize: bool = False,
    max_hops: int = 3,
    limit: int = 12,
) -> str:
    """Adaptive N-hop (up to ``max_hops=5``) deep research across AST symbols, Triple-Fusion docs/papers/OpenAPI/HF, HippoRAG-2, CodeGraph, memory, and optional web."""
    args = _OracleArgs(
        question=question,
        sources=sources,
        project=project,
        include_web=include_web,
        synthesize=synthesize,
        max_hops=max_hops,
        limit=limit,
    )
    res = get_atlas().oracle(
        args.question,
        sources=args.sources,
        project=args.project,
        include_web=args.include_web,
        synthesize=args.synthesize,
        max_hops=args.max_hops,
        limit=args.limit,
    )
    return _format_oracle(res)


@mcp.tool()
def atlas_explore(target: str = "", depth: int = 2) -> str:
    """Browse directory tree, README/doc files, Python & multi-language symbols, and CLI entrypoints."""
    args = _ExploreArgs(target=target, depth=depth)
    res = get_atlas().explore(target=args.target, depth=args.depth)
    return _format_explore(res)


@mcp.tool()
def atlas_registry(query: str, ecosystem: str = "all", limit: int = 10) -> str:
    """Discover open-source packages/repos across PyPI, npm, crates.io, Go, and GitHub without local install.

    Pass ``ecosystem="all"`` or filter to ``"pypi"``, ``"npm"``, ``"crates"``, ``"go"``, or ``"github"``.
    Returns exact ``index_spec`` identifiers ready to pass to ``atlas_index``.
    """
    args = _RegistryArgs(query=query, ecosystem=ecosystem, limit=limit)
    res = get_atlas().search_registry(query=args.query, ecosystem=args.ecosystem, limit=args.limit)
    return _format_registry(res)


@mcp.tool()
def atlas_research(question: str, sources: str = "", limit: int = 8) -> str:
    """Synthesize cross-source context across Python AST/MRO symbols, SQLite FTS5 docs, code, CSVs, and PDFs.

    Optionally pass comma-separated ``sources`` to ingest right before querying.
    """
    args = _ResearchArgs(question=question, sources=sources, limit=limit)
    res = get_atlas().research(question=args.question, sources=args.sources, limit=args.limit)
    return _format_research(res)


def main(argv: list[str] | None = None) -> None:
    """Run the ``pkg-atlas`` MCP server (local ``stdio`` or hosted ``streamable-http``) with optional scoping & live file watch."""
    parser = argparse.ArgumentParser(prog="pkg-atlas")
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http", "sse"),
        default="stdio",
        help="MCP transport protocol (default: stdio)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host for HTTP transports")
    parser.add_argument("--port", type=int, default=8000, help="Bind port for HTTP transports")
    parser.add_argument(
        "--scope",
        default="",
        help="Comma-separated source scope filter (e.g. 'priml,torch') to spin up a scoped zero-noise MCP server",
    )
    parser.add_argument(
        "--watch",
        action="append",
        default=[],
        help="Local directory path to watch and incrementally re-index live on file save (repeatable)",
    )
    args = parser.parse_args(argv)

    atlas = get_atlas()
    if args.scope.strip():
        atlas.set_scope([s.strip() for s in args.scope.split(",") if s.strip()])
    import os as _os
    env_watch = [w.strip() for w in _os.environ.get("PKG_ATLAS_WATCH", "").split(",") if w.strip()]
    for watch_path in (*args.watch, *env_watch):
        p = Path(watch_path).expanduser().resolve()
        if p.exists():
            atlas.start_watching(p)

    # Pre-warm the index asynchronously so MCP initialize responds immediately.
    threading.Thread(target=atlas.packages, daemon=True, name="atlas-prewarm").start()
    if args.transport == "stdio":
        mcp.run(transport="stdio")
    else:
        mcp.run(transport=args.transport, host=args.host, port=args.port)
