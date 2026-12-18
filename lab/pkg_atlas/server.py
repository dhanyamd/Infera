"""Production MCP stdio server exposing the dynamic Pydantic package atlas.

Tool inputs use flat primitive types (``str``, ``int``, ``bool``) validated
internally via Pydantic v2 request/response models. This guarantees ``inputSchema``
contains zero ``$defs`` or ``$ref`` nodes so Gemini, Claude, and sagent accept
every declaration natively while maintaining strict Pydantic validation.
"""

from __future__ import annotations

import threading

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from lab.pkg_atlas.indexer import get_atlas
from lab.pkg_atlas.models import (
    AtlasBaseModel,
    InspectResult,
    ModulesResult,
    PackagesResult,
    SearchResult,
    SourceResult,
)


mcp = MCPServer("pkg-atlas")


class _PackagesArgs(AtlasBaseModel):
    extra_packages: str = Field(default="")


class _ModulesArgs(AtlasBaseModel):
    package: str = Field(default="priml", min_length=1)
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


def _format_source(res: SourceResult) -> str:
    if not res.source:
        return f"Source not found for `{res.target}`: {res.note}"
    more = (
        f"\n... (lines {res.end_line + 1}..{res.total_lines} remain; pass `start_line={res.end_line + 1}`)"
        if res.has_more
        else ""
    )
    return (
        f"# `{res.resolved_target}` (`{res.file_path}` L{res.start_line}-{res.end_line}/{res.total_lines})\n"
        f"```python\n{res.source}\n```{more}"
    )


@mcp.tool()
def atlas_packages(extra_packages: str = "") -> str:
    """List dynamically indexed packages (defaults: priml, configgle) and symbol counts.

    Pass comma-separated package names in ``extra_packages`` (e.g. ``"sagent,torch"``)
    to dynamically index and search any other installed Python package with zero hardcoding.
    """
    args = _PackagesArgs(extra_packages=extra_packages)
    res = get_atlas().packages(extra_packages=args.extra_packages)
    return _format_packages(res)


@mcp.tool()
def atlas_modules(
    package: str = "priml",
    prefix: str = "",
    include_baselines: bool = False,
    offset: int = 0,
    limit: int = 80,
) -> str:
    """List every module inside ``package`` with docstring summary, symbol counts, and exports."""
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

    Accepts dotted targets (e.g. ``priml.model.MoE``, ``priml.optimizers.composite``,
    ``priml.loss.token.CrossEntropyTokens``) or short names (``CompositeOptimizer``, ``Fig``).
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
    """Read numbered Python source lines for any module, baseline experiment, class, or function."""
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


def main() -> None:
    """Run the ``priml-atlas`` MCP server over stdio."""
    # Pre-warm the index asynchronously so MCP initialize responds immediately.
    threading.Thread(target=get_atlas().packages, daemon=True, name="atlas-prewarm").start()
    mcp.run(transport="stdio")
