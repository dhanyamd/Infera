"""Dynamic, Pydantic-validated package atlas and flat-schema MCP server.

Indexes installed Python packages (``priml``, ``configgle``, or any requested
distribution) via combined AST + safe runtime inspection with zero hardcoded
symbol tables.
"""

from lab.pkg_atlas.indexer import PackageAtlas, get_atlas
from lab.pkg_atlas.models import (
    ConfigFieldSpec,
    InspectResult,
    MethodSpec,
    ModuleSpec,
    ModulesResult,
    ModuleSummary,
    PackageIndex,
    PackageOverview,
    PackagesResult,
    SearchHit,
    SearchResult,
    SourceResult,
    SymbolSpec,
)

__all__ = [
    "ConfigFieldSpec",
    "InspectResult",
    "MethodSpec",
    "ModuleSpec",
    "ModuleSummary",
    "ModulesResult",
    "PackageAtlas",
    "PackageIndex",
    "PackageOverview",
    "PackagesResult",
    "SearchHit",
    "SearchResult",
    "SourceResult",
    "SymbolSpec",
    "get_atlas",
]
