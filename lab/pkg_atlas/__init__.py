"""Dynamic, Pydantic-validated package atlas and flat-schema MCP server.

Indexes installed Python packages (``priml``, ``configgle``, or any requested
distribution) via combined AST + safe runtime inspection with zero hardcoded
symbol tables.
"""

from lab.pkg_atlas.codegraph import CodeGraphStore, analyze_file_ast
from lab.pkg_atlas.hippograph import (
    HippoGraphStore,
    OpenIEExtractor,
    PhraseExtractor,
    StatisticalPhraseExtractor,
    extract_phrases,
)
from lab.pkg_atlas.indexer import PackageAtlas, get_atlas
from lab.pkg_atlas.memory import AgentMemoryStore
from lab.pkg_atlas.models import (
    CallersResult,
    CodeEdge,
    CodeNode,
    ConfigFieldSpec,
    GrepHit,
    GrepResult,
    HandoffPacket,
    HandoffResult,
    ImpactNode,
    ImpactResult,
    InspectResult,
    MemoryEntry,
    MemorySaveResult,
    MemorySearchResult,
    MethodSpec,
    ModuleSpec,
    ModulesResult,
    ModuleSummary,
    OracleCitation,
    OracleResult,
    PackageIndex,
    PackageOverview,
    PackagesResult,
    RepoMapEntry,
    RepoMapResult,
    SearchHit,
    SearchResult,
    SourceResult,
    SymbolSpec,
)
from lab.pkg_atlas.oracle import decompose_question, run_oracle
from lab.pkg_atlas.vectors import (
    EmbeddingProvider,
    LocalSemanticHashEmbedder,
    rrf_fuse,
    select_embedding_provider,
)

__all__ = [
    "AgentMemoryStore",
    "CallersResult",
    "CodeEdge",
    "CodeGraphStore",
    "CodeNode",
    "ConfigFieldSpec",
    "EmbeddingProvider",
    "GrepHit",
    "GrepResult",
    "HandoffPacket",
    "HandoffResult",
    "HippoGraphStore",
    "ImpactNode",
    "ImpactResult",
    "InspectResult",
    "LocalSemanticHashEmbedder",
    "MemoryEntry",
    "MemorySaveResult",
    "MemorySearchResult",
    "MethodSpec",
    "ModuleSpec",
    "ModuleSummary",
    "ModulesResult",
    "OpenIEExtractor",
    "OracleCitation",
    "OracleResult",
    "PackageAtlas",
    "PackageIndex",
    "PackageOverview",
    "PackagesResult",
    "PhraseExtractor",
    "RepoMapEntry",
    "RepoMapResult",
    "SearchHit",
    "SearchResult",
    "SourceResult",
    "StatisticalPhraseExtractor",
    "SymbolSpec",
    "analyze_file_ast",
    "decompose_question",
    "extract_phrases",
    "get_atlas",
    "rrf_fuse",
    "run_oracle",
    "select_embedding_provider",
]
