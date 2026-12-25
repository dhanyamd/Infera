"""Multi-language tree-sitter AST chunker and persistent call/dependency graph.

Extracts exact function/class/struct/method boundaries, imports, inheritance, and
call sites across Python, JavaScript/TypeScript, Rust, Go, and Java using the
installed ``tree-sitter`` grammars (with a lightweight fallback for other
languages), and persists them in SQLite for instant ``callers``, ``callees``,
and BFS ``impact`` (ripple-effect / blast-radius) queries.
"""

from __future__ import annotations

import re
import sqlite3
import threading
from collections import deque
from pathlib import Path
from typing import Iterable, Sequence

from lab.pkg_atlas.models import (
    CallersResult,
    CodeEdge,
    CodeNode,
    DocChunk,
    EdgeKind,
    ImpactNode,
    ImpactResult,
)

try:
    import tree_sitter as _ts
except Exception:  # pragma: no cover
    _ts = None

_LANG_BY_SUFFIX: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "javascript",
    ".tsx": "javascript",
    ".rs": "rust",
    ".go": "go",
    ".java": "java",
}

_PARSER_CACHE: dict[str, object | None] = {}

_DEF_NODE_TYPES: dict[str, set[str]] = {
    "python": {"function_definition", "class_definition"},
    "javascript": {"function_declaration", "class_declaration", "method_definition", "arrow_function"},
    "rust": {"function_item", "struct_item", "enum_item", "trait_item", "impl_item"},
    "go": {"function_declaration", "method_declaration", "type_spec"},
    "java": {"class_declaration", "interface_declaration", "method_declaration", "constructor_declaration"},
}

_CALL_NODE_TYPES: set[str] = {"call", "call_expression", "method_invocation"}
_IMPORT_NODE_TYPES: set[str] = {
    "import_statement",
    "import_from_statement",
    "use_declaration",
    "import_spec",
    "import_declaration",
}

_BUILTIN_SKIP: frozenset[str] = frozenset({
    "len", "str", "int", "float", "bool", "dict", "list", "set", "tuple", "print",
    "range", "enumerate", "zip", "min", "max", "sum", "any", "all", "sorted",
    "isinstance", "issubclass", "getattr", "setattr", "hasattr", "type", "super",
    "open", "repr", "format", "append", "extend", "get", "items", "keys", "values",
    "pop", "update", "strip", "split", "join", "replace", "lower", "upper", "startswith",
    "endswith", "encode", "decode", "read", "write", "close", "add", "remove", "clear",
    "copy", "push", "map", "filter", "forEach", "toString", "valueOf", "log",
})

_FALLBACK_CALL_RE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]{2,})\s*\(")
_FALLBACK_DEF_RE = re.compile(
    r"^\s*(?:export\s+)?(?:pub\s+)?(?:async\s+)?(?:def|class|fn|func|struct|trait|interface|type)\s+([a-zA-Z_][a-zA-Z0-9_]*)",
    re.MULTILINE,
)


def _get_parser(lang: str) -> object | None:
    if lang in _PARSER_CACHE:
        return _PARSER_CACHE[lang]
    if _ts is None:
        _PARSER_CACHE[lang] = None
        return None
    mod_map = {
        "python": "tree_sitter_python",
        "javascript": "tree_sitter_javascript",
        "rust": "tree_sitter_rust",
        "go": "tree_sitter_go",
        "java": "tree_sitter_java",
    }
    mod_name = mod_map.get(lang)
    if not mod_name:
        _PARSER_CACHE[lang] = None
        return None
    try:
        mod = __import__(mod_name)
        language = _ts.Language(mod.language())
        parser = _ts.Parser(language)
        _PARSER_CACHE[lang] = parser
        return parser
    except Exception:
        _PARSER_CACHE[lang] = None
        return None


def _node_text(src_bytes: bytes, node: object) -> str:
    return src_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")  # type: ignore[attr-defined]


def _extract_def_name(src_bytes: bytes, node: object) -> str:
    name_child = node.child_by_field_name("name")  # type: ignore[attr-defined]
    if name_child is not None:
        return _node_text(src_bytes, name_child).strip()
    if node.type == "impl_item":  # type: ignore[attr-defined]
        ty = node.child_by_field_name("type")  # type: ignore[attr-defined]
        if ty is not None:
            return _node_text(src_bytes, ty).strip()
    return ""


def _extract_call_target(src_bytes: bytes, node: object) -> str:
    fn = node.child_by_field_name("function") or node.child_by_field_name("name")  # type: ignore[attr-defined]
    if fn is None:
        return ""
    raw = _node_text(src_bytes, fn).strip()
    if not raw:
        return ""
    # Take final attribute/segment (e.g. self.store.upsert_incremental -> upsert_incremental)
    parts = re.split(r"[.:]+", raw)
    target = parts[-1].strip()
    if not target or not re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", target):
        return ""
    if target in _BUILTIN_SKIP or len(target) < 2:
        return ""
    return target


def _extract_import_names(src_bytes: bytes, node: object) -> list[str]:
    text = _node_text(src_bytes, node)
    names: list[str] = []
    # Python: from pkg.mod import A, B
    m_from = re.match(r"^\s*from\s+([a-zA-Z0-9_.]+)\s+import\s+(.+)$", text, re.DOTALL)
    if m_from:
        mod = m_from.group(1).strip()
        if mod:
            names.append(mod.split(".")[-1])
        body = m_from.group(2).replace("(", "").replace(")", "")
        for part in body.split(","):
            tok = part.strip().split(" as ")[0].strip()
            if tok and tok != "*" and re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", tok):
                names.append(tok)
        return names
    # Generic fallback: capture imported identifiers/module tails
    for tok in re.findall(r"[a-zA-Z_][a-zA-Z0-9_]{1,}", text):
        if tok not in {"import", "from", "as", "use", "pub", "crate", "super", "self", "default"}:
            names.append(tok)
    return names[:12]


def analyze_file_ast(
    *,
    source: str,
    rel_path: str,
    abs_path: str,
    text: str,
) -> tuple[list[CodeNode], list[CodeEdge], list[DocChunk]]:
    """Parse one code file into AST nodes, call/import edges, and AST-aligned chunks."""
    suffix = Path(rel_path).suffix.lower()
    lang = _LANG_BY_SUFFIX.get(suffix, "")
    parser = _get_parser(lang) if lang else None
    lines = text.splitlines()
    if not lines:
        return [], [], []

    nodes: list[CodeNode] = []
    edges: list[CodeEdge] = []
    chunks: list[DocChunk] = []

    if parser is None:
        # Lightweight regex fallback for unsupported languages
        for m in _FALLBACK_DEF_RE.finditer(text):
            ln = text[: m.start()].count("\n") + 1
            name = m.group(1)
            nodes.append(CodeNode(
                source=source, rel_path=rel_path, abs_path=abs_path,
                name=name, qualname=name, kind="symbol", language=lang or suffix.lstrip(".") or "text",
                start_line=ln, end_line=min(len(lines), ln + 30),
            ))
        return nodes, edges, chunks

    src_bytes = text.encode("utf-8", errors="replace")
    tree = parser.parse(src_bytes)  # type: ignore[attr-defined]
    def_types = _DEF_NODE_TYPES.get(lang, set())

    def _walk(node: object, scope_stack: list[str]) -> None:
        ntype: str = node.type  # type: ignore[attr-defined]
        pushed = False
        cur_scope = ".".join(scope_stack) if scope_stack else Path(rel_path).stem

        if ntype in def_types:
            name = _extract_def_name(src_bytes, node)
            if name:
                start_ln = int(node.start_point[0]) + 1  # type: ignore[attr-defined]
                end_ln = int(node.end_point[0]) + 1  # type: ignore[attr-defined]
                qual = f"{'.'.join(scope_stack)}.{name}" if scope_stack else name
                kind = ntype.replace("_definition", "").replace("_declaration", "").replace("_item", "")
                nodes.append(CodeNode(
                    source=source,
                    rel_path=rel_path,
                    abs_path=abs_path,
                    name=name,
                    qualname=qual,
                    kind=kind,
                    language=lang,
                    start_line=start_ln,
                    end_line=end_ln,
                ))
                # Extract base classes / inheritance for Python/JS/Java classes
                if "class" in ntype:
                    sc = node.child_by_field_name("superclasses") or node.child_by_field_name("superclass")  # type: ignore[attr-defined]
                    if sc is not None:
                        for base_tok in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", _node_text(src_bytes, sc)):
                            if base_tok not in {"object", "Protocol", "BaseModel", "ABC", "Exception"}:
                                edges.append(CodeEdge(
                                    source=source, rel_path=rel_path, src_symbol=qual,
                                    dst_name=base_tok, edge_kind="inherits", lineno=start_ln,
                                ))
                # Emit clean AST-bounded code chunks (split giant classes into header + methods)
                span = end_ln - start_ln + 1
                if span <= 140 or not scope_stack:
                    slice_end = min(end_ln, start_ln + 139) if span > 140 else end_ln
                    body = "\n".join(lines[start_ln - 1 : slice_end]).strip()
                    if body:
                        chunks.append(DocChunk(
                            source=source,
                            rel_path=rel_path,
                            abs_path=abs_path,
                            title=f"{kind} {qual}",
                            start_line=start_ln,
                            end_line=slice_end,
                            text=body[:4500],
                        ))
                scope_stack.append(name)
                pushed = True
                cur_scope = qual
        elif ntype in _CALL_NODE_TYPES:
            target = _extract_call_target(src_bytes, node)
            if target and target != cur_scope.split(".")[-1]:
                edges.append(CodeEdge(
                    source=source,
                    rel_path=rel_path,
                    src_symbol=cur_scope,
                    dst_name=target,
                    edge_kind="calls",
                    lineno=int(node.start_point[0]) + 1,  # type: ignore[attr-defined]
                ))
        elif ntype in _IMPORT_NODE_TYPES:
            ln = int(node.start_point[0]) + 1  # type: ignore[attr-defined]
            for imp in _extract_import_names(src_bytes, node):
                edges.append(CodeEdge(
                    source=source,
                    rel_path=rel_path,
                    src_symbol=cur_scope,
                    dst_name=imp,
                    edge_kind="imports",
                    lineno=ln,
                ))

        for child in node.children:  # type: ignore[attr-defined]
            _walk(child, scope_stack)
        if pushed:
            scope_stack.pop()

    _walk(tree.root_node, [])

    # Always include a module-header chunk (imports + top docstring/constants)
    header_end = min(len(lines), 45)
    header_text = "\n".join(lines[:header_end]).strip()
    if header_text and (not chunks or chunks[0].start_line > 5):
        chunks.insert(0, DocChunk(
            source=source,
            rel_path=rel_path,
            abs_path=abs_path,
            title=f"module {Path(rel_path).name}",
            start_line=1,
            end_line=header_end,
            text=header_text[:3500],
        ))

    # Deduplicate identical edges per file
    seen_e: set[tuple[str, str, EdgeKind, int]] = set()
    uniq_edges: list[CodeEdge] = []
    for e in edges:
        k = (e.src_symbol, e.dst_name, e.edge_kind, e.lineno)
        if k not in seen_e:
            seen_e.add(k)
            uniq_edges.append(e)

    return nodes, uniq_edges, chunks


def _is_test_path(rel_path: str) -> bool:
    low = rel_path.lower()
    name = Path(low).name
    return (
        "test" in Path(low).parts
        or "tests" in Path(low).parts
        or name.startswith("test_")
        or name.endswith("_test.py")
        or name.endswith(".test.ts")
        or name.endswith(".spec.ts")
        or name.endswith("_test.go")
    )


class CodeGraphStore:
    """Persistent SQLite symbol + call/import/inheritance graph."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS cg_nodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source TEXT NOT NULL,
                    rel_path TEXT NOT NULL,
                    abs_path TEXT NOT NULL,
                    name TEXT NOT NULL,
                    qualname TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    language TEXT NOT NULL,
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_cg_nodes_src_file ON cg_nodes(source, rel_path);
                CREATE INDEX IF NOT EXISTS idx_cg_nodes_name ON cg_nodes(lower(name));
                CREATE INDEX IF NOT EXISTS idx_cg_nodes_qual ON cg_nodes(lower(qualname));

                CREATE TABLE IF NOT EXISTS cg_edges (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source TEXT NOT NULL,
                    rel_path TEXT NOT NULL,
                    src_symbol TEXT NOT NULL,
                    dst_name TEXT NOT NULL,
                    edge_kind TEXT NOT NULL,
                    lineno INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_cg_edges_src_file ON cg_edges(source, rel_path);
                CREATE INDEX IF NOT EXISTS idx_cg_edges_dst ON cg_edges(lower(dst_name));
                CREATE INDEX IF NOT EXISTS idx_cg_edges_src_sym ON cg_edges(lower(src_symbol));
                """
            )
            self._conn.commit()

    def upsert_files(
        self,
        *,
        source: str,
        changed_nodes: dict[str, list[CodeNode]],
        changed_edges: dict[str, list[CodeEdge]],
        removed_paths: Iterable[str],
    ) -> None:
        with self._lock:
            to_clear = set(removed_paths) | set(changed_nodes) | set(changed_edges)
            for rel in to_clear:
                self._conn.execute("DELETE FROM cg_nodes WHERE source = ? AND rel_path = ?", (source, rel))
                self._conn.execute("DELETE FROM cg_edges WHERE source = ? AND rel_path = ?", (source, rel))
            for rel, nlist in changed_nodes.items():
                if nlist:
                    self._conn.executemany(
                        "INSERT INTO cg_nodes(source, rel_path, abs_path, name, qualname, kind, language, start_line, end_line) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        [
                            (n.source, n.rel_path, n.abs_path, n.name, n.qualname, n.kind, n.language, n.start_line, n.end_line)
                            for n in nlist
                        ],
                    )
            for rel, elist in changed_edges.items():
                if elist:
                    self._conn.executemany(
                        "INSERT INTO cg_edges(source, rel_path, src_symbol, dst_name, edge_kind, lineno) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        [
                            (e.source, e.rel_path, e.src_symbol, e.dst_name, e.edge_kind, e.lineno)
                            for e in elist
                        ],
                    )
            self._conn.commit()

    def _scope_clause(self, col: str, scope: Sequence[str] | None, source: str = "") -> tuple[str, list[str]]:
        clauses: list[str] = []
        params: list[str] = []
        if source:
            clauses.append(f"lower({col}) LIKE ?")
            params.append(f"%{source.lower()}%")
        if scope:
            ors = [f"lower({col}) LIKE ?" for _ in scope]
            clauses.append("(" + " OR ".join(ors) + ")")
            params.extend(f"%{s.lower()}%" for s in scope)
        return (" AND " + " AND ".join(clauses)) if clauses else "", params

    def find_callers(
        self,
        symbol: str,
        *,
        source: str = "",
        scope: Sequence[str] | None = None,
        limit: int = 40,
    ) -> CallersResult:
        """Return definitions, inbound callers/importers, and outbound callees for ``symbol``."""
        target = symbol.strip()
        short = target.split(".")[-1].lower()
        full_low = target.lower()
        sc_sql, sc_params = self._scope_clause("source", scope, source)

        with self._lock:
            def_rows = self._conn.execute(
                f"SELECT * FROM cg_nodes WHERE (lower(name) = ? OR lower(qualname) = ? OR lower(qualname) LIKE ?){sc_sql} "
                "ORDER BY source, rel_path, start_line LIMIT 30",
                [short, full_low, f"%.{short}", *sc_params],
            ).fetchall()
            defs = [
                CodeNode(
                    source=r["source"], rel_path=r["rel_path"], abs_path=r["abs_path"],
                    name=r["name"], qualname=r["qualname"], kind=r["kind"],
                    language=r["language"], start_line=r["start_line"], end_line=r["end_line"],
                )
                for r in def_rows
            ]

            caller_rows = self._conn.execute(
                f"SELECT * FROM cg_edges WHERE lower(dst_name) = ?{sc_sql} "
                "ORDER BY edge_kind, source, rel_path, lineno LIMIT ?",
                [short, *sc_params, limit],
            ).fetchall()
            callers = [
                CodeEdge(
                    source=r["source"], rel_path=r["rel_path"], src_symbol=r["src_symbol"],
                    dst_name=r["dst_name"], edge_kind=r["edge_kind"], lineno=r["lineno"],
                )
                for r in caller_rows
            ]

            callee_rows = self._conn.execute(
                f"SELECT * FROM cg_edges WHERE (lower(src_symbol) = ? OR lower(src_symbol) LIKE ?){sc_sql} "
                "ORDER BY edge_kind, lineno LIMIT ?",
                [full_low, f"%.{short}", *sc_params, limit],
            ).fetchall()
            callees = [
                CodeEdge(
                    source=r["source"], rel_path=r["rel_path"], src_symbol=r["src_symbol"],
                    dst_name=r["dst_name"], edge_kind=r["edge_kind"], lineno=r["lineno"],
                )
                for r in callee_rows
            ]

        return CallersResult(symbol=target, definitions=defs, callers=callers, callees=callees)

    def compute_impact(
        self,
        target: str,
        *,
        max_depth: int = 2,
        source: str = "",
        scope: Sequence[str] | None = None,
        limit: int = 80,
    ) -> ImpactResult:
        """BFS ripple-effect analysis: find transitive callers, files, and tests impacted by ``target``."""
        clean = target.strip()
        sc_sql, sc_params = self._scope_clause("source", scope, source)
        seed_names: set[str] = set()
        defs: list[CodeNode] = []

        with self._lock:
            # Target can be either a file path fragment OR a symbol name
            if "/" in clean or clean.endswith((".py", ".ts", ".js", ".rs", ".go", ".java")):
                stem = Path(clean).stem
                seed_names.add(stem.lower())
                rows = self._conn.execute(
                    f"SELECT * FROM cg_nodes WHERE lower(rel_path) LIKE ?{sc_sql} LIMIT 60",
                    [f"%{clean.lower()}%", *sc_params],
                ).fetchall()
                for r in rows:
                    defs.append(CodeNode(
                        source=r["source"], rel_path=r["rel_path"], abs_path=r["abs_path"],
                        name=r["name"], qualname=r["qualname"], kind=r["kind"],
                        language=r["language"], start_line=r["start_line"], end_line=r["end_line"],
                    ))
                    seed_names.add(r["name"].lower())
            else:
                short = clean.split(".")[-1].lower()
                seed_names.add(short)
                rows = self._conn.execute(
                    f"SELECT * FROM cg_nodes WHERE (lower(name) = ? OR lower(qualname) = ?){sc_sql} LIMIT 25",
                    [short, clean.lower(), *sc_params],
                ).fetchall()
                for r in rows:
                    defs.append(CodeNode(
                        source=r["source"], rel_path=r["rel_path"], abs_path=r["abs_path"],
                        name=r["name"], qualname=r["qualname"], kind=r["kind"],
                        language=r["language"], start_line=r["start_line"], end_line=r["end_line"],
                    ))

            visited_syms: set[str] = set(seed_names)
            queue: deque[tuple[str, int]] = deque((s, 1) for s in sorted(seed_names))
            impact_nodes: list[ImpactNode] = []
            seen_hits: set[tuple[str, str, str]] = set()
            affected_files: set[str] = set()
            affected_tests: set[str] = set()

            while queue and len(impact_nodes) < limit:
                sym, depth = queue.popleft()
                if depth > max_depth:
                    continue
                edge_rows = self._conn.execute(
                    f"SELECT * FROM cg_edges WHERE lower(dst_name) = ?{sc_sql} "
                    "ORDER BY edge_kind, source, rel_path, lineno LIMIT 50",
                    [sym, *sc_params],
                ).fetchall()
                for r in edge_rows:
                    src_sym = r["src_symbol"]
                    rel = r["rel_path"]
                    src_label = r["source"]
                    key = (src_label, rel, src_sym)
                    if key in seen_hits:
                        continue
                    seen_hits.add(key)
                    is_test = _is_test_path(rel)
                    full_ref = f"{src_label}:{rel}"
                    affected_files.add(full_ref)
                    if is_test:
                        affected_tests.add(full_ref)
                    impact_nodes.append(ImpactNode(
                        depth=depth,
                        source=src_label,
                        rel_path=rel,
                        symbol=src_sym,
                        via_edge=f"{r['edge_kind']}({sym})",
                        lineno=int(r["lineno"]),
                        is_test=is_test,
                    ))
                    next_sym = src_sym.split(".")[-1].lower()
                    if next_sym and next_sym not in visited_syms and depth < max_depth:
                        visited_syms.add(next_sym)
                        queue.append((next_sym, depth + 1))

        return ImpactResult(
            target=clean,
            max_depth=max_depth,
            definitions=defs,
            affected_files=sorted(affected_files),
            affected_tests=sorted(affected_tests),
            impact_nodes=impact_nodes[:limit],
        )
