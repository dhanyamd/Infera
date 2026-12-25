"""Multi-language tree-sitter AST chunker, import-aware call graph, and Personalized PageRank repo map.

Implements the core structural context patterns proven by Aider (``repomap.py``)
and RepoGraph (ICLR):
1. Multi-language ``tree-sitter`` AST chunking + signature extraction (Python,
   JS/TS, Rust, Go, Java).
2. Import-aware symbol resolution (resolves ``from pkg.mod import fn as alias``
   and ``mod.fn()`` qualifiers to eliminate false-positive name collisions on
   common names like ``verify()`` or ``run()``).
3. Persistent SQLite dependency graph (``find_callers``, BFS ``compute_impact``)
   plus **Personalized PageRank** token-budgeted repo maps (``build_repomap``).
"""

from __future__ import annotations

import re
import sqlite3
import threading
from collections import defaultdict, deque
from pathlib import Path
from typing import Iterable, Literal, Sequence

import numpy as np
from scipy import sparse

from lab.pkg_atlas.models import (
    CallersResult,
    CodeEdge,
    CodeNode,
    DocChunk,
    EdgeKind,
    ImpactNode,
    ImpactResult,
    RepoMapEntry,
    RepoMapResult,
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
    ".sh": "bash",
    ".bash": "bash",
    ".sql": "sql",
}

_PARSER_CACHE: dict[str, object | None] = {}

_DEF_NODE_TYPES: dict[str, set[str]] = {
    "python": {"function_definition", "class_definition"},
    "javascript": {"function_declaration", "class_declaration", "method_definition"},
    "rust": {"function_item", "struct_item", "enum_item", "trait_item", "impl_item"},
    "go": {"function_declaration", "method_declaration", "type_spec"},
    "java": {"class_declaration", "interface_declaration", "method_declaration", "constructor_declaration"},
    "bash": {"function_definition"},
    "sql": {"create_table", "create_view", "create_function"},
}

_CALL_NODE_TYPES: set[str] = {"call", "call_expression", "method_invocation"}
_IMPORT_NODE_TYPES: set[str] = {
    "import_statement",
    "import_from_statement",
    "use_declaration",
    "import_spec",
    "import_declaration",
}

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
        "bash": "tree_sitter_bash",
        "sql": "tree_sitter_sql",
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


def _extract_signature(lines: list[str], start_line: int) -> str:
    """Extract a clean single-line signature header for repo-map rendering."""
    raw = lines[start_line - 1].strip() if 1 <= start_line <= len(lines) else ""
    if raw.endswith("(") and start_line < len(lines):
        joined = " ".join(ln.strip() for ln in lines[start_line - 1 : min(len(lines), start_line + 3)])
        raw = joined
    # Strip trailing body opener
    raw = raw.split("{", 1)[0].rstrip()
    if raw.endswith(":"):
        raw = raw[:-1].rstrip()
    return raw[:140]


def _parse_import_bindings(
    src_bytes: bytes,
    node: object,
) -> tuple[list[tuple[str, str]], dict[str, tuple[str, str]], dict[str, str]]:
    """Pure tree-sitter AST import parser across Python, JS/TS, Rust, Go, and Java (zero regexes).

    Returns:
      - ``raw_imports``: list of ``(dst_name, dst_qualifier)`` pairs
      - ``symbol_aliases``: ``local_name -> (module_qualifier, orig_symbol_name)``
      - ``module_aliases``: ``local_mod_alias -> module_qualifier``
    """
    raw_imports: list[tuple[str, str]] = []
    sym_aliases: dict[str, tuple[str, str]] = {}
    mod_aliases: dict[str, str] = {}
    ntype: str = node.type  # type: ignore[attr-defined]
    children: list[object] = list(node.children)  # type: ignore[attr-defined]

    # 1. Python: `from pkg.sub import (Foo as F, bar)`
    if ntype == "import_from_statement":
        mod_node = node.child_by_field_name("module_name")  # type: ignore[attr-defined]
        mod_path = _node_text(src_bytes, mod_node).strip().lstrip(".") if mod_node is not None else ""
        if mod_path:
            raw_imports.append((mod_path.split(".")[-1], mod_path))
        saw_import_kw = False
        for ch in children:
            ct: str = ch.type  # type: ignore[attr-defined]
            if ct == "import":
                saw_import_kw = True
                continue
            if not saw_import_kw:
                continue
            if ct == "aliased_import":
                nm_n = ch.child_by_field_name("name")  # type: ignore[attr-defined]
                al_n = ch.child_by_field_name("alias")  # type: ignore[attr-defined]
                orig = _node_text(src_bytes, nm_n).strip() if nm_n is not None else ""
                alias = _node_text(src_bytes, al_n).strip() if al_n is not None else orig
                if orig:
                    raw_imports.append((orig, mod_path))
                    sym_aliases[alias] = (mod_path, orig)
            elif ct in ("dotted_name", "identifier"):
                orig = _node_text(src_bytes, ch).strip()
                if orig:
                    raw_imports.append((orig, mod_path))
                    sym_aliases[orig] = (mod_path, orig)
        return raw_imports, sym_aliases, mod_aliases

    # 2. JS/TS `import_statement` (has `source` string node) vs Python `import_statement`
    if ntype == "import_statement":
        src_node = node.child_by_field_name("source")  # type: ignore[attr-defined]
        if src_node is not None:
            # JavaScript / TypeScript: import Default, { a as b }, * as ns from "./auth/jwt"
            mod_raw = _node_text(src_bytes, src_node).strip().strip("\"'")
            mod_path = mod_raw.lstrip("./").replace("/", ".")
            for ch in children:
                if ch.type == "import_clause":  # type: ignore[attr-defined]
                    for cl in ch.children:  # type: ignore[attr-defined]
                        clt: str = cl.type  # type: ignore[attr-defined]
                        if clt == "identifier":
                            nm = _node_text(src_bytes, cl).strip()
                            if nm:
                                raw_imports.append((nm, mod_path))
                                sym_aliases[nm] = (mod_path, nm)
                                mod_aliases[nm] = mod_path
                        elif clt == "namespace_import":
                            for sub in cl.children:  # type: ignore[attr-defined]
                                if sub.type == "identifier":  # type: ignore[attr-defined]
                                    ns = _node_text(src_bytes, sub).strip()
                                    if ns:
                                        raw_imports.append((ns, mod_path))
                                        mod_aliases[ns] = mod_path
                        elif clt == "named_imports":
                            for spec in cl.children:  # type: ignore[attr-defined]
                                if spec.type == "import_specifier":  # type: ignore[attr-defined]
                                    nm_n = spec.child_by_field_name("name")  # type: ignore[attr-defined]
                                    al_n = spec.child_by_field_name("alias")  # type: ignore[attr-defined]
                                    orig = _node_text(src_bytes, nm_n).strip() if nm_n is not None else ""
                                    alias = _node_text(src_bytes, al_n).strip() if al_n is not None else orig
                                    if orig:
                                        raw_imports.append((orig, mod_path))
                                        sym_aliases[alias] = (mod_path, orig)
            return raw_imports, sym_aliases, mod_aliases

        # Python: `import pkg.auth as a, billing`
        for ch in children:
            ct = ch.type  # type: ignore[attr-defined]
            if ct == "aliased_import":
                nm_n = ch.child_by_field_name("name")  # type: ignore[attr-defined]
                al_n = ch.child_by_field_name("alias")  # type: ignore[attr-defined]
                mod_path = _node_text(src_bytes, nm_n).strip() if nm_n is not None else ""
                alias = _node_text(src_bytes, al_n).strip() if al_n is not None else ""
                if mod_path:
                    raw_imports.append((mod_path.split(".")[-1], mod_path))
                    mod_aliases[alias or mod_path.split(".")[-1]] = mod_path
                    mod_aliases[mod_path] = mod_path
            elif ct in ("dotted_name", "identifier"):
                mod_path = _node_text(src_bytes, ch).strip()
                if mod_path:
                    tail = mod_path.split(".")[-1]
                    raw_imports.append((tail, mod_path))
                    mod_aliases[tail] = mod_path
                    mod_aliases[mod_path] = mod_path
        return raw_imports, sym_aliases, mod_aliases

    # 3. Rust: `use crate::auth::{verify, sign as s};` / `use std::collections::HashMap;`
    if ntype == "use_declaration":
        def _walk_rust_use(u_node: object, prefix: list[str]) -> None:
            ut: str = u_node.type  # type: ignore[attr-defined]
            if ut == "scoped_use_list":
                path_n = u_node.child_by_field_name("path")  # type: ignore[attr-defined]
                list_n = u_node.child_by_field_name("list")  # type: ignore[attr-defined]
                extra = (
                    [p for p in _node_text(src_bytes, path_n).split("::") if p and p not in {"crate", "self", "super"}]
                    if path_n is not None
                    else []
                )
                if list_n is not None:
                    for item in list_n.children:  # type: ignore[attr-defined]
                        _walk_rust_use(item, prefix + extra)
            elif ut == "use_as_clause":
                path_n = u_node.child_by_field_name("path")  # type: ignore[attr-defined]
                al_n = u_node.child_by_field_name("alias")  # type: ignore[attr-defined]
                parts = prefix + (
                    [p for p in _node_text(src_bytes, path_n).split("::") if p and p not in {"crate", "self", "super"}]
                    if path_n is not None
                    else []
                )
                alias = _node_text(src_bytes, al_n).strip() if al_n is not None else ""
                if parts:
                    orig = parts[-1]
                    mod_p = ".".join(parts[:-1])
                    raw_imports.append((orig, mod_p))
                    sym_aliases[alias or orig] = (mod_p, orig)
            elif ut in ("scoped_identifier", "identifier"):
                parts = prefix + [
                    p for p in _node_text(src_bytes, u_node).split("::") if p and p not in {"crate", "self", "super"}
                ]
                if parts:
                    orig = parts[-1]
                    mod_p = ".".join(parts[:-1])
                    raw_imports.append((orig, mod_p))
                    sym_aliases[orig] = (mod_p, orig)
                    mod_aliases[orig] = ".".join(parts)

        arg = node.child_by_field_name("argument")  # type: ignore[attr-defined]
        if arg is not None:
            _walk_rust_use(arg, [])
        else:
            for ch in children:
                if ch.type not in ("use", "visibility_modifier", ";"):  # type: ignore[attr-defined]
                    _walk_rust_use(ch, [])
        return raw_imports, sym_aliases, mod_aliases

    # 4. Go: `import_spec` (`auth "github.com/acme/svc/auth"` or `"net/http"`)
    if ntype == "import_spec":
        name_n = node.child_by_field_name("name")  # type: ignore[attr-defined]
        path_n = node.child_by_field_name("path")  # type: ignore[attr-defined]
        raw_p = _node_text(src_bytes, path_n).strip().strip('"`') if path_n is not None else ""
        mod_path = raw_p.strip("/").replace("/", ".")
        mod_tail = mod_path.split(".")[-1] if mod_path else ""
        alias = _node_text(src_bytes, name_n).strip() if name_n is not None else mod_tail
        if mod_tail:
            raw_imports.append((mod_tail, mod_path))
            if alias and alias not in (".", "_"):
                mod_aliases[alias] = mod_path
        return raw_imports, sym_aliases, mod_aliases

    # 5. Java `import_declaration` (note: Go also uses `import_declaration` wrapping `import_spec` children)
    if ntype == "import_declaration":
        is_static = any(ch.type == "static" for ch in children)  # type: ignore[attr-defined]
        for ch in children:
            if ch.type in ("scoped_identifier", "identifier"):  # type: ignore[attr-defined]
                dotted = _node_text(src_bytes, ch).strip()
                parts = [p for p in dotted.split(".") if p and p != "*"]
                if len(parts) >= 2:
                    orig = parts[-1]
                    mod_path = ".".join(parts[:-1])
                    raw_imports.append((orig, mod_path))
                    sym_aliases[orig] = (mod_path, orig)
                    if not is_static:
                        mod_aliases[orig] = dotted
        return raw_imports, sym_aliases, mod_aliases

    return raw_imports, sym_aliases, mod_aliases


def _extract_call_expr(src_bytes: bytes, node: object) -> tuple[str, str]:
    """Return ``(receiver_prefix, callee_name)`` for a call AST node."""
    fn = node.child_by_field_name("function")  # type: ignore[attr-defined]
    if fn is not None:
        raw = _node_text(src_bytes, fn).strip()
    else:
        # Java method_invocation splits receiver into `object` and method into `name`
        name_node = node.child_by_field_name("name")  # type: ignore[attr-defined]
        if name_node is None:
            return "", ""
        obj_node = node.child_by_field_name("object")  # type: ignore[attr-defined]
        name_txt = _node_text(src_bytes, name_node).strip()
        raw = f"{_node_text(src_bytes, obj_node).strip()}.{name_txt}" if obj_node is not None else name_txt
    if not raw:
        return "", ""
    parts = [p.strip() for p in re.split(r"[.:]+", raw) if p.strip()]
    if not parts:
        return "", ""
    target = parts[-1]
    if not re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", target) or len(target) < 2:
        return "", ""
    prefix = ".".join(parts[:-1]) if len(parts) > 1 else ""
    return prefix, target


def _module_from_rel_path(rel_path: str) -> str:
    p = Path(rel_path)
    parts = list(p.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def analyze_file_ast(
    *,
    source: str,
    rel_path: str,
    abs_path: str,
    text: str,
) -> tuple[list[CodeNode], list[CodeEdge], list[DocChunk]]:
    """Parse one code file into AST nodes, import-resolved call edges, and AST-aligned chunks."""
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
        for m in _FALLBACK_DEF_RE.finditer(text):
            ln = text[: m.start()].count("\n") + 1
            name = m.group(1)
            nodes.append(CodeNode(
                source=source, rel_path=rel_path, abs_path=abs_path,
                name=name, qualname=name, kind="symbol", language=lang or suffix.lstrip(".") or "text",
                signature=_extract_signature(lines, ln),
                start_line=ln, end_line=min(len(lines), ln + 30),
            ))
        return nodes, edges, chunks

    src_bytes = text.encode("utf-8", errors="replace")
    tree = parser.parse(src_bytes)  # type: ignore[attr-defined]
    def_types = _DEF_NODE_TYPES.get(lang, set())
    file_mod = _module_from_rel_path(rel_path)

    # Pass 1: collect local definitions + file-level import bindings for scope resolution
    local_defs: set[str] = set()
    sym_aliases: dict[str, tuple[str, str]] = {}
    mod_aliases: dict[str, str] = {}

    def _collect_bindings(node: object) -> None:
        ntype: str = node.type  # type: ignore[attr-defined]
        if ntype in def_types:
            nm = _extract_def_name(src_bytes, node)
            if nm:
                local_defs.add(nm)
        elif ntype in _IMPORT_NODE_TYPES:
            _, s_al, m_al = _parse_import_bindings(src_bytes, node)
            sym_aliases.update(s_al)
            mod_aliases.update(m_al)
        for ch in node.children:  # type: ignore[attr-defined]
            _collect_bindings(ch)

    _collect_bindings(tree.root_node)

    # Pass 2: emit AST nodes, chunks, and import-resolved edges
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
                sig = _extract_signature(lines, start_ln)
                nodes.append(CodeNode(
                    source=source,
                    rel_path=rel_path,
                    abs_path=abs_path,
                    name=name,
                    qualname=qual,
                    kind=kind,
                    language=lang,
                    signature=sig,
                    start_line=start_ln,
                    end_line=end_ln,
                ))
                if "class" in ntype:
                    sc = node.child_by_field_name("superclasses") or node.child_by_field_name("superclass")  # type: ignore[attr-defined]
                    if sc is not None:
                        for base_tok in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", _node_text(src_bytes, sc)):
                            qual_mod, orig = sym_aliases.get(base_tok, ("", base_tok))
                            conf: Literal["resolved", "same_file", "name_match"] = (
                                "resolved" if qual_mod else ("same_file" if orig in local_defs else "name_match")
                            )
                            edges.append(CodeEdge(
                                source=source, rel_path=rel_path, src_symbol=qual,
                                dst_name=orig, dst_qualifier=qual_mod or (file_mod if conf == "same_file" else ""),
                                edge_kind="inherits", lineno=start_ln, confidence=conf,
                            ))
                # Attach contiguous leading doc comments / decorators / attributes immediately above the def
                chunk_start = start_ln
                while chunk_start > 1:
                    prev_s = lines[chunk_start - 2].strip()
                    if prev_s.startswith(("//", "#", "/*", "*", "*/", "@", "#[", '"""', "'''")):
                        chunk_start -= 1
                    else:
                        break
                span = end_ln - chunk_start + 1
                if span <= 140 or not scope_stack:
                    slice_end = min(end_ln, chunk_start + 139) if span > 140 else end_ln
                    body = "\n".join(lines[chunk_start - 1 : slice_end]).strip()
                    if body:
                        chunks.append(DocChunk(
                            source=source,
                            rel_path=rel_path,
                            abs_path=abs_path,
                            title=f"{kind} {qual}",
                            start_line=chunk_start,
                            end_line=slice_end,
                            text=body[:4500],
                        ))
                scope_stack.append(name)
                pushed = True
                cur_scope = qual
        elif ntype in _CALL_NODE_TYPES:
            prefix, target = _extract_call_expr(src_bytes, node)
            if target and target != cur_scope.split(".")[-1]:
                dst_qual = ""
                dst_name = target
                conf = "name_match"
                if not prefix:
                    if target in sym_aliases:
                        dst_qual, dst_name = sym_aliases[target]
                        conf = "resolved"
                    elif target in local_defs:
                        dst_qual = file_mod
                        conf = "same_file"
                else:
                    if prefix in mod_aliases:
                        dst_qual = mod_aliases[prefix]
                        conf = "resolved"
                    elif prefix in sym_aliases:
                        m_q, orig_cls = sym_aliases[prefix]
                        dst_qual = f"{m_q}.{orig_cls}" if m_q else orig_cls
                        conf = "resolved"
                    elif prefix in {"self", "cls", "this"} and target in local_defs:
                        dst_qual = file_mod
                        conf = "same_file"
                    else:
                        dst_qual = prefix
                edges.append(CodeEdge(
                    source=source,
                    rel_path=rel_path,
                    src_symbol=cur_scope,
                    dst_name=dst_name,
                    dst_qualifier=dst_qual,
                    edge_kind="calls",
                    lineno=int(node.start_point[0]) + 1,  # type: ignore[attr-defined]
                    confidence=conf,
                ))
        elif ntype in _IMPORT_NODE_TYPES:
            ln = int(node.start_point[0]) + 1  # type: ignore[attr-defined]
            raw_imps, _, _ = _parse_import_bindings(src_bytes, node)
            for imp_name, imp_qual in raw_imps:
                edges.append(CodeEdge(
                    source=source,
                    rel_path=rel_path,
                    src_symbol=cur_scope,
                    dst_name=imp_name,
                    dst_qualifier=imp_qual,
                    edge_kind="imports",
                    lineno=ln,
                    confidence="resolved" if imp_qual else "name_match",
                ))

        for child in node.children:  # type: ignore[attr-defined]
            _walk(child, scope_stack)
        if pushed:
            scope_stack.pop()

    _walk(tree.root_node, [])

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

    seen_e: set[tuple[str, str, str, EdgeKind, int]] = set()
    uniq_edges: list[CodeEdge] = []
    for e in edges:
        k = (e.src_symbol, e.dst_name, e.dst_qualifier, e.edge_kind, e.lineno)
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


def _qualifier_matches(edge_qual: str, target_qual: str) -> bool:
    """Return True if an edge's resolved module qualifier is compatible with ``target_qual``."""
    if not target_qual:
        return True
    eq = edge_qual.lower().strip(".")
    tq = target_qual.lower().strip(".")
    if not eq:
        return False
    return eq == tq or eq.endswith(f".{tq}") or tq.endswith(f".{eq}") or (tq in eq.split("."))


class CodeGraphStore:
    """Persistent SQLite symbol + import-resolved call graph + Personalized PageRank repo map."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), timeout=30.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA busy_timeout=15000")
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
                    signature TEXT NOT NULL DEFAULT '',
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
                    dst_qualifier TEXT NOT NULL DEFAULT '',
                    edge_kind TEXT NOT NULL,
                    lineno INTEGER NOT NULL,
                    confidence TEXT NOT NULL DEFAULT 'name_match'
                );
                CREATE INDEX IF NOT EXISTS idx_cg_edges_src_file ON cg_edges(source, rel_path);
                CREATE INDEX IF NOT EXISTS idx_cg_edges_dst ON cg_edges(lower(dst_name));
                CREATE INDEX IF NOT EXISTS idx_cg_edges_src_sym ON cg_edges(lower(src_symbol));
                """
            )
            # Safe schema migration for DBs created before signature/dst_qualifier/confidence existed
            node_cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(cg_nodes)").fetchall()}
            if "signature" not in node_cols:
                self._conn.execute("ALTER TABLE cg_nodes ADD COLUMN signature TEXT NOT NULL DEFAULT ''")
            edge_cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(cg_edges)").fetchall()}
            if "dst_qualifier" not in edge_cols:
                self._conn.execute("ALTER TABLE cg_edges ADD COLUMN dst_qualifier TEXT NOT NULL DEFAULT ''")
            if "confidence" not in edge_cols:
                self._conn.execute("ALTER TABLE cg_edges ADD COLUMN confidence TEXT NOT NULL DEFAULT 'name_match'")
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
                        "INSERT INTO cg_nodes(source, rel_path, abs_path, name, qualname, kind, language, signature, start_line, end_line) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        [
                            (n.source, n.rel_path, n.abs_path, n.name, n.qualname, n.kind, n.language, n.signature, n.start_line, n.end_line)
                            for n in nlist
                        ],
                    )
            for rel, elist in changed_edges.items():
                if elist:
                    self._conn.executemany(
                        "INSERT INTO cg_edges(source, rel_path, src_symbol, dst_name, dst_qualifier, edge_kind, lineno, confidence) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        [
                            (e.source, e.rel_path, e.src_symbol, e.dst_name, e.dst_qualifier, e.edge_kind, e.lineno, e.confidence)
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
        """Return definitions, import-resolved callers/importers, and callees for ``symbol``.

        Accepts either an unqualified name (``verify``) or a module-qualified
        name (``auth.verify``) to disambiguate colliding symbol names!
        """
        target = symbol.strip()
        parts = target.split(".")
        short = parts[-1].lower()
        target_qual = ".".join(parts[:-1]).lower() if len(parts) > 1 else ""
        full_low = target.lower()
        sc_sql, sc_params = self._scope_clause("source", scope, source)

        with self._lock:
            def_rows = self._conn.execute(
                f"SELECT * FROM cg_nodes WHERE (lower(name) = ? OR lower(qualname) = ? OR lower(qualname) LIKE ?){sc_sql} "
                "ORDER BY source, rel_path, start_line LIMIT 40",
                [short, full_low, f"%.{short}", *sc_params],
            ).fetchall()
            defs = [
                CodeNode(
                    source=r["source"], rel_path=r["rel_path"], abs_path=r["abs_path"],
                    name=r["name"], qualname=r["qualname"], kind=r["kind"],
                    language=r["language"], signature=r["signature"],
                    start_line=r["start_line"], end_line=r["end_line"],
                )
                for r in def_rows
            ]
            if target_qual:
                filtered_defs = [
                    d for d in defs
                    if _qualifier_matches(_module_from_rel_path(d.rel_path), target_qual)
                    or target_qual in d.qualname.lower()
                ]
                if filtered_defs:
                    defs = filtered_defs

            caller_rows = self._conn.execute(
                f"SELECT * FROM cg_edges WHERE lower(dst_name) = ?{sc_sql} "
                "ORDER BY CASE confidence WHEN 'resolved' THEN 0 WHEN 'same_file' THEN 1 ELSE 2 END, "
                "edge_kind, source, rel_path, lineno LIMIT ?",
                [short, *sc_params, max(limit * 3, 120)],
            ).fetchall()
            callers_all = [
                CodeEdge(
                    source=r["source"], rel_path=r["rel_path"], src_symbol=r["src_symbol"],
                    dst_name=r["dst_name"], dst_qualifier=r["dst_qualifier"],
                    edge_kind=r["edge_kind"], lineno=r["lineno"], confidence=r["confidence"],
                )
                for r in caller_rows
            ]
            if target_qual:
                # Filter out edges that clearly belong to a *different* module qualifier!
                callers = [
                    e for e in callers_all
                    if _qualifier_matches(e.dst_qualifier, target_qual)
                    or (e.confidence == "same_file" and _qualifier_matches(_module_from_rel_path(e.rel_path), target_qual))
                ][:limit]
            else:
                callers = callers_all[:limit]

            callee_rows = self._conn.execute(
                f"SELECT * FROM cg_edges WHERE (lower(src_symbol) = ? OR lower(src_symbol) LIKE ?){sc_sql} "
                "ORDER BY CASE WHEN EXISTS (SELECT 1 FROM cg_nodes n WHERE lower(n.name) = lower(cg_edges.dst_name)) "
                "THEN 0 ELSE 1 END, edge_kind, lineno LIMIT ?",
                [full_low, f"%.{short}", *sc_params, limit],
            ).fetchall()
            callees = [
                CodeEdge(
                    source=r["source"], rel_path=r["rel_path"], src_symbol=r["src_symbol"],
                    dst_name=r["dst_name"], dst_qualifier=r["dst_qualifier"],
                    edge_kind=r["edge_kind"], lineno=r["lineno"], confidence=r["confidence"],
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
        """Import-aware BFS ripple-effect analysis: find transitive callers, files, and tests impacted by ``target``."""
        clean = target.strip()
        sc_sql, sc_params = self._scope_clause("source", scope, source)
        seed_pairs: set[tuple[str, str]] = set()  # (short_name_low, qualifier_low)
        defs: list[CodeNode] = []

        with self._lock:
            if "/" in clean or Path(clean).suffix.lower() in _LANG_BY_SUFFIX:
                stem = Path(clean).stem.lower()
                seed_pairs.add((stem, ""))
                rows = self._conn.execute(
                    f"SELECT * FROM cg_nodes WHERE lower(rel_path) LIKE ?{sc_sql} LIMIT 60",
                    [f"%{clean.lower()}%", *sc_params],
                ).fetchall()
                for r in rows:
                    d = CodeNode(
                        source=r["source"], rel_path=r["rel_path"], abs_path=r["abs_path"],
                        name=r["name"], qualname=r["qualname"], kind=r["kind"],
                        language=r["language"], signature=r["signature"],
                        start_line=r["start_line"], end_line=r["end_line"],
                    )
                    defs.append(d)
                    seed_pairs.add((d.name.lower(), _module_from_rel_path(d.rel_path).lower()))
            else:
                parts = clean.split(".")
                short = parts[-1].lower()
                tqual = ".".join(parts[:-1]).lower() if len(parts) > 1 else ""
                seed_pairs.add((short, tqual))
                rows = self._conn.execute(
                    f"SELECT * FROM cg_nodes WHERE (lower(name) = ? OR lower(qualname) = ?){sc_sql} LIMIT 25",
                    [short, clean.lower(), *sc_params],
                ).fetchall()
                for r in rows:
                    d = CodeNode(
                        source=r["source"], rel_path=r["rel_path"], abs_path=r["abs_path"],
                        name=r["name"], qualname=r["qualname"], kind=r["kind"],
                        language=r["language"], signature=r["signature"],
                        start_line=r["start_line"], end_line=r["end_line"],
                    )
                    if not tqual or _qualifier_matches(_module_from_rel_path(d.rel_path), tqual):
                        defs.append(d)

            visited_syms: set[tuple[str, str]] = set(seed_pairs)
            queue: deque[tuple[str, str, int]] = deque((s, q, 1) for s, q in sorted(seed_pairs))
            impact_nodes: list[ImpactNode] = []
            seen_hits: set[tuple[str, str, str]] = set()
            affected_files: set[str] = set()
            affected_tests: set[str] = set()

            while queue and len(impact_nodes) < limit:
                sym, qual, depth = queue.popleft()
                if depth > max_depth:
                    continue
                edge_rows = self._conn.execute(
                    f"SELECT * FROM cg_edges WHERE lower(dst_name) = ?{sc_sql} "
                    "ORDER BY CASE confidence WHEN 'resolved' THEN 0 WHEN 'same_file' THEN 1 ELSE 2 END, "
                    "edge_kind, source, rel_path, lineno LIMIT 60",
                    [sym, *sc_params],
                ).fetchall()
                for r in edge_rows:
                    if qual and r["dst_qualifier"] and not _qualifier_matches(r["dst_qualifier"], qual):
                        continue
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
                        via_edge=f"{r['edge_kind']}({sym})[{r['confidence']}]",
                        lineno=int(r["lineno"]),
                        is_test=is_test,
                    ))
                    next_sym = src_sym.split(".")[-1].lower()
                    next_qual = _module_from_rel_path(rel).lower()
                    if next_sym and (next_sym, next_qual) not in visited_syms and depth < max_depth:
                        visited_syms.add((next_sym, next_qual))
                        queue.append((next_sym, next_qual, depth + 1))

        return ImpactResult(
            target=clean,
            max_depth=max_depth,
            definitions=defs,
            affected_files=sorted(affected_files),
            affected_tests=sorted(affected_tests),
            impact_nodes=impact_nodes[:limit],
        )

    def build_repomap(
        self,
        *,
        focus: Sequence[str] = (),
        token_budget: int = 2000,
        source: str = "",
        scope: Sequence[str] | None = None,
    ) -> RepoMapResult:
        """Build an Aider/RepoGraph-style Personalized PageRank structural signature map."""
        sc_sql, sc_params = self._scope_clause("source", scope, source)
        clean_focus = [f.strip() for f in focus if f.strip()]

        with self._lock:
            node_rows = self._conn.execute(
                f"SELECT source, rel_path, name, qualname, kind, language, signature, start_line "
                f"FROM cg_nodes WHERE 1=1{sc_sql} ORDER BY source, rel_path, start_line",
                sc_params,
            ).fetchall()
            edge_rows = self._conn.execute(
                f"SELECT source, rel_path, dst_name, dst_qualifier, edge_kind, confidence "
                f"FROM cg_edges WHERE 1=1{sc_sql}",
                sc_params,
            ).fetchall()

        if not node_rows:
            return RepoMapResult(focus=clean_focus, token_budget=token_budget, rendered_map="No indexed code symbols found.")

        # Map files -> symbols, and symbol_name -> defining files
        file_nodes: dict[tuple[str, str], list[sqlite3.Row]] = defaultdict(list)
        def_files_by_name: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for r in node_rows:
            fk = (str(r["source"]), str(r["rel_path"]))
            file_nodes[fk].append(r)
            nm = str(r["name"]).lower()
            if fk not in def_files_by_name[nm]:
                def_files_by_name[nm].append(fk)

        files = sorted(file_nodes.keys())
        n = len(files)
        f_idx = {fk: i for i, fk in enumerate(files)}

        # Build weighted directed file dependency matrix M (col-stochastic for PageRank)
        adj: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))
        for e in edge_rows:
            src_fk = (str(e["source"]), str(e["rel_path"]))
            if src_fk not in f_idx:
                continue
            u = f_idx[src_fk]
            dst_nm = str(e["dst_name"]).lower()
            dst_qual = str(e["dst_qualifier"]).lower()
            cands = def_files_by_name.get(dst_nm, [])
            if not cands:
                continue
            # Prefer qualifier-matched definition files over ambiguous matches
            if dst_qual:
                matched = [fk for fk in cands if _qualifier_matches(_module_from_rel_path(fk[1]), dst_qual)]
                if matched:
                    cands = matched
            base_w = 2.0 if e["confidence"] == "resolved" else (1.0 if e["edge_kind"] == "imports" else 0.6)
            w = base_w / len(cands)
            for dst_fk in cands:
                v = f_idx[dst_fk]
                if u != v:
                    # Directed caller -> callee edge (Aider repomap formulation: referenced definitions accumulate rank)
                    adj[u][v] += w

        # Personalization vector: boost files/symbols explicitly named in `focus`
        pers = np.ones(n, dtype=np.float64)
        if clean_focus:
            low_focus = [f.lower() for f in clean_focus]
            for i, (src_l, rel_p) in enumerate(files):
                sym_names = {str(r["name"]).lower() for r in file_nodes[(src_l, rel_p)]}
                if any(f in rel_p.lower() or f in sym_names or f in src_l.lower() for f in low_focus):
                    pers[i] = 12.0
        pers /= pers.sum()

        # Vectorized CSR sparse Personalized PageRank (Aider repomap formulation, damping = 0.85)
        rows_i: list[int] = []
        cols_i: list[int] = []
        vals_f: list[float] = []
        for u, nbrs in adj.items():
            for v, w in nbrs.items():
                rows_i.append(u)
                cols_i.append(v)
                vals_f.append(w)

        rank = pers.copy()
        damping = 0.85
        if rows_i:
            mat = sparse.coo_matrix(
                (np.asarray(vals_f, dtype=np.float64), (np.asarray(rows_i, dtype=np.int32), np.asarray(cols_i, dtype=np.int32))),
                shape=(n, n),
            ).tocsr()
            out_deg = np.asarray(mat.sum(axis=1)).ravel()
            dangling_mask = out_deg <= 0.0
            inv_deg = np.where(dangling_mask, 0.0, 1.0 / np.maximum(out_deg, 1e-15))
            trans_t = (mat.T.multiply(inv_deg)).tocsr()
            teleport = (1.0 - damping) * pers
            has_dangling = bool(dangling_mask.any())
            for _ in range(40):
                new_rank = teleport + damping * (trans_t @ rank)
                if has_dangling:
                    dang = float(rank[dangling_mask].sum())
                    if dang > 0.0:
                        new_rank += damping * dang * pers
                delta = float(np.abs(new_rank - rank).sum())
                rank = new_rank
                if delta < 1e-6:
                    break

        order = np.argsort(rank)[::-1]
        char_budget = max(400, token_budget * 4)
        used_chars = 0
        entries: list[RepoMapEntry] = []
        rendered_lines: list[str] = [
            f"# Personalized PageRank Repo Map (files={n}, budget~{token_budget} tok"
            + (f", focus={clean_focus}" if clean_focus else "")
            + ")"
        ]

        for idx in order:
            fk = files[int(idx)]
            score = round(float(rank[int(idx)]), 4)
            rows_f = file_nodes[fk]
            lang = str(rows_f[0]["language"]) if rows_f else ""
            sigs: list[str] = []
            for r in rows_f[:25]:
                sig = str(r["signature"] or f"{r['kind']} {r['qualname']}")
                sigs.append(f"L{r['start_line']}: {sig}")
            block_lines = [f"\n## [{fk[0]}] `{fk[1]}` (rank={score})"] + [f"  {s}" for s in sigs]
            block = "\n".join(block_lines)
            if used_chars + len(block) > char_budget and entries:
                break
            used_chars += len(block)
            rendered_lines.append(block)
            entries.append(RepoMapEntry(
                rank_score=score,
                source=fk[0],
                rel_path=fk[1],
                language=lang,
                symbols=sigs,
            ))

        return RepoMapResult(
            focus=clean_focus,
            token_budget=token_budget,
            total_files_ranked=n,
            entries=entries,
            rendered_map="\n".join(rendered_lines),
        )
