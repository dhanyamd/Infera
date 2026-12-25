"""Universal source ingestion, multi-language symbol extraction, docs crawling, & registry search.

Provides unified local + remote source context inside ``pkg-atlas`` with zero
cloud dependencies and zero untrusted code execution:
- Persistent SQLite FTS5 chunk store with Porter stemming, trigram fuzzy bonus,
  regex grep, and automatic incremental mtime sync on local directories.
- Multi-ecosystem registry search (`pypi`, `npm`, `crates`, `go`, `github`) and
  zero-exec archive unpacking (`pypi:<pkg>`, `npm:<pkg>`, `crates:<pkg>`, `github:<o>/<r>`).
- Multi-page documentation crawler (`sitemap.xml` + same-prefix links up to `max_pages`).
- Research papers (`arxiv:<id>`, PDF URLs, local `.pdf`) via `wesearch.paper.fetch` + `pypdfium2`.
- Multi-language structural symbol indexing (Rust, Go, TS/JS, C/C++/CUDA, SystemVerilog)
  plus `.csv`/`.tsv` schema previews and Python AST + runtime MRO indexing.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import tarfile
import threading
import time
import tomllib
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Iterable, Sequence
from urllib.parse import quote, urljoin, urlparse

import httpx2
import pypdfium2
import yaml

from lab.pkg_atlas.codegraph import CodeGraphStore, analyze_file_ast
from lab.pkg_atlas.memory import AgentMemoryStore
from lab.pkg_atlas.models import (
    CallersResult,
    CodeEdge,
    CodeNode,
    DocChunk,
    DocsSearchResult,
    ExploreResult,
    GitCommitEntry,
    GitContextResult,
    GrepResult,
    ImpactResult,
    IndexedSourceInfo,
    IndexSourcesResult,
    RegistryHit,
    RegistrySearchResult,
    RepoMapResult,
    SourceKind,
)
from lab.pkg_atlas.store import FTSChunkStore

_CACHE_ROOT = Path.home() / ".cache" / "pkg-atlas" / "remote"
_USER_AGENT = "pkg-atlas/0.2 (https://github.com/dhanyamd/Infera)"
_WIKILINK_RE = re.compile(r"\[\[([^\[\]|]+)(?:\|[^\[\]]+)?\]\]")
_TAG_RE = re.compile(r"(?<!\w)#([a-zA-Z][a-zA-Z0-9_/-]{1,40})")


def _github_headers() -> dict[str, str]:
    headers = {"Accept": "application/vnd.github+json", "User-Agent": _USER_AGENT}
    if token := (os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or "").strip():
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _cache_ttl_seconds() -> float:
    raw = os.environ.get("PKG_ATLAS_CACHE_TTL_HOURS", "24").strip()
    try:
        hours = float(raw)
    except ValueError:
        hours = 24.0
    return max(0.0, hours * 3600.0)


def _cache_meta_path(dest: Path) -> Path:
    return dest.parent / f".{dest.name}.meta.json"


def _read_cache_meta(dest: Path) -> dict[str, object]:
    mp = _cache_meta_path(dest)
    if not mp.is_file():
        return {}
    try:
        data = json.loads(mp.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_cache_meta(dest: Path, **fields: object) -> None:
    mp = _cache_meta_path(dest)
    mp.parent.mkdir(parents=True, exist_ok=True)
    payload = _read_cache_meta(dest)
    payload.update(fields)
    payload["fetched_at"] = time.time()
    mp.write_text(json.dumps(payload), encoding="utf-8")


def _cache_is_fresh(dest: Path, *, refresh: bool, glob_pat: str = "*") -> bool:
    if refresh or not dest.is_dir() or not any(dest.glob(glob_pat)):
        return False
    ttl = _cache_ttl_seconds()
    if ttl <= 0.0:
        return False
    meta = _read_cache_meta(dest)
    fetched_at = float(meta.get("fetched_at") or 0.0)
    if fetched_at <= 0.0:
        try:
            fetched_at = dest.stat().st_mtime
        except OSError:
            return False
    return (time.time() - fetched_at) < ttl


def _format_vault_note(path: Path, raw_text: str) -> str:
    """Annotate Obsidian/Markdown vault notes with extracted tags and [[wikilinks]]."""
    links = sorted(set(_WIKILINK_RE.findall(raw_text)))
    tags = sorted(set(_TAG_RE.findall(raw_text)))
    header_parts: list[str] = []
    if tags:
        header_parts.append("Tags: " + ", ".join(f"#{t}" for t in tags[:25]))
    if links:
        header_parts.append("Wikilinks: " + ", ".join(f"[[{l}]]" for l in links[:30]))
    if not header_parts:
        return raw_text
    return "\n".join(header_parts) + "\n\n" + raw_text


def _render_openapi_markdown(spec: dict[str, object], origin: str) -> list[tuple[str, str]]:
    """Convert an OpenAPI 3.x / Swagger 2.0 document into endpoint-grouped Markdown files."""
    info = spec.get("info") if isinstance(spec.get("info"), dict) else {}
    title = str(info.get("title") or origin)
    version = str(info.get("version") or "")
    desc = str(info.get("description") or "").strip()
    servers = spec.get("servers") if isinstance(spec.get("servers"), list) else []
    base_urls = [str(s.get("url")) for s in servers if isinstance(s, dict) and s.get("url")]

    overview_lines = [f"# {title} {version}".strip(), f"Source: {origin}"]
    if base_urls:
        overview_lines.append("Servers: " + ", ".join(base_urls[:5]))
    if desc:
        overview_lines.extend(["", desc[:3000]])

    paths_obj = spec.get("paths") if isinstance(spec.get("paths"), dict) else {}
    endpoint_files: list[tuple[str, str]] = [("00_overview.md", "\n".join(overview_lines) + "\n")]
    by_tag: dict[str, list[str]] = {}
    for route, methods in paths_obj.items():
        if not isinstance(methods, dict):
            continue
        for method, op in methods.items():
            if method.lower() not in {"get", "post", "put", "patch", "delete", "head", "options"} or not isinstance(op, dict):
                continue
            tags = op.get("tags") if isinstance(op.get("tags"), list) and op.get("tags") else ["endpoints"]
            tag = str(tags[0])
            summary = str(op.get("summary") or op.get("operationId") or "").strip()
            op_desc = str(op.get("description") or "").strip()
            params = op.get("parameters") if isinstance(op.get("parameters"), list) else []
            block = [f"## {method.upper()} {route}"]
            if summary:
                block.append(f"Summary: {summary}")
            if op_desc:
                block.append(op_desc[:1000])
            if params:
                p_lines = []
                for p in params[:20]:
                    if isinstance(p, dict):
                        pname = p.get("name", "?")
                        pin = p.get("in", "")
                        preq = "required" if p.get("required") else "optional"
                        pdesc = str(p.get("description") or "").replace("\n", " ")[:120]
                        p_lines.append(f"- `{pname}` ({pin}, {preq}): {pdesc}")
                if p_lines:
                    block.append("Parameters:\n" + "\n".join(p_lines))
            req_body = op.get("requestBody")
            if isinstance(req_body, dict):
                block.append("RequestBody: " + json.dumps(req_body)[:800])
            responses = op.get("responses")
            if isinstance(responses, dict):
                resp_keys = ", ".join(f"{k}: {str((v or {}).get('description', ''))[:80]}" for k, v in list(responses.items())[:8] if isinstance(v, dict))
                if resp_keys:
                    block.append(f"Responses: {resp_keys}")
            by_tag.setdefault(tag, []).append("\n".join(block))

    for idx, (tag, blocks) in enumerate(sorted(by_tag.items()), start=1):
        slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", tag).strip("_") or "endpoints"
        endpoint_files.append((f"{idx:02d}_{slug}.md", f"# Tag: {tag}\n\n" + "\n\n---\n\n".join(blocks) + "\n"))

    comps = spec.get("components") if isinstance(spec.get("components"), dict) else {}
    schemas = comps.get("schemas") if isinstance(comps.get("schemas"), dict) else spec.get("definitions")
    if isinstance(schemas, dict) and schemas:
        s_lines = ["# Schemas"]
        for sname, sdef in list(schemas.items())[:100]:
            s_lines.append(f"## {sname}\n```json\n{json.dumps(sdef, indent=2)[:1200]}\n```")
        endpoint_files.append(("99_schemas.md", "\n\n".join(s_lines) + "\n"))
    return endpoint_files
_SKIP_DIRS = frozenset({
    "__pycache__", ".git", ".hg", ".svn", ".venv", "venv", "node_modules",
    "dist", "build", "target", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox",
    ".pkg_atlas",
})
_STRUCTURED_BINARY_EXTS = frozenset({
    ".pdf", ".parquet", ".docx", ".xlsx", ".pptx", ".epub",
    ".sqlite", ".db", ".sqlite3", ".npy", ".npz", ".h5", ".hdf5",
})
_ARCHIVE_SUFFIXES = (".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz")
_BINARY_EXTENSIONS = frozenset({
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ico", ".tiff",
    ".zip", ".tar", ".gz", ".bz2", ".xz", ".7z", ".whl",
    ".so", ".dylib", ".dll", ".exe", ".o", ".a", ".lib", ".wasm",
    ".pyc", ".pyo", ".class", ".jar", ".pt", ".pth", ".ckpt",
    ".safetensors", ".onnx", ".feather",
    ".mp3", ".mp4", ".wav", ".flac", ".avi", ".mov",
    ".woff", ".woff2", ".ttf", ".otf", ".eot",
})
_NON_CODE_TEXT_EXTENSIONS = frozenset({
    ".md", ".mdx", ".rst", ".txt", ".csv", ".tsv", ".json", ".yaml",
    ".yml", ".toml", ".ini", ".cfg", ".conf", ".lock", ".log", ".rpt", ".ipynb",
})
_DOC_FILENAMES = frozenset({
    "README", "README.md", "README.rst", "README.txt",
    "CHANGELOG.md", "CONTRIBUTING.md", "LICENSE", "Makefile", "Dockerfile",
})
_MAX_FILE_BYTES = 512 * 1024
_MAX_LARGE_TEXT_BYTES = 500 * 1024 * 1024
_MAX_STRUCTURED_BYTES = 100 * 1024 * 1024
_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*$")
_GITHUB_URL_RE = re.compile(r"^https?://github\.com/([^/]+)/([^/#?]+?)(?:\.git)?/?(?:tree/([^/#?]+))?/?$")
_ARXIV_ID_RE = re.compile(r"(?:arxiv\.org/(?:abs|pdf)/|arxiv:)([0-9]{4}\.[0-9]{4,5}(?:v\d+)?|[a-z-]+/\d{7})", re.I)
_HREF_RE = re.compile(r'href=["\']([^"\'#]+)["\']', re.I)

_MULTILANG_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    ".rs": (
        re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?fn\s+([A-Za-z_]\w*)", re.M),
        re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:struct|enum|trait|type)\s+([A-Za-z_]\w*)", re.M),
        re.compile(r"^\s*impl(?:<[^>]+>)?\s+(?:[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*\s+for\s+)?([A-Za-z_]\w*)", re.M),
    ),
    ".go": (
        re.compile(r"^\s*func\s+(?:\([^)]+\)\s*)?([A-Za-z_]\w*)\s*\(", re.M),
        re.compile(r"^\s*type\s+([A-Za-z_]\w*)\s+(?:struct|interface)\b", re.M),
    ),
    ".ts": (
        re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+([A-Za-z_]\w*)", re.M),
        re.compile(r"^\s*(?:export\s+)?(?:abstract\s+)?(?:class|interface|type|enum)\s+([A-Za-z_]\w*)", re.M),
        re.compile(r"^\s*export\s+(?:const|let)\s+([A-Za-z_]\w*)\s*=", re.M),
    ),
    ".c": (
        re.compile(r"^\s*(?:__global__|__device__|__host__|static|inline|extern)?\s*(?:[\w:*&<>]+\s+)+([A-Za-z_]\w*)\s*\([^;]*\)\s*\{", re.M),
        re.compile(r"^\s*(?:struct|class|enum|namespace)\s+([A-Za-z_]\w*)", re.M),
    ),
    ".sv": (
        re.compile(r"^\s*(?:module|interface|package|class|function|task)\s+(?:automatic\s+)?([A-Za-z_]\w*)", re.M),
    ),
}
_EXT_GROUP = {
    ".rs": ".rs", ".go": ".go",
    ".ts": ".ts", ".tsx": ".ts", ".js": ".ts", ".jsx": ".ts",
    ".c": ".c", ".cc": ".c", ".cpp": ".c", ".h": ".c", ".hpp": ".c", ".cu": ".c", ".cuh": ".c",
    ".v": ".sv", ".sv": ".sv",
}


_UNIVERSAL_SYMBOL_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+|export\s+|async\s+|static\s+|inline\s+|extern\s+|__\w+__\s+)*"
    r"(?:fn|def|func|function|subroutine|program|module|entity|architecture|"
    r"struct|class|enum|trait|interface|type|theorem|lemma|inductive|"
    r"structure|kernel|shader|contract|macro|procedure)\s+(?:automatic\s+)?([A-Za-z_]\w*)",
    re.M,
)


def extract_multilang_symbols(path: Path, text: str) -> list[str]:
    """Extract declaration names for specialized or arbitrary source/DSL files."""
    suf = path.suffix.lower()
    if suf in _NON_CODE_TEXT_EXTENSIONS:
        return []
    group = _EXT_GROUP.get(suf)
    patterns = _MULTILANG_PATTERNS[group] if group else (_UNIVERSAL_SYMBOL_RE,)
    seen: list[str] = []
    for rx in patterns:
        for match in rx.finditer(text):
            name = match.group(1)
            if name not in seen and name not in ("if", "for", "while", "switch", "return", "else"):
                seen.append(name)
                if len(seen) >= 40:
                    return seen
    return seen


def _format_tabular_preview(path: Path, raw_text: str) -> str:
    delim = "\t" if path.suffix.lower() == ".tsv" else ","
    reader = csv.reader(io.StringIO(raw_text[:65536]), delimiter=delim)
    rows = []
    for i, row in enumerate(reader):
        rows.append(row)
        if i >= 16:
            break
    if not rows:
        return ""
    header = rows[0]
    lines = [
        f"# Tabular Schema: {path.name}",
        f"Columns ({len(header)}): {', '.join(header)}",
        "",
        "Sample rows:",
    ]
    for r in rows[1:]:
        lines.append(" | ".join(r))
    return "\n".join(lines)


def _safe_extract_zip(blob: bytes, dest: Path, *, strip_top_dir: bool = False) -> None:
    dest_resolved = dest.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        infos = zf.infolist()
        top = ""
        if strip_top_dir and infos:
            parts = [Path(i.filename).parts[0] for i in infos if Path(i.filename).parts]
            if parts and len(set(parts)) == 1:
                top = parts[0]
        for info in infos:
            if info.is_dir():
                continue
            rel_parts = Path(info.filename).parts
            if top and rel_parts and rel_parts[0] == top:
                rel_parts = rel_parts[1:]
            if ".." in rel_parts or any(p.startswith("/") for p in rel_parts):
                raise ValueError(f"Unsafe zip entry path: {info.filename}")
            if not rel_parts or any(p == "" for p in rel_parts):
                continue
            target = (dest_resolved / Path(*rel_parts)).resolve()
            if not target.is_relative_to(dest_resolved):
                raise ValueError(f"Unsafe zip entry path: {info.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zf.read(info))


def _safe_extract_tar(blob: bytes, dest: Path, *, strip_top_dir: bool = True) -> None:
    dest_resolved = dest.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:*") as tf:
        members = [m for m in tf.getmembers() if m.isfile()]
        top = ""
        if strip_top_dir and members:
            parts = [Path(m.name).parts[0] for m in members if Path(m.name).parts]
            if parts and len(set(parts)) == 1:
                top = parts[0]
        for member in members:
            rel_parts = Path(member.name).parts
            if top and rel_parts and rel_parts[0] == top:
                rel_parts = rel_parts[1:]
            if ".." in rel_parts or any(p.startswith("/") for p in rel_parts):
                raise ValueError(f"Unsafe tar entry path: {member.name}")
            if not rel_parts or any(p == "" for p in rel_parts):
                continue
            target = (dest_resolved / Path(*rel_parts)).resolve()
            if not target.is_relative_to(dest_resolved):
                raise ValueError(f"Unsafe tar entry path: {member.name}")
            src = tf.extractfile(member)
            if src is None:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(src.read())


def extract_pdf_to_markdown(pdf_bytes: bytes, title: str = "") -> str:
    """Extract PDF bytes page-by-page via ``pypdfium2`` into structured Markdown."""
    doc = pypdfium2.PdfDocument(pdf_bytes)
    parts: list[str] = []
    if title:
        parts.append(f"# {title}\n")
    try:
        for idx in range(len(doc)):
            page = doc[idx]
            try:
                tp = page.get_textpage()
                try:
                    raw = tp.get_text_bounded() or ""
                finally:
                    tp.close()
            finally:
                page.close()
            cleaned = "\n".join(ln.rstrip() for ln in raw.splitlines()).strip()
            parts.append(f"## Page {idx + 1}\n\n{cleaned}\n")
    finally:
        doc.close()
    return "\n".join(parts)


def _detect_python_packages(root: Path) -> list[str]:
    found: list[str] = []
    for base in (root, root / "src"):
        if not base.is_dir():
            continue
        for child in sorted(base.iterdir()):
            if (
                child.is_dir()
                and (child / "__init__.py").is_file()
                and not child.name.startswith((".", "_"))
                and child.name not in ("tests", "test", "docs", "examples")
                and child.name not in found
            ):
                found.append(child.name)
    return found


def _format_parquet_preview(path: Path) -> str:
    """Summarize a binary ``.parquet`` dataset's schema, row count, and sample rows via pyarrow."""
    try:
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(path)
        schema = pf.schema_arrow
        num_rows = pf.metadata.num_rows if pf.metadata is not None else 0
        cols = [f"- `{field.name}`: `{field.type}`" for field in schema]
        lines = [
            f"# Parquet Dataset: {path.name}",
            f"Rows: {num_rows} | Columns ({len(schema)})",
            "",
            "## Schema",
            *cols[:80],
        ]
        try:
            batch = next(pf.iter_batches(batch_size=5), None)
            if batch is not None:
                rows = batch.to_pylist()
                lines.append("\n## Sample Rows")
                for row in rows[:5]:
                    lines.append("```json\n" + json.dumps(row, default=str)[:900] + "\n```")
        except Exception:
            pass
        return "\n".join(lines) + "\n"
    except Exception as exc:
        return f"# Parquet Dataset: {path.name}\n(Parquet read error: {type(exc).__name__}: {exc})\n"


def _format_jsonl_preview(path: Path, raw_text: str) -> str:
    """Summarize a ``.jsonl`` dataset's record count, key schema, and sample entries."""
    lines_raw = [ln for ln in raw_text.splitlines() if ln.strip()]
    key_types: dict[str, set[str]] = {}
    samples: list[str] = []
    for ln in lines_raw[:50]:
        try:
            obj = json.loads(ln)
        except Exception:
            continue
        if isinstance(obj, dict):
            for k, v in obj.items():
                key_types.setdefault(str(k), set()).add(type(v).__name__)
            if len(samples) < 5:
                samples.append(json.dumps(obj, default=str)[:900])
    if not key_types:
        return raw_text
    out = [
        f"# JSONL Dataset: {path.name}",
        f"Lines: {len(lines_raw)} | Fields ({len(key_types)})",
        "",
        "## Schema",
        *[f"- `{k}`: `{', '.join(sorted(ts))}`" for k, ts in sorted(key_types.items())[:80]],
        "",
        "## Sample Records",
        *[f"```json\n{s}\n```" for s in samples],
    ]
    return "\n".join(out) + "\n"


def _read_large_text_preview(path: Path, size_bytes: int) -> str:
    """Read head + tail preview of large UTF-8 logs, reports, or data files (>512KB) without loading gigabytes."""
    head_bytes = 128 * 1024
    tail_bytes = 128 * 1024
    with path.open("rb") as fh:
        head = fh.read(head_bytes).decode("utf-8", errors="replace")
        fh.seek(max(0, size_bytes - tail_bytes))
        tail = fh.read(tail_bytes).decode("utf-8", errors="replace")
    mb = size_bytes / (1024 * 1024)
    return (
        f"# Large Text File: {path.name} ({mb:.2f} MB — Head & Tail Preview)\n\n"
        f"## Head\n{head}\n\n"
        f"## Tail (latest entries / final summary)\n{tail}\n"
    )


def _format_ipynb_preview(path: Path, raw_text: str) -> str:
    """Extract clean markdown, code, and text outputs from a Jupyter ``.ipynb`` notebook (stripping base64 blobs)."""
    try:
        nb = json.loads(raw_text)
    except Exception:
        return raw_text
    cells = nb.get("cells")
    if not isinstance(cells, list):
        return raw_text
    lines = [f"# Jupyter Notebook: {path.name} ({len(cells)} cells)"]
    for idx, cell in enumerate(cells[:250], start=1):
        if not isinstance(cell, dict):
            continue
        ctype = str(cell.get("cell_type") or "code")
        src = cell.get("source") or ""
        body = "".join(src) if isinstance(src, list) else str(src)
        body = body.strip()
        if not body:
            continue
        lines.append(f"\n## Cell {idx} ({ctype})")
        if ctype == "code":
            lines.append(f"```python\n{body[:3000]}\n```")
            outs = cell.get("outputs") or []
            out_txts: list[str] = []
            for out in outs[:6]:
                if not isinstance(out, dict):
                    continue
                if "text" in out:
                    t = out["text"]
                    out_txts.append(("".join(t) if isinstance(t, list) else str(t)).strip()[:600])
                elif isinstance(out.get("data"), dict) and "text/plain" in out["data"]:
                    t = out["data"]["text/plain"]
                    out_txts.append(("".join(t) if isinstance(t, list) else str(t)).strip()[:600])
                elif out.get("output_type") == "error":
                    out_txts.append(f"{out.get('ename', 'Error')}: {out.get('evalue', '')}"[:400])
            clean_outs = [t for t in out_txts if t]
            if clean_outs:
                lines.append("Output:\n```\n" + "\n".join(clean_outs)[:1200] + "\n```")
        else:
            lines.append(body[:3000])
    return "\n".join(lines) + "\n"


def _xml_text(xml_bytes: bytes) -> list[str]:
    root = ET.fromstring(xml_bytes)
    parts: list[str] = []
    for elem in root.iter():
        if elem.text and elem.text.strip():
            parts.append(elem.text.strip())
    return parts


def _format_office_preview(path: Path) -> str:
    """Zero-dependency pure-stdlib text/table extractor for ``.docx``, ``.xlsx``, ``.pptx``, and ``.epub``."""
    suf = path.suffix.lower()
    try:
        with zipfile.ZipFile(path) as zf:
            names = zf.namelist()
            if suf == ".docx":
                if "word/document.xml" not in names:
                    return f"# Document: {path.name}\n(No word/document.xml found)\n"
                root = ET.fromstring(zf.read("word/document.xml")[:8_000_000])
                paras: list[str] = []
                for p in root.iter():
                    if p.tag.endswith("}p") or p.tag == "p":
                        txt = "".join(t.text or "" for t in p.iter() if t.tag.endswith("}t") or t.tag == "t").strip()
                        if txt:
                            paras.append(txt)
                return f"# DOCX Document: {path.name}\n\n" + "\n\n".join(paras[:1500]) + "\n"

            if suf == ".xlsx":
                shared: list[str] = []
                if "xl/sharedStrings.xml" in names:
                    ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml")[:8_000_000])
                    for si in ss_root.iter():
                        if si.tag.endswith("}si") or si.tag == "si":
                            shared.append("".join(t.text or "" for t in si.iter() if t.tag.endswith("}t") or t.tag == "t"))
                sheets = sorted(n for n in names if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"))
                out = [f"# XLSX Workbook: {path.name} ({len(sheets)} sheet(s))"]
                for s_name in sheets[:15]:
                    s_root = ET.fromstring(zf.read(s_name)[:8_000_000])
                    out.append(f"\n## {Path(s_name).stem}")
                    row_cnt = 0
                    for row in s_root.iter():
                        if not (row.tag.endswith("}row") or row.tag == "row"):
                            continue
                        vals: list[str] = []
                        for c in row:
                            if not (c.tag.endswith("}c") or c.tag == "c"):
                                continue
                            ctype = c.attrib.get("t", "")
                            v_el = next((ch for ch in c if ch.tag.endswith("}v") or ch.tag == "v"), None)
                            if v_el is not None and v_el.text is not None:
                                if ctype == "s" and v_el.text.isdigit() and int(v_el.text) < len(shared):
                                    vals.append(shared[int(v_el.text)].replace("\n", " "))
                                else:
                                    vals.append(v_el.text)
                            else:
                                inline = "".join(t.text or "" for t in c.iter() if t.tag.endswith("}t") or t.tag == "t")
                                vals.append(inline.replace("\n", " "))
                        if any(vals):
                            out.append(" | ".join(vals[:40]))
                            row_cnt += 1
                            if row_cnt >= 60:
                                break
                return "\n".join(out) + "\n"

            if suf == ".pptx":
                slides = sorted(
                    (n for n in names if n.startswith("ppt/slides/slide") and n.endswith(".xml")),
                    key=lambda n: int(re.search(r"(\d+)\.xml$", n).group(1)) if re.search(r"(\d+)\.xml$", n) else 0,
                )
                out = [f"# PPTX Deck: {path.name} ({len(slides)} slides)"]
                for idx, sl in enumerate(slides[:120], start=1):
                    texts = _xml_text(zf.read(sl)[:2_000_000])
                    if texts:
                        out.append(f"\n## Slide {idx}\n" + "\n".join(texts))
                return "\n".join(out) + "\n"

            if suf == ".epub":
                htmls = sorted(n for n in names if n.lower().endswith((".xhtml", ".html", ".htm")))
                out = [f"# EPUB Book: {path.name} ({len(htmls)} chapters)"]
                for idx, ch in enumerate(htmls[:80], start=1):
                    raw_h = zf.read(ch)[:2_000_000].decode("utf-8", errors="replace")
                    txt = re.sub(r"<[^>]+>", " ", raw_h)
                    txt = " ".join(txt.split())
                    if txt:
                        out.append(f"\n## Section {idx} ({Path(ch).name})\n{txt[:4000]}")
                return "\n".join(out) + "\n"
    except Exception as exc:
        return f"# Office File: {path.name}\n(Read error: {type(exc).__name__}: {exc})\n"
    return ""


def _format_sqlite_preview(path: Path) -> str:
    """Strictly read-only SQLite database schema, row-count, and sample-row summarizer."""
    import sqlite3

    try:
        conn = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True, timeout=5.0)
        try:
            tables = [
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' ORDER BY name"
                ).fetchall()
            ]
            out = [f"# SQLite Database: {path.name} ({len(tables)} tables/views)"]
            for tbl in tables[:50]:
                q_tbl = '"' + tbl.replace('"', '""') + '"'
                cols = [f"`{c[1]}` ({c[2] or 'ANY'})" for c in conn.execute(f"PRAGMA table_info({q_tbl})").fetchall()]
                try:
                    cnt = conn.execute(f"SELECT COUNT(*) FROM {q_tbl}").fetchone()[0]
                except Exception:
                    cnt = "?"
                out.append(f"\n## Table `{tbl}` (rows={cnt})\nColumns: {', '.join(cols[:40])}")
                try:
                    cur = conn.execute(f"SELECT * FROM {q_tbl} LIMIT 3")
                    col_names = [d[0] for d in (cur.description or ())]
                    for row in cur.fetchall():
                        rec = {k: (f"<{len(v)}B blob>" if isinstance(v, bytes) else v) for k, v in zip(col_names, row)}
                        out.append("```json\n" + json.dumps(rec, default=str)[:600] + "\n```")
                except Exception:
                    pass
            return "\n".join(out) + "\n"
        finally:
            conn.close()
    except Exception as exc:
        return f"# SQLite Database: {path.name}\n(Read error: {type(exc).__name__}: {exc})\n"


def _format_numpy_preview(path: Path) -> str:
    """Zero-exec (``allow_pickle=False``) NumPy ``.npy`` / ``.npz`` array schema & statistics preview."""
    import numpy as np

    def _summarize(name: str, arr: np.ndarray) -> str:
        line = f"- `{name}`: shape=`{tuple(arr.shape)}`, dtype=`{arr.dtype}`"
        if arr.size > 0 and np.issubdtype(arr.dtype, np.number):
            flat = arr.ravel()[:200_000].astype(np.float64, copy=False)
            fin = flat[np.isfinite(flat)]
            if fin.size > 0:
                line += f", min={fin.min():.4g}, max={fin.max():.4g}, mean={fin.mean():.4g}, std={fin.std():.4g}"
            if arr.size <= 16:
                line += f", values={arr.tolist()}"
        return line

    try:
        if path.suffix.lower() == ".npy":
            arr = np.load(path, allow_pickle=False)
            return f"# NumPy Array: {path.name}\n{_summarize(path.stem, arr)}\n"
        with np.load(path, allow_pickle=False) as data:
            lines = [f"# NumPy Archive: {path.name} ({len(data.files)} arrays)"]
            for k in data.files[:80]:
                lines.append(_summarize(k, data[k]))
            return "\n".join(lines) + "\n"
    except Exception as exc:
        return f"# NumPy File: {path.name}\n(Read error: {type(exc).__name__}: {exc})\n"


def _format_hdf5_preview(path: Path) -> str:
    """Inspect ``.h5`` / ``.hdf5`` dataset tree, shapes, dtypes, and attributes when ``h5py`` is installed."""
    try:
        import h5py  # type: ignore[import-not-found]
    except Exception:
        sz_mb = path.stat().st_size / (1024 * 1024)
        return f"# HDF5 Archive: {path.name} ({sz_mb:.2f} MB)\n(Install `h5py` to inspect internal HDF5 dataset schemas.)\n"
    try:
        lines = [f"# HDF5 Archive: {path.name}"]
        with h5py.File(path, "r") as hf:
            def _visit(name: str, obj: object) -> None:
                if len(lines) >= 120:
                    return
                if hasattr(obj, "shape") and hasattr(obj, "dtype"):
                    lines.append(f"- dataset `/{name}`: shape=`{tuple(obj.shape)}`, dtype=`{obj.dtype}`")  # type: ignore[attr-defined]
                else:
                    lines.append(f"- group `/{name}`")
            hf.visititems(_visit)
        return "\n".join(lines) + "\n"
    except Exception as exc:
        return f"# HDF5 Archive: {path.name}\n(Read error: {type(exc).__name__}: {exc})\n"


def _is_indexable_text_file(path: Path) -> bool:
    if any(part in _SKIP_DIRS for part in path.parts):
        return False
    suf = path.suffix.lower()
    if suf in _STRUCTURED_BINARY_EXTS:
        try:
            sz = path.stat().st_size
            return 0 < sz <= _MAX_STRUCTURED_BYTES
        except OSError:
            return False
    if suf in _BINARY_EXTENSIONS:
        return False
    try:
        size = path.stat().st_size
    except OSError:
        return False
    if size <= 0 or size > _MAX_LARGE_TEXT_BYTES:
        return False
    try:
        with path.open("rb") as fh:
            head = fh.read(2048)
    except OSError:
        return False
    if b"\x00" in head:
        return False
    # Allow trailing partial UTF-8 sequence at 2048-byte read boundary
    for trim in range(0, min(4, len(head))):
        try:
            head[: len(head) - trim].decode("utf-8")
            return True
        except UnicodeDecodeError:
            continue
    return False


def _chunk_file_lines(source: str, rel_path: str, abs_path: str, text: str) -> list[DocChunk]:
    lines = text.splitlines()
    if not lines:
        return []
    syms = extract_multilang_symbols(Path(rel_path), text)
    base_title = Path(rel_path).name
    if syms:
        base_title = f"{base_title} [symbols: {', '.join(syms[:12])}]"

    chunks: list[DocChunk] = []
    cur_title = base_title
    buf: list[str] = []
    start_ln = 1

    def _flush(end_ln: int) -> None:
        nonlocal buf
        joined = "\n".join(buf).strip()
        if joined:
            chunks.append(DocChunk(
                source=source,
                rel_path=rel_path,
                abs_path=abs_path,
                title=cur_title,
                start_line=start_ln,
                end_line=end_ln,
                text=joined,
            ))
        buf = []

    for idx, line in enumerate(lines, start=1):
        heading = _HEADING_RE.match(line)
        if heading and buf and len("\n".join(buf)) >= 120:
            _flush(idx - 1)
            cur_title = heading.group(2).strip()
            start_ln = idx
        elif heading and not buf:
            cur_title = heading.group(2).strip()
        buf.append(line)
        if len(buf) >= 48 or sum(len(x) + 1 for x in buf) >= 1800:
            _flush(idx)
            overlap = lines[max(start_ln - 1, idx - 6):idx] if idx < len(lines) else []
            start_ln = max(1, idx - len(overlap) + 1)
            buf = list(overlap)
    if buf:
        _flush(len(lines))
    return chunks


class SourceLibrary:
    """Thread-safe persistent SQLite FTS5 + Hybrid Vector + CodeGraph + Memory + Connectors."""

    def __init__(self, cache_root: Path | None = None, store_path: Path | None = None) -> None:
        self._cache_root = cache_root or (Path.home() / ".cache" / "pkg-atlas" / "remote")
        self._lock = threading.RLock()
        db_file = store_path or (self._cache_root.parent / "fts_store.sqlite")
        self._db_file = db_file
        self._store = FTSChunkStore(db_file)
        self._graph = CodeGraphStore(db_file)
        self._memory = AgentMemoryStore(db_file, embedder=self._store.embedder)
        self._watch_stop = threading.Event()
        self._watch_threads: dict[str, threading.Thread] = {}
        self._connectors: dict[str, Callable[[str], tuple[str, SourceKind, Path]]] = {}

    def register_connector(
        self,
        prefix: str,
        handler: Callable[[str], tuple[str, SourceKind, Path]],
    ) -> None:
        """Register a custom pluggable source connector for ``<prefix>:<spec>`` (domain-agnostic)."""
        clean = prefix.strip().lower().rstrip(":")
        if not clean:
            raise ValueError("Connector prefix must not be empty.")
        with self._lock:
            self._connectors[clean] = handler

    @property
    def memory(self) -> AgentMemoryStore:
        return self._memory

    @property
    def graph(self) -> CodeGraphStore:
        return self._graph

    def _ingest_directory(self, label: str, kind: SourceKind, root: Path) -> IndexedSourceInfo:
        with self._lock:
            files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
            existing_fp = self._store.file_fingerprints(label)
            current_meta: dict[str, tuple[str, int, int]] = {}
            changed_chunks: dict[str, list[DocChunk]] = {}
            changed_nodes: dict[str, list[CodeNode]] = {}
            changed_edges: dict[str, list[CodeEdge]] = {}

            for path in files:
                # Fast path: skip ignored dirs & binary extensions BEFORE calling stat/open
                if any(part in _SKIP_DIRS for part in path.parts):
                    continue
                suf = path.suffix.lower()
                if suf not in _STRUCTURED_BINARY_EXTS and suf in _BINARY_EXTENSIONS:
                    continue
                try:
                    st = path.stat()
                except OSError:
                    continue
                rel = path.name if root.is_file() else str(path.relative_to(root))
                fp = (int(st.st_mtime_ns), int(st.st_size))
                abs_str = str(path.resolve())
                # Never try to index our own active pkg-atlas SQLite store
                if abs_str == str(self._db_file.resolve()):
                    continue
                # Fast mtime+size check BEFORE opening file to sniff UTF-8 bytes!
                if existing_fp.get(rel) == fp:
                    current_meta[rel] = (abs_str, fp[0], fp[1])
                    continue
                if not _is_indexable_text_file(path):
                    continue
                current_meta[rel] = (abs_str, fp[0], fp[1])
                if suf == ".pdf":
                    try:
                        content = extract_pdf_to_markdown(path.read_bytes(), title=path.name)
                    except Exception as exc:
                        content = f"# PDF: {path.name}\n(Read error: {type(exc).__name__}: {exc})\n"
                    changed_chunks[rel] = _chunk_file_lines(label, rel, abs_str, content)
                    continue
                if suf == ".parquet":
                    content = _format_parquet_preview(path)
                    changed_chunks[rel] = _chunk_file_lines(label, rel, abs_str, content)
                    continue
                if suf in (".docx", ".xlsx", ".pptx", ".epub"):
                    content = _format_office_preview(path)
                    changed_chunks[rel] = _chunk_file_lines(label, rel, abs_str, content)
                    continue
                if suf in (".sqlite", ".db", ".sqlite3"):
                    content = _format_sqlite_preview(path)
                    changed_chunks[rel] = _chunk_file_lines(label, rel, abs_str, content)
                    continue
                if suf in (".npy", ".npz"):
                    content = _format_numpy_preview(path)
                    changed_chunks[rel] = _chunk_file_lines(label, rel, abs_str, content)
                    continue
                if suf in (".h5", ".hdf5"):
                    content = _format_hdf5_preview(path)
                    changed_chunks[rel] = _chunk_file_lines(label, rel, abs_str, content)
                    continue
                try:
                    if st.st_size > _MAX_FILE_BYTES:
                        content = _read_large_text_preview(path, int(st.st_size))
                        changed_chunks[rel] = _chunk_file_lines(label, rel, abs_str, content)
                        continue
                    content = path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                if suf == ".ipynb":
                    content = _format_ipynb_preview(path, content)
                    changed_chunks[rel] = _chunk_file_lines(label, rel, abs_str, content)
                elif suf in (".csv", ".tsv"):
                    content = _format_tabular_preview(path, content)
                    changed_chunks[rel] = _chunk_file_lines(label, rel, abs_str, content)
                elif suf == ".jsonl":
                    content = _format_jsonl_preview(path, content)
                    changed_chunks[rel] = _chunk_file_lines(label, rel, abs_str, content)
                elif kind == "vault" and suf in (".md", ".mdx"):
                    content = _format_vault_note(path, content)
                    changed_chunks[rel] = _chunk_file_lines(label, rel, abs_str, content)
                else:
                    nodes, edges, ast_chunks = analyze_file_ast(
                        source=label, rel_path=rel, abs_path=abs_str, text=content,
                    )
                    if nodes or edges:
                        changed_nodes[rel] = nodes
                        changed_edges[rel] = edges
                    changed_chunks[rel] = ast_chunks if ast_chunks else _chunk_file_lines(label, rel, abs_str, content)

            removed = set(existing_fp) - set(current_meta)
            if not changed_chunks and not removed:
                info = self._store.get_source(label)
                if info is not None:
                    return info

            py_pkgs = _detect_python_packages(root) if root.is_dir() else []
            info = self._store.upsert_incremental(
                source=label,
                kind=kind,
                root_path=str(root.resolve()),
                python_packages=py_pkgs,
                file_meta=current_meta,
                changed_chunks=changed_chunks,
                removed_paths=removed,
            )
            if changed_nodes or changed_edges or removed:
                self._graph.upsert_files(
                    source=label,
                    changed_nodes=changed_nodes,
                    changed_edges=changed_edges,
                    removed_paths=removed,
                )
            return info

    def register_local_tree(self, label: str, root: Path) -> IndexedSourceInfo:
        return self._ingest_directory(label, "local", root)

    def sync_local_sources(self) -> None:
        """Incrementally sync locally indexed directories/vaults (skipping actively watched roots)."""
        with self._lock:
            watched_alive = {k for k, th in self._watch_threads.items() if th.is_alive()}
        for info in self._store.list_sources():
            if info.kind in ("local", "vault"):
                if info.root_path in watched_alive:
                    continue
                p = Path(info.root_path)
                if p.exists():
                    self._ingest_directory(info.source, info.kind, p)

    def start_watching(self, root: Path, *, label: str = "", kind: SourceKind = "local") -> str:
        """Start a live background ``watchfiles`` thread that re-indexes changed files on save."""
        resolved = root.expanduser().resolve()
        src_label = label or resolved.name
        self._ingest_directory(src_label, kind, resolved)
        key = str(resolved)
        with self._lock:
            if key in self._watch_threads and self._watch_threads[key].is_alive():
                return src_label

            def _watch_loop() -> None:
                try:
                    from watchfiles import watch
                except Exception:
                    return
                for _changes in watch(resolved, stop_event=self._watch_stop, debounce=400):
                    if self._watch_stop.is_set():
                        break
                    try:
                        self._ingest_directory(src_label, kind, resolved)
                    except Exception:
                        pass

            th = threading.Thread(target=_watch_loop, daemon=True, name=f"atlas-watch-{src_label[:20]}")
            self._watch_threads[key] = th
            th.start()
        return src_label

    def stop_watching(self) -> None:
        self._watch_stop.set()

    def _fetch_pypi(self, pkg_spec: str) -> tuple[str, SourceKind, Path]:
        name = pkg_spec.split("==", 1)[0].split(">=", 1)[0].split("<", 1)[0].strip()
        meta_url = f"https://pypi.org/pypi/{name}/json"
        with httpx2.Client(timeout=30.0, follow_redirects=True, headers={"User-Agent": _USER_AGENT}) as client:
            resp = client.get(meta_url)
            resp.raise_for_status()
            data = resp.json()
            version = str((data.get("info") or {}).get("version") or "latest")
            urls = list(data.get("urls") or [])
            chosen = next((u for u in urls if u.get("packagetype") == "bdist_wheel"), None)
            if chosen is None:
                chosen = next((u for u in urls if u.get("packagetype") == "sdist"), None)
            if chosen is None:
                raise ValueError(f"No wheel or sdist archive available on PyPI for {name!r}.")
            dl_url = str(chosen["url"])
            dest = self._cache_root / "pypi" / f"{name}-{version}"
            if not (dest.is_dir() and any(dest.iterdir())):
                blob = client.get(dl_url).content
                if dl_url.endswith((".whl", ".zip")):
                    _safe_extract_zip(blob, dest, strip_top_dir=False)
                else:
                    _safe_extract_tar(blob, dest, strip_top_dir=True)
            desc = str((data.get("info") or {}).get("description") or "").strip()
            if desc and not any(dest.glob("README*")):
                (dest / "README_PYPI.md").write_text(desc, encoding="utf-8")
        return f"pypi:{name}", "pypi", dest

    def _fetch_npm(self, pkg_spec: str) -> tuple[str, SourceKind, Path]:
        name = pkg_spec.strip()
        with httpx2.Client(timeout=30.0, follow_redirects=True, headers={"User-Agent": _USER_AGENT}) as client:
            resp = client.get(f"https://registry.npmjs.org/{name}/latest")
            resp.raise_for_status()
            data = resp.json()
            version = str(data.get("version") or "latest")
            tarball = str(((data.get("dist") or {}).get("tarball")) or "")
            if not tarball:
                raise ValueError(f"No tarball URL returned by NPM for {name!r}.")
            safe = name.replace("/", "__").lstrip("@")
            dest = self._cache_root / "npm" / f"{safe}-{version}"
            if not (dest.is_dir() and any(dest.iterdir())):
                blob = client.get(tarball).content
                _safe_extract_tar(blob, dest, strip_top_dir=True)
        return f"npm:{name}", "npm", dest

    def _fetch_crates(self, pkg_spec: str) -> tuple[str, SourceKind, Path]:
        name = pkg_spec.strip()
        with httpx2.Client(timeout=30.0, follow_redirects=True, headers={"User-Agent": _USER_AGENT}) as client:
            resp = client.get(f"https://crates.io/api/v1/crates/{name}")
            resp.raise_for_status()
            data = resp.json()
            crate = data.get("crate") or {}
            version = str(crate.get("max_stable_version") or crate.get("newest_version") or "latest")
            dl_url = f"https://crates.io/api/v1/crates/{name}/{version}/download"
            dest = self._cache_root / "crates" / f"{name}-{version}"
            if not (dest.is_dir() and any(dest.iterdir())):
                blob = client.get(dl_url).content
                _safe_extract_tar(blob, dest, strip_top_dir=True)
        return f"crates:{name}", "crates", dest

    def _fetch_github(self, spec: str, *, refresh: bool = False) -> tuple[str, SourceKind, Path]:
        m = _GITHUB_URL_RE.match(spec)
        if m:
            owner, repo, ref = m.group(1), m.group(2), m.group(3)
        else:
            clean = spec.removeprefix("github:").strip().strip("/")
            parts = clean.split("/")
            if len(parts) < 2:
                raise ValueError(f"Expected github:<owner>/<repo>, got {spec!r}")
            owner, repo = parts[0], parts[1].removesuffix(".git")
            ref = parts[2] if len(parts) > 2 else ""
        label = f"github:{owner}/{repo}"
        dest = self._cache_root / "github" / f"{owner}__{repo}"
        has_cache = dest.is_dir() and any(dest.iterdir())
        if _cache_is_fresh(dest, refresh=refresh):
            return label, "github", dest

        # Check live HEAD commit SHA before re-downloading when cache already exists
        remote_sha = ""
        cached_sha = str(_read_cache_meta(dest).get("sha") or "")
        with httpx2.Client(
            timeout=45.0,
            follow_redirects=True,
            headers=_github_headers(),
        ) as client:
            try:
                sha_url = f"https://api.github.com/repos/{owner}/{repo}/commits/{ref or 'HEAD'}"
                sr = client.get(sha_url)
                if sr.status_code == 200:
                    remote_sha = str(sr.json().get("sha") or "")
                    if has_cache and remote_sha and remote_sha == cached_sha:
                        _write_cache_meta(dest, sha=remote_sha)
                        return label, "github", dest
            except Exception:
                if has_cache and not refresh:
                    return label, "github", dest

            zip_url = (
                f"https://github.com/{owner}/{repo}/archive/refs/heads/{ref}.zip"
                if ref
                else f"https://api.github.com/repos/{owner}/{repo}/zipball"
            )
            try:
                resp = client.get(zip_url)
                resp.raise_for_status()
                staging = dest.parent / f".{dest.name}.staging"
                if staging.exists():
                    shutil.rmtree(staging, ignore_errors=True)
                _safe_extract_zip(resp.content, staging, strip_top_dir=True)
                if dest.exists():
                    shutil.rmtree(dest, ignore_errors=True)
                staging.rename(dest)
                _write_cache_meta(dest, sha=remote_sha)
            except Exception:
                if has_cache:
                    return label, "github", dest
                raise
        return label, "github", dest

    def _fetch_go(self, mod_spec: str) -> tuple[str, SourceKind, Path]:
        """Zero-exec Go module source archive fetcher via ``proxy.golang.org``."""
        raw = mod_spec.strip()
        mod_path, _, version = raw.partition("@")
        escaped = re.sub(r"([A-Z])", lambda m: "!" + m.group(1).lower(), mod_path)
        with httpx2.Client(timeout=30.0, follow_redirects=True, headers={"User-Agent": _USER_AGENT}) as client:
            if not version:
                vr = client.get(f"https://proxy.golang.org/{escaped}/@latest")
                vr.raise_for_status()
                version = str(vr.json().get("Version") or "")
            if not version:
                raise ValueError(f"Could not resolve Go module version for {mod_path!r}.")
            safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", f"{mod_path}-{version}")[:90]
            dest = self._cache_root / "go" / safe
            if not (dest.is_dir() and any(dest.iterdir())):
                zr = client.get(f"https://proxy.golang.org/{escaped}/@v/{version}.zip")
                zr.raise_for_status()
                _safe_extract_zip(zr.content, dest, strip_top_dir=True)
        return f"go:{mod_path}", "go", dest

    def _fetch_huggingface(self, spec: str, *, refresh: bool = False) -> tuple[str, SourceKind, Path]:
        """Index a HuggingFace dataset or model card + schema + sample rows (optional ``HF_TOKEN``)."""
        repo_id = spec.strip().strip("/")
        safe = repo_id.replace("/", "__")
        dest = self._cache_root / "huggingface" / safe
        headers = {"User-Agent": _USER_AGENT}
        if token := os.environ.get("HF_TOKEN", "").strip():
            headers["Authorization"] = f"Bearer {token}"

        has_cache = dest.is_dir() and any(dest.glob("*.md"))
        if _cache_is_fresh(dest, refresh=refresh, glob_pat="*.md"):
            return f"hf:{repo_id}", "huggingface", dest

        dest.mkdir(parents=True, exist_ok=True)
        wrote = 0
        with httpx2.Client(timeout=25.0, follow_redirects=True, headers=headers) as client:
            # Try dataset metadata + splits + sample rows first
            encoded = quote(repo_id, safe="/")
            for kind_prefix in ("datasets", "models"):
                try:
                    mr = client.get(f"https://huggingface.co/api/{kind_prefix}/{encoded}")
                    if mr.status_code == 200:
                        meta = mr.json()
                        lines = [
                            f"# HuggingFace ({kind_prefix[:-1]}): {repo_id}",
                            f"Tags: {', '.join(str(t) for t in (meta.get('tags') or [])[:20])}",
                            f"Downloads: {meta.get('downloads', 'n/a')} | Likes: {meta.get('likes', 'n/a')}",
                        ]
                        card = meta.get("cardData") or {}
                        if card:
                            lines.append("```yaml\n" + yaml.safe_dump(card, sort_keys=False)[:2500] + "\n```")
                        (dest / "00_metadata.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")
                        wrote += 1
                        # Pull raw README.md
                        rm_url = (
                            f"https://huggingface.co/datasets/{repo_id}/raw/main/README.md"
                            if kind_prefix == "datasets"
                            else f"https://huggingface.co/{repo_id}/raw/main/README.md"
                        )
                        rm = client.get(rm_url)
                        if rm.status_code == 200 and rm.text.strip():
                            (dest / "01_README.md").write_text(rm.text[:40_000], encoding="utf-8")
                            wrote += 1
                        break
                except Exception:
                    pass

            # Pull dataset splits, features schema, and sample rows from datasets-server
            try:
                sp = client.get("https://datasets-server.huggingface.co/splits", params={"dataset": repo_id})
                if sp.status_code == 200:
                    splits = sp.json().get("splits") or []
                    if splits:
                        s_lines = [f"# Dataset Splits: {repo_id}"]
                        for s in splits[:20]:
                            s_lines.append(f"- config=`{s.get('config')}` split=`{s.get('split')}`")
                        first = splits[0]
                        rr = client.get(
                            "https://datasets-server.huggingface.co/rows",
                            params={
                                "dataset": repo_id,
                                "config": first.get("config", "default"),
                                "split": first.get("split", "train"),
                                "offset": 0,
                                "length": 5,
                            },
                        )
                        if rr.status_code == 200:
                            rdata = rr.json()
                            feats = rdata.get("features") or []
                            s_lines.append("\n## Schema Features")
                            for f in feats:
                                s_lines.append(f"- `{f.get('name')}`: `{json.dumps(f.get('type'))}`")
                            rows = rdata.get("rows") or []
                            if rows:
                                s_lines.append("\n## Sample Rows")
                                for row_wrap in rows[:5]:
                                    s_lines.append("```json\n" + json.dumps(row_wrap.get("row"), indent=2)[:1200] + "\n```")
                        (dest / "02_schema_and_samples.md").write_text("\n".join(s_lines) + "\n", encoding="utf-8")
                        wrote += 1
            except Exception:
                pass

        if wrote == 0:
            if has_cache:
                return f"hf:{repo_id}", "huggingface", dest
            raise ValueError(f"Could not fetch HuggingFace dataset or model metadata for {repo_id!r}.")
        _write_cache_meta(dest)
        return f"hf:{repo_id}", "huggingface", dest

    def _fetch_openapi(self, spec: str) -> tuple[str, SourceKind, Path]:
        """Parse a local or remote OpenAPI 3.x / Swagger 2.0 JSON or YAML spec into endpoint docs."""
        raw = spec.strip()
        local_p = Path(raw).expanduser()
        if local_p.is_file():
            text = local_p.read_text(encoding="utf-8", errors="replace")
            origin = str(local_p.resolve())
            slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", local_p.stem)
        else:
            with httpx2.Client(timeout=25.0, follow_redirects=True, headers={"User-Agent": _USER_AGENT}) as client:
                resp = client.get(raw)
                resp.raise_for_status()
                text = resp.text
            origin = raw
            slug = hashlib.sha256(raw.encode()).hexdigest()[:12]

        parsed: object
        try:
            parsed = json.loads(text)
        except Exception:
            parsed = yaml.safe_load(text)
        if not isinstance(parsed, dict) or ("paths" not in parsed and "openapi" not in parsed and "swagger" not in parsed):
            raise ValueError(f"Input {raw!r} does not appear to be a valid OpenAPI/Swagger specification.")

        dest = self._cache_root / "openapi" / slug
        dest.mkdir(parents=True, exist_ok=True)
        for fname, body in _render_openapi_markdown(parsed, origin):
            (dest / fname).write_text(body, encoding="utf-8")
        info = parsed.get("info") if isinstance(parsed.get("info"), dict) else {}
        title = re.sub(r"[^a-zA-Z0-9._-]+", "-", str(info.get("title") or slug).lower()).strip("-")
        return f"openapi:{title or slug}", "openapi", dest

    def _fetch_vault(self, spec: str) -> tuple[str, SourceKind, Path]:
        """Index a local Obsidian or Markdown knowledge vault with tag & wikilink metadata."""
        root = Path(spec.strip()).expanduser().resolve()
        if not root.exists():
            raise FileNotFoundError(f"Knowledge vault path not found: {root}")
        return f"vault:{root.name}", "vault", root

    def _fetch_doi(self, doi_spec: str) -> tuple[str, SourceKind, Path]:
        """Index any scientific paper by DOI across all disciplines via Crossref + Semantic Scholar."""
        doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", doi_spec.strip(), flags=re.I)
        slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", doi)[:90]
        dest = self._cache_root / "doi" / slug
        out_md = dest / "paper.md"
        if out_md.is_file():
            return f"doi:{doi}", "doi", dest

        dest.mkdir(parents=True, exist_ok=True)
        title = doi
        authors: list[str] = []
        venue = ""
        year = ""
        abstract = ""
        citations_cnt = ""
        oa_pdf_url = ""

        with httpx2.Client(timeout=25.0, follow_redirects=True, headers={"User-Agent": _USER_AGENT}) as client:
            # 1. Semantic Scholar open Graph API (abstract + citations + openAccessPdf)
            try:
                s2 = client.get(
                    f"https://api.semanticscholar.org/graph/v1/paper/DOI:{quote(doi, safe='/')}",
                    params={"fields": "title,authors,year,venue,abstract,citationCount,openAccessPdf,url"},
                )
                if s2.status_code == 200:
                    data = s2.json()
                    title = str(data.get("title") or title)
                    authors = [str(a.get("name") or "") for a in (data.get("authors") or []) if a.get("name")]
                    venue = str(data.get("venue") or "")
                    year = str(data.get("year") or "")
                    abstract = str(data.get("abstract") or "")
                    if data.get("citationCount") is not None:
                        citations_cnt = str(data["citationCount"])
                    oa = data.get("openAccessPdf") or {}
                    if isinstance(oa, dict) and oa.get("url"):
                        oa_pdf_url = str(oa["url"])
            except Exception:
                pass

            # 2. Crossref fallback for bibliographic metadata & JATS abstract
            if not abstract or title == doi:
                try:
                    cr = client.get(f"https://api.crossref.org/works/{quote(doi, safe='/')}")
                    if cr.status_code == 200:
                        msg = (cr.json().get("message") or {})
                        if title == doi and msg.get("title"):
                            title = str(msg["title"][0])
                        if not authors:
                            for a in msg.get("author") or []:
                                nm = f"{a.get('given', '')} {a.get('family', '')}".strip()
                                if nm:
                                    authors.append(nm)
                        if not venue and msg.get("container-title"):
                            venue = str(msg["container-title"][0])
                        if not abstract and msg.get("abstract"):
                            abstract = re.sub(r"<[^>]+>", " ", str(msg["abstract"])).strip()
                except Exception:
                    pass

            # 3. Optional open-access PDF full-text extraction
            full_pdf_md = ""
            if oa_pdf_url:
                try:
                    pr = client.get(oa_pdf_url)
                    if pr.status_code == 200 and pr.content[:4] == b"%PDF":
                        full_pdf_md = extract_pdf_to_markdown(pr.content, title=title)
                except Exception:
                    pass

        if title == doi and not abstract and not authors:
            raise ValueError(f"Could not resolve DOI metadata for {doi!r}.")

        parts = [f"# {title}", f"DOI: {doi}"]
        if authors:
            parts.append("Authors: " + ", ".join(authors[:20]))
        if venue or year or citations_cnt:
            parts.append(f"Venue: {venue or 'n/a'} | Year: {year or 'n/a'} | Citations: {citations_cnt or 'n/a'}")
        if abstract:
            parts.extend(["", "## Abstract", abstract])
        if full_pdf_md:
            parts.extend(["", "## Full Text (Open Access PDF)", full_pdf_md])
        out_md.write_text("\n".join(parts) + "\n", encoding="utf-8")
        return f"doi:{doi}", "doi", dest

    def _fetch_pdf_or_arxiv(self, spec: str) -> tuple[str, SourceKind, Path]:
        arxiv_m = _ARXIV_ID_RE.search(spec)
        if arxiv_m:
            aid = arxiv_m.group(1)
            slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", aid)
            dest = self._cache_root / "arxiv" / slug
            out_md = dest / "paper.md"
            if not out_md.is_file():
                pdf_bytes: bytes
                try:
                    from wesearch.paper.fetch import download
                    pdf_bytes, _ = download("arxiv", aid)
                except Exception:
                    with httpx2.Client(timeout=45.0, follow_redirects=True, headers={"User-Agent": _USER_AGENT}) as client:
                        r = client.get(f"https://arxiv.org/pdf/{aid}.pdf")
                        r.raise_for_status()
                        pdf_bytes = r.content
                dest.mkdir(parents=True, exist_ok=True)
                out_md.write_text(extract_pdf_to_markdown(pdf_bytes, title=f"arXiv:{aid}"), encoding="utf-8")
            return f"arxiv:{aid}", "arxiv", dest

        local_p = Path(spec).expanduser()
        if local_p.is_file() and local_p.suffix.lower() == ".pdf":
            digest = hashlib.sha256(local_p.read_bytes()).hexdigest()[:12]
            dest = self._cache_root / "pdf" / f"{local_p.stem}-{digest}"
            out_md = dest / f"{local_p.stem}.md"
            if not out_md.is_file():
                dest.mkdir(parents=True, exist_ok=True)
                out_md.write_text(
                    extract_pdf_to_markdown(local_p.read_bytes(), title=local_p.name),
                    encoding="utf-8",
                )
            return local_p.name, "pdf", dest

        digest = hashlib.sha256(spec.encode()).hexdigest()[:12]
        dest = self._cache_root / "pdf" / digest
        out_md = dest / "document.md"
        if not out_md.is_file():
            with httpx2.Client(timeout=45.0, follow_redirects=True, headers={"User-Agent": _USER_AGENT}) as client:
                r = client.get(spec)
                r.raise_for_status()
                dest.mkdir(parents=True, exist_ok=True)
                out_md.write_text(extract_pdf_to_markdown(r.content, title=spec), encoding="utf-8")
        return f"pdf:{digest}", "pdf", dest

    def _discover_site_urls(self, seed_url: str, *, max_pages: int) -> list[str]:
        if max_pages <= 1:
            return [seed_url]
        parsed = urlparse(seed_url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        prefix = parsed.path.rstrip("/") or "/"
        urls: list[str] = [seed_url]
        seen = {seed_url}

        with httpx2.Client(timeout=15.0, follow_redirects=True, headers={"User-Agent": _USER_AGENT}) as client:
            # 1. Try sitemap.xml on same host
            for sm in (f"{origin}/sitemap.xml", f"{origin}{prefix}/sitemap.xml"):
                try:
                    sr = client.get(sm)
                    if sr.status_code == 200 and "<loc>" in sr.text:
                        root = ET.fromstring(sr.text)
                        for loc in root.iter():
                            if loc.tag.endswith("loc") and loc.text:
                                cand = loc.text.strip()
                                cp = urlparse(cand)
                                if cp.netloc == parsed.netloc and cp.path.startswith(prefix) and cand not in seen:
                                    seen.add(cand)
                                    urls.append(cand)
                                    if len(urls) >= max_pages:
                                        return urls
                except Exception:
                    pass
            # 2. Fall back to same-prefix href links inside seed page HTML
            try:
                hr = client.get(seed_url)
                if hr.status_code == 200 and "text/html" in (hr.headers.get("content-type") or "").lower():
                    for href in _HREF_RE.findall(hr.text):
                        cand = urljoin(seed_url, href).split("#", 1)[0]
                        cp = urlparse(cand)
                        if (
                            cp.netloc == parsed.netloc
                            and cp.path.startswith(prefix)
                            and not cp.path.lower().endswith((".png", ".jpg", ".svg", ".css", ".js", ".zip", ".pdf"))
                            and cand not in seen
                        ):
                            seen.add(cand)
                            urls.append(cand)
                            if len(urls) >= max_pages:
                                break
            except Exception:
                pass
        return urls[:max_pages]

    def _fetch_web_docs(self, url: str, *, max_pages: int = 1, refresh: bool = False) -> tuple[str, SourceKind, Path]:
        digest = hashlib.sha256(f"{url}::{max_pages}".encode()).hexdigest()[:12]
        dest = self._cache_root / "web" / digest
        has_cache = dest.is_dir() and any(dest.glob("*.md"))
        if _cache_is_fresh(dest, refresh=refresh, glob_pat="*.md"):
            return url, "web", dest

        targets = self._discover_site_urls(url, max_pages=max_pages)

        def _pull(u: str) -> tuple[str, str]:
            body = ""
            try:
                from wesearch.web import fetch_web
                res = fetch_web(u)
                body = res.text.strip()
            except Exception:
                body = ""
            # Fallback to Jina Reader (r.jina.ai) for JS-rendered docs sites (Next.js/Mintlify)
            if len(body) < 120:
                try:
                    j_headers = {"User-Agent": _USER_AGENT, "Accept": "text/markdown"}
                    if jkey := os.environ.get("JINA_API_KEY", "").strip():
                        j_headers["Authorization"] = f"Bearer {jkey}"
                    with httpx2.Client(timeout=20.0, follow_redirects=True, headers=j_headers) as jc:
                        jr = jc.get(f"https://r.jina.ai/{u}")
                        if jr.status_code == 200 and len(jr.text.strip()) > len(body):
                            body = jr.text.strip()
                except Exception:
                    pass
            return u, body

        if len(targets) == 1:
            results = [_pull(targets[0])]
        else:
            with ThreadPoolExecutor(max_workers=min(4, len(targets))) as pool:
                results = list(pool.map(_pull, targets))

        saved = 0
        dest.mkdir(parents=True, exist_ok=True)
        for idx, (page_url, body) in enumerate(results, start=1):
            if not body:
                continue
            slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", urlparse(page_url).path.strip("/") or "index")[:60]
            fname = f"{idx:02d}_{slug}.md" if len(results) > 1 else "page.md"
            (dest / fname).write_text(f"# {page_url}\n\n{body}\n", encoding="utf-8")
            saved += 1
        if saved == 0:
            if has_cache:
                return url, "web", dest
            raise ValueError(f"No readable text extracted from {url}")
        _write_cache_meta(dest, url=url)
        return url, "web", dest

    def ingest_one(self, spec: str, *, label: str = "", max_pages: int = 10, refresh: bool = False) -> IndexedSourceInfo:
        raw = spec.strip()
        if not raw:
            raise ValueError("Empty source spec.")
        local_cand = Path(raw).expanduser()
        if local_cand.exists():
            if local_cand.is_file() and local_cand.suffix.lower() == ".pdf":
                lbl, kind, root = self._fetch_pdf_or_arxiv(raw)
                return self._ingest_directory(label or lbl, kind, root)
            if local_cand.is_file() and local_cand.name.lower().endswith(_ARCHIVE_SUFFIXES):
                digest = hashlib.sha256(local_cand.read_bytes()).hexdigest()[:12]
                dest = self._cache_root / "archives" / f"{local_cand.stem}-{digest}"
                if not (dest.is_dir() and any(dest.iterdir())):
                    blob = local_cand.read_bytes()
                    if local_cand.name.lower().endswith(".zip"):
                        _safe_extract_zip(blob, dest, strip_top_dir=False)
                    else:
                        _safe_extract_tar(blob, dest, strip_top_dir=False)
                return self._ingest_directory(label or local_cand.name, "local", dest)
            return self._ingest_directory(label or local_cand.name, "local", local_cand)

        low = raw.lower()
        if ":" in raw and not low.startswith(("http://", "https://")):
            prefix_cand, rest_cand = raw.split(":", 1)
            custom_handler = self._connectors.get(prefix_cand.strip().lower())
            if custom_handler is not None:
                lbl, kind, root = custom_handler(rest_cand.strip())
                return self._ingest_directory(label or lbl, kind, root)
        if low.startswith("pypi:"):
            lbl, kind, root = self._fetch_pypi(raw[5:].strip())
        elif low.startswith("npm:"):
            lbl, kind, root = self._fetch_npm(raw[4:].strip())
        elif low.startswith("crates:"):
            lbl, kind, root = self._fetch_crates(raw[7:].strip())
        elif low.startswith("go:"):
            lbl, kind, root = self._fetch_go(raw[3:].strip())
        elif low.startswith("hf:") or low.startswith("huggingface:"):
            repo = raw.split(":", 1)[1].strip()
            lbl, kind, root = self._fetch_huggingface(repo, refresh=refresh)
        elif low.startswith("openapi:") or low.startswith("swagger:"):
            spec_target = raw.split(":", 1)[1].strip()
            lbl, kind, root = self._fetch_openapi(spec_target)
        elif low.startswith("vault:") or low.startswith("obsidian:"):
            vpath = raw.split(":", 1)[1].strip()
            lbl, kind, root = self._fetch_vault(vpath)
        elif low.startswith("github:") or _GITHUB_URL_RE.match(raw):
            lbl, kind, root = self._fetch_github(raw, refresh=refresh)
        elif low.startswith("doi:"):
            lbl, kind, root = self._fetch_doi(raw[4:].strip())
        elif low.startswith("arxiv:") or _ARXIV_ID_RE.search(raw) or (low.startswith(("http://", "https://")) and low.split("?")[0].endswith(".pdf")):
            lbl, kind, root = self._fetch_pdf_or_arxiv(raw)
        elif low.startswith(("http://", "https://")):
            lbl, kind, root = self._fetch_web_docs(raw, max_pages=max_pages, refresh=refresh)
        else:
            raise FileNotFoundError(
                f"Source {raw!r} not found locally; prefix remote targets with "
                f"`pypi:`, `npm:`, `crates:`, `go:`, `github:`, `hf:`, `openapi:`, `vault:`, `arxiv:`, `doi:`, `https://`, or a registered custom connector."
            )
        return self._ingest_directory(label or lbl, kind, root)

    def ingest_many(self, specs: Iterable[str], *, label: str = "", max_pages: int = 10, refresh: bool = False) -> IndexSourcesResult:
        cleaned = [s.strip() for s in specs if s.strip()]
        if not cleaned:
            return IndexSourcesResult()
        indexed: list[IndexedSourceInfo] = []
        errors: dict[str, str] = {}

        def _work(item: str) -> tuple[str, IndexedSourceInfo | None, str]:
            try:
                use_label = label if (label and len(cleaned) == 1) else ""
                return item, self.ingest_one(item, label=use_label, max_pages=max_pages, refresh=refresh), ""
            except Exception as exc:
                return item, None, f"{type(exc).__name__}: {exc}"

        if len(cleaned) == 1:
            items = [_work(cleaned[0])]
        else:
            with ThreadPoolExecutor(max_workers=min(6, len(cleaned))) as pool:
                items = list(pool.map(_work, cleaned))

        for raw, info, err in items:
            if info is not None:
                indexed.append(info)
            else:
                errors[raw] = err
        return IndexSourcesResult(indexed=indexed, errors=errors)

    def search_docs(
        self,
        *,
        query: str,
        source: str = "",
        mode: str = "hybrid",
        limit: int = 10,
        scope: Sequence[str] | None = None,
    ) -> DocsSearchResult:
        self.sync_local_sources()
        norm_mode = mode if mode in ("bm25", "hybrid", "semantic", "hippo", "grep") else "hybrid"
        total, hits = self._store.search(
            query=query, source=source, mode=norm_mode, limit=limit, scope=scope,
        )
        return DocsSearchResult(
            query=query,
            mode=norm_mode,  # type: ignore[arg-type]
            source_filter=source,
            embedding_provider=self._store.embedder.name if norm_mode in ("hybrid", "semantic", "hippo") else "",
            reranker=(
                "hipporag2-dual-node-ppr"
                if norm_mode == "hippo"
                else (self._store.reranker_name if norm_mode in ("hybrid", "semantic") else "")
            ),
            total_matches=total,
            hits=hits,
        )

    def grep_lines(
        self,
        *,
        pattern: str,
        source: str = "",
        path_glob: str = "",
        context_lines: int = 2,
        case_sensitive: bool = False,
        scope: Sequence[str] | None = None,
        limit: int = 40,
    ) -> GrepResult:
        self.sync_local_sources()
        return self._store.grep_lines(
            pattern=pattern,
            source=source,
            path_glob=path_glob,
            context_lines=context_lines,
            case_sensitive=case_sensitive,
            scope=scope,
            limit=limit,
        )

    def find_callers(
        self,
        symbol: str,
        *,
        source: str = "",
        scope: Sequence[str] | None = None,
        limit: int = 40,
    ) -> CallersResult:
        self.sync_local_sources()
        return self._graph.find_callers(symbol, source=source, scope=scope, limit=limit)

    def compute_impact(
        self,
        target: str,
        *,
        max_depth: int = 2,
        source: str = "",
        scope: Sequence[str] | None = None,
        limit: int = 80,
    ) -> ImpactResult:
        self.sync_local_sources()
        return self._graph.compute_impact(
            target, max_depth=max_depth, source=source, scope=scope, limit=limit,
        )

    def build_repomap(
        self,
        *,
        focus: Sequence[str] = (),
        token_budget: int = 2000,
        source: str = "",
        scope: Sequence[str] | None = None,
    ) -> RepoMapResult:
        self.sync_local_sources()
        return self._graph.build_repomap(
            focus=focus, token_budget=token_budget, source=source, scope=scope,
        )

    def git_context(
        self,
        *,
        target: str = "",
        repo_path: str = "",
        limit: int = 12,
        include_diff: bool = True,
        blame_lines: str = "",
    ) -> GitContextResult:
        """Inspect recent git commits, diffs, and optional line-range blame for a repo or file."""
        base = Path(repo_path).expanduser().resolve() if repo_path.strip() else Path.cwd().resolve()
        if not base.exists():
            return GitContextResult(target=target, note=f"Path not found: {base}")

        def _git(*git_args: str) -> tuple[int, str]:
            try:
                p = subprocess.run(
                    ["git", "-C", str(base), *git_args],
                    text=True,
                    capture_output=True,
                    timeout=10.0,
                )
                return p.returncode, p.stdout.strip()
            except Exception as exc:
                return 1, f"{type(exc).__name__}: {exc}"

        rc, root_out = _git("rev-parse", "--show-toplevel")
        if rc != 0 or not root_out:
            return GitContextResult(target=target, note=f"Not a git repository: {base}")

        _, branch = _git("rev-parse", "--abbrev-ref", "HEAD")
        log_args = [
            "log",
            f"-n{max(1, min(limit, 40))}",
            "--pretty=format:%h%x1f%an%x1f%ad%x1f%s",
            "--date=short",
            "--name-only",
        ]
        if target.strip():
            log_args.extend(["--", target.strip()])
        _, log_out = _git(*log_args)

        commits: list[GitCommitEntry] = []
        current: GitCommitEntry | None = None
        for line in log_out.splitlines():
            if "\x1f" in line:
                if current is not None:
                    commits.append(current)
                parts = line.split("\x1f", 3)
                if len(parts) == 4:
                    current = GitCommitEntry(sha=parts[0], author=parts[1], date=parts[2], subject=parts[3])
            elif line.strip() and current is not None and len(current.files_changed) < 15:
                current.files_changed.append(line.strip())
        if current is not None:
            commits.append(current)

        diff_excerpt = ""
        if include_diff:
            d_args = ["diff", "HEAD~1..HEAD", "--stat"] if commits else ["status", "-s"]
            if target.strip():
                d_args = ["log", "-n1", "-p", "--", target.strip()]
            _, d_out = _git(*d_args)
            diff_excerpt = d_out[:2500]

        blame_excerpt = ""
        if blame_lines.strip() and target.strip():
            _, b_out = _git("blame", "-L", blame_lines.strip(), "--date=short", "--", target.strip())
            blame_excerpt = b_out[:2500]

        return GitContextResult(
            repo_root=root_out,
            target=target.strip(),
            branch=branch,
            commits=commits,
            blame_excerpt=blame_excerpt,
            diff_excerpt=diff_excerpt,
        )

    def search_registry(
        self,
        *,
        query: str,
        ecosystem: str = "all",
        limit: int = 10,
    ) -> RegistrySearchResult:
        eco = ecosystem.strip().lower() or "all"
        hits: list[RegistryHit] = []
        errors: dict[str, str] = {}

        with httpx2.Client(timeout=15.0, follow_redirects=True, headers={"User-Agent": _USER_AGENT}) as client:
            if eco in ("all", "npm"):
                try:
                    r = client.get("https://registry.npmjs.org/-/v1/search", params={"text": query, "size": min(limit, 20)})
                    r.raise_for_status()
                    for obj in r.json().get("objects") or []:
                        pkg = obj.get("package") or {}
                        name = str(pkg.get("name") or "")
                        if name:
                            hits.append(RegistryHit(
                                ecosystem="npm",
                                name=name,
                                version=str(pkg.get("version") or ""),
                                description=str(pkg.get("description") or "")[:200],
                                url=str(((pkg.get("links") or {}).get("npm")) or ""),
                                index_spec=f"npm:{name}",
                                score=round(float((obj.get("score") or {}).get("final") or 0.5), 3),
                            ))
                except Exception as exc:
                    errors["npm"] = f"{type(exc).__name__}: {exc}"

            if eco in ("all", "crates"):
                try:
                    r = client.get("https://crates.io/api/v1/crates", params={"q": query, "per_page": min(limit, 20)})
                    r.raise_for_status()
                    for cr in r.json().get("crates") or []:
                        name = str(cr.get("id") or cr.get("name") or "")
                        if name:
                            hits.append(RegistryHit(
                                ecosystem="crates",
                                name=name,
                                version=str(cr.get("max_stable_version") or cr.get("newest_version") or ""),
                                description=str(cr.get("description") or "").strip()[:200],
                                url=f"https://crates.io/crates/{name}",
                                index_spec=f"crates:{name}",
                                score=0.8,
                            ))
                except Exception as exc:
                    errors["crates"] = f"{type(exc).__name__}: {exc}"

            if eco in ("all", "pypi"):
                # Try exact PyPI lookup + GitHub python repo lookup when searching keywords
                q_parts = query.strip().split()
                slug = q_parts[0].lower() if q_parts else ""
                if slug and re.match(r"^[a-z0-9_.-]+$", slug):
                    try:
                        pr = client.get(f"https://pypi.org/pypi/{slug}/json")
                        if pr.status_code == 200:
                            info = pr.json().get("info") or {}
                            hits.append(RegistryHit(
                                ecosystem="pypi",
                                name=str(info.get("name") or slug),
                                version=str(info.get("version") or ""),
                                description=str(info.get("summary") or "")[:200],
                                url=str(info.get("project_url") or f"https://pypi.org/project/{slug}/"),
                                index_spec=f"pypi:{info.get('name') or slug}",
                                score=1.0,
                            ))
                    except Exception:
                        pass
            if eco in ("all", "github", "pypi"):
                gh_query = f"{query} language:python" if eco == "pypi" else query
                try:
                    gr = client.get(
                        "https://api.github.com/search/repositories",
                        params={"q": gh_query, "per_page": min(limit, 10)},
                        headers=_github_headers(),
                    )
                    if gr.status_code == 200:
                        for item in gr.json().get("items") or []:
                            full = str(item.get("full_name") or "")
                            if full:
                                hits.append(RegistryHit(
                                    ecosystem="github",
                                    name=full,
                                    description=str(item.get("description") or "")[:200],
                                    url=str(item.get("html_url") or ""),
                                    index_spec=f"github:{full}",
                                    score=min(0.95, 0.5 + float(item.get("stargazers_count") or 0) / 50000.0),
                                ))
                except Exception as exc:
                    errors["github"] = f"{type(exc).__name__}: {exc}"

            if eco == "go":
                try:
                    gr = client.get(
                        "https://api.github.com/search/repositories",
                        params={"q": f"{query} language:go", "per_page": min(limit, 15)},
                        headers=_github_headers(),
                    )
                    gr.raise_for_status()
                    for item in gr.json().get("items") or []:
                        full = str(item.get("full_name") or "")
                        if full:
                            hits.append(RegistryHit(
                                ecosystem="go",
                                name=full,
                                description=str(item.get("description") or "")[:200],
                                url=str(item.get("html_url") or ""),
                                index_spec=f"github:{full}",
                                score=min(0.95, 0.5 + float(item.get("stargazers_count") or 0) / 50000.0),
                            ))
                except Exception as exc:
                    errors["go"] = f"{type(exc).__name__}: {exc}"

        hits.sort(key=lambda h: (-h.score, h.ecosystem, h.name))
        return RegistrySearchResult(query=query, ecosystem=eco, hits=hits[:limit], errors=errors)

    def resolve_file_target(self, target: str) -> Path | None:
        raw = target.strip()
        cand = Path(raw).expanduser()
        if cand.is_file():
            return cand.resolve()
        src_hint = ""
        rel_hint = raw
        if ":" in raw and not raw.startswith("/"):
            src_hint, rel_hint = raw.split(":", 1)
        for info in self._store.list_sources():
            if src_hint and src_hint.lower() not in info.source.lower():
                continue
            root = Path(info.root_path)
            if root.is_file() and root.name == rel_hint:
                return root
            direct = root / rel_hint
            if direct.is_file():
                return direct.resolve()
            matches = [p for p in root.rglob(Path(rel_hint).name) if p.is_file() and str(p).endswith(rel_hint)]
            if matches:
                return matches[0].resolve()
        return None

    def explore(self, *, target: str = "", depth: int = 2) -> ExploreResult:
        root: Path | None = None
        label = target.strip() or str(Path.cwd().name)
        if target.strip():
            for info in self._store.list_sources():
                if target.lower() in (info.source.lower(), info.root_path.lower()):
                    root = Path(info.root_path)
                    label = info.source
                    break
            if root is None:
                p = Path(target).expanduser()
                if p.exists():
                    root = p.resolve()
        else:
            root = Path.cwd().resolve()

        if root is None or not root.exists():
            return ExploreResult(target=target or ".", note="Target directory or indexed source not found.")

        tree_lines: list[str] = []
        doc_files: list[str] = []
        py_modules: list[str] = []
        non_py_symbols: list[str] = []
        total_files = 0
        max_depth = max(1, min(depth, 5))

        for path in sorted(root.rglob("*")):
            if any(part in _SKIP_DIRS for part in path.parts):
                continue
            rel = path.relative_to(root)
            if path.is_file():
                total_files += 1
                rel_s = str(rel)
                if path.suffix.lower() in (".md", ".mdx", ".rst", ".txt", ".csv", ".tsv") or path.name in _DOC_FILENAMES:
                    if len(doc_files) < 60:
                        doc_files.append(rel_s)
                if path.suffix == ".py" and len(py_modules) < 80:
                    py_modules.append(rel_s)
                elif (
                    path.suffix.lower() not in _NON_CODE_TEXT_EXTENSIONS
                    and path.name not in _DOC_FILENAMES
                    and len(non_py_symbols) < 60
                    and _is_indexable_text_file(path)
                ):
                    try:
                        syms = extract_multilang_symbols(path, path.read_text(encoding="utf-8", errors="replace"))
                        for sym in syms[:6]:
                            non_py_symbols.append(f"{rel_s}:{sym}")
                    except OSError:
                        pass
            if len(rel.parts) <= max_depth and len(tree_lines) < 120:
                indent = "  " * (len(rel.parts) - 1)
                suffix = "/" if path.is_dir() else ""
                tree_lines.append(f"{indent}{rel.name}{suffix}")

        cli_scripts: dict[str, str] = {}
        pyproj = root / "pyproject.toml"
        if pyproj.is_file():
            try:
                parsed = tomllib.loads(pyproj.read_text(encoding="utf-8", errors="replace"))
                scripts = ((parsed.get("project") or {}).get("scripts") or {})
                cli_scripts = {str(k): str(v) for k, v in scripts.items()}
            except Exception:
                pass

        return ExploreResult(
            target=label,
            root_path=str(root),
            total_files=total_files,
            tree=tree_lines,
            doc_files=doc_files,
            python_modules=py_modules,
            non_py_symbols=non_py_symbols,
            cli_scripts=cli_scripts,
        )
