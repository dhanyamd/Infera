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
import re
import tarfile
import threading
import tomllib
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable
from urllib.parse import urljoin, urlparse

import httpx2
import pypdfium2

from lab.pkg_atlas.models import (
    DocChunk,
    DocsSearchResult,
    ExploreResult,
    IndexedSourceInfo,
    IndexSourcesResult,
    RegistryHit,
    RegistrySearchResult,
    SourceKind,
)
from lab.pkg_atlas.store import FTSChunkStore

_CACHE_ROOT = Path.home() / ".cache" / "pkg-atlas" / "remote"
_USER_AGENT = "pkg-atlas/0.1 (https://github.com/dhanyamd/Infera)"
_SKIP_DIRS = frozenset({
    "__pycache__", ".git", ".hg", ".svn", ".venv", "venv", "node_modules",
    "dist", "build", "target", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox",
})
_BINARY_EXTENSIONS = frozenset({
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ico", ".tiff",
    ".pdf", ".zip", ".tar", ".gz", ".bz2", ".xz", ".7z", ".whl",
    ".so", ".dylib", ".dll", ".exe", ".o", ".a", ".lib", ".wasm",
    ".pyc", ".pyo", ".class", ".jar", ".pt", ".pth", ".ckpt",
    ".safetensors", ".onnx", ".parquet", ".feather", ".npy", ".npz",
    ".h5", ".hdf5", ".db", ".sqlite", ".sqlite3",
    ".mp3", ".mp4", ".wav", ".flac", ".avi", ".mov",
    ".woff", ".woff2", ".ttf", ".otf", ".eot",
})
_NON_CODE_TEXT_EXTENSIONS = frozenset({
    ".md", ".mdx", ".rst", ".txt", ".csv", ".tsv", ".json", ".yaml",
    ".yml", ".toml", ".ini", ".cfg", ".conf", ".lock", ".log",
})
_DOC_FILENAMES = frozenset({
    "README", "README.md", "README.rst", "README.txt",
    "CHANGELOG.md", "CONTRIBUTING.md", "LICENSE", "Makefile", "Dockerfile",
})
_MAX_FILE_BYTES = 512 * 1024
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
            if not str(target).startswith(str(dest_resolved) + "/") and target != dest_resolved:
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
            if not str(target).startswith(str(dest_resolved) + "/") and target != dest_resolved:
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


def _is_indexable_text_file(path: Path) -> bool:
    if any(part in _SKIP_DIRS for part in path.parts):
        return False
    if path.suffix.lower() in _BINARY_EXTENSIONS:
        return False
    try:
        size = path.stat().st_size
    except OSError:
        return False
    if size <= 0 or size > _MAX_FILE_BYTES:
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
    """Thread-safe persistent SQLite FTS5 + remote registry/docs crawler."""

    def __init__(self, cache_root: Path | None = None, store_path: Path | None = None) -> None:
        self._cache_root = cache_root or (Path.home() / ".cache" / "pkg-atlas" / "remote")
        self._lock = threading.RLock()
        db_file = store_path or (self._cache_root.parent / "fts_store.sqlite")
        self._store = FTSChunkStore(db_file)

    def _ingest_directory(self, label: str, kind: SourceKind, root: Path) -> IndexedSourceInfo:
        files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
        existing_fp = self._store.file_fingerprints(label)
        current_meta: dict[str, tuple[str, int, int]] = {}
        changed_chunks: dict[str, list[DocChunk]] = {}

        for path in files:
            if not _is_indexable_text_file(path):
                continue
            try:
                st = path.stat()
            except OSError:
                continue
            rel = path.name if root.is_file() else str(path.relative_to(root))
            fp = (int(st.st_mtime_ns), int(st.st_size))
            current_meta[rel] = (str(path.resolve()), fp[0], fp[1])
            if existing_fp.get(rel) == fp:
                continue
            try:
                content = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if path.suffix.lower() in (".csv", ".tsv"):
                content = _format_tabular_preview(path, content)
            changed_chunks[rel] = _chunk_file_lines(label, rel, str(path.resolve()), content)

        removed = set(existing_fp) - set(current_meta)
        if not changed_chunks and not removed:
            info = self._store.get_source(label)
            if info is not None:
                return info

        py_pkgs = _detect_python_packages(root) if root.is_dir() else []
        return self._store.upsert_incremental(
            source=label,
            kind=kind,
            root_path=str(root.resolve()),
            python_packages=py_pkgs,
            file_meta=current_meta,
            changed_chunks=changed_chunks,
            removed_paths=removed,
        )

    def register_local_tree(self, label: str, root: Path) -> IndexedSourceInfo:
        return self._ingest_directory(label, "local", root)

    def sync_local_sources(self) -> None:
        """Incrementally sync any locally indexed directory whose files changed on disk."""
        for info in self._store.list_sources():
            if info.kind == "local":
                p = Path(info.root_path)
                if p.exists():
                    self._ingest_directory(info.source, "local", p)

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

    def _fetch_github(self, spec: str) -> tuple[str, SourceKind, Path]:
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
        if not (dest.is_dir() and any(dest.iterdir())):
            zip_url = (
                f"https://github.com/{owner}/{repo}/archive/refs/heads/{ref}.zip"
                if ref
                else f"https://api.github.com/repos/{owner}/{repo}/zipball"
            )
            with httpx2.Client(
                timeout=45.0,
                follow_redirects=True,
                headers={"Accept": "application/vnd.github+json", "User-Agent": _USER_AGENT},
            ) as client:
                resp = client.get(zip_url)
                resp.raise_for_status()
                _safe_extract_zip(resp.content, dest, strip_top_dir=True)
        return label, "github", dest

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

    def _fetch_web_docs(self, url: str, *, max_pages: int = 1) -> tuple[str, SourceKind, Path]:
        digest = hashlib.sha256(f"{url}::{max_pages}".encode()).hexdigest()[:12]
        dest = self._cache_root / "web" / digest
        if dest.is_dir() and any(dest.glob("*.md")):
            return url, "web", dest

        targets = self._discover_site_urls(url, max_pages=max_pages)
        from wesearch.web import fetch_web

        def _pull(u: str) -> tuple[str, str]:
            try:
                res = fetch_web(u)
                return u, res.text.strip()
            except Exception:
                return u, ""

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
            raise ValueError(f"No readable text extracted from {url}")
        return url, "web", dest

    def ingest_one(self, spec: str, *, label: str = "", max_pages: int = 10) -> IndexedSourceInfo:
        raw = spec.strip()
        if not raw:
            raise ValueError("Empty source spec.")
        local_cand = Path(raw).expanduser()
        if local_cand.exists():
            if local_cand.is_file() and local_cand.suffix.lower() == ".pdf":
                lbl, kind, root = self._fetch_pdf_or_arxiv(raw)
                return self._ingest_directory(label or lbl, kind, root)
            return self._ingest_directory(label or local_cand.name, "local", local_cand)

        low = raw.lower()
        if low.startswith("pypi:"):
            lbl, kind, root = self._fetch_pypi(raw[5:].strip())
        elif low.startswith("npm:"):
            lbl, kind, root = self._fetch_npm(raw[4:].strip())
        elif low.startswith("crates:"):
            lbl, kind, root = self._fetch_crates(raw[7:].strip())
        elif low.startswith("github:") or _GITHUB_URL_RE.match(raw):
            lbl, kind, root = self._fetch_github(raw)
        elif low.startswith("arxiv:") or _ARXIV_ID_RE.search(raw) or (low.startswith(("http://", "https://")) and low.split("?")[0].endswith(".pdf")):
            lbl, kind, root = self._fetch_pdf_or_arxiv(raw)
        elif low.startswith(("http://", "https://")):
            lbl, kind, root = self._fetch_web_docs(raw, max_pages=max_pages)
        else:
            raise FileNotFoundError(
                f"Source {raw!r} not found locally; prefix remote targets with "
                f"`pypi:`, `npm:`, `crates:`, `github:`, `arxiv:`, or `https://`."
            )
        return self._ingest_directory(label or lbl, kind, root)

    def ingest_many(self, specs: Iterable[str], *, label: str = "", max_pages: int = 10) -> IndexSourcesResult:
        cleaned = [s.strip() for s in specs if s.strip()]
        if not cleaned:
            return IndexSourcesResult()
        indexed: list[IndexedSourceInfo] = []
        errors: dict[str, str] = {}

        def _work(item: str) -> tuple[str, IndexedSourceInfo | None, str]:
            try:
                use_label = label if (label and len(cleaned) == 1) else ""
                return item, self.ingest_one(item, label=use_label, max_pages=max_pages), ""
            except BaseException as exc:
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
        mode: str = "bm25",
        limit: int = 10,
    ) -> DocsSearchResult:
        self.sync_local_sources()
        total, hits = self._store.search(query=query, source=source, mode=mode, limit=limit)
        return DocsSearchResult(
            query=query,
            mode="grep" if mode == "grep" else "bm25",
            source_filter=source,
            total_matches=total,
            hits=hits,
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
                except BaseException as exc:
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
                except BaseException as exc:
                    errors["crates"] = f"{type(exc).__name__}: {exc}"

            if eco in ("all", "pypi"):
                # Try exact PyPI lookup + GitHub python repo lookup when searching keywords
                slug = query.strip().split()[0].lower()
                if re.match(r"^[a-z0-9_.-]+$", slug):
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
                    except BaseException:
                        pass
            if eco in ("all", "github", "pypi"):
                gh_query = f"{query} language:python" if eco == "pypi" else query
                try:
                    gr = client.get(
                        "https://api.github.com/search/repositories",
                        params={"q": gh_query, "per_page": min(limit, 10)},
                        headers={"Accept": "application/vnd.github+json", "User-Agent": _USER_AGENT},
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
                except BaseException as exc:
                    errors["github"] = f"{type(exc).__name__}: {exc}"

            if eco == "go":
                try:
                    gr = client.get(
                        "https://api.github.com/search/repositories",
                        params={"q": f"{query} language:go", "per_page": min(limit, 15)},
                        headers={"Accept": "application/vnd.github+json", "User-Agent": _USER_AGENT},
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
                except BaseException as exc:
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
