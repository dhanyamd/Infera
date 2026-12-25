"""Dynamic AST + safe runtime inspection indexer for installed Python packages.

Zero hardcoded symbol tables or module lists: discovers any installed package
via ``importlib``, parses every module AST safely (preserving modules gated by
optional dependencies like ``triton`` or ``fla``), and merges inherited MRO
``.Config`` dataclass fields and signatures when safely importable.
"""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import importlib
import importlib.machinery
import importlib.metadata
import inspect
import io
import os
import threading
import time
from pathlib import Path
from typing import Any, Sequence

from lab.pkg_atlas.memory import AgentMemoryStore
from lab.pkg_atlas.models import (
    CallersResult,
    ConfigFieldSpec,
    DocsSearchResult,
    ExploreResult,
    GitContextResult,
    GrepResult,
    ImpactResult,
    IndexSourcesResult,
    InspectResult,
    MethodSpec,
    ModuleSpec,
    ModulesResult,
    ModuleSummary,
    OracleResult,
    PackageIndex,
    PackageOverview,
    PackagesResult,
    RegistrySearchResult,
    RepoMapResult,
    ResearchResult,
    SearchHit,
    SearchResult,
    SourceResult,
    SymbolKind,
    SymbolSpec,
)
from lab.pkg_atlas.oracle import run_oracle
from lab.pkg_atlas.sources import SourceLibrary


_DEFAULT_PACKAGES: tuple[str, ...] = ("priml", "configgle", "trackinizer", "wesearch", "sagent")


def _discover_default_packages() -> tuple[str, ...]:
    """Resolve initial packages from PKG_ATLAS_PACKAGES, cwd packages, and installed defaults."""
    env_raw = os.environ.get("PKG_ATLAS_PACKAGES", "").strip()
    if env_raw:
        return tuple(p.strip() for p in env_raw.split(",") if p.strip())
    found: list[str] = []
    cwd = Path.cwd()
    for pkg in _DEFAULT_PACKAGES:
        try:
            _resolve_package_root(pkg)
            found.append(pkg)
        except ImportError:
            pass
    if not found and cwd.is_dir():
        for child in sorted(cwd.iterdir()):
            if (
                child.is_dir()
                and (child / "__init__.py").is_file()
                and not child.name.startswith((".", "_"))
                and child.name not in ("tests", "test")
            ):
                found.append(child.name)
    return tuple(found) if found else _DEFAULT_PACKAGES
_MAKEABLE_BASES: frozenset[str] = frozenset({"Fig", "Makes", "Makes2", "PartialConfig", "InlineConfig"})


def _first_line(doc: str) -> str:
    for line in doc.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return ""


def _unparse(node: ast.AST | None) -> str:
    if node is None:
        return ""
    try:
        return ast.unparse(node)
    except Exception:
        return ""


def _format_ast_signature(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    args = fn.args
    parts: list[str] = []

    posonly = args.posonlyargs
    normal = args.args
    all_pos = [*posonly, *normal]
    n_defaults = len(args.defaults)
    first_default = len(all_pos) - n_defaults

    for idx, arg in enumerate(all_pos):
        ann = f": {_unparse(arg.annotation)}" if arg.annotation else ""
        default_idx = idx - first_default
        default = f" = {_unparse(args.defaults[default_idx])}" if default_idx >= 0 else ""
        parts.append(f"{arg.arg}{ann}{default}")
        if posonly and idx == len(posonly) - 1:
            parts.append("/")

    if args.vararg:
        ann = f": {_unparse(args.vararg.annotation)}" if args.vararg.annotation else ""
        parts.append(f"*{args.vararg.arg}{ann}")
    elif args.kwonlyargs:
        parts.append("*")

    for kwarg, kwdefault in zip(args.kwonlyargs, args.kw_defaults):
        ann = f": {_unparse(kwarg.annotation)}" if kwarg.annotation else ""
        default = f" = {_unparse(kwdefault)}" if kwdefault is not None else ""
        parts.append(f"{kwarg.arg}{ann}{default}")

    if args.kwarg:
        ann = f": {_unparse(args.kwarg.annotation)}" if args.kwarg.annotation else ""
        parts.append(f"**{args.kwarg.arg}{ann}")

    ret = f" -> {_unparse(fn.returns)}" if fn.returns else ""
    return f"({', '.join(parts)}){ret}"


def _extract_body_field_docs(body: list[ast.stmt]) -> dict[str, tuple[str, str, str]]:
    """Map field name -> (annotation, default, inline_docstring) from class body AST."""
    fields_map: dict[str, tuple[str, str, str]] = {}
    for idx, stmt in enumerate(body):
        name = ""
        ann = ""
        default = ""
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            name = stmt.target.id
            ann = _unparse(stmt.annotation)
            default = _unparse(stmt.value) if stmt.value is not None else "<required>"
        elif (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            name = stmt.targets[0].id
            default = _unparse(stmt.value)

        if not name or name.startswith("_"):
            continue

        doc = ""
        if idx + 1 < len(body):
            nxt = body[idx + 1]
            if (
                isinstance(nxt, ast.Expr)
                and isinstance(nxt.value, ast.Constant)
                and isinstance(nxt.value.value, str)
            ):
                doc = inspect.cleandoc(nxt.value.value)
        fields_map[name] = (ann, default or "<required>", doc)
    return fields_map


def _extract_all_exports(tree: ast.Module) -> list[str]:
    for stmt in tree.body:
        targets: list[ast.expr] = []
        value: ast.expr | None = None
        if isinstance(stmt, ast.Assign):
            targets = stmt.targets
            value = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            targets = [stmt.target]
            value = stmt.value
        for tgt in targets:
            if isinstance(tgt, ast.Name) and tgt.id == "__all__" and isinstance(value, (ast.List, ast.Tuple, ast.Set)):
                out: list[str] = []
                for elt in value.elts:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                        out.append(elt.value)
                return out
    return []


def _parse_class_ast(
    pkg_name: str,
    mod_name: str,
    file_path: str,
    cls_node: ast.ClassDef,
    exports_set: set[str],
    parent_qual: str = "",
) -> tuple[SymbolSpec, list[SymbolSpec]]:
    qualname = f"{parent_qual}.{cls_node.name}" if parent_qual else cls_node.name
    bases = [_unparse(b) for b in cls_node.bases]
    doc = ast.get_docstring(cls_node) or ""
    exported = (not parent_qual) and (cls_node.name in exports_set or not exports_set)

    methods: list[MethodSpec] = []
    init_sig = ""
    nested_configs: list[SymbolSpec] = []
    nested_extra: list[SymbolSpec] = []
    nested_config_fields: list[ConfigFieldSpec] = []

    for stmt in cls_node.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            sig = _format_ast_signature(stmt)
            if stmt.name == "__init__":
                init_sig = sig
            if stmt.name.startswith("_") and stmt.name not in {"__init__", "__call__"}:
                continue
            m_doc = ast.get_docstring(stmt) or ""
            methods.append(
                MethodSpec(
                    name=stmt.name,
                    signature=sig,
                    summary=_first_line(m_doc),
                    lineno=stmt.lineno,
                    decorators=[_unparse(d) for d in stmt.decorator_list],
                )
            )
        elif isinstance(stmt, ast.ClassDef) and not stmt.name.startswith("_"):
            nested_sym, deeper = _parse_class_ast(
                pkg_name,
                mod_name,
                file_path,
                stmt,
                exports_set,
                parent_qual=qualname,
            )
            if stmt.name == "Config":
                nested_configs.append(nested_sym)
                nested_config_fields = list(nested_sym.config_fields)
            else:
                nested_extra.append(nested_sym)
            nested_extra.extend(deeper)

    body_fields = _extract_body_field_docs(cls_node.body)
    is_config_cls = cls_node.name == "Config" or any(
        any(mb in b for mb in _MAKEABLE_BASES) for b in bases
    )
    own_fields: list[ConfigFieldSpec] = []
    if is_config_cls or nested_configs:
        target_fields_source = nested_config_fields if nested_configs else []
        if is_config_cls:
            for fname, (ann, default, fdoc) in body_fields.items():
                own_fields.append(
                    ConfigFieldSpec(
                        name=fname,
                        annotation=ann,
                        default=default,
                        required=(default == "<required>"),
                        inherited_from=qualname,
                        docstring=fdoc,
                    )
                )
        else:
            own_fields = target_fields_source

    kind: SymbolKind = "config" if is_config_cls else "class"
    spec = SymbolSpec(
        package=pkg_name,
        module=mod_name,
        name=cls_node.name,
        qualname=qualname,
        kind=kind,
        import_stmt=f"from {mod_name} import {qualname.split('.')[0]}",
        file_path=file_path,
        lineno=cls_node.lineno,
        end_lineno=cls_node.end_lineno or cls_node.lineno,
        signature=init_sig or "()",
        bases=bases,
        summary=_first_line(doc),
        docstring=doc,
        exported=exported,
        is_makeable=bool(nested_configs) or is_config_cls,
        config_fields=own_fields,
        methods=methods,
    )
    return spec, [*nested_configs, *nested_extra]


def _safe_repr_default(val: Any) -> str:
    try:
        if val is dataclasses.MISSING:
            return "<required>"
        txt = repr(val)
        return txt if len(txt) <= 140 else txt[:137] + "..."
    except Exception:
        return "<unrepresentable>"


def _enrich_symbol_runtime(
    sym: SymbolSpec,
    mod_obj: Any,
    ast_field_docs: dict[str, dict[str, str]],
) -> None:
    """Safely enrich a single AST-parsed symbol from the live imported module."""
    try:
        obj: Any = mod_obj
        for part in sym.qualname.split("."):
            obj = getattr(obj, part)
    except BaseException as exc:
        sym.runtime_note = f"AST-only (attribute resolution skipped: {type(exc).__name__})"
        return

    try:
        doc = inspect.getdoc(obj)
        if doc and not sym.docstring:
            sym.docstring = doc
            sym.summary = _first_line(doc)
    except BaseException:
        pass

    try:
        sig = str(inspect.signature(obj))
        if sig:
            sym.signature = sig
    except BaseException:
        pass

    cfg_cls = obj if sym.kind == "config" else getattr(obj, "Config", None)
    if cfg_cls is None:
        return

    try:
        if not dataclasses.is_dataclass(cfg_cls):
            return
        rt_fields = dataclasses.fields(cfg_cls)
        sym.is_makeable = True

        # Map each class in MRO -> field names it explicitly declares
        declaring_owner: dict[str, str] = {}
        try:
            for mro_cls in reversed(getattr(cfg_cls, "__mro__", ())):
                ann = mro_cls.__dict__.get("__annotations__", {})
                for fname in ann:
                    declaring_owner[fname] = f"{mro_cls.__module__}.{mro_cls.__qualname__}"
        except BaseException:
            pass

        existing_docs = {f.name: f.docstring for f in sym.config_fields if f.docstring}
        merged: list[ConfigFieldSpec] = []
        for f in rt_fields:
            if f.name.startswith("_"):
                continue
            has_default = f.default is not dataclasses.MISSING
            has_factory = f.default_factory is not dataclasses.MISSING
            if has_default:
                default_str = _safe_repr_default(f.default)
            elif has_factory:
                default_str = f"factory({getattr(f.default_factory, '__name__', repr(f.default_factory))})"
            else:
                default_str = "<required>"

            owner = declaring_owner.get(f.name, "")
            fdoc = existing_docs.get(f.name, "")
            if not fdoc and owner:
                fdoc = ast_field_docs.get(owner, {}).get(f.name, "")

            merged.append(
                ConfigFieldSpec(
                    name=f.name,
                    annotation=str(f.type),
                    default=default_str,
                    required=not (has_default or has_factory),
                    inherited_from=owner,
                    docstring=fdoc,
                )
            )
        if merged:
            sym.config_fields = merged
    except BaseException as exc:
        if not sym.runtime_note:
            sym.runtime_note = f"partial runtime enrichment ({type(exc).__name__})"


def _package_version(package_name: str) -> str:
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        try:
            mod = importlib.import_module(package_name)
            return str(getattr(mod, "__version__", ""))
        except Exception:
            return ""


def _extra_discovery_paths() -> list[str]:
    """Return additional search paths from cwd, src/, PYTHONPATH, or active envs."""
    roots: list[str] = []
    seen: set[str] = set()

    def _add(p: Path) -> None:
        s = str(p)
        if p.is_dir() and s not in seen:
            seen.add(s)
            roots.append(s)

    cwd = Path.cwd()
    _add(cwd)
    _add(cwd / "src")
    for raw in os.environ.get("PYTHONPATH", "").split(os.pathsep):
        if raw.strip():
            _add(Path(raw.strip()))
    for env_var in ("VIRTUAL_ENV", "CONDA_PREFIX"):
        env_val = os.environ.get(env_var, "").strip()
        if env_val:
            lib_dir = Path(env_val) / "lib"
            if lib_dir.is_dir():
                for sp in sorted(lib_dir.glob("python*/site-packages")):
                    _add(sp)
    for name in (".venv", "venv"):
        lib_dir = cwd / name / "lib"
        if lib_dir.is_dir():
            for sp in sorted(lib_dir.glob("python*/site-packages")):
                _add(sp)
    return roots


def _resolve_package_root(package_name: str, extra_roots: list[str] | tuple[str, ...] = ()) -> Path:
    spec = importlib.util.find_spec(package_name)
    if spec is None or spec.origin is None:
        extra_paths = list(extra_roots) + _extra_discovery_paths()
        if extra_paths:
            spec = importlib.machinery.PathFinder.find_spec(package_name, extra_paths)
    if spec is None or spec.origin is None:
        raise ImportError(
            f"Package {package_name!r} is not importable in the active Python runtime "
            f"or workspace search paths."
        )
    origin = Path(spec.origin).resolve()
    if origin.name == "__init__.py":
        return origin.parent
    return origin


class PackageAtlas:
    """Thread-safe, mtime-cached dynamic indexer & query engine for installed packages."""

    def __init__(
        self,
        default_packages: tuple[str, ...] | None = None,
        *,
        cache_root: Path | None = None,
        store_path: Path | None = None,
        scope: Sequence[str] | None = None,
    ) -> None:
        self._default_packages = (
            _discover_default_packages() if default_packages is None else default_packages
        )
        self._cache: dict[str, PackageIndex] = {}
        self._field_docs: dict[str, dict[str, str]] = {}
        self._enriched_symbols: set[str] = set()
        self._extra_roots: list[str] = []
        self.sources = SourceLibrary(cache_root=cache_root, store_path=store_path)
        env_scope = [s.strip() for s in os.environ.get("PKG_ATLAS_SCOPE", "").split(",") if s.strip()]
        self._scope: tuple[str, ...] = tuple(scope) if scope is not None else tuple(env_scope)
        self._lock = threading.RLock()

    @property
    def scope(self) -> tuple[str, ...]:
        return self._scope

    def set_scope(self, scope: Sequence[str]) -> None:
        self._scope = tuple(s.strip() for s in scope if s.strip())

    @property
    def memory(self) -> AgentMemoryStore:
        return self.sources.memory

    def start_watching(self, root: Path, *, label: str = "") -> str:
        return self.sources.start_watching(root, label=label)

    def _disk_cache_path(self, package_name: str, max_mtime: int) -> Path:
        base = Path.home() / ".cache" / "pkg-atlas"
        safe_pkg = package_name.replace("/", "_").replace(".", "_")
        return base / f"{safe_pkg}-{max_mtime}.json"

    def ensure_indexed(self, package_name: str, *, include_tests: bool = False) -> PackageIndex:
        root = _resolve_package_root(package_name, self._extra_roots)
        if root.is_file():
            py_files = [root]
        else:
            py_files = sorted(
                p for p in root.rglob("*.py")
                if "__pycache__" not in p.parts
                and (include_tests or (not p.name.endswith("_test.py") and not p.name.startswith("test_")))
            )
        max_mtime = max((p.stat().st_mtime_ns for p in py_files), default=0)
        with self._lock:
            cached = self._cache.get(package_name)
            if cached is not None and cached.max_mtime_ns == max_mtime:
                return cached
            cache_file = self._disk_cache_path(package_name, max_mtime)
            if cache_file.exists():
                try:
                    loaded = PackageIndex.model_validate_json(cache_file.read_text(encoding="utf-8"))
                    self._cache[package_name] = loaded
                    for sym in loaded.symbols.values():
                        if sym.kind == "config":
                            self._field_docs[f"{sym.module}.{sym.qualname}"] = {
                                cf.name: cf.docstring for cf in sym.config_fields if cf.docstring
                            }
                    return loaded
                except Exception:
                    pass
            built = self._build_index(package_name, root, py_files, max_mtime)
            self._cache[package_name] = built
            try:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(built.model_dump_json(), encoding="utf-8")
            except OSError:
                pass
            return built

    def _build_index(
        self,
        package_name: str,
        root: Path,
        py_files: list[Path],
        max_mtime: int,
    ) -> PackageIndex:
        started = time.monotonic()
        modules: dict[str, ModuleSpec] = {}
        symbols: dict[str, SymbolSpec] = {}
        short_index: dict[str, list[str]] = {}
        ast_field_docs: dict[str, dict[str, str]] = {}

        # First pass: pure AST parse of every module file (0 misses even on optional CUDA/Triton deps)
        parsed_trees: list[tuple[str, Path, ast.Module, list[str]]] = []
        for path in py_files:
            if root.is_file():
                mod_name = package_name
            else:
                rel = path.relative_to(root).with_suffix("")
                parts = list(rel.parts)
                if parts and parts[-1] == "__init__":
                    parts = parts[:-1]
                mod_name = ".".join([package_name, *parts]) if parts else package_name

            try:
                source_text = path.read_text(encoding="utf-8", errors="replace")
                tree = ast.parse(source_text, filename=str(path))
            except SyntaxError:
                continue

            exports = _extract_all_exports(tree)
            parsed_trees.append((mod_name, path, tree, exports))
            lines_count = source_text.count("\n") + (1 if source_text else 0)
            mod_doc = ast.get_docstring(tree) or ""
            is_base = mod_name.startswith(f"{package_name}.baselines") or ".baselines." in mod_name

            mod_sym_keys: list[str] = []
            cls_cnt = 0
            cfg_cnt = 0
            fn_cnt = 0
            const_cnt = 0
            exports_set = set(exports)

            for stmt in tree.body:
                if isinstance(stmt, ast.ClassDef) and not stmt.name.startswith("_"):
                    main_sym, nested = _parse_class_ast(
                        package_name, mod_name, str(path), stmt, exports_set
                    )
                    for item in [main_sym, *nested]:
                        full_key = f"{mod_name}.{item.qualname}"
                        symbols[full_key] = item
                        mod_sym_keys.append(full_key)
                        short_index.setdefault(item.name.lower(), []).append(full_key)
                        short_index.setdefault(item.qualname.lower(), []).append(full_key)
                        if item.kind == "config":
                            cfg_cnt += 1
                            ast_field_docs[f"{mod_name}.{item.qualname}"] = {
                                cf.name: cf.docstring for cf in item.config_fields if cf.docstring
                            }
                        else:
                            cls_cnt += 1
                elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and not stmt.name.startswith("_"):
                    fn_cnt += 1
                    fdoc = ast.get_docstring(stmt) or ""
                    full_key = f"{mod_name}.{stmt.name}"
                    exported = stmt.name in exports_set or not exports_set
                    sym = SymbolSpec(
                        package=package_name,
                        module=mod_name,
                        name=stmt.name,
                        qualname=stmt.name,
                        kind="function",
                        import_stmt=f"from {mod_name} import {stmt.name}",
                        file_path=str(path),
                        lineno=stmt.lineno,
                        end_lineno=stmt.end_lineno or stmt.lineno,
                        signature=_format_ast_signature(stmt),
                        summary=_first_line(fdoc),
                        docstring=fdoc,
                        exported=exported,
                    )
                    symbols[full_key] = sym
                    mod_sym_keys.append(full_key)
                    short_index.setdefault(stmt.name.lower(), []).append(full_key)
                elif isinstance(stmt, ast.TypeAlias) and not stmt.name.id.startswith("_"):
                    const_cnt += 1
                    full_key = f"{mod_name}.{stmt.name.id}"
                    sym = SymbolSpec(
                        package=package_name,
                        module=mod_name,
                        name=stmt.name.id,
                        qualname=stmt.name.id,
                        kind="constant",
                        import_stmt=f"from {mod_name} import {stmt.name.id}",
                        file_path=str(path),
                        lineno=stmt.lineno,
                        end_lineno=stmt.end_lineno or stmt.lineno,
                        signature=f"= {_unparse(stmt.value)[:120]}",
                        summary="TypeAlias",
                        exported=stmt.name.id in exports_set,
                    )
                    symbols[full_key] = sym
                    mod_sym_keys.append(full_key)
                    short_index.setdefault(stmt.name.id.lower(), []).append(full_key)

            modules[mod_name] = ModuleSpec(
                package=package_name,
                module=mod_name,
                file_path=str(path),
                summary=_first_line(mod_doc),
                docstring=mod_doc,
                is_baseline=is_base,
                all_exports=exports,
                line_count=lines_count,
                class_count=cls_cnt,
                function_count=fn_cnt,
                config_class_count=cfg_cnt,
                constant_count=const_cnt,
                symbol_keys=mod_sym_keys,
            )

        # Store AST field docstrings for lazy single-module runtime MRO enrichment on inspect()
        self._field_docs.update(ast_field_docs)

        core_mods = sum(1 for m in modules.values() if not m.is_baseline)
        base_mods = sum(1 for m in modules.values() if m.is_baseline)
        overview = PackageOverview(
            package=package_name,
            version=_package_version(package_name),
            root_path=str(root),
            total_modules=len(modules),
            core_modules=core_mods,
            baseline_modules=base_mods,
            total_classes=sum(1 for s in symbols.values() if s.kind == "class"),
            total_functions=sum(1 for s in symbols.values() if s.kind == "function"),
            config_classes=sum(1 for s in symbols.values() if s.kind == "config"),
            constants=sum(1 for s in symbols.values() if s.kind == "constant"),
            index_seconds=round(time.monotonic() - started, 3),
        )
        return PackageIndex(
            overview=overview,
            max_mtime_ns=max_mtime,
            modules=modules,
            symbols=symbols,
            short_name_index=short_index,
        )

    def _active_packages(self, extra_packages: str = "") -> tuple[list[PackageIndex], dict[str, str]]:
        names: list[str] = list(self._default_packages)
        for pkg in (p.strip() for p in extra_packages.split(",") if p.strip()):
            if pkg not in names:
                names.append(pkg)
        with self._lock:
            for cached_name in self._cache:
                if cached_name not in names:
                    names.append(cached_name)

        indexes: list[PackageIndex] = []
        errors: dict[str, str] = {}
        for name in names:
            try:
                indexes.append(self.ensure_indexed(name))
            except BaseException as exc:
                errors[name] = f"{type(exc).__name__}: {exc}"
        return indexes, errors

    def packages(self, extra_packages: str = "") -> PackagesResult:
        indexes, errors = self._active_packages(extra_packages)
        return PackagesResult(
            packages=[idx.overview for idx in indexes],
            errors=errors,
        )

    def list_modules(
        self,
        *,
        package: str = "",
        prefix: str = "",
        include_baselines: bool = False,
        offset: int = 0,
        limit: int = 80,
    ) -> ModulesResult:
        target_pkg = package.strip() or (self._default_packages[0] if self._default_packages else "")
        if not target_pkg:
            return ModulesResult(
                package="", prefix=prefix, include_baselines=include_baselines,
                total=0, offset=0, limit=limit, has_more=False, modules=[],
            )
        idx = self.ensure_indexed(target_pkg)
        norm_prefix = prefix.strip().lower()
        filtered: list[ModuleSpec] = []
        for mod_name in sorted(idx.modules):
            ms = idx.modules[mod_name]
            if not include_baselines and ms.is_baseline and "baselines" not in norm_prefix:
                continue
            if norm_prefix and norm_prefix not in mod_name.lower():
                continue
            filtered.append(ms)

        clamped_offset = max(0, offset)
        clamped_limit = max(1, min(limit, 250))
        page = filtered[clamped_offset : clamped_offset + clamped_limit]
        summaries = [
            ModuleSummary(
                module=m.module,
                summary=m.summary,
                is_baseline=m.is_baseline,
                class_count=m.class_count,
                function_count=m.function_count,
                config_class_count=m.config_class_count,
                exports_preview=(m.all_exports[:8] if m.all_exports else [
                    k.rsplit(".", 1)[-1] for k in m.symbol_keys[:8] if ".Config" not in k
                ]),
            )
            for m in page
        ]
        return ModulesResult(
            package=package,
            prefix=prefix,
            include_baselines=include_baselines,
            total=len(filtered),
            offset=clamped_offset,
            limit=clamped_limit,
            has_more=(clamped_offset + len(summaries)) < len(filtered),
            modules=summaries,
        )

    def search(
        self,
        *,
        query: str,
        package: str = "",
        kind: str = "",
        include_baselines: bool = False,
        limit: int = 25,
    ) -> SearchResult:
        q = query.strip()
        q_lower = q.lower()
        tokens = [t for t in q_lower.replace(".", " ").replace("_", " ").split() if t]
        pkg_names = [package.strip()] if package.strip() else []
        indexes, _ = self._active_packages(",".join(pkg_names))
        if package.strip():
            indexes = [idx for idx in indexes if idx.overview.package == package.strip()]

        want_baselines = include_baselines or ("baseline" in q_lower)
        kind_filter = kind.strip().lower()
        hits: list[SearchHit] = []

        for idx in indexes:
            # Module-level matches when kind is empty or 'module'
            if kind_filter in {"", "module"}:
                for ms in idx.modules.values():
                    if not want_baselines and ms.is_baseline:
                        continue
                    score, reason = _score_text(
                        q_lower, tokens,
                        primary=ms.module.lower(),
                        secondary=ms.summary.lower(),
                        body=ms.docstring.lower(),
                    )
                    if score > 0:
                        hits.append(
                            SearchHit(
                                score=score + 1.5,
                                kind="module",
                                package=ms.package,
                                module=ms.module,
                                qualname=ms.module,
                                signature=f"{ms.class_count} classes, {ms.function_count} funcs",
                                summary=ms.summary,
                                is_makeable=ms.config_class_count > 0,
                                exported=True,
                                match_reason=reason,
                            )
                        )

            for sym in idx.symbols.values():
                is_base = sym.module.startswith(f"{sym.package}.baselines")
                if not want_baselines and is_base:
                    continue
                if kind_filter == "config_field":
                    matched_fields = [cf.name for cf in sym.config_fields if q_lower in cf.name.lower()]
                    if matched_fields:
                        hits.append(
                            SearchHit(
                                score=8.0 + (2.0 if q_lower in matched_fields else 0.0),
                                kind=sym.kind,
                                package=sym.package,
                                module=sym.module,
                                qualname=sym.qualname,
                                signature=sym.signature,
                                summary=f"Fields: {', '.join(matched_fields[:5])} | {sym.summary}",
                                is_makeable=sym.is_makeable,
                                exported=sym.exported,
                                match_reason=f"config field: {matched_fields[0]}",
                            )
                        )
                    continue

                if kind_filter and sym.kind != kind_filter:
                    continue
                if sym.kind == "config" and f"{sym.module}.{sym.qualname.rsplit('.', 1)[0]}" in idx.symbols:
                    # Prefer parent class match unless user explicitly searched for '.Config'
                    if ".config" not in q_lower and kind_filter != "config":
                        continue

                field_names = " ".join(cf.name.lower() for cf in sym.config_fields)
                method_names = " ".join(m.name.lower() for m in sym.methods)
                score, reason = _score_text(
                    q_lower, tokens,
                    primary=sym.name.lower(),
                    secondary=f"{sym.qualname.lower()} {sym.module.lower()}",
                    body=f"{sym.docstring.lower()} {field_names} {method_names}",
                )
                if score > 0:
                    if sym.exported:
                        score += 1.0
                    if sym.is_makeable:
                        score += 0.5
                    hits.append(
                        SearchHit(
                            score=round(score, 2),
                            kind=sym.kind,
                            package=sym.package,
                            module=sym.module,
                            qualname=sym.qualname,
                            signature=sym.signature[:160],
                            summary=sym.summary,
                            is_makeable=sym.is_makeable,
                            exported=sym.exported,
                            match_reason=reason,
                        )
                    )

        hits.sort(key=lambda h: (-h.score, h.module, h.qualname))
        clamped_limit = max(1, min(limit, 100))
        return SearchResult(
            query=query,
            package_filter=package,
            kind_filter=kind,
            include_baselines=want_baselines,
            total_matches=len(hits),
            hits=hits[:clamped_limit],
        )

    def inspect(
        self,
        *,
        target: str,
        include_inherited_config: bool = True,
        include_methods: bool = True,
    ) -> InspectResult:
        t = target.strip()
        if not t:
            return InspectResult(target=target, resolved_as="not_found", note="Empty target.")

        pkg_hint = t.split(".", 1)[0] if "." in t else ""
        indexes, _ = self._active_packages(pkg_hint)

        # 1. Exact full symbol match (<module>.<QualName>)
        for idx in indexes:
            sym = idx.symbols.get(t)
            if sym is not None:
                return InspectResult(
                    target=target,
                    resolved_as="symbol",
                    symbol=self._trim_sym(sym, include_inherited_config, include_methods),
                )

        # 2. Exact module match (<pkg>.<submod>)
        for idx in indexes:
            ms = idx.modules.get(t)
            if ms is not None:
                mod_syms = [
                    self._trim_sym(idx.symbols[k], include_inherited_config=False, include_methods=False)
                    for k in ms.symbol_keys
                    if k in idx.symbols and idx.symbols[k].kind != "config"
                ]
                return InspectResult(
                    target=target,
                    resolved_as="module",
                    module_info=ms,
                    module_symbols=mod_syms,
                )

        # 3. Short symbol name match (e.g. "CompositeOptimizer" or "TransformerBlock.Config")
        t_low = t.lower()
        matches: list[SymbolSpec] = []
        for idx in indexes:
            for key in dict.fromkeys(idx.short_name_index.get(t_low, [])):
                if key in idx.symbols:
                    matches.append(idx.symbols[key])

        if len(matches) == 1:
            return InspectResult(
                target=target,
                resolved_as="symbol",
                symbol=self._trim_sym(matches[0], include_inherited_config, include_methods),
            )
        if len(matches) > 1:
            # Prefer exported non-baseline primary hit if unambiguous among top-level non-baselines
            core_exported = [
                m for m in matches
                if not m.module.startswith(f"{m.package}.baselines") and m.exported
            ]
            chosen = core_exported[0] if len(core_exported) == 1 else None
            cands = [
                SearchHit(
                    score=10.0,
                    kind=m.kind,
                    package=m.package,
                    module=m.module,
                    qualname=m.qualname,
                    signature=m.signature[:160],
                    summary=m.summary,
                    is_makeable=m.is_makeable,
                    exported=m.exported,
                    match_reason="exact short name",
                )
                for m in matches[:25]
            ]
            if chosen is not None:
                return InspectResult(
                    target=target,
                    resolved_as="symbol",
                    symbol=self._trim_sym(chosen, include_inherited_config, include_methods),
                    candidates=cands,
                    note="Multiple matches exist; selected the sole exported core symbol (others listed in candidates).",
                )
            return InspectResult(
                target=target,
                resolved_as="ambiguous",
                candidates=cands,
                note=f"Found {len(matches)} exact matches; pass the full dotted target like '{matches[0].module}.{matches[0].qualname}'.",
            )

        # 4. Fallback: top search candidates
        sr = self.search(query=t, include_baselines=True, limit=15)
        return InspectResult(
            target=target,
            resolved_as="not_found",
            candidates=sr.hits,
            note="No exact module or symbol match; closest candidates listed.",
        )

    def _enrich_on_demand(self, sym: SymbolSpec) -> None:
        key = f"{sym.module}.{sym.qualname}"
        if key in self._enriched_symbols:
            return
        self._enriched_symbols.add(key)
        if sym.module.endswith(".__main__") or ".scripts." in sym.module:
            return
        try:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                mod_obj = importlib.import_module(sym.module)
                _enrich_symbol_runtime(sym, mod_obj, self._field_docs)
        except BaseException as exc:
            if not sym.runtime_note:
                sym.runtime_note = f"AST-only (optional runtime import skipped: {type(exc).__name__})"

    def _trim_sym(
        self,
        sym: SymbolSpec,
        include_inherited_config: bool,
        include_methods: bool,
    ) -> SymbolSpec:
        if include_inherited_config:
            self._enrich_on_demand(sym)
        copy = sym.model_copy(deep=True)
        if not include_inherited_config:
            own_owner = f"{sym.module}.{sym.qualname}"
            copy.config_fields = [
                f for f in copy.config_fields
                if not f.inherited_from or f.inherited_from.startswith(own_owner)
            ]
        if not include_methods:
            copy.methods = []
        return copy

    def read_source(
        self,
        *,
        target: str,
        start_line: int = 1,
        line_count: int = 120,
    ) -> SourceResult:
        res = self.inspect(target=target, include_inherited_config=False, include_methods=False)
        file_path = ""
        resolved_target = target
        default_start = max(1, start_line)

        if res.resolved_as == "module" and res.module_info is not None:
            file_path = res.module_info.file_path
            resolved_target = res.module_info.module
        elif res.resolved_as == "symbol" and res.symbol is not None:
            file_path = res.symbol.file_path
            resolved_target = f"{res.symbol.module}.{res.symbol.qualname}"
            if start_line <= 1 and res.symbol.lineno > 0:
                default_start = res.symbol.lineno
        else:
            file_hit = self.sources.resolve_file_target(target)
            if file_hit is not None:
                file_path = str(file_hit)
                resolved_target = file_hit.name
            else:
                cand_msg = ""
                if res.candidates:
                    cand_msg = " Closest: " + ", ".join(f"{c.module}.{c.qualname}" for c in res.candidates[:5])
                return SourceResult(target=target, note=(res.note or "Target not found.") + cand_msg)

        p = Path(file_path)
        all_lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(all_lines)
        clamped_count = max(1, min(line_count, 300))
        start_idx = max(0, default_start - 1)
        end_idx = min(total, start_idx + clamped_count)
        numbered = "\n".join(
            f"{i + 1:4d}: {all_lines[i]}" for i in range(start_idx, end_idx)
        )
        return SourceResult(
            target=target,
            resolved_target=resolved_target,
            file_path=file_path,
            start_line=start_idx + 1,
            end_line=end_idx,
            total_lines=total,
            has_more=end_idx < total,
            source=numbered,
        )

    def index_sources(
        self,
        sources: str | Sequence[str],
        *,
        label: str = "",
        max_pages: int = 10,
        refresh: bool = False,
    ) -> IndexSourcesResult:
        """Concurrently ingest PyPI, npm, crates, GitHub, arXiv, PDF, web docs, archives, or local repos."""
        if isinstance(sources, str):
            specs = [s.strip() for s in sources.split(",") if s.strip()]
        else:
            specs = [s.strip() for item in sources for s in str(item).split(",") if s.strip()]
        res = self.sources.ingest_many(specs, label=label, max_pages=max_pages, refresh=refresh)
        with self._lock:
            for item in res.indexed:
                root = Path(item.root_path)
                for p in (root, root / "src"):
                    ps = str(p)
                    if p.is_dir() and ps not in self._extra_roots:
                        self._extra_roots.append(ps)
        for item in res.indexed:
            for pkg in item.python_packages:
                try:
                    self.ensure_indexed(pkg)
                except BaseException:
                    pass
        return res

    def _ensure_default_doc_sources(self) -> None:
        if not getattr(self, "_env_sources_loaded", False):
            self._env_sources_loaded = True
            env_sources = os.environ.get("PKG_ATLAS_SOURCES", "").strip()
            if env_sources:
                self.index_sources(env_sources)
        if self.sources._store.list_sources():
            self.sources.sync_local_sources()
            return
        cwd = Path.cwd().resolve()
        if any((cwd / name).exists() for name in ("README.md", "README.rst", "pyproject.toml", "docs")):
            self.sources.register_local_tree(cwd.name or "workspace", cwd)
        indexes, _ = self._active_packages()
        for idx in indexes:
            root = Path(idx.overview.root_path)
            if root.is_dir():
                self.sources.register_local_tree(idx.overview.package, root)

    def search_docs(
        self,
        query: str,
        *,
        source: str = "",
        mode: str = "hybrid",
        limit: int = 10,
        scope: Sequence[str] | None = None,
    ) -> DocsSearchResult:
        self._ensure_default_doc_sources()
        eff_scope = tuple(scope) if scope is not None else (self._scope or None)
        return self.sources.search_docs(
            query=query, source=source, mode=mode, limit=limit, scope=eff_scope,
        )

    def grep_lines(
        self,
        pattern: str,
        *,
        source: str = "",
        path_glob: str = "",
        context_lines: int = 2,
        case_sensitive: bool = False,
        limit: int = 40,
        scope: Sequence[str] | None = None,
    ) -> GrepResult:
        self._ensure_default_doc_sources()
        eff_scope = tuple(scope) if scope is not None else (self._scope or None)
        return self.sources.grep_lines(
            pattern=pattern,
            source=source,
            path_glob=path_glob,
            context_lines=context_lines,
            case_sensitive=case_sensitive,
            scope=eff_scope,
            limit=limit,
        )

    def find_callers(
        self,
        symbol: str,
        *,
        source: str = "",
        limit: int = 40,
        scope: Sequence[str] | None = None,
    ) -> CallersResult:
        self._ensure_default_doc_sources()
        eff_scope = tuple(scope) if scope is not None else (self._scope or None)
        return self.sources.find_callers(symbol, source=source, scope=eff_scope, limit=limit)

    def compute_impact(
        self,
        target: str,
        *,
        max_depth: int = 2,
        source: str = "",
        limit: int = 80,
        scope: Sequence[str] | None = None,
    ) -> ImpactResult:
        self._ensure_default_doc_sources()
        eff_scope = tuple(scope) if scope is not None else (self._scope or None)
        return self.sources.compute_impact(
            target, max_depth=max_depth, source=source, scope=eff_scope, limit=limit,
        )

    def build_repomap(
        self,
        *,
        focus: Sequence[str] = (),
        token_budget: int = 2000,
        source: str = "",
        scope: Sequence[str] | None = None,
    ) -> RepoMapResult:
        self._ensure_default_doc_sources()
        eff_scope = tuple(scope) if scope is not None else (self._scope or None)
        return self.sources.build_repomap(
            focus=focus, token_budget=token_budget, source=source, scope=eff_scope,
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
        return self.sources.git_context(
            target=target,
            repo_path=repo_path,
            limit=limit,
            include_diff=include_diff,
            blame_lines=blame_lines,
        )

    def oracle(
        self,
        question: str,
        *,
        sources: str = "",
        project: str = "",
        include_web: bool = False,
        synthesize: bool = False,
        max_hops: int = 3,
        limit: int = 12,
        scope: Sequence[str] | None = None,
    ) -> OracleResult:
        """Adaptive N-hop deep research across AST, Triple-Fusion Docs, HippoRAG-2, CodeGraph, Memory, and Web."""
        self._ensure_default_doc_sources()
        eff_scope = tuple(scope) if scope is not None else (self._scope or None)
        src_list = [s.strip() for s in sources.split(",") if s.strip()] if sources.strip() else []
        return run_oracle(
            self,
            question=question,
            sources=src_list,
            project=project,
            scope=eff_scope,
            include_web=include_web,
            synthesize=synthesize,
            max_hops=max_hops,
            limit=limit,
        )

    def search_registry(
        self,
        *,
        query: str,
        ecosystem: str = "all",
        limit: int = 10,
    ) -> RegistrySearchResult:
        """Search public package registries & GitHub without running remote code."""
        return self.sources.search_registry(query=query, ecosystem=ecosystem, limit=limit)

    def research(
        self,
        *,
        question: str,
        sources: str = "",
        limit: int = 8,
    ) -> ResearchResult:
        """Synthesize AST/MRO Python symbol hits with hybrid vector + FTS5 docs/code/PDF evidence."""
        ingested = []
        errors: dict[str, str] = {}
        if sources.strip():
            idx_res = self.index_sources(sources)
            ingested = idx_res.indexed
            errors = idx_res.errors
        sym_res = self.search(query=question, include_baselines=True, limit=limit)
        doc_res = self.search_docs(query=question, mode="hybrid", limit=limit)
        return ResearchResult(
            question=question,
            ingested=ingested,
            symbol_hits=sym_res.hits,
            doc_hits=doc_res.hits,
            errors=errors,
        )

    def explore(self, *, target: str = "", depth: int = 2) -> ExploreResult:
        if target.strip():
            # Allow exploring an indexed Python package by name directly
            with self._lock:
                idx = self._cache.get(target.strip())
            if idx is not None and Path(idx.overview.root_path).exists():
                return self.sources.explore(target=idx.overview.root_path, depth=depth)
        return self.sources.explore(target=target, depth=depth)


def _score_text(
    q_lower: str,
    tokens: list[str],
    *,
    primary: str,
    secondary: str,
    body: str,
) -> tuple[float, str]:
    if primary == q_lower:
        return 100.0, "exact name"
    if primary.endswith(f".{q_lower}"):
        return 90.0, "exact suffix"
    if primary.startswith(q_lower):
        return 75.0, "prefix"
    if q_lower in primary:
        return 60.0, "name substring"
    if q_lower in secondary:
        return 45.0, "qualname/module match"
    if len(tokens) > 1 and all(tok in f"{primary} {secondary}" for tok in tokens):
        return 40.0, "multi-token name/module match"
    if len(tokens) >= 1 and all(tok in f"{primary} {secondary} {body}" for tok in tokens):
        score = 20.0 + sum(3.0 for tok in tokens if tok in primary or tok in secondary)
        return score, "docstring/field/method match"
    return 0.0, ""


_ATLAS_SINGLETON: PackageAtlas | None = None
_SINGLETON_LOCK = threading.Lock()


def get_atlas() -> PackageAtlas:
    """Return process-wide cached ``PackageAtlas`` instance (honoring ``PKG_ATLAS_STORE`` & ``PKG_ATLAS_SCOPE``)."""
    global _ATLAS_SINGLETON
    with _SINGLETON_LOCK:
        if _ATLAS_SINGLETON is None:
            raw_store = os.environ.get("PKG_ATLAS_STORE", "").strip()
            store_path = Path(raw_store).expanduser().resolve() if raw_store else None
            _ATLAS_SINGLETON = PackageAtlas(store_path=store_path)
        return _ATLAS_SINGLETON
