"""Tests for the dynamic Pydantic package atlas and zero-$defs MCP server."""

from __future__ import annotations

import asyncio
import json
import sys

import pytest
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from pydantic import ValidationError

from lab.pkg_atlas.indexer import PackageAtlas
from lab.pkg_atlas.server import (
    _InspectArgs,
    _ModulesArgs,
    _SearchArgs,
    _SourceArgs,
    atlas_inspect,
    atlas_modules,
    atlas_packages,
    atlas_search,
    atlas_source,
    mcp,
)


def test_mcp_tool_schemas_are_flat_without_defs_or_refs() -> None:
    tools = asyncio.run(mcp.list_tools())
    names = {t.name for t in tools}
    assert names == {
        "atlas_packages",
        "atlas_modules",
        "atlas_search",
        "atlas_inspect",
        "atlas_source",
        "atlas_index",
        "atlas_docs",
        "atlas_explore",
        "atlas_registry",
        "atlas_research",
    }
    for tool in tools:
        schema_json = json.dumps(tool.input_schema)
        assert "$defs" not in schema_json, tool.name
        assert "$ref" not in schema_json, tool.name
        assert "additionalProperties" not in schema_json, tool.name


def test_pydantic_argument_validation() -> None:
    with pytest.raises(ValidationError):
        _ModulesArgs(limit=0)
    with pytest.raises(ValidationError):
        _ModulesArgs(offset=-1)
    with pytest.raises(ValidationError):
        _SearchArgs(query="")
    with pytest.raises(ValidationError):
        _InspectArgs(target="")
    with pytest.raises(ValidationError):
        _SourceArgs(target="x", start_line=0)


def test_dynamic_index_covers_all_priml_and_configgle(tmp_path, monkeypatch) -> None:
    # Force a clean cold cache inside tmp_path so we test both cold AST & warm disk reload.
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)

    cold = PackageAtlas()
    pkgs = cold.packages()
    by_name = {ov.package: ov for ov in pkgs.packages}
    assert set(by_name) >= {"priml", "configgle", "trackinizer", "wesearch", "sagent"}
    assert by_name["priml"].core_modules >= 200
    assert by_name["priml"].baseline_modules >= 400
    assert by_name["priml"].total_classes >= 1500
    assert by_name["priml"].total_functions >= 2000
    assert by_name["configgle"].total_modules >= 15

    # Warm disk cache reload on a brand-new atlas instance
    warm = PackageAtlas()
    warm_pkgs = warm.packages()
    assert {ov.package: ov.total_modules for ov in warm_pkgs.packages} == {
        ov.package: ov.total_modules for ov in pkgs.packages
    }

    # Optional dependency failure (fla) still preserves full AST index
    gdn = warm.inspect(target="priml.model.attention.gated_delta_net")
    assert gdn.resolved_as == "module"
    assert any(s.qualname == "GatedDeltaNet" for s in gdn.module_symbols)

    # Inherited MRO .Config fields are resolved on demand for TrainStep subclass
    step_res = warm.inspect(target="priml.baselines.cifar10.train_step.Cifar10TrainStep")
    assert step_res.resolved_as == "symbol" and step_res.symbol is not None
    field_names = {f.name for f in step_res.symbol.config_fields}
    assert {"model", "optimizer", "lr_schedule", "warmup_fraction", "label_smoothing"} <= field_names

    # Dynamic arbitrary package works with zero hardcoding
    extra = warm.packages(extra_packages="mcp")
    assert any(ov.package == "mcp" for ov in extra.packages)
    assert extra.errors == {}

    # Scratch workspace packages under cwd/src (with zero .venv) are indexed dynamically
    ws = tmp_path / "scratch_project"
    pkg_dir = ws / "src" / "custom_bio_sim"
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "__init__.py").write_text('"""Custom domain solver."""\nclass AssaySolver:\n    pass\n', encoding="utf-8")
    monkeypatch.chdir(ws)
    local_res = warm.inspect(target="custom_bio_sim.AssaySolver")
    assert local_res.resolved_as == "symbol" and local_res.symbol is not None
    assert local_res.symbol.qualname == "AssaySolver"

    # Standalone PKG_ATLAS_PACKAGES override works without hardcoded defaults
    monkeypatch.setenv("PKG_ATLAS_PACKAGES", "mcp")
    standalone = PackageAtlas()
    standalone_pkgs = standalone.packages()
    assert [p.package for p in standalone_pkgs.packages] == ["mcp"]


def test_mcp_tool_handlers_end_to_end() -> None:
    assert "priml" in atlas_packages()
    assert "priml.optimizers" in atlas_modules(package="priml", prefix="optimizers", limit=50)
    assert "CrossEntropyTokens" in atlas_search(query="CrossEntropyTokens")
    inspected_json = atlas_inspect(target="priml.optimizers.composite.CompositeOptimizer", response_format="json")
    payload = json.loads(inspected_json)
    assert payload["resolved_as"] == "symbol"
    assert payload["symbol"]["qualname"] == "CompositeOptimizer"
    src = atlas_source(target="priml.optimizers.composite", start_line=1, line_count=20)
    assert "CompositeOptimizer" in src


def test_mcp_stdio_protocol_roundtrip() -> None:
    async def _run() -> None:
        params = StdioServerParameters(command=sys.executable, args=["-m", "lab.pkg_atlas"])
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                init_res = await session.initialize()
                assert init_res.server_info.name == "pkg-atlas"
                listed = await session.list_tools()
                assert len(listed.tools) == 10
                call_res = await session.call_tool("atlas_inspect", {"target": "configgle.Fig"})
                text = "\n".join(c.text for c in call_res.content if getattr(c, "text", None))
                assert "Fig" in text

    asyncio.run(_run())


def test_universal_source_indexing_docs_bm25_grep_pdf_and_explore(tmp_path) -> None:
    import io
    import zipfile
    import pypdfium2
    from lab.pkg_atlas.sources import _safe_extract_zip, extract_pdf_to_markdown

    repo = tmp_path / "sim_repo"
    (repo / "docs").mkdir(parents=True)
    (repo / "README.md").write_text(
        "# BioSim\n\n## Solver Usage\nRun `biosim-cli --dt 0.01` for stiff ODE integration.\n",
        encoding="utf-8",
    )
    (repo / "docs" / "guide.md").write_text(
        "# Numerical Tolerance\nUse `atol=1e-8` for Jacobian stability.\n",
        encoding="utf-8",
    )
    (repo / "pyproject.toml").write_text(
        '[project]\nname = "biosim"\n[project.scripts]\nbiosim-cli = "biosim.cli:main"\n',
        encoding="utf-8",
    )
    (repo / "biosim").mkdir()
    (repo / "biosim" / "__init__.py").write_text("def step_ode(dt: float) -> float:\n    return dt\n", encoding="utf-8")

    # Build a valid PDF cleanly via pypdfium2? Minimal raw PDF with Helvetica text is 100% deterministic
    minimal_pdf = (
        b"%PDF-1.4\n1 0 obj<< /Type /Catalog /Pages 2 0 R >>endobj\n"
        b"2 0 obj<< /Type /Pages /Kids [3 0 R] /Count 1 >>endobj\n"
        b"3 0 obj<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>endobj\n"
        b"4 0 obj<< /Length 49 >>stream\nBT /F1 12 Tf 72 720 Td (Spectral bound Chebyshev P2) Tj ET\nendstream\nendobj\n"
        b"5 0 obj<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>endobj\n"
        b"xref\n0 6\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \n0000000115 00000 n \n0000000241 00000 n \n0000000340 00000 n \n"
        b"trailer<< /Size 6 /Root 1 0 R >>\nstartxref\n408\n%%EOF\n"
    )
    assert pypdfium2.PdfDocument(minimal_pdf) is not None
    pdf_path = tmp_path / "spectral_note.pdf"
    pdf_path.write_bytes(minimal_pdf)
    assert "Spectral bound Chebyshev" in extract_pdf_to_markdown(minimal_pdf)

    atlas = PackageAtlas(default_packages=(), cache_root=tmp_path / "cache", store_path=tmp_path / "fts.sqlite")
    res = atlas.index_sources(f"{repo}, {pdf_path}")
    assert not res.errors
    assert len(res.indexed) == 2

    # BM25 docs search across repo & PDF chunks + regex grep
    bm25_hits = atlas.search_docs(query="stiff ODE integration biosim-cli")
    assert bm25_hits.hits and bm25_hits.hits[0].rel_path == "README.md"

    pdf_hits = atlas.search_docs(query="Spectral bound Chebyshev", source="spectral_note")
    assert pdf_hits.hits and "Page 1" in pdf_hits.hits[0].snippet

    grep_hits = atlas.search_docs(query=r"atol=1e-8", mode="grep")
    assert grep_hits.total_matches == 1

    # Non-.py doc reading via atlas.read_source
    doc_src = atlas.read_source(target="sim_repo:README.md", start_line=1, line_count=20)
    assert "biosim-cli" in doc_src.source

    # Explorer tree + CLI entrypoints
    exp = atlas.explore(target="sim_repo", depth=2)
    assert exp.cli_scripts == {"biosim-cli": "biosim.cli:main"}
    assert "README.md" in exp.doc_files

    # Safe zip unpacking rejects path traversal
    evil = io.BytesIO()
    with zipfile.ZipFile(evil, "w") as zf:
        zf.writestr("../../outside.txt", "pwned")
    with pytest.raises(ValueError, match="Unsafe zip entry"):
        _safe_extract_zip(evil.getvalue(), tmp_path / "unpack")


def test_context_engine_fts5_persistence_multilang_crawler_registry_and_research(tmp_path, monkeypatch) -> None:
    import httpx2

    cache_dir = tmp_path / "cache"
    store_db = tmp_path / "fts_store.sqlite"

    repo = tmp_path / "polyglot_repo"
    (repo / "kernels").mkdir(parents=True)
    (repo / "rtl").mkdir(parents=True)
    (repo / "data").mkdir(parents=True)

    rs_file = repo / "src_lib.rs"
    rs_file.write_text(
        "pub struct RingAttention {\n    pub block_size: usize,\n}\n"
        "pub fn fused_rmsnorm(x: f32) -> f32 { x }\n",
        encoding="utf-8",
    )
    cu_file = repo / "kernels" / "cheb_ortho.cu"
    cu_file.write_text(
        "__global__ void cheb_poly_kernel(float* x, int n) {\n    // 2-step Chebyshev kernel\n}\n",
        encoding="utf-8",
    )
    sv_file = repo / "rtl" / "systolic_mac.sv"
    sv_file.write_text(
        "module systolic_mac #(parameter WIDTH=16) (input logic clk);\nendmodule\n",
        encoding="utf-8",
    )
    csv_file = repo / "data" / "sweep.csv"
    csv_file.write_text(
        "step,val_loss,throughput_toks\n100,2.31,184000\n500,2.14,191000\n",
        encoding="utf-8",
    )
    (repo / "sim_solver.zig").write_text(
        "pub fn rk4_integrate(dt: f64) f64 { return dt; }\n",
        encoding="utf-8",
    )
    (repo / "proof.lean").write_text(
        "theorem contraction_bound : True := by trivial\n",
        encoding="utf-8",
    )
    (repo / "weights.bin").write_bytes(b"\x00\x01binaryweights\xff")

    # 1. Index into persistent SQLite FTS5 store on instance A
    atlas_a = PackageAtlas(default_packages=("configgle",), cache_root=cache_dir, store_path=store_db)
    idx_res = atlas_a.index_sources(str(repo), label="polyglot")
    assert not idx_res.errors
    assert idx_res.indexed[0].file_count == 6  # .bin skipped dynamically via null-byte check

    # Universal & specialized multi-language symbol extraction in explore()
    exp = atlas_a.explore(target="polyglot", depth=2)
    sym_joined = "\n".join(exp.non_py_symbols)
    assert "RingAttention" in sym_joined
    assert "fused_rmsnorm" in sym_joined
    assert "cheb_poly_kernel" in sym_joined
    assert "systolic_mac" in sym_joined
    assert "rk4_integrate" in sym_joined
    assert "contraction_bound" in sym_joined

    # Tabular CSV schema + sample rows searchable
    csv_hits = atlas_a.search_docs(query="throughput_toks 191000")
    assert csv_hits.hits and csv_hits.hits[0].rel_path.endswith("sweep.csv")

    # 2. Brand-new instance B loads persisted FTS5 index immediately from disk
    atlas_b = PackageAtlas(default_packages=("configgle",), cache_root=cache_dir, store_path=store_db)
    persisted_hits = atlas_b.search_docs(query="cheb_poly_kernel")
    assert persisted_hits.hits and "kernels/cheb_ortho.cu" in persisted_hits.hits[0].rel_path

    # 3. Incremental file sync detects disk modifications automatically without re-calling index_sources
    cu_file.write_text(
        "__global__ void cheb_poly_kernel_v2(float* x, int n) {\n    // fused bf16 contraction\n}\n",
        encoding="utf-8",
    )
    updated_hits = atlas_b.search_docs(query="cheb_poly_kernel_v2 fused bf16")
    assert updated_hits.hits and "cheb_poly_kernel_v2" in updated_hits.hits[0].snippet

    # 4. Cross-source research unites Python AST/MRO symbols + FTS5 non-Python code/docs
    research_res = atlas_b.research(question="Fig", limit=5)
    assert any(h.qualname == "Fig" for h in research_res.symbol_hits)
    from lab.pkg_atlas.server import _format_research
    assert "configgle.fig.Fig" in _format_research(research_res)

    # 5. Multi-page web crawler (sitemap + same-prefix links) & multi-ecosystem registry search (mocked HTTP)
    class _FakeResp:
        def __init__(self, status_code: int, *, text: str = "", json_data=None, content_type: str = "text/html") -> None:
            self.status_code = status_code
            self.text = text
            self._json = json_data
            self.headers = {"content-type": content_type}

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def json(self):
            return self._json

    class _FakeClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            pass

        def get(self, url: str, params=None, headers=None):
            if url.endswith("/sitemap.xml"):
                return _FakeResp(
                    200,
                    text="<urlset><url><loc>https://docs.example.org/guide/intro</loc></url>"
                    "<url><loc>https://docs.example.org/guide/api</loc></url>"
                    "<url><loc>https://docs.example.org/blog/ignore</loc></url></urlset>",
                    content_type="application/xml",
                )
            if "registry.npmjs.org" in url:
                return _FakeResp(200, json_data={
                    "objects": [{"package": {"name": "zod", "version": "3.24.0", "description": "Schema validation", "links": {"npm": "https://npmjs.com/package/zod"}}, "score": {"final": 0.9}}]
                })
            if "crates.io/api/v1/crates" in url:
                return _FakeResp(200, json_data={
                    "crates": [{"id": "burn", "max_stable_version": "0.16.0", "description": "Rust deep learning"}]
                })
            if "pypi.org/pypi/" in url:
                return _FakeResp(200, json_data={
                    "info": {"name": "zod-py", "version": "0.1.0", "summary": "Py test", "project_url": "https://pypi.org/project/zod-py/"}
                })
            if "api.github.com/search/repositories" in url:
                return _FakeResp(200, json_data={
                    "items": [{"full_name": "tracel-ai/burn", "description": "Tensor lib", "html_url": "https://github.com/tracel-ai/burn", "stargazers_count": 9000}]
                })
            return _FakeResp(404)

    class _FakeFetchResult:
        def __init__(self, url: str, text: str) -> None:
            self.url = url
            self.text = text

    monkeypatch.setattr(httpx2, "Client", _FakeClient)
    import wesearch.web
    monkeypatch.setattr(
        wesearch.web,
        "fetch_web",
        lambda u: _FakeFetchResult(u, f"Documentation body for {u} with spectral norm details."),
    )

    crawl_res = atlas_b.index_sources("https://docs.example.org/guide/", label="exdocs", max_pages=4)
    assert not crawl_res.errors
    assert crawl_res.indexed[0].file_count == 3  # seed + intro + api (blog ignored)
    assert atlas_b.search_docs(query="docs.example.org/guide/api", source="exdocs").hits

    reg = atlas_b.search_registry(query="zod", ecosystem="all", limit=10)
    assert {h.ecosystem for h in reg.hits} >= {"pypi", "npm", "crates", "github"}
    assert any(h.index_spec == "crates:burn" for h in reg.hits)

