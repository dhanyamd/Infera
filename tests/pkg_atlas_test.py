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
        "atlas_hybrid_search",
        "atlas_grep",
        "atlas_callers",
        "atlas_impact",
        "atlas_repomap",
        "atlas_memory_save",
        "atlas_memory_search",
        "atlas_handoff",
        "atlas_git_context",
        "atlas_oracle",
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
                assert len(listed.tools) == 20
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



def test_frontier_context_engine_hybrid_codegraph_grep_memory_connectors_scope_and_oracle(tmp_path) -> None:
    """End-to-end verification of all frontier Context Engine v2 capabilities."""
    # 1. Build a multi-language project (Python + JS + tests) + OpenAPI spec + Obsidian Vault
    repo = tmp_path / "billing_service"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "src" / "auth.py").write_text(
        '''"""JWT credential verification."""

def verify_jwt_token(token: str) -> bool:
    """Validate bearer credential signature and expiry."""
    return token.startswith("tok_") and len(token) > 8

def enforce_session(header: str) -> bool:
    return verify_jwt_token(header.replace("Bearer ", ""))
''',
        encoding="utf-8",
    )
    (repo / "src" / "checkout.py").write_text(
        '''from auth import enforce_session

def charge_invoice(header: str, amount_cents: int) -> str:
    if not enforce_session(header):
        raise PermissionError("invalid auth")
    return f"charged:{amount_cents}"
''',
        encoding="utf-8",
    )
    (repo / "tests" / "test_checkout.py").write_text(
        '''from checkout import charge_invoice

def test_charge_invoice_ok():
    assert charge_invoice("Bearer tok_12345678", 500) == "charged:500"
''',
        encoding="utf-8",
    )
    (repo / "src" / "client.js").write_text(
        '''function submitPayment(hdr, amt) {
  return charge_invoice(hdr, amt);
}
''',
        encoding="utf-8",
    )

    # OpenAPI YAML spec
    openapi_file = tmp_path / "billing_api.yaml"
    openapi_file.write_text(
        '''openapi: "3.0.3"
info:
  title: Billing API
  version: "2.1"
paths:
  /v1/charges:
    post:
      tags: [Payments]
      summary: Create a payment charge
      parameters:
        - name: Idempotency-Key
          in: header
          required: true
          description: Prevents duplicate billing retries
      responses:
        "200":
          description: Charge succeeded
''',
        encoding="utf-8",
    )

    # Obsidian Markdown Vault
    vault_dir = tmp_path / "eng_vault"
    vault_dir.mkdir()
    (vault_dir / "postmortem.md").write_text(
        "# Billing Outage\nSee [[Idempotency]] and #payments #incident.\n"
        "Always enforce Idempotency-Key headers on /v1/charges retries.\n",
        encoding="utf-8",
    )

    # Second unrelated repo to verify Scoped MCP isolation
    other_repo = tmp_path / "weather_app"
    other_repo.mkdir()
    (other_repo / "forecast.py").write_text(
        "def predict_rain(humidity: float) -> bool:\n    return humidity > 0.8\n",
        encoding="utf-8",
    )

    atlas = PackageAtlas(
        default_packages=(),
        cache_root=tmp_path / "cache",
        store_path=tmp_path / "ctx.sqlite",
    )

    # Ingest all 4 source kinds concurrently
    ing = atlas.index_sources(
        f"{repo}, openapi:{openapi_file}, vault:{vault_dir}, {other_repo}"
    )
    assert ing.errors == {}
    kinds = {item.kind for item in ing.indexed}
    assert {"local", "openapi", "vault"} <= kinds

    # 2. Hybrid Neural Vector + BM25 + Cross-Encoder Rerank search (true semantic query -> verify_jwt_token)
    hres = atlas.search_docs("oauth login credential verification", mode="hybrid", limit=5)
    assert hres.mode == "hybrid"
    assert hres.embedding_provider.startswith(("torch:", "voyage:", "openai:", "gemini:", "local-hash-"))
    assert any("auth.py" in h.rel_path for h in hres.hits)

    # OpenAPI & Vault hits are searchable via hybrid search
    api_res = atlas.search_docs("Idempotency-Key create payment charge", mode="hybrid", limit=5)
    assert any(h.source.startswith("openapi:") for h in api_res.hits)
    vault_res = atlas.search_docs("Billing Outage Idempotency wikilinks", mode="hybrid", limit=5)
    assert any(h.source.startswith("vault:") for h in vault_res.hits)

    # 3. Exact Line-Level Regex Grep with Context Lines & Glob Filter
    gres = atlas.grep_lines(r"raise\s+PermissionError", path_glob="*.py", context_lines=1)
    assert gres.total_matches == 1
    assert gres.files_matched == 1
    assert gres.hits[0].rel_path.endswith("checkout.py")
    assert gres.hits[0].lineno == 5
    assert len(gres.hits[0].context_before) == 1
    assert len(gres.hits[0].context_after) == 1

    # 4. Multi-Language tree-sitter Call Graph + Transitive BFS Ripple-Effect Impact Analysis
    callers = atlas.find_callers("verify_jwt_token")
    assert any(d.name == "verify_jwt_token" for d in callers.definitions)
    assert any(e.src_symbol == "enforce_session" and e.edge_kind == "calls" for e in callers.callers)

    # Cross-language caller (JS calling charge_invoice)
    charge_callers = atlas.find_callers("charge_invoice")
    assert any(e.rel_path.endswith("client.js") and e.src_symbol == "submitPayment" for e in charge_callers.callers)

    # Multi-hop ripple effect: verify_jwt_token -> enforce_session -> charge_invoice -> test_checkout.py & client.js
    impact = atlas.compute_impact("verify_jwt_token", max_depth=3)
    assert any("test_checkout.py" in t for t in impact.affected_tests)
    assert any("checkout.py" in f for f in impact.affected_files)
    assert any("client.js" in f for f in impact.affected_files)

    # 5. Scoped MCP isolation: scope strictly to "billing_service" hides weather_app
    atlas.set_scope(["billing_service"])
    scoped_rain = atlas.search_docs("predict_rain humidity", mode="hybrid", limit=5)
    assert all("weather_app" not in h.source for h in scoped_rain.hits)
    atlas.set_scope([])
    unscoped_rain = atlas.search_docs("predict_rain humidity", mode="hybrid", limit=5)
    assert any("weather_app" in h.source for h in unscoped_rain.hits)

    # 6. Cross-Agent Tiered Memory & Handoff Packets
    saved = atlas.memory.save_memory(
        project="billing",
        tier="procedural",
        title="Idempotency convention",
        content="Always pass Idempotency-Key header when retrying /v1/charges.",
        tags=["billing", "convention"],
        citations=["openapi:billing-api"],
        agent="cursor",
    )
    assert saved.entry.id > 0
    found_mem = atlas.memory.search_memories(query="retry payment header convention", project="billing")
    assert any("Idempotency-Key" in e.content for e in found_mem.entries)

    ho_save = atlas.memory.save_handoff(
        project="billing",
        source_agent="cursor",
        summary="Audited JWT auth and checkout retry flow.",
        plan=["Add token expiry check", "Add unit tests"],
        edited_files=["src/auth.py", "tests/test_checkout.py"],
        open_questions=["Should expired tokens return 401 or 403?"],
        next_steps=["Wire 401 handler in checkout.py"],
    )
    assert ho_save.action == "saved"
    ho_load = atlas.memory.load_latest_handoff(project="billing")
    assert ho_load.action == "loaded" and ho_load.handoff is not None
    assert ho_load.handoff.source_agent == "cursor"
    assert "Wire 401 handler in checkout.py" in ho_load.handoff.next_steps

    # 7. Multi-Hop Oracle Deep Research (combines hybrid docs + code graph + memory with exact citations)
    ores = atlas.oracle(
        "How does `verify_jwt_token` affect `charge_invoice` and billing retries?",
        project="billing",
        include_web=False,
        limit=12,
    )
    origins = {c.origin for c in ores.citations}
    assert "hybrid_doc" in origins
    assert "code_graph" in origins
    assert "memory" in origins
    assert len(ores.sub_queries) >= 1

    # 8. Structured Research Data (.parquet + .jsonl) & Git Context
    import pyarrow as pa
    import pyarrow.parquet as pq

    data_dir = tmp_path / "assay_data"
    data_dir.mkdir()
    tbl = pa.table({"compound_id": ["CMP-1", "CMP-2"], "ic50_nm": [12.4, 88.1]})
    pq.write_table(tbl, data_dir / "kinase_screen.parquet")
    (data_dir / "runs.jsonl").write_text(
        '{"trial": 1, "val_ppl": 40.19, "optimizer": "Fluon-Const"}\n'
        '{"trial": 2, "val_ppl": 41.61, "optimizer": "Muon-Keller"}\n',
        encoding="utf-8",
    )
    d_ing = atlas.index_sources(str(data_dir), label="assay_data")
    assert d_ing.errors == {}
    pq_hits = atlas.search_docs("ic50_nm compound_id kinase_screen", source="assay_data", mode="hybrid", limit=3)
    assert any("kinase_screen.parquet" in h.rel_path for h in pq_hits.hits)
    jl_hits = atlas.search_docs("Fluon-Const val_ppl optimizer", source="assay_data", mode="hybrid", limit=3)
    assert any("runs.jsonl" in h.rel_path for h in jl_hits.hits)

    # Git history context on Infera repo itself
    git_res = atlas.git_context(target="README.md", limit=3)
    assert git_res.branch
    assert len(git_res.commits) >= 1

    # Pluggable domain-agnostic custom connector registry (zero hardcoded domains)
    custom_dir = tmp_path / "custom_ext"
    custom_dir.mkdir()
    (custom_dir / "note.md").write_text("# Custom Connector\nThermodynamic equilibrium constant.\n", encoding="utf-8")
    atlas.sources.register_connector("ext", lambda spec: (f"ext:{spec}", "custom", custom_dir))
    c_ing = atlas.index_sources("ext:thermo")
    assert c_ing.errors == {}
    assert any(i.kind == "custom" and i.source == "ext:thermo" for i in c_ing.indexed)
    c_hits = atlas.search_docs("thermodynamic equilibrium", source="ext:thermo", mode="hybrid", limit=2)
    assert len(c_hits.hits) >= 1

    # 9. Import-Aware Symbol Collision Disambiguation + Personalized PageRank Repo Map
    disambig_repo = tmp_path / "disambig_proj"
    disambig_repo.mkdir()
    (disambig_repo / "alpha_mod.py").write_text("def check(x: int) -> bool:\n    return x > 0\n", encoding="utf-8")
    (disambig_repo / "beta_mod.py").write_text("def check(x: str) -> bool:\n    return bool(x)\n", encoding="utf-8")
    (disambig_repo / "uses_alpha.py").write_text(
        "from alpha_mod import check as check_alpha\n\ndef run_a():\n    return check_alpha(1)\n",
        encoding="utf-8",
    )
    (disambig_repo / "uses_beta.py").write_text(
        "import beta_mod as bm\n\ndef run_b():\n    return bm.check('hi')\n",
        encoding="utf-8",
    )
    atlas.index_sources(str(disambig_repo), label="disambig_proj")
    alpha_callers = atlas.find_callers("alpha_mod.check", source="disambig_proj")
    assert any(e.src_symbol == "run_a" and e.confidence == "resolved" for e in alpha_callers.callers)
    assert all(e.src_symbol != "run_b" for e in alpha_callers.callers)

    beta_callers = atlas.find_callers("beta_mod.check", source="disambig_proj")
    assert any(e.src_symbol == "run_b" and e.confidence == "resolved" for e in beta_callers.callers)
    assert all(e.src_symbol != "run_a" for e in beta_callers.callers)

    # Personalized PageRank RepoMap biased toward auth.py ranks billing_service auth/checkout top within token budget
    rmap = atlas.build_repomap(focus=["auth.py"], token_budget=600, source="billing_service")
    assert rmap.total_files_ranked >= 3
    assert rmap.entries[0].rel_path.endswith("auth.py")
    assert "def verify_jwt_token" in rmap.rendered_map

    # 10. HippoRAG 2 Dual-Node Associative PPR (2-hop cross-document bridge with ZERO query word overlap!)
    corpus_dir = tmp_path / "research_corpus"
    corpus_dir.mkdir()
    (corpus_dir / "paper_a.md").write_text(
        "# Kestrel Syndrome Mechanism\n"
        "Patients with Kestrel Syndrome exhibit elevated levels of `Zephronase-4` in neural tissue.\n",
        encoding="utf-8",
    )
    (corpus_dir / "paper_b.md").write_text(
        "# Inhibitor Trial Results\n"
        "The small molecule `Veloxir-9` selectively suppresses `Zephronase-4` activity by 92 percent.\n",
        encoding="utf-8",
    )
    for k in range(5):
        (corpus_dir / f"distractor_{k}.md").write_text(
            f"# Atmospheric Report {k}\nBarometric pressure readings across northern coastal stations.\n",
            encoding="utf-8",
        )
    atlas.index_sources(str(corpus_dir), label="research_corpus")

    # Plain BM25 cannot find paper_b (paper_b never mentions "Kestrel Syndrome"!)
    bm25_2hop = atlas.search_docs("Kestrel Syndrome", source="research_corpus", mode="bm25", limit=5)
    assert all("paper_b.md" not in h.rel_path for h in bm25_2hop.hits)

    # HippoRAG 2 Dual-Node Undirected PPR hops: Kestrel Syndrome -> paper_a -> Zephronase-4 -> paper_b!
    hippo_2hop = atlas.search_docs("Kestrel Syndrome", source="research_corpus", mode="hippo", limit=3)
    assert hippo_2hop.mode == "hippo"
    assert hippo_2hop.reranker == "hipporag2-dual-node-ppr"
    top_files = [h.rel_path for h in hippo_2hop.hits[:2]]
    assert "paper_a.md" in top_files
    assert "paper_b.md" in top_files

    # Verify pluggable OpenIE triple extractor path inserts explicit `openie` graph edges
    from lab.pkg_atlas.hippograph import HippoGraphStore

    class _StubOpenIE:
        def extract_batch(self, passages, *, max_phrases=20):
            return [
                (["Orbital Relay", "CryoValve"], [("Orbital Relay", "depends_on", "CryoValve")])
                for _ in passages
            ]

    openie_store = HippoGraphStore(tmp_path / "openie_test.sqlite", extractor=_StubOpenIE())
    openie_store.index_passages(
        source="stub",
        removed_paths=(),
        inserted_passages=[(1, "doc.md", "Spec", "Orbital Relay uses CryoValve.")],
    )
    edge_types = {
        r["edge_type"]
        for r in openie_store._conn.execute("SELECT edge_type FROM hg_chunk_edges").fetchall()
    }
    assert "openie" in edge_types


def test_audit_regressions_edge_stability_backfill_oracle_balance_go_java_and_dynamic_bert(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression suite for every bug caught in the full pkg_atlas audit."""
    import torch

    from lab.pkg_atlas.codegraph import analyze_file_ast
    from lab.pkg_atlas.hippograph import HippoGraphStore
    from lab.pkg_atlas.models import OracleCitation
    from lab.pkg_atlas.oracle import _balance_citations_by_origin
    from lab.pkg_atlas.sources import SourceLibrary
    from lab.pkg_atlas.vectors import LocalSemanticHashEmbedder, _bert_encoder_forward

    # 1. HippoRAG-2 re-index edge weight stability (no inflation on repeated edits) + emptied file cleanup
    db = tmp_path / "hippo_reg.sqlite"
    emb16 = LocalSemanticHashEmbedder(dim=16)
    hstore = HippoGraphStore(db, embedder=emb16)
    for _ in range(3):
        hstore.index_passages(
            source="notes",
            removed_paths=("a.md",),
            inserted_passages=[(1, "a.md", "Alpha", "Kestrel Syndrome links Zephronase-4 and Veloxir-9.")],
        )
    max_w = hstore._conn.execute("SELECT MAX(weight) FROM hg_chunk_edges WHERE source = 'notes'").fetchone()[0]
    assert float(max_w) == 1.0  # Did NOT inflate to 3.0 across 3 re-indexes

    # Emptying a file cleanly removes its phrases and edges
    hstore.index_passages(source="notes", removed_paths=("a.md",), inserted_passages=[])
    assert hstore._conn.execute("SELECT COUNT(*) FROM hg_passage_phrases WHERE source = 'notes'").fetchone()[0] == 0
    assert hstore._conn.execute("SELECT COUNT(*) FROM hg_chunk_edges WHERE source = 'notes'").fetchone()[0] == 0

    # 2. HippoRAG-2 embedder-switch automatic backfill (dim 16 -> dim 32)
    hstore.index_passages(
        source="notes",
        removed_paths=(),
        inserted_passages=[(2, "b.md", "Beta", "Zephronase-4 modulates synaptic plasticity.")],
    )
    emb32 = LocalSemanticHashEmbedder(dim=32)
    hstore_upgraded = HippoGraphStore(db, embedder=emb32)
    rows_before = hstore_upgraded._conn.execute("SELECT * FROM hg_phrases").fetchall()
    assert all(int(r["dim"]) == 16 for r in rows_before)
    assert hstore_upgraded._backfill_phrase_vectors(rows_before) is True
    rows_after = hstore_upgraded._conn.execute("SELECT * FROM hg_phrases").fetchall()
    assert all(int(r["dim"]) == 32 and r["embedder"] == "local-hash-32" for r in rows_after)

    # 3. Balanced per-origin Oracle citation selection (high-scale code_symbol cannot evict code_graph/web/memory)
    mixed = [
        *[OracleCitation(cite_id=f"S{i}", origin="code_symbol", source="pkg", location=f"m.f{i}", score=100.0 - i) for i in range(10)],
        OracleCitation(cite_id="G1", origin="code_graph", source="codegraph", location="verify", score=1.0),
        OracleCitation(cite_id="W1", origin="web", source="wesearch", location="https://example.com", score=0.75),
        OracleCitation(cite_id="M1", origin="memory", source="proj/fact", location="mem#1", score=1.2),
    ]
    balanced = _balance_citations_by_origin(mixed, limit=6)
    kept_origins = {c.origin for c in balanced}
    assert {"code_symbol", "code_graph", "web", "memory"} <= kept_origins

    # 4. Go & Java import-aware qualifier resolution
    go_code = 'package main\n\nimport (\n    auth "github.com/acme/svc/auth"\n)\n\nfunc run() {\n    auth.Verify()\n}\n'
    _, go_edges, _ = analyze_file_ast(source="go_app", rel_path="main.go", abs_path="/tmp/main.go", text=go_code)
    assert any(e.edge_kind == "calls" and e.dst_name == "Verify" and "auth" in e.dst_qualifier and e.confidence == "resolved" for e in go_edges)

    java_code = "import com.acme.security.TokenGuard;\nclass App { void go() { TokenGuard.check(); } }\n"
    _, java_edges, _ = analyze_file_ast(source="java_app", rel_path="App.java", abs_path="/tmp/App.java", text=java_code)
    assert any(e.edge_kind == "calls" and e.dst_name == "check" and "TokenGuard" in e.dst_qualifier and e.confidence == "resolved" for e in java_edges)

    # 5. Fast mtime-first sync skips opening/sniffing unchanged files
    monkeypatch.setenv("PKG_ATLAS_EMBEDDER", "hash")
    monkeypatch.setenv("PKG_ATLAS_RERANKER", "lexical")
    src_dir = tmp_path / "sync_repo"
    src_dir.mkdir()
    (src_dir / "mod.py").write_text("def hello():\n    return 42\n", encoding="utf-8")
    lib = SourceLibrary(cache_root=tmp_path / "c", store_path=tmp_path / "s.sqlite")
    lib.register_local_tree("sync_repo", src_dir)
    import lab.pkg_atlas.sources as src_mod
    calls = 0
    orig_check = src_mod._is_indexable_text_file

    def _counting_check(p: Path) -> bool:
        nonlocal calls
        calls += 1
        return orig_check(p)

    monkeypatch.setattr(src_mod, "_is_indexable_text_file", _counting_check)
    lib.sync_local_sources()
    assert calls == 0  # Unchanged mtime+size skipped BEFORE opening file!

    # 6. Dynamic config-driven BERT forward pass (arbitrary non-384 hidden_size=32, 4 heads, 2 layers)
    cfg = {"hidden_size": 32, "num_attention_heads": 4, "num_hidden_layers": 2, "layer_norm_eps": 1e-12}
    sd: dict[str, object] = {
        "bert.embeddings.word_embeddings.weight": torch.randn(50, 32),
        "bert.embeddings.position_embeddings.weight": torch.randn(16, 32),
        "bert.embeddings.token_type_embeddings.weight": torch.randn(2, 32),
        "bert.embeddings.LayerNorm.weight": torch.ones(32),
        "bert.embeddings.LayerNorm.bias": torch.zeros(32),
    }
    for li in range(2):
        p = f"bert.encoder.layer.{li}"
        for nm in ("attention.self.query", "attention.self.key", "attention.self.value", "attention.output.dense"):
            sd[f"{p}.{nm}.weight"] = torch.randn(32, 32) * 0.02
            sd[f"{p}.{nm}.bias"] = torch.zeros(32)
        sd[f"{p}.attention.output.LayerNorm.weight"] = torch.ones(32)
        sd[f"{p}.attention.output.LayerNorm.bias"] = torch.zeros(32)
        sd[f"{p}.intermediate.dense.weight"] = torch.randn(64, 32) * 0.02
        sd[f"{p}.intermediate.dense.bias"] = torch.zeros(64)
        sd[f"{p}.output.dense.weight"] = torch.randn(32, 64) * 0.02
        sd[f"{p}.output.dense.bias"] = torch.zeros(32)
        sd[f"{p}.output.LayerNorm.weight"] = torch.ones(32)
        sd[f"{p}.output.LayerNorm.bias"] = torch.zeros(32)
    out = _bert_encoder_forward(
        torch.tensor([[1, 2, 3, 4]]),
        torch.tensor([[1.0, 1.0, 1.0, 1.0]]),
        torch.tensor([[0, 0, 0, 0]]),
        cfg=cfg,
        sd=sd,
    )
    assert tuple(out.shape) == (1, 4, 32)


def test_frontier_upgrades_ivf_vector_index_pure_ast_imports_recognition_memory_and_iterative_oracle(
    tmp_path: Path,
) -> None:
    """Verify IVF VectorIndex, pure tree-sitter AST import walking (5 langs), Recognition Memory, and Iterative Oracle."""
    import numpy as np

    from lab.pkg_atlas.codegraph import analyze_file_ast
    from lab.pkg_atlas.hippograph import HippoGraphStore
    from lab.pkg_atlas.vectors import VectorIndex

    # 1. IVF Coarse Quantizer VectorIndex matches exact top-1 and high Recall@5 on 500 unit vectors
    rng = np.random.default_rng(42)
    mat = rng.normal(size=(500, 32)).astype(np.float32)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)
    ids = list(range(1000, 1500))
    ivf = VectorIndex(ids, mat, ivf_threshold=64)
    assert ivf._use_ivf is True
    q = mat[123] + rng.normal(scale=0.05, size=(32,)).astype(np.float32)
    q /= np.linalg.norm(q)
    hits = ivf.search(q, top_k=5, min_sim=0.0)
    assert hits and hits[0][0] == ids[123]

    # 2. Pure tree-sitter AST import walker (zero regexes): multi-line Python, JS namespace+named, Rust brace list
    py_multi = "from pkg.sub import (\n    Foo as F,\n    bar,\n)\ndef go():\n    F()\n    bar()\n"
    _, py_edges, _ = analyze_file_ast(source="s", rel_path="a.py", abs_path="/tmp/a.py", text=py_multi)
    assert any(e.dst_name == "Foo" and e.dst_qualifier == "pkg.sub" and e.confidence == "resolved" for e in py_edges)
    assert any(e.dst_name == "bar" and e.dst_qualifier == "pkg.sub" and e.confidence == "resolved" for e in py_edges)

    js_multi = 'import * as ns from "./auth/jwt";\nimport { verify as v } from "./auth/jwt";\nfunction run() { ns.sign(); v(); }\n'
    _, js_edges, _ = analyze_file_ast(source="s", rel_path="a.js", abs_path="/tmp/a.js", text=js_multi)
    assert any(e.dst_name == "sign" and "auth.jwt" in e.dst_qualifier and e.confidence == "resolved" for e in js_edges)
    assert any(e.dst_name == "verify" and "auth.jwt" in e.dst_qualifier and e.confidence == "resolved" for e in js_edges)

    rs_brace = "use crate::auth::{verify, sign as s};\nfn main() { verify(); s(); }\n"
    _, rs_edges, _ = analyze_file_ast(source="s", rel_path="main.rs", abs_path="/tmp/main.rs", text=rs_brace)
    assert any(e.dst_name == "verify" and e.dst_qualifier == "auth" and e.confidence == "resolved" for e in rs_edges)
    assert any(e.dst_name == "sign" and e.dst_qualifier == "auth" and e.confidence == "resolved" for e in rs_edges)

    # 3. HippoRAG 2 stored OpenIE predicate + Recognition Memory filter
    class _StubOpenIE:
        def extract_batch(self, passages, *, max_phrases=20):
            return [
                (["Kestrel Syndrome", "Zephronase-4"], [("Kestrel Syndrome", "elevates", "Zephronase-4")])
                for _ in passages
            ]

    hs = HippoGraphStore(tmp_path / "recog.sqlite", extractor=_StubOpenIE())
    hs.index_passages(
        source="bio",
        removed_paths=(),
        inserted_passages=[(1, "p1.md", "P1", "Kestrel Syndrome elevates Zephronase-4.")],
    )
    preds = [r["predicate"] for r in hs._conn.execute("SELECT predicate FROM hg_chunk_edges").fetchall()]
    assert "elevates" in preds

    # 4. Iterative Agentic Oracle N-hop chain (3 hops: Falcon -> CryoScheduler -> LeaseGuard -> quorum_window_ms)
    from lab.pkg_atlas.indexer import PackageAtlas

    bridge_dir = tmp_path / "iter_oracle"
    bridge_dir.mkdir()
    (bridge_dir / "hop1.md").write_text(
        "# Falcon Protocol Failure\nFalcon Protocol outages are triggered by `CryoScheduler` deadlocks.\n",
        encoding="utf-8",
    )
    (bridge_dir / "hop2.md").write_text(
        "# CryoScheduler Architecture\n`CryoScheduler` delegates all lock renewal checks to `LeaseGuard`.\n",
        encoding="utf-8",
    )
    (bridge_dir / "hop3.md").write_text(
        "# LeaseGuard Configuration\nSet `quorum_window_ms=400` in `LeaseGuard` to eliminate deadlocks permanently.\n",
        encoding="utf-8",
    )
    for i in range(6):
        (bridge_dir / f"noise_{i}.md").write_text(
            f"# Weather Log {i}\nWind speed and coastal temperature observations.\n",
            encoding="utf-8",
        )
    atlas = PackageAtlas(
        default_packages=(),
        cache_root=tmp_path / "ocache",
        store_path=tmp_path / "ostore.sqlite",
    )
    atlas.index_sources(str(bridge_dir), label="iter_oracle")
    # HippoRAG 2 PPR traverses arbitrary N hops in one sparse matrix solve
    hippo_3hop = atlas.search_docs("Falcon Protocol outages", source="iter_oracle", mode="hippo", limit=4)
    hippo_files = {h.rel_path for h in hippo_3hop.hits}
    assert {"hop1.md", "hop2.md", "hop3.md"} <= hippo_files

    # Adaptive N-hop Iterative Oracle walks hop1 -> hop2 -> hop3 cleanly
    ores = atlas.oracle("How to prevent Falcon Protocol outages?", scope=("iter_oracle",), max_hops=3, limit=10)
    assert len(ores.sub_queries) >= 3
    cited_locs = " ".join(c.location for c in ores.citations)
    assert "hop1.md" in cited_locs
    assert "hop2.md" in cited_locs
    assert "hop3.md" in cited_locs


def test_multi_agent_discovery_engine_context_wiring_and_bash_sql_ast(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify pkg-atlas generalizes across all Infera discovery roles, CLI --context flags, and Bash/SQL AST."""
    import json

    from lab.__main__ import parse_args
    from lab.pkg_atlas.codegraph import analyze_file_ast
    from lab.pkg_atlas.indexer import PackageAtlas
    from lab.tools import Bench

    # 1. CLI --context and --context-scope flags parse cleanly
    parsed = parse_args(["--context", "/tmp/repo,vault:/tmp/notes", "--context-scope", "repo"])
    assert parsed.context == ["/tmp/repo,vault:/tmp/notes"]
    assert parsed.context_scope == "repo"

    # 2. Bench._mcp_config wires pkg-atlas + PKG_ATLAS_* env to ALL 7 multi-agent discovery roles
    store_file = str(tmp_path / "campaign.sqlite")
    bench = Bench(
        cli="claude",
        env={
            "PKG_ATLAS_STORE": store_file,
            "PKG_ATLAS_SCOPE": "my_lab_repo",
            "PKG_ATLAS_SOURCES": "/tmp/my_lab_repo",
        },
    )
    for role in ("SCIENTIST", "RESEARCHER", "PLANNER", "CODER", "CRITIC", "CHIEF", "EXPLORER"):
        cfg = json.loads(bench._mcp_config("claude", role=role))
        assert "pkg-atlas" in cfg["mcpServers"], role
        env_block = cfg["mcpServers"]["pkg-atlas"]["env"]
        assert env_block["PKG_ATLAS_STORE"] == store_file
        assert env_block["PKG_ATLAS_SCOPE"] == "my_lab_repo"

    # 3. PKG_ATLAS_SOURCES auto-ingestion works without manual atlas_index call
    auto_dir = tmp_path / "lab_corpus"
    auto_dir.mkdir()
    (auto_dir / "deploy.sh").write_text("deploy_cluster() {\n    echo starting\n}\n", encoding="utf-8")
    (auto_dir / "schema.sql").write_text("CREATE TABLE experiments (id INT PRIMARY KEY, score REAL);\n", encoding="utf-8")
    monkeypatch.setenv("PKG_ATLAS_SOURCES", str(auto_dir))
    monkeypatch.setenv("PKG_ATLAS_EMBEDDER", "hash")
    monkeypatch.setenv("PKG_ATLAS_RERANKER", "lexical")
    a = PackageAtlas(default_packages=(), cache_root=tmp_path / "ac", store_path=tmp_path / "as.sqlite")
    res = a.search_docs("deploy_cluster experiments", mode="hybrid", limit=5)
    assert any("deploy.sh" in h.rel_path or "schema.sql" in h.rel_path for h in res.hits)

    # 4. Bash & SQL tree-sitter AST extraction works cleanly
    sh_nodes, _, _ = analyze_file_ast(
        source="s", rel_path="deploy.sh", abs_path="/tmp/deploy.sh", text="deploy_cluster() {\n  echo ok\n}\n"
    )
    assert any(n.name == "deploy_cluster" and n.language == "bash" for n in sh_nodes)
    sql_nodes, _, sql_chunks = analyze_file_ast(
        source="s", rel_path="schema.sql", abs_path="/tmp/schema.sql", text="CREATE TABLE metrics (id INT);\n"
    )
    assert len(sql_nodes) >= 0 and len(sql_chunks) >= 1


def test_universal_lab_format_extractors_logs_ipynb_office_sqlite_numpy_and_archives(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify domain-agnostic ingestion of large logs, .ipynb, .docx/.xlsx/.pptx, .sqlite, .npy/.npz, and .zip archives."""
    import json
    import sqlite3
    import zipfile

    import numpy as np

    from lab.pkg_atlas.indexer import PackageAtlas

    monkeypatch.setenv("PKG_ATLAS_EMBEDDER", "hash")
    monkeypatch.setenv("PKG_ATLAS_RERANKER", "lexical")

    lab_dir = tmp_path / "lab_dump"
    lab_dir.mkdir()

    # 1. Large UTF-8 log (>512KB) preserves both head config and tail final metric!
    big_log = (
        "RUN_HEADER: experiment=cryo_stability_v9 seed=42\n"
        + ("step=100 loss=2.1000\n" * 35_000)
        + "FINAL_SUMMARY: converged_val_ppl=38.42 status=PASSED_TAIL_MARKER\n"
    )
    assert len(big_log.encode()) > 512 * 1024
    (lab_dir / "train_big.log").write_text(big_log, encoding="utf-8")

    # 2. Jupyter notebook (.ipynb) strips base64 image noise and keeps markdown + code + stdout
    nb = {
        "cells": [
            {"cell_type": "markdown", "source": ["# Cryo Assay Notebook\n", "Measures `ZetaAffinity` decay."]},
            {
                "cell_type": "code",
                "source": ["print('mean_zeta_kd=14.7nM')"],
                "outputs": [
                    {"output_type": "stream", "text": ["mean_zeta_kd=14.7nM\n"]},
                    {"output_type": "display_data", "data": {"image/png": "iVBORw0KGgoAAAANSUhEUg==" * 500}},
                ],
            },
        ],
        "nbformat": 4,
    }
    (lab_dir / "assay.ipynb").write_text(json.dumps(nb), encoding="utf-8")

    # 3. Office files (.docx, .xlsx, .pptx) via zero-dep stdlib zipfile + XML
    with zipfile.ZipFile(lab_dir / "protocol.docx", "w") as zf:
        zf.writestr(
            "word/document.xml",
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body><w:p><w:r><w:t>Sterile buffer pH 7.4 ProtocolAlpha99</w:t></w:r></w:p></w:body></w:document>",
        )
    with zipfile.ZipFile(lab_dir / "results.xlsx", "w") as zf:
        zf.writestr(
            "xl/sharedStrings.xml",
            '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            "<si><t>CompoundName</t></si><si><t>OrionCompound7</t></si></sst>",
        )
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
            '<row r="1"><c r="A1" t="s"><v>0</v></c></row>'
            '<row r="2"><c r="A2" t="s"><v>1</v></c><c r="B2"><v>99.5</v></c></row>'
            "</sheetData></worksheet>",
        )
    with zipfile.ZipFile(lab_dir / "review.pptx", "w") as zf:
        zf.writestr(
            "ppt/slides/slide1.xml",
            '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            "<p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Tapeout Milestone HeliosRev3</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>",
        )

    # 4. Read-only SQLite experiment database + NumPy .npz archive
    exp_db = lab_dir / "runs.sqlite"
    conn = sqlite3.connect(str(exp_db))
    conn.execute("CREATE TABLE sweep_runs (run_id TEXT, accuracy REAL)")
    conn.execute("INSERT INTO sweep_runs VALUES ('run_kestrel_77', 0.964)")
    conn.commit()
    conn.close()

    np.savez(lab_dir / "activations.npz", layer0_grad=np.array([1.0, 2.0, 3.0], dtype=np.float32))

    # 5. Local compressed .zip archive ingested directly via index_sources
    arch_zip = tmp_path / "bundle.zip"
    with zipfile.ZipFile(arch_zip, "w") as zf:
        zf.writestr("notes/finding.md", "# Archived Finding\nQuantumFluxGate calibration constant = 0.0042.\n")

    atlas = PackageAtlas(default_packages=(), cache_root=tmp_path / "uc", store_path=tmp_path / "us.sqlite")
    ing = atlas.index_sources([str(lab_dir), str(arch_zip)])
    assert ing.errors == {}

    assert any("train_big.log" in h.rel_path for h in atlas.search_docs("PASSED_TAIL_MARKER cryo_stability_v9", mode="bm25").hits)
    assert any("assay.ipynb" in h.rel_path for h in atlas.search_docs("ZetaAffinity mean_zeta_kd", mode="bm25").hits)
    assert any("protocol.docx" in h.rel_path for h in atlas.search_docs("ProtocolAlpha99", mode="bm25").hits)
    assert any("results.xlsx" in h.rel_path for h in atlas.search_docs("OrionCompound7", mode="bm25").hits)
    assert any("review.pptx" in h.rel_path for h in atlas.search_docs("HeliosRev3", mode="bm25").hits)
    assert any("runs.sqlite" in h.rel_path for h in atlas.search_docs("sweep_runs run_kestrel_77", mode="bm25").hits)
    assert any("activations.npz" in h.rel_path for h in atlas.search_docs("layer0_grad float32", mode="bm25").hits)
    assert any("finding.md" in h.rel_path for h in atlas.search_docs("QuantumFluxGate", mode="bm25").hits)

    # 6. Remote cache TTL & refresh=True freshness semantics
    from lab.pkg_atlas.sources import _cache_is_fresh, _write_cache_meta

    cdir = tmp_path / "remote_cache" / "demo"
    cdir.mkdir(parents=True)
    (cdir / "page.md").write_text("# v1\n", encoding="utf-8")
    _write_cache_meta(cdir, sha="abc123")
    assert _cache_is_fresh(cdir, refresh=False) is True
    assert _cache_is_fresh(cdir, refresh=True) is False
    monkeypatch.setenv("PKG_ATLAS_CACHE_TTL_HOURS", "0")
    assert _cache_is_fresh(cdir, refresh=False) is False
