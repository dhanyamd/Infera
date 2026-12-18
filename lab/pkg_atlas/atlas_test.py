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
    assert set(by_name) >= {"priml", "configgle"}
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
                assert len(listed.tools) == 5
                call_res = await session.call_tool("atlas_inspect", {"target": "configgle.Fig"})
                text = "\n".join(c.text for c in call_res.content if getattr(c, "text", None))
                assert "Fig" in text

    asyncio.run(_run())
