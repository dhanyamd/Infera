"""Tests for SagentAdapter, CODER sagent routing, and wesearch MCP wiring."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from lab import __main__ as lab_main
from lab import tools
from lab.support.sagent_adapter import SagentAdapter, cwd_slug
from trackinizer.sagent.journal.jsonl import record_line
from trackinizer.sagent.journal.types import AssistantMessage, ToolCall, UserMessage


def test_sagent_adapter_paths_and_subagents(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    work = tmp_path / "repo"
    work.mkdir()
    monkeypatch.chdir(work)

    adapter = SagentAdapter()
    proj = tmp_path / "xdg" / "rekursiv-ai" / "sagent" / "projects"
    assert list(adapter.session_dirs()) == [proj]
    assert adapter.session_scope() == proj / cwd_slug(work)

    sess_dir = adapter.session_scope() / "abc123"
    sess_file = sess_dir / "session.jsonl"
    sess_dir.mkdir(parents=True)
    sess_file.write_text("")
    child_file = sess_dir / "child-uuid" / "session.jsonl"
    child_file.parent.mkdir()
    child_file.write_text("")

    assert adapter.matches_session_file(sess_file)
    assert not adapter.matches_session_file(sess_dir / "session.legacy.jsonl")
    assert adapter.session_id_from_path(sess_file) == "abc123"
    assert adapter.subagent(sess_file) is None
    sub = adapter.subagent(child_file)
    assert sub is not None
    assert (sub.child, sub.parent) == ("child-uuid", "abc123")

    assert adapter.resumed_session(("--continue",)) == ""
    assert adapter.resumed_session(("--resume", "deadbeef")) == "deadbeef"
    assert adapter.resumed_session(("--resume=cafe",)) == "cafe"
    assert adapter.resumed_session(("--session", str(sess_file))) is None

    reader = adapter.reader()
    lines = [
        record_line(UserMessage(content="hi")).decode().rstrip("\n"),
        record_line(ToolCall(call_id="c1", name="PaperSearch", arguments={"q": "muon"})).decode().rstrip("\n"),
        record_line(AssistantMessage(content="done")).decode().rstrip("\n"),
    ]
    records = []
    for line in lines:
        records.extend(reader.feed(line))
    records.extend(reader.close())
    assert [type(r).__name__ for r in records] == ["UserMessage", "ToolCall", "AssistantMessage"]


def test_bench_routes_coder_to_sagent_and_attaches_wesearch_mcp(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    calls: list[tuple[list[str], str]] = []

    def fake_run(argv, **kw):
        calls.append((list(argv), kw.get("input", "")))
        if "--session" in argv:
            sess_path = Path(argv[argv.index("--session") + 1])
            sess_path.parent.mkdir(parents=True, exist_ok=True)
            sess_path.write_text(
                record_line(ToolCall(call_id="1", name="PaperSearch", arguments={"query": "x"})).decode()
                + record_line(AssistantMessage(content='{"ok": true}')).decode()
            )
            return SimpleNamespace(stdout=json.dumps({"content": '{"ok": true}'}), stderr="", returncode=0)
        return SimpleNamespace(
            stdout=json.dumps({"result": "research ok", "session_id": "", "num_turns": 1}),
            stderr="",
            returncode=0,
        )

    monkeypatch.setattr(tools.subprocess, "run", fake_run)
    bench = tools.Bench(
        cli="claude", model="opus", coder_cli="sagent", wesearch=True, autonomy=tools.SANDBOXED,
    )

    r_sess = bench.ask("RESEARCHER", "check priors", str(tmp_path), charter="R")
    c_sess = bench.ask("CODER", "build model", str(tmp_path), charter="C", schema='{"type":"object"}')
    d_sess = bench.ask("CODER:draft", "draft py", str(tmp_path), tools="none")

    assert len(calls) == 3
    r_argv, _ = calls[0]
    c_argv, _ = calls[1]
    d_argv, _ = calls[2]

    assert Path(r_argv[0]).name == "claude"
    assert "--mcp-config" in r_argv
    mcp_payload = json.loads(r_argv[r_argv.index("--mcp-config") + 1])
    assert mcp_payload["mcpServers"]["wesearch"] == {
        "command": sys.executable,
        "args": ["-m", "wesearch.mcp.server"],
    }
    assert mcp_payload["mcpServers"]["pkg-atlas"] == {
        "command": sys.executable,
        "args": ["-m", "lab.pkg_atlas"],
    }
    assert bench._child_env(cli="claude")["CLAUDE_CODE_PROMPT_CACHE_TTL"] == "1h"
    assert r_sess.answer == "research ok"

    assert Path(c_argv[0]).name == "sagent"
    assert c_argv[c_argv.index("--model") + 1] == "anthropic-cli/opus-4.6"
    assert "--mcp-config" in c_argv
    coder_mcp = json.loads(c_argv[c_argv.index("--mcp-config") + 1])
    assert set(coder_mcp["mcpServers"]) == {"pkg-atlas"}
    assert "<required_json_schema>" in c_argv[c_argv.index("--append-system-prompt") + 1]
    assert c_sess.cli == "sagent"
    assert c_sess.structured == {"ok": True}
    assert c_sess.turns == 1
    assert c_sess.looked_outward == 1
    assert c_sess.transcript is not None

    assert Path(d_argv[0]).name == "sagent"
    assert d_argv[d_argv.index("--tools") + 1] == "none"
    assert "--mcp-config" not in d_argv
    assert d_sess.cli == "sagent"


def test_short_rate_limit_retries_cleanly(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    sleeps: list[float] = []
    monkeypatch.setattr(tools.time, "sleep", lambda s: sleeps.append(s))
    calls = 0

    def fake_run(argv, **kw):
        nonlocal calls
        calls += 1
        if calls == 1:
            return SimpleNamespace(
                stdout="",
                stderr='{"error": "Rate limited. Resets Thu Dec 17 17:18:59 (57s)."}',
                returncode=1,
            )
        return SimpleNamespace(stdout=json.dumps({"content": "recovered"}), stderr="", returncode=0)

    monkeypatch.setattr(tools.subprocess, "run", fake_run)
    bench = tools.Bench(cli="sagent", model="google/gemini-hydrogen-4.0", autonomy=tools.SANDBOXED)
    sess = bench.ask("PLANNER", "design", str(tmp_path))
    assert calls == 2
    assert sleeps == [62]
    assert not sess.exhausted
    assert sess.answer == "recovered"


def test_parse_args_coder_cli_and_wesearch_flags() -> None:
    args = lab_main.parse_args([
        "--cli", "claude",
        "--model", "opus",
        "--coder-cli", "sagent",
        "--coder-model", "anthropic-cli/sonnet",
        "--no-wesearch",
    ])
    assert args.cli == "claude"
    assert args.coder_cli == "sagent"
    assert args.coder_model == "anthropic-cli/sonnet"
    assert args.wesearch is False

    default_args = lab_main.parse_args([])
    assert default_args.wesearch is True
    assert default_args.coder_cli == "sagent"

    same_args = lab_main.parse_args(["--coder-cli", "same"])
    assert same_args.coder_cli == "same"

    # Default --cli claude + default CODER sagent routes cleanly via anthropic-cli when no API key is set
    bench_default = tools.Bench(cli="claude", coder_cli="sagent", autonomy=tools.SANDBOXED)
    cli_name, _, routed_model = bench_default._route("CODER", None)
    assert cli_name == "sagent"
    assert routed_model == "anthropic-cli/opus-4.6" or bool(os.environ.get("ANTHROPIC_API_KEY"))


def test_workspace_provisions_packaged_skills_and_gemini_mcp_without_repo_dotfolders(tmp_path) -> None:
    assert (tools._SKILLS_DIR / "trax" / "SKILL.md").is_file()
    assert (tools._SKILLS_DIR / "priml" / "SKILL.md").is_file()
    assert (tools._SKILLS_DIR / "configgle" / "SKILL.md").is_file()
    for dot in (".claude", ".gemini", ".sagent"):
        assert not (tools._REPO_ROOT / dot).exists()

    bench = tools.Bench(cli="gemini", wesearch=True, autonomy=tools.SANDBOXED)

    # tools="none" turns (e.g. pure readers) do not materialize workspace dotfolders
    reader_room = tmp_path / "reader_room"
    reader_room.mkdir()
    bench._prepare_workspace(reader_room, "gemini", "EXPLORER", tools="none")
    assert not (reader_room / ".gemini").exists()

    # Gemini CODER room gets .gemini/skills, .gemini/settings.json (wesearch + pkg-atlas), and AGENTS.md
    gemini_room = tmp_path / "gemini_coder"
    gemini_room.mkdir()
    bench._prepare_workspace(gemini_room, "gemini", "CODER")
    assert (gemini_room / ".gemini" / "skills").resolve() == tools._SKILLS_DIR.resolve()
    assert (gemini_room / "AGENTS.md").resolve() == (tools._REPO_ROOT / "AGENTS.md").resolve()
    g_settings = json.loads((gemini_room / ".gemini" / "settings.json").read_text())
    assert set(g_settings["mcpServers"]) == {"wesearch", "pkg-atlas"}

    # Claude & Sagent rooms get their respective skills symlinks
    claude_room = tmp_path / "claude_res"
    claude_room.mkdir()
    bench._prepare_workspace(claude_room, "claude", "RESEARCHER")
    assert (claude_room / ".claude" / "skills").resolve() == tools._SKILLS_DIR.resolve()

    sagent_room = tmp_path / "sagent_coder"
    sagent_room.mkdir()
    bench._prepare_workspace(sagent_room, "sagent", "CODER")
    assert (sagent_room / ".sagent" / "skills").resolve() == tools._SKILLS_DIR.resolve()

    # Repo root is never mutated
    bench._prepare_workspace(tools._REPO_ROOT, "claude", "RESEARCHER")
    for dot in (".claude", ".gemini", ".sagent"):
        assert not (tools._REPO_ROOT / dot).exists()


def test_sagent_passes_name_effort_and_extracts_journal_spend_and_outward(tmp_path, monkeypatch) -> None:
    from trackinizer.sagent.journal.types import TokenUsage

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    seen_argv: list[list[str]] = []

    def fake_run(argv, **kw):
        seen_argv.append(list(argv))
        sess_path = Path(argv[argv.index("--session") + 1])
        sess_path.parent.mkdir(parents=True, exist_ok=True)
        sess_path.write_text(
            record_line(ToolCall(call_id="p1", name="PaperDetails", arguments={"paper_id": "2501.00001"})).decode()
            + record_line(TokenUsage(info={"spend_usd": 0.0425})).decode()
            + record_line(AssistantMessage(content="complete")).decode()
        )
        return SimpleNamespace(stdout=json.dumps({"content": "complete"}), stderr="", returncode=0)

    monkeypatch.setattr(tools.subprocess, "run", fake_run)
    bench = tools.Bench(cli="sagent", model="google/gemini-hydrogen-4.0", thinking=12000, autonomy=tools.SANDBOXED)
    sess = bench.ask("SCIENTIST", "find frontier", str(tmp_path), charter="CHARTER")

    argv = seen_argv[0]
    assert argv[argv.index("--name") + 1] == "SCIENTIST"
    assert argv[argv.index("--effort") + 1] == "high"
    assert sess.looked_outward == 1
    assert abs(sess.cost_usd - 0.0425) < 1e-9


def test_anthropic_cli_disables_tool_search_and_mcp_serializes_immutable_schema() -> None:
    import asyncio
    from dataclasses import dataclass
    from treekle import immutable
    from sagent.providers.anthropic.cli import AnthropicCLI
    from sagent.providers.tool_server import McpMount

    @dataclass
    class _FakeTool:
        name: str
        description: str
        schema: object

    async def _check() -> None:
        provider = AnthropicCLI()
        try:
            env = await provider.environment()
            assert env.get("ENABLE_TOOL_SEARCH") == "false"
        finally:
            await provider.aclose()

        mount = McpMount("http://127.0.0.1:0/mcp")
        mount.offer([
            _FakeTool(
                name="Bash",
                description="run shell",
                schema=immutable({"type": "object", "properties": {"command": {"type": "string"}}}),
            ),
        ])
        dumped = mount.listed().model_dump(by_alias=True, mode="json", exclude_none=True)
        assert dumped["tools"][0]["inputSchema"]["properties"]["command"]["type"] == "string"

    asyncio.run(_check())


def test_simulated_tool_calls_without_real_execution_fail_and_sagent_quota_detected(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))

    def fake_simulated_run(argv, **kw):
        sess_path = Path(argv[argv.index("--session") + 1])
        sess_path.parent.mkdir(parents=True, exist_ok=True)
        fake_prose = '<invoke name="Bash"><parameter name="command">python x.py</parameter></invoke> {"role":"CODER","thought":"t","done":true}'
        sess_path.write_text(record_line(AssistantMessage(content=fake_prose)).decode())
        return SimpleNamespace(stdout=json.dumps({"content": fake_prose}), stderr="", returncode=0)

    monkeypatch.setattr(tools.subprocess, "run", fake_simulated_run)
    bench = tools.Bench(cli="claude", coder_cli="sagent", autonomy=tools.SANDBOXED)
    fake_sess = bench.ask("CODER", "run x", str(tmp_path), charter="C")
    assert fake_sess.failed is True
    assert "simulated tool calls" in fake_sess.stopped

    def fake_quota_run(argv, **kw):
        return SimpleNamespace(
            stdout=json.dumps({"error": "5-hour limit reached. Resets Mon Dec 21 23:10:00 (3h 58m 2s)."}),
            stderr="model call failed: You've hit your session limit · resets 11:10pm (Asia/Calcutta)\n",
            returncode=1,
        )

    monkeypatch.setattr(tools.subprocess, "run", fake_quota_run)
    quota_sess = bench.ask("CODER", "run x", str(tmp_path), charter="C")
    assert quota_sess.failed is True
    assert "5-hour limit reached" in quota_sess.exhausted


def test_anthropic_cli_unseen_ignores_post_reply_stamps() -> None:
    import datetime
    from treekle import immutable
    from sagent.journal.types import Thinking, ToolCall, ToolMessage
    from sagent.providers.anthropic.cli import _Claude

    user = UserMessage(content="run")
    thinking = Thinking(content="think", encrypted="sig", prefix_digest="")
    call = ToolCall(call_id="c1", name="Bash", arguments=immutable({"command": "echo ok"}))
    resp = SimpleNamespace(records=(thinking, call))
    proc = SimpleNamespace()
    claude = _Claude(proc, started_with=("cmd",))
    claude.saw((user,), response=resp)

    stamped_thinking = Thinking(content="think", encrypted="sig", prefix_digest="abc123")
    stamped_call = ToolCall(
        call_id="c1",
        name="Bash",
        arguments=immutable({"command": "echo ok"}),
        timestamp=datetime.datetime(2026, 12, 22, 13, 39, 9, tzinfo=datetime.timezone.utc),
        extra=immutable({"$summary": "echo ok", "$display": "bash"}),
    )
    result = ToolMessage(call_id="c1", state="done", stdout=("ok\n",))

    unseen = claude.unseen((user, stamped_thinking, stamped_call, result), started_with=("cmd",))
    assert unseen == [result]

    tampered_call = ToolCall(call_id="c1", name="Bash", arguments=immutable({"command": "echo NO"}))
    assert claude.unseen((user, stamped_thinking, tampered_call, result), started_with=("cmd",)) is None


def test_anthropic_cli_read_ignores_non_chunk_stream_events_for_stall_deadline(monkeypatch) -> None:
    import asyncio
    from sagent.model.exceptions import DisconnectedError
    from sagent.providers.anthropic import cli as anthropic_cli

    lines = [
        b'{"type":"rate_limit_event","rate_limit_info":{}}\n',
        b'{"type":"stream_event","event":{"type":"ping"}}\n',
    ]
    idx = 0

    class FakeStdout:
        async def readline(self) -> bytes:
            nonlocal idx
            if idx < len(lines):
                line = lines[idx]
                idx += 1
                await asyncio.sleep(0.01)
                return line
            await asyncio.sleep(1.0)
            return b""

    class FakeReader:
        stop_reason = ""

        def feed(self, event):
            return None

    claude = anthropic_cli._Claude(SimpleNamespace(stdout=FakeStdout()), started_with=("cmd",))
    orig_wait_for = asyncio.wait_for

    async def fast_wait_for(coro, timeout):
        return await orig_wait_for(coro, timeout=min(timeout, 0.05))

    monkeypatch.setattr(asyncio, "wait_for", fast_wait_for)

    async def _run() -> None:
        try:
            async for _ in claude.read(FakeReader()):
                pass
            raise AssertionError("expected DisconnectedError")
        except DisconnectedError as exc:
            assert "went quiet" in str(exc)

    asyncio.run(_run())
