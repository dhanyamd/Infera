"""End-to-end headless & performance tests for the Infera Discovery TUI."""

from __future__ import annotations

from pathlib import Path
import threading
import time

import pytest
from textual.widgets import Static

from lab.tui.app import ArtifactDiffModal, InferaTUIApp
from lab.tui.charts import (
    build_graph_dag_svg,
    build_matrix_svg,
    build_trajectory_svg,
    render_svg_to_pil,
)
from lab.tui.state import TUIStore
from lab.tui.stream import (
    SessionStreamTailer,
    classify_tool_call,
    compute_edit_diff_stats,
    is_noise_command,
    parse_telemetry_line,
)


def test_resvg_chart_matrix_and_dag_render_fast() -> None:
    store = TUIStore()
    store.load_domain_showcase("ml")

    # Warm single-font cache on first call
    first_img = render_svg_to_pil(build_trajectory_svg(store), zoom=1.5)
    assert first_img.size == (480, 192)

    t0 = time.perf_counter()
    traj_img = render_svg_to_pil(build_trajectory_svg(store), zoom=1.5)
    traj_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    mat_img = render_svg_to_pil(build_matrix_svg(store.matrix), zoom=1.5)
    mat_ms = (time.perf_counter() - t1) * 1000.0

    t2 = time.perf_counter()
    dag_img = render_svg_to_pil(build_graph_dag_svg(store), zoom=1.25)
    dag_ms = (time.perf_counter() - t2) * 1000.0

    assert traj_img.size == (480, 192)
    assert mat_img.size == (323, 192)
    assert dag_img.size == (950, 275)
    assert traj_ms < 25.0
    assert mat_ms < 25.0
    assert dag_ms < 30.0


def test_stream_signal_filtering_and_multi_domain_telemetry(tmp_path: Path) -> None:
    assert is_noise_command("ls")
    assert is_noise_command("python train.py --help")
    assert not is_noise_command("pytest tests/test_cheb_bf16.py -q")

    badge, diff = compute_edit_diff_stats("a = 1\nb = 2\n", "a = 1\nb = 3\nc = 4\n", "optim.py")
    assert badge == "(+2/-1)"
    assert "+c = 4" in diff

    edit_ev = classify_tool_call("Edit", {"file_path": "priml/optim/muon.py", "old_string": "x=1", "new_string": "x=2\ny=3"})
    assert edit_ev is not None and edit_ev["kind"] == "edit" and edit_ev["badge"] == "(+2/-1)"
    assert classify_tool_call("Bash", {"command": "ls"}) is None

    ml_tick = parse_telemetry_line("step 3,420/5,000 val_loss 2.156 184k tok/s gnorm 0.42")
    assert ml_tick is not None and ml_tick["step"] == 3420 and abs(ml_tick["primary"] - 2.156) < 1e-6

    chip_tick = parse_telemetry_line("step 360/500 droop 18.4mV slack +7.2ps")
    assert chip_tick is not None and chip_tick["primary_name"] == "IR-DROP" and abs(chip_tick["primary"] - 18.4) < 1e-6

    bio_tick = parse_telemetry_line("IC50 13.8nM hERG 16.4uM")
    assert bio_tick is not None and bio_tick["primary_name"] == "IC50"

    quant_tick = parse_telemetry_line("OOS Sharpe 1.94")
    assert quant_tick is not None and quant_tick["primary_name"] == "SHARPE"

    events = []
    telem_file = tmp_path / "telemetry.jsonl"
    tailer = SessionStreamTailer(
        cwd=tmp_path,
        cli="sagent",
        adapter=None,
        role="CODER",
        on_event=events.append,
        poll_interval=0.03,
    )
    tailer.start()
    telem_file.write_text('{"exp_id": "exp-99", "name": "FastKernel", "step": 50, "total_steps": 100, "val_loss": 2.11}\n')
    time.sleep(0.09)
    tailer.stop(cost_usd=0.42)

    kinds = [e["type"] for e in events]
    assert "agent_start" in kinds
    assert "telemetry_tick" in kinds
    assert "agent_end" in kinds


def test_front_only_approval_gate_blocks_and_releases_selectively() -> None:
    store = TUIStore()
    result_holder: list[tuple[str, ...]] = []

    def _worker() -> None:
        approved = store.request_front_approval(("Issue#101", "Issue#102", "Issue#103"))
        result_holder.append(approved)

    th = threading.Thread(target=_worker, daemon=True)
    th.start()

    # Wait until all 3 gates are posted
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        with store.lock:
            if len(store.gates) == 3:
                break
        time.sleep(0.02)

    assert len(store.gates) == 3
    assert store.decide_current_gate(True, "F1") is not None
    assert store.decide_current_gate(False, "F2") is not None
    assert store.decide_current_gate(True, "F3") is not None

    th.join(timeout=2.0)
    assert not th.is_alive()
    assert result_holder == [("Issue#101", "Issue#103")]


@pytest.mark.asyncio
async def test_infera_tui_app_tabs_fronts_gate_repl_and_modals() -> None:
    app = InferaTUIApp(demo_mode=True, initial_domain="ml")
    async with app.run_test(size=(150, 46)) as pilot:
        await pilot.pause(0.12)

        header_left = str(app.query_one("#header-left", Static).render())
        assert "INFERA" in header_left
        assert "[1] Discovery" in header_left
        assert "[2] Graph" in header_left
        assert "[3] Breakthroughs" in header_left

        # Cycle fronts and collapse/expand trace
        assert app.store.selected_front == 1
        await pilot.press("f")
        assert app.store.selected_front == 2
        await pilot.press("c")
        assert any(b.collapsed for b in app.store.blocks if b.front_idx == 2)

        # Approve pending F3 gate with 'y'
        assert any(g.status == "pending" for g in app.store.gates)
        await pilot.press("y")
        assert all(g.status == "approved" for g in app.store.gates)

        # [2] Graph and [3] Breakthroughs stay on Discovery (deferred)
        await pilot.press("2")
        assert app.store.active_tab == "engine"
        await pilot.press("3")
        assert app.store.active_tab == "engine"

        # Open syntax-highlighted artifact modal via 'd' and dismiss via 'escape'
        await pilot.press("d")
        await pilot.pause(0.05)
        assert isinstance(app.screen, ArtifactDiffModal)
        await pilot.press("escape")
        await pilot.pause(0.05)
        assert not isinstance(app.screen, ArtifactDiffModal)

        # Test multi-domain hot-swap via infera> REPL
        for dom, expected_col in (("chip", "IR-DROP"), ("bio", "IC50"), ("quant", "SHARPE")):
            app.execute_repl_command(f"/domain {dom}")
            await pilot.pause(0.1)
            assert app.store.col_primary == expected_col


def test_round_work_respects_front_gate_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace
    from lab import contracts, round as one_round
    from lab.contracts import Ask, Finding, Report
    from lab.tools import Bench, Session

    knowledge = SimpleNamespace(
        records=(
            {"id": "Issue#1", "kind": "Issue", "title": "Front 1: ChebMuon"},
            {"id": "Issue#2", "kind": "Issue", "title": "Front 2: Overridden Front"},
        ),
        edges=(),
    )
    dispatched_fronts: list[str] = []

    def _fake_runner(role: str):
        def _run(bench, current, room, *, task="", skill="", carried="", carried_from=""):
            if role == "SCIENTIST" and not carried:
                rep = Report(
                    role=role,
                    thought="Sealed two fronts.",
                    searched=("prior art query",),
                    fronts=("Issue#1", "Issue#2"),
                    findings=(
                        Finding(
                            claim="Opened Issue#1 and Issue#2.",
                            checked=True,
                            could_have_failed="No gap.",
                            filed=("Issue#1", "Issue#2"),
                        ),
                    ),
                    asks=(
                        Ask(role="RESEARCHER", front="Issue#1", because="Audit F1", question="Search F1"),
                        Ask(role="RESEARCHER", front="Issue#2", because="Audit F2", question="Search F2"),
                    ),
                )
            else:
                dispatched_fronts.append(task)
                rep = Report(
                    role=role,
                    thought="Completed literature pass.",
                    searched=("literature query",),
                    done=True,
                )
            return Session(role=role, cli="claude", structured=rep.model_dump(), looked_outward=1)

        return _run

    monkeypatch.setattr(contracts, "runner", _fake_runner)

    events: list[dict] = []
    bench = Bench(
        cli="claude",
        on_event=events.append,
        front_gate=lambda proposed, _k: ("Issue#1",),  # Approve Issue#1, Override Issue#2
    )
    rnd = one_round.work(bench, knowledge, str(tmp_path), turns=6, number=1)

    assert tuple(f.handle for f in rnd.fronts) == ("Issue#1",)
    assert len(dispatched_fronts) == 1
    assert "Search F1" in dispatched_fronts[0]
    assert any(e["type"] == "round_start" for e in events)
    assert any(e["type"] == "turn_done" for e in events)


def test_cluster_reader_fanout_collapses_with_subtitle_and_live_progress() -> None:
    store = TUIStore()
    for i in range(10):
        store.ingest_event({
            "type": "agent_start",
            "role": "CLUSTER_READER",
            "cwd": f"/tmp/reader-{i:02d}",
        })

    assert len(store.blocks) == 1
    blk = store.blocks[0]
    assert blk.role == "CLUSTER_READER"
    assert blk.subtitle == "Cluster DFS Read"
    assert blk.fanout == 10
    assert blk.fanout_done == 0
    assert blk.active is True
    assert blk.thinking_label == "0/10 batches read"

    for i in range(4):
        store.ingest_event({
            "type": "agent_end",
            "role": "CLUSTER_READER",
            "cwd": f"/tmp/reader-{i:02d}",
            "cost_usd": 0.05,
        })
    assert blk.active is True
    assert blk.fanout_done == 4
    assert blk.thinking_label == "4/10 batches read"

    for i in range(4, 10):
        store.ingest_event({
            "type": "agent_end",
            "role": "CLUSTER_READER",
            "cwd": f"/tmp/reader-{i:02d}",
            "cost_usd": 0.05,
        })
    assert blk.active is False
    assert blk.fanout_done == 10
    assert "10 batches" in blk.meta_right


def test_session_stream_tailer_parses_sagent_thinking_toolcall_and_telemetry(tmp_path) -> None:
    from sagent.journal.jsonl import record_line
    from sagent.journal.types import Thinking, ToolCall, ToolMessage
    from lab.tui.stream import SessionStreamTailer

    events: list[dict] = []
    tailer = SessionStreamTailer(
        cwd=tmp_path,
        cli="sagent",
        adapter=None,
        role="CODER",
        on_event=events.append,
    )
    lines = [
        record_line(Thinking(summary="Deriving Cayley manifold drift", content="details")).decode(),
        record_line(ToolCall(call_id="c1", name="Remote", arguments={"command": "torchrun train.py"})).decode(),
        record_line(ToolCall(call_id="c2", name="PaperSearch", arguments={"query": "Muon"})).decode(),
        record_line(ToolMessage(call_id="c1", state="done", stdout=("step 420/5000 val_loss 2.148 tok/s=184k",))).decode(),
    ]
    for ln in lines:
        tailer._extract_from_json_event(__import__("json").loads(ln))

    assert any(e["type"] == "agent_thought" and "Cayley manifold" in e["subject"] for e in events)
    assert any(e["type"] == "agent_tool" and "remote torchrun" in e["text"] for e in events)
    assert any(e["type"] == "agent_tool" and "paper_search Muon" in e["text"] for e in events)
    assert any(e["type"] == "telemetry_tick" and abs(e["primary"] - 2.148) < 1e-6 for e in events)


def test_no_fake_fallback_heatmap_and_arbitrary_visual_libraries(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from PIL import Image as PILImage
    from lab.tui.charts import load_visual_to_pil

    store = TUIStore()
    store.hydrate_from_knowledge(SimpleNamespace(
        records=(
            {"id": "Issue#1", "kind": "Issue", "title": "Placement crossover", "status": "active"},
        ),
        edges=(),
    ))
    assert not store.matrix.values
    assert "matrix" not in store.results_available()

    fig_path = tmp_path / "crossover.png"
    PILImage.new("RGB", (320, 180), (14, 22, 36)).save(fig_path)

    tick = parse_telemetry_line(
        '{"visual_path": "crossover.png", "title": "Span/Window Crossover", "library": "matplotlib"}',
        base_dir=tmp_path,
    )
    assert tick is not None and tick["visual_path"] == str(fig_path.resolve())
    store.ingest_event(tick)

    avail = store.results_available()
    assert "visual" in avail
    assert "matrix" not in avail
    assert store.visual.title == "Span/Window Crossover"
    assert store.visual.subtitle == "matplotlib"
    loaded = load_visual_to_pil(store.visual)
    assert loaded is not None and loaded.size == (320, 180)



