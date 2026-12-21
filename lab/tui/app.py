"""Pure-TUI Infera Discovery Engine — the reference Discovery layout, 1:1.

Design tokens:
- Ground ``#08090B``, Pane ``#0D0E12``, Well ``#050607``
- Hairline ``#22252E``, Outer border ``#3A3F4D``, Corner L-ticks ``#E4E7EE``
- Sharp ``0px`` square corners, ``tabular-nums`` monospace
- Brand ``#FED7AA`` (``◊ INFERA``, ``infera>``), Mint ``#A7F3D0``, Sky ``#BAE6FD``,
  Lilac ``#D8B4FE`` (``on-lilac #08090B``), Rose ``#FBCFE8``, Silver ``#B8C0CE``

Two rules hold the layout together at every terminal width:

1. **No row ever wraps.** Header rows are ``text-wrap: nowrap`` with ellipsis and
   a flexible left cell, so a narrow terminal truncates one label instead of
   spilling a button onto the next line (which is what made ``[collapse]``
   unclickable below ~140 columns).
2. **Plots are drawn in cells, not pixels.** ``lab.tui.cells`` paints braille and
   block glyphs straight onto the character grid, so the trajectory and the
   diagnostic matrix stay sharp in any terminal with no image protocol.

Focused strictly on ``[1] Discovery``. ``[2] Graph`` will render Trackinizer
directly, and ``[3] Breakthroughs`` is deferred.
"""

from __future__ import annotations

import os
import time
from typing import Callable, Dict, List, Optional, Tuple

from rich.markup import escape
from rich.segment import Segment
from rich.style import Style
from rich.syntax import Syntax
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.strip import Strip
from textual.widgets import Button, Input, Static

from lab.tui.bus import EventBus, pump_into
from lab.tui.charts import (
    DynamicChartWidget,
    build_matrix_svg,
    build_trajectory_svg,
    load_visual_to_pil,
)
from lab.tui.cells import MatrixHeatmap, TrajectoryChart
from lab.tui.state import AgentBlock, TUIStore


_COLOR_HEX = {
    "ink": "#F5F6F8",
    "soft": "#D0D4DD",
    "muted": "#A6AEBC",
    "silver": "#B8C0CE",
    "brand": "#FED7AA",
    "lilac": "#D8B4FE",
    "sky": "#BAE6FD",
    "mint": "#A7F3D0",
    "rose": "#FBCFE8",
    "amber": "#FDBA74",
    "coral": "#FDA4AF",
}

_CORNER_STYLE = Style(color="#E4E7EE", bgcolor="#0D0E12", bold=True)

# Terminal width below which long right-hand captions are swapped for short ones.
_NARROW_COLS = 158
# Left-pane width below which the REPL pill strip drops its tail entries.
_NARROW_PANE_COLS = 88


def _highlight_corner_ticks(strip: Strip, y: int, height: int) -> Strip:
    """Paint crisp ``#E4E7EE`` corner L-brackets at all 4 panel corners."""
    if y != 0 and y != height - 1:
        return strip
    segs = list(strip)
    if not segs:
        return strip
    text = strip.text
    if len(text) < 2:
        return strip
    first_ch, last_ch = text[0], text[-1]
    if first_ch in ("┌", "└") and last_ch in ("┐", "┘"):
        mid = Strip(segs).crop(1, strip.cell_length - 1)
        return Strip.join([
            Strip([Segment(first_ch, _CORNER_STYLE)]),
            mid,
            Strip([Segment(last_ch, _CORNER_STYLE)]),
        ])
    return strip


class SciVertical(Vertical):
    """Vertical panel with ``#3A3F4D`` borders and crisp ``#E4E7EE`` corner ticks."""

    def render_line(self, y: int) -> Strip:
        return _highlight_corner_ticks(super().render_line(y), y, self.size.height)


class SciHorizontal(Horizontal):
    """Horizontal bar with ``#3A3F4D`` borders and crisp ``#E4E7EE`` corner ticks."""

    def render_line(self, y: int) -> Strip:
        return _highlight_corner_ticks(super().render_line(y), y, self.size.height)


class ArtifactDiffModal(ModalScreen[None]):
    """Syntax-highlighted modal inspector for live file diffs."""

    BINDINGS = [
        Binding("escape", "dismiss_modal", "Close", show=False),
        Binding("q", "dismiss_modal", "Close", show=False),
    ]

    DEFAULT_CSS = """
    ArtifactDiffModal {
        align: center middle;
        background: #08090B 82%;
    }
    #diff-modal-box {
        width: 84%;
        height: 80%;
        background: #0D0E12;
        border: solid #3A3F4D;
        padding: 1 2;
    }
    #diff-modal-header {
        height: 2;
        border-bottom: solid #22252E;
        color: #FED7AA;
    }
    #diff-modal-scroll {
        height: 1fr;
        background: #050607;
        border: solid #22252E;
        padding: 1;
        margin-top: 1;
    }
    #diff-modal-footer {
        height: 1;
        margin-top: 1;
        color: #A6AEBC;
    }
    """

    def __init__(self, title: str, code_or_diff: str, lexer: str = "diff") -> None:
        super().__init__()
        self._title = title
        self._body = code_or_diff or "# No artifact diff captured yet on this front."
        self._lexer = lexer

    def compose(self) -> ComposeResult:
        with SciVertical(id="diff-modal-box"):
            yield Static(
                f"[bold #FED7AA]◊ ARTIFACT INSPECTOR[/]  [#3A3F4D]│[/]  [#BAE6FD]{escape(self._title)}[/]",
                id="diff-modal-header",
            )
            with VerticalScroll(id="diff-modal-scroll"):
                yield Static(
                    Syntax(
                        self._body,
                        self._lexer,
                        theme="monokai",
                        line_numbers=True,
                        background_color="#050607",
                        word_wrap=True,
                    )
                )
            yield Static(r"[bold #F5F6F8]\[esc / q][/] close inspector", id="diff-modal-footer")

    def action_dismiss_modal(self) -> None:
        self.dismiss(None)


class InferaTUIApp(App[None]):
    """Pure terminal UI workbench matching the reference Discovery layout 1:1."""

    TITLE = "INFERA"

    CSS = """
    Screen {
        background: #08090B;
        color: #F5F6F8;
    }

    #root-shell {
        width: 1fr;
        height: 1fr;
        padding: 0 1;
        background: #08090B;
    }

    .hidden {
        display: none;
    }

    /* Every head row is a single, non-wrapping line: flexible left cell with an
       ellipsis, rigid right cell. This is what keeps buttons on their own row. */
    .row-left {
        width: 1fr;
        min-width: 6;
        height: 1;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }
    .row-right {
        width: auto;
        max-width: 60%;
        height: 1;
        margin-left: 2;
        text-align: right;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }

    /* Top status & keybind bar */
    #top-header {
        height: 3;
        background: #0D0E12;
        border: solid #3A3F4D;
        padding: 0 1;
        align: left middle;
    }

    /* Main Discovery grid (6 / 6) */
    #panel-engine {
        width: 1fr;
        height: 1fr;
    }

    /* Left pane: front switcher + stream + gate + REPL */
    #left-pane {
        width: 1fr;
        height: 1fr;
        background: #0D0E12;
        border: solid #3A3F4D;
        margin-right: 1;
    }
    #front-switcher-row {
        height: 2;
        padding: 0 1;
        border-bottom: solid #22252E;
        align: left middle;
    }
    #front-tabs-left {
        width: 1fr;
        height: 1;
        overflow-x: hidden;
    }
    .front-tab-btn {
        min-width: 1;
        width: auto;
        height: 1;
        border: none;
        background: #0D0E12;
        color: #A6AEBC;
        padding: 0;
        margin-right: 2;
        text-style: none;
    }
    .front-tab-btn:hover, .front-tab-btn:focus {
        background: #0D0E12;
        color: #F5F6F8;
        border: none;
    }
    .front-tab-btn.-active {
        color: #F5F6F8;
        text-style: bold underline;
    }

    /* Session stream */
    #session-scroll {
        height: 1fr;
        padding: 0 1;
        background: #0D0E12;
        scrollbar-size: 1 1;
        scrollbar-color: #2E3340;
        scrollbar-color-hover: #3A3F4D;
        scrollbar-background: #0D0E12;
        scrollbar-background-hover: #0D0E12;
    }
    .agent-block {
        height: auto;
        margin-bottom: 1;
    }
    .agent-head-row {
        height: 1;
        align: left middle;
    }
    .collapse-btn {
        min-width: 12;
        width: 12;
        height: 1;
        border: none;
        background: #0D0E12;
        color: #A6AEBC;
        padding: 0;
        margin-left: 2;
        text-align: right;
    }
    .collapse-btn:hover, .collapse-btn:focus {
        background: #0D0E12;
        color: #F5F6F8;
        border: none;
    }
    .trace-well {
        height: auto;
        background: #050607;
        border: solid #22252E;
        padding: 0 1;
        margin-bottom: 1;
    }
    .trace-row {
        height: 1;
    }
    .trace-left {
        width: 1fr;
        height: 1;
        color: #D0D4DD;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }
    .trace-right {
        width: auto;
        max-width: 45%;
        height: 1;
        margin-left: 2;
        text-align: right;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }
    .agent-narrative {
        height: auto;
        color: #F5F6F8;
    }
    .agent-narrative.-dim {
        color: #D0D4DD;
    }
    .agent-summary {
        height: auto;
        color: #A6AEBC;
    }

    /* Gate card */
    #gate-card {
        height: auto;
        background: #050607;
        border: solid #D8B4FE;
        margin: 1 1 0 1;
        padding: 0 1;
    }
    #gate-head-row {
        height: 1;
    }
    #gate-question {
        height: auto;
        color: #D0D4DD;
    }
    #gate-actions {
        height: 1;
        margin-top: 1;
    }
    .gate-btn-approve {
        min-width: 13;
        width: auto;
        height: 1;
        background: #D8B4FE;
        color: #08090B;
        border: none;
        padding: 0 1;
        text-style: bold;
        margin-right: 3;
    }
    .gate-btn-approve:hover, .gate-btn-approve:focus {
        background: #E9D5FF;
        color: #08090B;
        border: none;
        text-style: bold;
    }
    .gate-btn-override {
        min-width: 12;
        width: auto;
        height: 1;
        background: #050607;
        color: #D0D4DD;
        border: none;
        padding: 0;
    }
    .gate-btn-override:hover, .gate-btn-override:focus {
        background: #050607;
        color: #F5F6F8;
        border: none;
    }

    /* Bottom REPL */
    #repl-box {
        height: 3;
        background: #0D0E12;
        border-top: solid #22252E;
        padding: 0 1;
        margin-top: 1;
    }
    #repl-pills {
        height: 1;
        color: #A6AEBC;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }
    #repl-row {
        height: 1;
        align: left middle;
    }
    #repl-prompt-lbl {
        width: 8;
        height: 1;
        color: #FED7AA;
        text-style: bold;
    }
    #repl-input {
        width: 1fr;
        height: 1;
        border: none;
        background: #0D0E12;
        color: #F5F6F8;
        padding: 0;
    }
    #repl-input:focus {
        border: none;
        background: #0D0E12;
    }
    #repl-enter-hint {
        width: auto;
        height: 1;
        color: #A6AEBC;
        margin-left: 2;
    }

    /* Right column: three stacked panels with a one-row gutter between them */
    #right-col {
        width: 1fr;
        height: 1fr;
    }
    .sci-pane {
        background: #0D0E12;
        border: solid #3A3F4D;
    }
    .sec-head-row {
        height: 2;
        padding: 0 1;
        border-bottom: solid #3A3F4D;
        align: left middle;
    }
    .pane-body {
        height: auto;
        padding: 0 1;
    }

    /* 01 LIVE RUNS */
    #pane-live-runs {
        height: 13;
        margin-bottom: 1;
    }
    #live-runs-box {
        height: auto;
    }
    .run-card {
        height: auto;
        padding-bottom: 1;
    }
    .run-card.-last {
        padding-bottom: 0;
    }
    .run-top-row {
        height: 1;
    }
    .run-sub {
        height: 1;
        color: #D0D4DD;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }
    .run-watch {
        height: 1;
        color: #8E95A3;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }

    /* 02 LIVE RESULTS */
    #pane-live-results {
        height: 1fr;
        margin-bottom: 1;
    }
    #results-body {
        height: 1fr;
        overflow: hidden;
    }
    #results-table-box {
        height: auto;
        max-height: 45%;
    }
    .res-row {
        height: 1;
    }
    .res-head-row {
        height: 2;
        border-bottom: solid #22252E;
        color: #8E95A3;
    }
    .col-cand { width: 1fr; height: 1; text-wrap: nowrap; text-overflow: ellipsis; }
    .col-prim { width: 9; height: 1; text-align: right; }
    .col-sec  { width: 8; height: 1; text-align: right; }
    .col-st   { width: 7; height: 1; text-align: right; }

    #dual-viz-well {
        height: 1fr;
        min-height: 5;
        background: #050607;
        border: solid #3A3F4D;
        padding: 0 1;
        margin-top: 1;
    }
    #dual-viz-row {
        height: 1fr;
        width: 1fr;
    }
    #traj-col {
        width: 7fr;
        height: 1fr;
    }
    #matrix-col {
        width: 5fr;
        height: 1fr;
        border-left: solid #22252E;
        padding-left: 1;
        margin-left: 1;
    }
    .viz-sub-row {
        height: 1;
    }
    .viz-sub-left {
        width: 1fr; height: 1; color: #A6AEBC;
        text-wrap: nowrap; text-overflow: ellipsis;
    }
    .viz-sub-right {
        width: auto; height: 1; color: #B8C0CE; text-align: right; margin-left: 1;
        text-wrap: nowrap;
    }
    #viz-well-footer {
        height: 1;
    }
    #results-narrative {
        height: 1fr;
        background: #050607;
        border: solid #3A3F4D;
        padding: 0 1;
        margin-top: 1;
        scrollbar-size: 1 1;
        scrollbar-color: #2E3340;
        scrollbar-background: #050607;
    }
    .narr-head {
        height: 1;
    }
    .narr-body {
        margin-bottom: 1;
    }
    .narr-body {
        height: auto;
        color: #D0D4DD;
    }

    /* 03 COMPUTE & COST */
    #pane-compute-cost {
        height: 7;
    }
    #cost-sub-row {
        height: 1;
    }
    #cost-bars-box {
        height: auto;
    }
    .cost-bar-row {
        height: 1;
    }
    .cost-name {
        width: 20; height: 1; color: #F5F6F8;
        text-wrap: nowrap; text-overflow: ellipsis;
    }
    .cost-bar  { width: 13; height: 1; }
    .cost-meta {
        width: 1fr; height: 1; text-align: right; color: #D0D4DD;
        text-wrap: nowrap; text-overflow: ellipsis;
    }

    /* Bottom footer */
    #bottom-footer {
        height: 3;
        background: #0D0E12;
        border: solid #3A3F4D;
        padding: 0 1;
        align: left middle;
    }
    """

    BINDINGS = [
        Binding("1", "switch_tab('engine')", "Discovery", show=False),
        Binding("2", "switch_tab('graph')", "Graph", show=False),
        Binding("3", "switch_tab('breakthroughs')", "Breakthroughs", show=False),
        Binding("f1", "select_front(1)", "F1", show=False),
        Binding("f2", "select_front(2)", "F2", show=False),
        Binding("f3", "select_front(3)", "F3", show=False),
        Binding("f4", "select_front(4)", "F4", show=False),
        Binding("f", "cycle_front", "Next Front", show=False),
        Binding("c", "toggle_collapse", "Collapse", show=False),
        Binding("y", "approve_gate", "Approve Gate", show=False),
        Binding("n", "override_gate", "Override Gate", show=False),
        Binding("p", "toggle_pause", "Pause", show=False),
        Binding("d", "inspect_diff", "Inspect Diff", show=False),
        Binding("slash", "focus_repl", "Command", show=False),
        Binding("escape", "unfocus_repl", "Unfocus", show=False),
        Binding("q", "quit_app", "Quit", show=False),
    ]

    def _chart_widgets(self) -> Tuple[object, object]:
        """Pick the plot backend: pixel-exact graphics first, cells as fallback.

        The spec calls for anti-aliased plots over the Kitty Graphics Protocol,
        which Ghostty/Kitty/WezTerm all speak. Where that is unavailable (plain
        SSH, CI, a headless test) the character-cell renderers in ``lab.tui.cells``
        draw the same plots out of block glyphs instead — lower fidelity, but
        sharp and dependency-free rather than a blurry half-block bitmap.
        """
        from lab.tui.charts import _probe_tty_image_widget

        forced = os.environ.get("INFERA_TUI_GRAPHICS", "").strip()
        use_graphics = (forced == "1") or (forced != "0" and _probe_tty_image_widget() is not None)
        self.graphics_mode = bool(use_graphics)
        if use_graphics:
            return (
                DynamicChartWidget(
                    self._primary_chart_svg,
                    pil_builder=self._primary_chart_pil,
                    sig_builder=self._primary_chart_sig,
                    zoom=2.0,
                    widget_id="chart-trajectory",
                ),
                DynamicChartWidget(
                    self._secondary_chart_svg,
                    pil_builder=self._secondary_chart_pil,
                    sig_builder=self._secondary_chart_sig,
                    zoom=2.0,
                    widget_id="chart-matrix",
                ),
            )
        return (TrajectoryChart(self.store, widget_id="chart-trajectory"),
                MatrixHeatmap(self.store, widget_id="chart-matrix"))

    def _active_matrix(self):
        with self.store.lock:
            return self.store.per_front_matrices.get(self.store.selected_front, self.store.matrix)

    def _active_visual(self):
        with self.store.lock:
            return self.store.per_front_visuals.get(self.store.selected_front, self.store.visual)

    def _has_series(self) -> bool:
        with self.store.lock:
            return any(len(r.series_y) >= 2 for r in self.store.runs)

    def _primary_chart_svg(self) -> str:
        vis = self._active_visual()
        if not self._has_series() and vis.svg.strip():
            return vis.svg
        return build_trajectory_svg(self.store)

    def _primary_chart_pil(self):
        vis = self._active_visual()
        if not self._has_series() and (vis.path or vis.svg):
            return load_visual_to_pil(vis, zoom=2.0)
        return None

    def _primary_chart_sig(self) -> str:
        vis = self._active_visual()
        if not self._has_series() and (vis.path or vis.svg):
            return f"vis:{vis.path}:{vis.updated_at}:{len(vis.svg)}"
        return build_trajectory_svg(self.store)

    def _secondary_chart_svg(self) -> str:
        vis = self._active_visual()
        if self._has_series() and vis.svg.strip():
            return vis.svg
        return build_matrix_svg(self._active_matrix())

    def _secondary_chart_pil(self):
        vis = self._active_visual()
        if self._has_series() and (vis.path or vis.svg):
            return load_visual_to_pil(vis, zoom=2.0)
        return None

    def _secondary_chart_sig(self) -> str:
        vis = self._active_visual()
        if self._has_series() and (vis.path or vis.svg):
            return f"vis2:{vis.path}:{vis.updated_at}:{len(vis.svg)}"
        return build_matrix_svg(self._active_matrix())

    def __init__(
        self,
        store: Optional[TUIStore] = None,
        *,
        demo_mode: bool = False,
        initial_domain: str = "ml",
        tick_interval: float = 1.2,
        background_runner: Optional[Callable[[TUIStore], None]] = None,
        pause_callback: Optional[Callable[[bool], None]] = None,
        bus: Optional[EventBus] = None,
        watch_bus: bool = False,
    ) -> None:
        super().__init__()
        self.store = store or TUIStore()
        self.bus = bus
        self._watch_bus = bool(watch_bus)
        self._bus_tail_offset: int = 0
        self.demo_mode = demo_mode
        self._tick_interval = max(0.08, tick_interval)
        self._background_runner = background_runner
        self._pause_callback = pause_callback

        if demo_mode and not self.store.fronts:
            self.store.load_domain_showcase(initial_domain)

        self._rendered_version: int = -1
        self._rendered_chart_version: int = -1
        self._last_chart_ms: float = 0.0
        self._stream_sig: Optional[Tuple] = None
        self._runs_sig: Optional[Tuple] = None
        self._results_sig: Optional[Tuple] = None
        self._cost_sig: Optional[Tuple] = None
        self._front_sig: Optional[Tuple] = None
        self._narr_sig: Optional[Tuple] = None
        self._layout_mode: Dict[str, int] = {}
        self._run_cards: int = 3
        self._results_body_rows: int = 0
        # remove_children() is deferred, so ids are generation-stamped to stop a
        # rebuild colliding with the widgets it is replacing.
        self._widget_gen: int = 0
        self._btn_to_block: Dict[str, str] = {}
        self._row_to_block: Dict[int, str] = {}
        self._btn_to_front: Dict[str, int] = {}

    # -- width-aware caption helpers ------------------------------------

    @property
    def _narrow(self) -> bool:
        return self.size.width < _NARROW_COLS

    @property
    def _left_cols(self) -> int:
        """Usable text columns inside the left pane (it owns half the shell)."""
        return max(10, (self.size.width - 7) // 2)

    @property
    def _right_cols(self) -> int:
        """Usable text columns inside a right-hand panel."""
        return max(10, (self.size.width - 11) // 2)

    def _pick(self, wide: str, narrow: str) -> str:
        return narrow if self._narrow else wide

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        focused = self.focused
        if isinstance(focused, Input) and focused.id == "repl-input":
            if action == "unfocus_repl":
                return True
            if action == "select_front" and parameters:
                return True
            return False
        return True

    def compose(self) -> ComposeResult:
        traj_widget, matrix_widget = self._chart_widgets()
        with Vertical(id="root-shell"):
            with SciHorizontal(id="top-header"):
                yield Static("", id="header-left", classes="row-left")
                yield Static("", id="header-right", classes="row-right")

            with Horizontal(id="panel-engine"):
                # LEFT PANE
                with SciVertical(id="left-pane"):
                    with Horizontal(id="front-switcher-row"):
                        yield Horizontal(id="front-tabs-left")
                        yield Static("", id="front-meta-right", classes="row-right")
                    yield VerticalScroll(id="session-scroll")
                    with Vertical(id="gate-card"):
                        with Horizontal(id="gate-head-row"):
                            yield Static("", id="gate-title", classes="row-left")
                            yield Static("", id="gate-status", classes="row-right")
                        yield Static("", id="gate-question")
                        with Horizontal(id="gate-actions"):
                            yield Button(r"\[y] Approve", id="btn-gate-approve", classes="gate-btn-approve")
                            yield Button(r"\[n] Override", id="btn-gate-override", classes="gate-btn-override")
                    with Vertical(id="repl-box"):
                        yield Static("", id="repl-pills")
                        with Horizontal(id="repl-row"):
                            yield Static("infera>", id="repl-prompt-lbl")
                            yield Input(
                                placeholder="/front approve F3 · /ask scientist · /domain chip",
                                id="repl-input",
                            )
                            yield Static(r"\[enter]", id="repl-enter-hint")

                # RIGHT COLUMN
                with Vertical(id="right-col"):
                    with SciVertical(id="pane-live-runs", classes="sci-pane"):
                        with Horizontal(classes="sec-head-row"):
                            yield Static(
                                "[#8E95A3]01[/] [bold #F5F6F8]LIVE RUNS[/]",
                                classes="row-left",
                            )
                            yield Static("", id="runs-head-right", classes="row-right")
                        yield Vertical(id="live-runs-box", classes="pane-body")

                    with SciVertical(id="pane-live-results", classes="sci-pane"):
                        with Horizontal(classes="sec-head-row"):
                            yield Static(
                                "[#8E95A3]02[/] [bold #F5F6F8]LIVE RESULTS[/]",
                                classes="row-left",
                            )
                            yield Static("", id="results-headline", classes="row-right")
                        with Vertical(id="results-body", classes="pane-body"):
                            yield Vertical(id="results-table-box")
                            with Vertical(id="dual-viz-well"):
                                with Horizontal(id="dual-viz-row"):
                                    with Vertical(id="traj-col"):
                                        with Horizontal(classes="viz-sub-row"):
                                            yield Static("", id="traj-title", classes="viz-sub-left")
                                            yield Static("", id="traj-horizon", classes="viz-sub-right")
                                        yield traj_widget
                                    with Vertical(id="matrix-col"):
                                        with Horizontal(classes="viz-sub-row"):
                                            yield Static("", id="mat-title", classes="viz-sub-left")
                                            yield Static("", id="mat-bound", classes="viz-sub-right")
                                        yield matrix_widget
                            yield VerticalScroll(id="results-narrative", classes="hidden")
                            with Horizontal(id="viz-well-footer"):
                                yield Static("", id="well-foot-left", classes="row-left")
                                yield Static("", id="well-foot-right", classes="row-right")

                    with SciVertical(id="pane-compute-cost", classes="sci-pane"):
                        with Horizontal(classes="sec-head-row"):
                            yield Static(
                                "[#8E95A3]03[/] [bold #F5F6F8]COMPUTE & COST[/]",
                                classes="row-left",
                            )
                            yield Static("", id="cost-headline", classes="row-right")
                        with Vertical(classes="pane-body"):
                            with Horizontal(id="cost-sub-row"):
                                yield Static("", id="cost-hw", classes="row-left")
                                yield Static("", id="cost-break", classes="row-right")
                            yield Vertical(id="cost-bars-box")

            with SciHorizontal(id="bottom-footer"):
                yield Static("", id="footer-left", classes="row-left")
                yield Static("", id="footer-right", classes="row-right")

    def on_mount(self) -> None:
        self._sync_ui(force=True)
        # Widget sizes are still zero during the first compose pass, so the
        # height-aware trims below re-run once the layout has actually settled.
        self.call_after_refresh(self._sync_ui, force=True)
        # Start with nothing focused: otherwise the REPL input claims the first
        # focus and swallows every single-key binding until the user escapes it.
        self.call_after_refresh(self.set_focus, None)
        # Calm tick in demo mode (default 1.2s); live event watcher runs at ~8 Hz.
        interval = self._tick_interval if self.demo_mode else 0.12
        self.set_interval(interval, self._on_tick)

        if self.bus is not None:
            if self._watch_bus:
                events, self._bus_tail_offset = self.bus.tail_spool(0)
                for event in events:
                    self.store.ingest_event(event)
                self.store.live = True
            else:
                # Drained at 20 Hz: a metric printed by a training step shows up in
                # well under a second, with no polling anywhere in the chain.
                for event in self.bus.replay_spool(since=self.store.started_mono_wall()):
                    self.store.ingest_event(event)
            self.set_interval(0.05, self._drain_bus)

        if self._background_runner is not None:
            runner = self._background_runner
            self.run_worker(lambda: runner(self.store), thread=True, name="infera-campaign-runner")

    def _drain_bus(self) -> None:
        if self.bus is None:
            return
        changed = False
        if self._watch_bus:
            events, self._bus_tail_offset = self.bus.tail_spool(self._bus_tail_offset)
            for event in events:
                self.store.ingest_event(event)
                changed = True
        if pump_into(self.bus, self.store.ingest_event):
            changed = True
        if changed:
            self._sync_ui(force=False)

    def on_resize(self) -> None:
        self.call_after_refresh(self._sync_ui, force=True)

    def _on_tick(self) -> None:
        if self.demo_mode:
            self.store.step_live_demo_tick()
        else:
            with self.store.lock:
                if any(b.active for b in self.store.blocks) or self.store.live:
                    self.store.version += 1
        self._sync_ui(force=False)

    def _sync_ui(self, *, force: bool = False) -> None:
        with self.store.lock:
            ver = self.store.version
            cver = self.store.chart_version

        if force or ver != self._rendered_version:
            self._rendered_version = ver
            self._layout_right_column()
            self._render_header_and_footer()
            self._render_front_bar()
            self._render_stream(force=force)
            self._render_gate()
            self._render_live_runs()
            self._render_live_results(force=force)
            self._render_compute_cost()

        now_ms = time.monotonic() * 1000.0
        min_gap = 200.0 if self.demo_mode else 60.0
        if force or (cver != self._rendered_chart_version and now_ms - self._last_chart_ms >= min_gap):
            self._rendered_chart_version = cver
            self._last_chart_ms = now_ms
            for wid in ("#chart-trajectory", "#chart-matrix"):
                widget = self.query_one(wid)
                if isinstance(widget, DynamicChartWidget):
                    widget.request_redraw(force=force)
                else:
                    widget.refresh_data()

    def _layout_right_column(self) -> None:
        """Assign the three right-hand panels explicit heights.

        ``01`` and ``03`` are content-shaped and ``02`` takes the remainder, but
        Textual will not hand a ``1fr`` sibling the slack left over by auto-sized
        ones, so the split is computed here instead of left to the layout engine.
        The plot well has first claim on anything scarce: below ten rows for
        ``02`` the run list gives rows back rather than the visualisation.
        """
        col_h = self.query_one("#right-col", Vertical).size.height
        if col_h < 14:
            return
        with self.store.lock:
            n_runs = len([r for r in self.store.runs
                          if not r.is_baseline and r.state in ("LIVE", "GATE")]) or 2
            n_bars = max(1, min(4, len(self.store.fronts)))

        cards = max(1, min(n_runs, (int(col_h * 0.36) - 3) // 4))
        runs_h = 4 + cards * 4 - 1
        cost_h = 5 + n_bars
        results_h = col_h - runs_h - cost_h - 2
        if results_h < 16 and cards > 1:
            give_back = min((cards - 1) * 4, 16 - results_h)
            runs_h -= give_back
            results_h += give_back
            cards = max(1, (runs_h - 3) // 4)

        self._run_cards = cards
        self.query_one("#pane-live-runs", SciVertical).styles.height = runs_h
        self.query_one("#pane-compute-cost", SciVertical).styles.height = cost_h
        self.query_one("#pane-live-results", SciVertical).styles.height = max(10, results_h)

        # Rows available inside 02 for its sections to share out;
        # _pack_results_sections decides who gets what.
        self._results_body_rows = max(4, max(10, results_h) - 4)

    # ------------------------------------------------------------------
    # Component renderers
    # ------------------------------------------------------------------

    def _render_header_and_footer(self) -> None:
        with self.store.lock:
            n_inq = self.store.total_inquiries
            n_bt = len(self.store.breakthroughs)
            target = self.store.target_summary
            badge = self.store.loop_badge
            paused = self.store.paused
            fline = self.store.footer_engine_line
        clock = self.store.clock_line()

        left_markup = (
            "[bold #FED7AA]◊ INFERA[/] [#3A3F4D]│[/] "
            r"[bold #F5F6F8]\[1] Discovery[/]  "
            f"[#8E95A3]\\[2] Graph ({n_inq:,})[/]  "
            f"[#8E95A3]\\[3] Breakthroughs ({n_bt})[/]"
        )
        b_col = "#FDBA74" if paused else "#A7F3D0"
        p_lbl = r"\[p] resume" if paused else r"\[p] pause"
        target = target[: 46 if self.size.width >= 148 else 30]
        right_markup = (
            f"[#D0D4DD]{escape(target)}[/]   [bold {b_col}]{escape(badge)}[/]   [#A6AEBC]{p_lbl}[/]"
        )

        self.query_one("#header-left", Static).update(left_markup)
        self.query_one("#header-right", Static).update(right_markup)

        self.query_one("#footer-left", Static).update(
            self._pick(
                r"[bold #F5F6F8]\[1-3][/] [#8E95A3]tabs[/]   [bold #F5F6F8]\[f/F1-F3][/] [#8E95A3]fronts[/]   "
                r"[bold #F5F6F8]\[c][/] [#8E95A3]collapse[/]   [bold #F5F6F8]\[y/n][/] [#8E95A3]gate[/]   "
                r"[bold #F5F6F8]\[d][/] [#8E95A3]diff[/]   [bold #F5F6F8]\[/][/] [#8E95A3]command[/]   "
                r"[bold #F5F6F8]\[p][/] [#8E95A3]pause[/]",
                r"[bold #F5F6F8]\[1-3][/] [#8E95A3]tabs[/]  [bold #F5F6F8]\[f][/] [#8E95A3]fronts[/]  "
                r"[bold #F5F6F8]\[c][/] [#8E95A3]collapse[/]  [bold #F5F6F8]\[y/n][/] [#8E95A3]gate[/]  "
                r"[bold #F5F6F8]\[/][/] [#8E95A3]cmd[/]",
            )
        )
        # The clock replaces the static engine line only once a real run is going,
        # so "how long will this take" is always answerable at a glance.
        self.query_one("#footer-right", Static).update(
            f"[#A6AEBC]{escape(clock or fline)}[/]"
        )
        pills = (
            "/front approve all   /ask scientist   /compare   "
            "/domain chip   /domain bio   /domain quant"
            if self._left_cols >= _NARROW_PANE_COLS
            else "/front approve all   /ask scientist   /compare   /domain chip"
        )
        self.query_one("#repl-pills", Static).update(f"[#8E95A3]{pills}[/]")

    def _render_front_bar(self) -> None:
        with self.store.lock:
            fronts = [(f.idx, f.short_name) for f in self.store.fronts]
            sel = self.store.selected_front
            meta = self.store.session_meta
        if self._left_cols < 76:
            meta = meta.split(" · ")[-1]
        self.query_one("#front-meta-right", Static).update(f"[#8E95A3]{escape(meta)}[/]")
        sig = (tuple(fronts), sel)
        if sig == self._front_sig:
            return
        self._front_sig = sig
        bar = self.query_one("#front-tabs-left", Horizontal)
        bar.remove_children()
        self._btn_to_front.clear()
        self._widget_gen += 1
        gen = self._widget_gen
        if not fronts:
            bid = f"btn-front-{gen}-1"
            bar.mount(Button(r"\[F1] Discovery", id=bid, classes="front-tab-btn -active"))
            self._btn_to_front[bid] = 1
            return
        for idx, short in fronts:
            bid = f"btn-front-{gen}-{idx}"
            cls = "front-tab-btn -active" if idx == sel else "front-tab-btn"
            bar.mount(Button(f"\\[F{idx}] {short}", id=bid, classes=cls))
            self._btn_to_front[bid] = idx

    def _render_stream(self, *, force: bool = False) -> None:
        with self.store.lock:
            sel = self.store.selected_front
            blocks = [b for b in self.store.blocks if b.front_idx == sel] or list(self.store.blocks[-5:])
            sig = tuple(
                (
                    b.block_id,
                    b.collapsed,
                    b.active,
                    b.awaiting_gate,
                    b.thinking_label,
                    b.meta_right,
                    b.fanout,
                    b.fanout_done,
                    len(b.tools),
                    b.narrative,
                )
                for b in blocks
            )
            snap = list(blocks)

        if not force and sig == self._stream_sig:
            return
        self._stream_sig = sig

        scroll = self.query_one("#session-scroll", VerticalScroll)
        scroll.remove_children()
        self._btn_to_block.clear()
        self._row_to_block.clear()
        self._widget_gen += 1

        if not snap:
            scroll.mount(
                Static("[#8E95A3]Waiting for Explorer / Scientist opening pass...[/]", classes="agent-block")
            )
            return

        for blk in snap:
            scroll.mount(self._build_agent_block(blk))
        if any(b.active for b in snap):
            scroll.call_after_refresh(scroll.scroll_end, animate=False)

    def _build_agent_block(self, blk: AgentBlock) -> Vertical:
        rhex = _COLOR_HEX.get(blk.role_color, "#F5F6F8")
        if blk.active:
            if blk.fanout > 1:
                label = f"{blk.fanout_done}/{blk.fanout} batches read"
            else:
                label = blk.thinking_label[: 20 if self._narrow else 30]
            th = f" · {escape(label)}" if label else ""
            meta = f"[bold #A7F3D0]●[/] [#A7F3D0]active{th}[/]"
        elif blk.awaiting_gate:
            meta = "[#FBCFE8]awaiting gate[/]"
        else:
            meta = f"[#8E95A3]{escape(blk.meta_right)}[/]"

        head_children: List[object] = [
            Static(
                f"[bold {rhex}]{escape(blk.role)}[/] [#3A3F4D]·[/] [bold {rhex}]{escape(blk.subtitle)}[/]",
                classes="row-left",
            ),
            Static(meta, classes="row-right"),
        ]
        if blk.tools:
            btn_id = f"btn-blk-{self._widget_gen}-{len(self._btn_to_block)}"
            self._btn_to_block[btn_id] = blk.block_id
            lbl = r"\[expand]" if blk.collapsed else r"\[collapse]"
            head_children.append(Button(lbl, id=btn_id, classes="collapse-btn"))

        body_widgets: List[object] = [Horizontal(*head_children, classes="agent-head-row")]
        if blk.collapsed:
            summ = blk.collapsed_summary or blk.narrative or f"{len(blk.tools)} tool step(s) collapsed"
            body_widgets.append(Static(escape(summ), classes="agent-summary"))
        else:
            if blk.tools:
                rows = []
                for t in blk.tools[-4:]:
                    pfx = "edit>" if t.kind == "edit" else ("bash$" if t.kind == "bash" else "tool>")
                    bhex = _COLOR_HEX.get(t.right_color, "#8E95A3")
                    row_kids: List[object] = [
                        Static(f"[#8E95A3]{pfx}[/] [#D0D4DD]{escape(t.text)}[/]", classes="trace-left")
                    ]
                    if t.right_badge:
                        row_kids.append(Static(f"[{bhex}]{escape(t.right_badge)}[/]", classes="trace-right"))
                    rows.append(Horizontal(*row_kids, classes="trace-row"))
                body_widgets.append(Vertical(*rows, classes="trace-well"))
            if blk.narrative:
                cls = "agent-narrative -dim" if blk.active else "agent-narrative"
                body_widgets.append(Static(escape(blk.narrative), classes=cls))
        return Vertical(*body_widgets, classes="agent-block")

    def _render_gate(self) -> None:
        with self.store.lock:
            gates = list(self.store.gates)
        card = self.query_one("#gate-card", Vertical)
        pending = next((g for g in gates if g.status == "pending"), None)
        if pending is None:
            card.add_class("hidden")
            return
        card.remove_class("hidden")
        self.query_one("#gate-title", Static).update(
            f"[bold #D8B4FE]GATE[/] [#3A3F4D]·[/] [bold #D8B4FE]Approve Front F{pending.front_idx} "
            f"({escape(pending.front_name)})[/]"
        )
        self.query_one("#gate-status", Static).update("[#8E95A3]awaiting input[/]")
        self.query_one("#gate-question", Static).update(f"Question: {escape(pending.question)}")

    def _render_live_runs(self) -> None:
        with self.store.lock:
            runs = [r for r in self.store.runs if not r.is_baseline and r.state in ("LIVE", "GATE")][:3]
            if not runs:
                runs = [r for r in self.store.runs if not r.is_baseline][:2]
            snap = [
                (r.exp_id, r.name, r.front_tag, r.dot_color, r.step, r.total_steps,
                 r.state, r.telemetry_line, r.watchdog_line)
                for r in runs
            ]
            hz = "12.5Hz live vector" if not self.store.live else "live event stream"
        runs_caption = f"watchdog · {hz}" if self._right_cols >= 46 else "watchdog"
        self.query_one("#runs-head-right", Static).update(
            f"[#BAE6FD]●[/] [#8E95A3]{runs_caption}[/]"
        )

        # Each card is three lines plus a spacer; show only what actually fits so
        # the pane never clips a run halfway through its watchdog line.
        # Derive the card budget from the column's height, not the pane's own:
        # the pane is auto-sized, so measuring it would feed trimming back into
        # itself and collapse to a single card.
        keep = self._run_cards
        if keep > 0:
            if len(snap) > keep:
                gated = [c for c in snap if c[6] == "GATE"]
                snap = (snap[: keep - len(gated)] + gated) if gated else snap[:keep]

        sig = (tuple(snap), self._narrow)
        if sig == self._runs_sig:
            return
        self._runs_sig = sig

        box = self.query_one("#live-runs-box", Vertical)
        box.remove_children()
        if not snap:
            box.mount(Static("[#8E95A3]No sandbox experiments dispatched yet.[/]", classes="run-sub"))
            return
        for idx, (eid, name, ftag, dcol, step, total, state, tline, wline) in enumerate(snap):
            dhex = _COLOR_HEX.get(dcol, "#BAE6FD")
            dot = "○" if state == "GATE" else "●"
            if state == "GATE":
                prog = r"[bold #FBCFE8]\[AWAITING GATE][/]"
            else:
                pct = int(round(100.0 * step / max(1, total)))
                prog = f"[bold {dhex}]{step:,} / {total:,} ({pct}%)[/]"
            kids: List[object] = [
                Horizontal(
                    Static(
                        f"[{dhex}]{dot}[/] [bold #F5F6F8]{escape(name)}[/] [#3A3F4D]·[/] "
                        f"[bold #F5F6F8]{escape(ftag)}[/] [#8E95A3]({escape(eid)})[/]",
                        classes="row-left",
                    ),
                    Static(prog, classes="row-right"),
                    classes="run-top-row",
                )
            ]
            if tline:
                kids.append(Static(escape(tline), classes="run-sub"))
            if wline:
                kids.append(Static(escape(wline), classes="run-watch"))
            cls = "run-card -last" if idx == len(snap) - 1 else "run-card"
            box.mount(Vertical(*kids, classes=cls))

    # -- 02 LIVE RESULTS, dynamically shaped to the data ----------------

    def _pack_results_sections(self) -> Dict[str, int]:
        """Decide which results sections appear, and how many rows each gets.

        Every section that has data behind it is shown, in priority order,
        until the pane runs out of rows — the panel is a composition, not a
        single chosen view. The table is first because it is the densest thing
        per row; the plot well next because a trajectory is the point of a
        running experiment; prose last, unless nothing numeric exists yet, in
        which case it takes the whole pane.
        """
        want = self.store.results_available()
        rows = self._results_body_rows
        cols = self._right_cols
        plan: Dict[str, int] = {}
        if rows <= 0:
            return plan

        # Route standalone custom visuals into the primary plot well when no
        # trajectory curve exists; otherwise pair them side-by-side when wide.
        has_traj = "chart" in want
        has_vis = "visual" in want
        if has_vis and not has_traj:
            want["chart"] = want.pop("visual")
            has_traj = True
            has_vis = False

        secondary_kind = "visual" if has_vis else ("matrix" if "matrix" in want else "")
        side_by_side = cols >= 56 and has_traj and bool(secondary_kind)
        if side_by_side:
            want.pop(secondary_kind, None)

        footer = 1 if rows >= 13 else 0
        budget = rows - footer

        if "prose" in want and len(want) == 1:
            plan["prose"] = budget
            plan["footer"] = footer
            return plan

        for name in ("table", "chart", "visual", "matrix", "prose"):
            need = want.get(name)
            if need is None or budget < need:
                continue
            if name == "table":
                take = min(7, max(need, budget - sum(
                    want.get(k, 0) for k in ("chart", "visual", "matrix", "prose"))))
            elif name in ("chart", "visual", "matrix"):
                # Give the plot the slack: a taller plot is strictly more
                # readable, whereas extra table rows are just more baselines.
                take = min(budget - want.get("prose", 0) if "prose" in want else budget,
                           max(need, budget - sum(
                               want.get(k, 0) for k in ("visual", "matrix", "prose") if k != name)))
            else:
                take = budget
            take = max(need, min(take, budget))
            plan[name] = take
            budget -= take
        plan["side_by_side"] = int(side_by_side)
        plan["footer"] = footer
        return plan

    def _apply_results_layout(self, plan: Dict[str, int]) -> None:
        if plan == self._layout_mode:
            return
        self._layout_mode = dict(plan)

        table = self.query_one("#results-table-box", Vertical)
        well = self.query_one("#dual-viz-well", Vertical)
        prose = self.query_one("#results-narrative", VerticalScroll)
        footer = self.query_one("#viz-well-footer", Horizontal)
        traj = self.query_one("#traj-col", Vertical)
        matrix = self.query_one("#matrix-col", Vertical)

        table.set_class("table" not in plan, "hidden")
        if "table" in plan:
            table.styles.height = plan["table"]

        well_rows = plan.get("chart", 0) or plan.get("visual", 0) or plan.get("matrix", 0)
        well.set_class(not well_rows, "hidden")
        if well_rows:
            well.styles.height = well_rows
        traj.set_class("chart" not in plan, "hidden")
        matrix.set_class(not (plan.get("side_by_side") or "matrix" in plan or "visual" in plan), "hidden")

        prose.set_class("prose" not in plan, "hidden")
        if "prose" in plan:
            prose.styles.height = plan["prose"]
        footer.set_class(not plan.get("footer"), "hidden")

    def _render_live_results(self, *, force: bool = False) -> None:
        plan = self._pack_results_sections()
        self._apply_results_layout(plan)

        with self.store.lock:
            headline = self.store.headline_result
            hdelta = self.store.headline_delta
            c_cand, c_prim, c_sec = self.store.col_candidate, self.store.col_primary, self.store.col_secondary
            lower_better = self.store.plot_lower_is_better
            # Rank candidates above references and best-first, so the row that
            # gets cut on a short terminal is always the least interesting one.
            ranked = sorted(
                (r for r in self.store.runs if r.state != "GATE"),
                key=lambda r: (
                    1 if r.is_baseline else 0,
                    0 if r.state == "DONE" else 1,
                    r.primary_val if lower_better else -r.primary_val,
                ),
            )
            candidates = [
                (r.exp_id, r.name, r.is_baseline, r.primary_fmt, r.secondary_fmt, r.state)
                for r in ranked
            ]
            ptitle, phoriz = self.store.plot_title, self.store.plot_horizon
            vis = self.store.per_front_visuals.get(self.store.selected_front, self.store.visual)
            mat = self.store.per_front_matrices.get(self.store.selected_front, self.store.matrix)
            has_series = any(len(r.series_y) >= 2 for r in self.store.runs)
            if not has_series and (vis.path or vis.svg):
                ptitle, phoriz = vis.title, vis.subtitle
            if has_series and (vis.path or vis.svg):
                mtitle, mbound = vis.title, vis.subtitle
            else:
                mtitle, mbound = mat.title, mat.bound_label
            wleft, wright = self.store.well_footer_left, self.store.well_footer_right

        # Row budget comes from _layout_right_column, which owns the vertical
        # split; measuring the table here would feed its own size back in.
        shown = candidates[: max(2, plan.get("table", 4) - 2)]


        dmk = f" [bold #A7F3D0]{escape(hdelta)}[/]" if hdelta else ""
        self.query_one("#results-headline", Static).update(
            f"[bold #F5F6F8]{escape(headline)}[/]{dmk}"
        )
        self.query_one("#traj-title", Static).update(escape(ptitle.upper()))
        self.query_one("#traj-horizon", Static).update(escape(phoriz.upper()))
        mat_cols = max(10, self._right_cols - 40)
        self.query_one("#mat-title", Static).update(
            escape(mtitle.upper()[: max(6, mat_cols - len(mbound) - 2)]))
        self.query_one("#mat-bound", Static).update(f"[#BAE6FD]{escape(mbound)}[/]")
        self.query_one("#well-foot-left", Static).update(f"[#D0D4DD]{escape(wleft)}[/]")
        self.query_one("#well-foot-right", Static).update(f"[#8E95A3]{escape(wright)}[/]")

        if "prose" in plan:
            self._render_results_narrative(force=force)
        if "table" not in plan:
            return

        sig = (c_cand, c_prim, c_sec, tuple(shown))
        if not force and sig == self._results_sig:
            return
        self._results_sig = sig

        tbox = self.query_one("#results-table-box", Vertical)
        tbox.remove_children()
        tbox.mount(
            Horizontal(
                Static(escape(c_cand), classes="col-cand"),
                Static(escape(c_prim), classes="col-prim"),
                Static(escape(c_sec), classes="col-sec"),
                Static("STATE", classes="col-st"),
                classes="res-head-row",
            )
        )
        for eid, name, is_base, pfmt, sfmt, state in shown:
            lbl = escape(name) if is_base else f"{escape(name)} [#8E95A3]({escape(eid)})[/]"
            if state == "DONE":
                lbl_mk, p_mk = f"[bold #F5F6F8]{lbl}[/]", f"[bold #A7F3D0]{escape(pfmt)}[/]"
                s_mk, st_mk = f"[bold #F5F6F8]{escape(sfmt)}[/]", "[bold #A7F3D0]DONE[/]"
            elif state == "LIVE":
                lbl_mk, p_mk = f"[#F5F6F8]{lbl}[/]", f"[#D0D4DD]{escape(pfmt)}[/]"
                s_mk, st_mk = f"[#D0D4DD]{escape(sfmt)}[/]", "[bold #BAE6FD]LIVE[/]"
            else:
                lbl_mk, p_mk = f"[#8E95A3]{lbl}[/]", f"[#8E95A3]{escape(pfmt)}[/]"
                s_mk, st_mk = f"[#8E95A3]{escape(sfmt)}[/]", "[#8E95A3]REF[/]"
            tbox.mount(
                Horizontal(
                    Static(lbl_mk, classes="col-cand"),
                    Static(p_mk, classes="col-prim"),
                    Static(s_mk, classes="col-sec"),
                    Static(st_mk, classes="col-st"),
                    classes="res-row",
                )
            )

    def _render_results_narrative(self, *, force: bool = False) -> None:
        rows = self.store.narrative_rows(limit=6)
        sig = tuple((a, l, t[:80]) for a, l, t in rows)
        if not force and sig == self._narr_sig:
            return
        self._narr_sig = sig
        box = self.query_one("#results-narrative", VerticalScroll)
        box.remove_children()
        if not rows:
            box.mount(Static("[#8E95A3]No agent output on this front yet.[/]", classes="narr-body"))
            return
        for accent, label, text in rows:
            ahex = _COLOR_HEX.get(accent, "#BAE6FD")
            box.mount(Static(f"[bold {ahex}]{escape(label)}[/]", classes="narr-head"))
            box.mount(Static(escape(text), classes="narr-body"))

    def _render_compute_cost(self) -> None:
        with self.store.lock:
            cost = self.store.cost_usd
            budget = max(1.0, self.store.budget_usd)
            hw = self.store.hardware_summary
            cbreak = self.store.cost_breakdown
            fronts = [
                (f.idx, f.short_name, f.color, f.compute_label, f.cost_usd, f.progress_ratio, f.gated)
                for f in self.store.fronts[:4]
            ]
            n_bt = max(1, len(self.store.breakthroughs))

        pct_b = 100.0 * cost / budget
        per_out = cost / n_bt
        self.query_one("#cost-headline", Static).update(
            f"[bold #F5F6F8]${cost:.2f}[/] [#8E95A3]/ ${budget:.2f} ({pct_b:.1f}%) ·[/] "
            f"[#D0D4DD]${per_out:.2f} / out[/]"
        )
        # Drop trailing breakdown terms rather than letting the hardware line,
        # which carries more signal, get eaten by an ellipsis.
        while len(hw) + len(cbreak) + 2 > self._right_cols and " · " in cbreak:
            cbreak = cbreak.rsplit(" · ", 1)[0]
        self.query_one("#cost-hw", Static).update(f"[#D0D4DD]{escape(hw)}[/]")
        self.query_one("#cost-break", Static).update(f"[#8E95A3]{escape(cbreak)}[/]")

        sig = tuple(fronts)
        if sig == self._cost_sig:
            return
        self._cost_sig = sig

        cbox = self.query_one("#cost-bars-box", Vertical)
        cbox.remove_children()
        for fidx, short, color, clbl, fcost, prog, gated in fronts:
            filled = max(1, min(12, int(round(prog * 12))))
            bhex = _COLOR_HEX.get(color, "#BAE6FD")
            bar = f"[{bhex}]{'█' * filled}[/][#1C1F28]{'░' * (12 - filled)}[/]"
            tag = "gated" if gated else f"{int(round(prog * 100))}%"
            cbox.mount(
                Horizontal(
                    Static(f"F{fidx} {escape(short[:16])}", classes="cost-name"),
                    Static(bar, classes="cost-bar"),
                    Static(f"{escape(clbl)} · ${fcost:.2f} ({tag})", classes="cost-meta"),
                    classes="cost-bar-row",
                )
            )

    # ------------------------------------------------------------------
    # Actions, mouse clicks & slash-command REPL
    # ------------------------------------------------------------------

    def action_switch_tab(self, tab_name: str) -> None:
        if tab_name == "graph":
            self.notify("Graph tab will render Trackinizer directly", title="Deferred")
            return
        if tab_name == "breakthroughs":
            self.notify("Breakthroughs panel deferred", title="Deferred")
            return
        with self.store.lock:
            self.store.active_tab = "engine"
            self.store.version += 1
        self._sync_ui(force=True)

    def action_select_front(self, idx: int) -> None:
        with self.store.lock:
            if not self.store.fronts or 1 <= idx <= max(4, len(self.store.fronts)):
                self.store.selected_front = idx
                self.store.version += 1
                self.store.chart_version += 1
        self._sync_ui(force=False)

    def action_cycle_front(self) -> None:
        with self.store.lock:
            n = max(1, len(self.store.fronts))
            self.store.selected_front = (self.store.selected_front % n) + 1
            self.store.version += 1
            self.store.chart_version += 1
        self._sync_ui(force=False)

    def action_toggle_collapse(self) -> None:
        with self.store.lock:
            sel = self.store.selected_front
            targets = [b for b in self.store.blocks if b.front_idx == sel and b.tools]
            if not targets:
                targets = [b for b in self.store.blocks if b.front_idx == sel]
            if targets:
                new_state = not all(b.collapsed for b in targets)
                for b in targets:
                    b.collapsed = new_state
                self.store.version += 1
        self._sync_ui(force=False)

    def _toggle_single_block(self, block_id: str) -> None:
        with self.store.lock:
            for b in self.store.blocks:
                if b.block_id == block_id:
                    b.collapsed = not b.collapsed
                    self.store.version += 1
                    break
        self._sync_ui(force=False)

    def action_approve_gate(self) -> None:
        msg = self.store.decide_current_gate(True)
        if msg:
            self.notify(msg, title="Front Gate")
        self._sync_ui(force=False)

    def action_override_gate(self) -> None:
        msg = self.store.decide_current_gate(False)
        if msg:
            self.notify(msg, title="Front Gate", severity="warning")
        self._sync_ui(force=False)

    def action_toggle_pause(self) -> None:
        with self.store.lock:
            self.store.paused = not self.store.paused
            if "AUTO" in self.store.loop_badge and self.store.paused:
                self.store.loop_badge = self.store.loop_badge.replace("AUTO", "PAUSED")
            elif "PAUSED" in self.store.loop_badge and not self.store.paused:
                self.store.loop_badge = self.store.loop_badge.replace("PAUSED", "AUTO")
            paused = self.store.paused
            self.store.version += 1
        if self._pause_callback is not None:
            self._pause_callback(paused)
        self._sync_ui(force=False)

    def action_focus_repl(self) -> None:
        self.query_one("#repl-input", Input).focus()

    def action_unfocus_repl(self) -> None:
        self.set_focus(None)

    def action_inspect_diff(self) -> None:
        with self.store.lock:
            sel = self.store.selected_front
            title, body, lexer = f"Front F{sel} · Latest Edit", "", "diff"
            for b in reversed(self.store.blocks):
                if b.front_idx != sel:
                    continue
                for t in reversed(b.tools):
                    if t.diff_text:
                        title = f"Front F{sel} · {t.file_path or t.text}"
                        body = t.diff_text
                        break
                if body:
                    break
        self.push_screen(ArtifactDiffModal(title, body, lexer=lexer))

    def action_quit_app(self) -> None:
        self.exit()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid == "btn-gate-approve":
            self.action_approve_gate()
        elif bid == "btn-gate-override":
            self.action_override_gate()
        elif bid in self._btn_to_block:
            self._toggle_single_block(self._btn_to_block[bid])
        elif bid in self._btn_to_front:
            self.action_select_front(self._btn_to_front[bid])

    def on_click(self, event) -> None:
        """Clicking anywhere on an agent header toggles that block.

        The ``[collapse]`` button is only 10 cells wide; making the whole header
        row a hit target means collapse still works when the terminal is too
        narrow to show the button's label in full.
        """
        widget = getattr(event, "widget", None)
        while widget is not None and widget is not self.screen:
            if isinstance(widget, Button):
                return
            classes = getattr(widget, "classes", frozenset())
            if "agent-head-row" in classes:
                for child in widget.children:
                    if isinstance(child, Button) and child.id in self._btn_to_block:
                        self._toggle_single_block(self._btn_to_block[child.id])
                        return
                return
            widget = widget.parent

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id != "repl-input":
            return
        cmd = event.value.strip()
        event.input.value = ""
        self.set_focus(None)
        if cmd:
            self.execute_repl_command(cmd)

    def execute_repl_command(self, raw: str) -> None:
        parts = raw.strip().split()
        head = parts[0].lower()

        if head == "/front" and len(parts) >= 2:
            sub = parts[1].lower()
            target = parts[2] if len(parts) >= 3 else ""
            if sub == "approve":
                msg = self.store.decide_current_gate(True, target=target) or "No pending front gate."
                self.notify(msg, title="infera>")
            elif sub in ("override", "reject"):
                msg = self.store.decide_current_gate(False, target=target) or "No pending front gate."
                self.notify(msg, title="infera>", severity="warning")
            elif sub.lstrip("f").isdigit():
                self.action_select_front(int(sub.lstrip("f")))
            self._sync_ui(force=False)
            return

        if head == "/domain" and len(parts) >= 2:
            dom = parts[1].lower()
            self.store.load_domain_showcase(dom)
            self.demo_mode = True
            self._stream_sig = self._runs_sig = self._results_sig = None
            self._cost_sig = self._front_sig = self._narr_sig = None
            self._layout_mode = {}
            self.notify(f"Switched live telemetry preset to: {dom.upper()}", title="infera>")
            self._sync_ui(force=True)
            return

        if head == "/compare":
            with self.store.lock:
                non_ref = [r for r in self.store.runs if not r.is_baseline and r.primary_fmt != "—"]
                refs = [r for r in self.store.runs if r.is_baseline]
                msg = (
                    f"{non_ref[0].name} ({non_ref[0].primary_fmt}, {non_ref[0].secondary_fmt}) "
                    f"vs {refs[0].name} ({refs[0].primary_fmt})"
                    if non_ref and refs
                    else self.store.headline_result
                )
            self._append_operator_block("COMPARE", msg, "sky")
            return

        if head == "/ask" and len(parts) >= 2:
            role = parts[1].upper()
            question = " ".join(parts[2:]) or "Explain current mechanism & falsification margin."
            with self.store.lock:
                self.store.steering_notes.append(f"[OPERATOR -> {role}]: {question}")
            self._append_operator_block(f"OPERATOR → {role}", question, "lilac")
            return

        if head == "/view":
            mode = (parts[1].lower() if len(parts) >= 2 else "auto")
            if mode not in ("auto", "table", "chart", "matrix", "narrative", "text"):
                self.notify(f"Unknown view {mode!r}; use auto|table|chart|matrix|text",
                            title="infera>", severity="warning")
                return
            with self.store.lock:
                self.store.view_override = "" if mode == "auto" else (
                    "narrative" if mode == "text" else mode)
                self.store.version += 1
            self._layout_mode = ()
            self.notify(f"02 LIVE RESULTS view: {mode.upper()}", title="infera>")
            self._sync_ui(force=True)
            return

        if head in ("/pause", "/resume"):
            self.action_toggle_pause()
            return

        with self.store.lock:
            self.store.steering_notes.append(raw)
        self._append_operator_block("OPERATOR", raw, "brand")

    def _append_operator_block(self, label: str, text: str, color: str) -> None:
        with self.store.lock:
            self.store.blocks.append(
                AgentBlock(
                    block_id=f"op-{len(self.store.blocks)+1}",
                    front_idx=self.store.selected_front,
                    role=label,
                    subtitle="Interactive REPL Note",
                    role_color=color,
                    meta_right=time.strftime("%H:%M:%S"),
                    narrative=text,
                    collapsed_summary=text[:120],
                )
            )
            self.store.version += 1
        self._sync_ui(force=False)


def run_tui(
    *,
    store: Optional[TUIStore] = None,
    demo_mode: bool = False,
    initial_domain: str = "ml",
    tick_interval: float = 1.2,
    background_runner: Optional[Callable[[TUIStore], None]] = None,
    pause_callback: Optional[Callable[[bool], None]] = None,
) -> None:
    app = InferaTUIApp(
        store=store,
        demo_mode=demo_mode,
        initial_domain=initial_domain,
        tick_interval=tick_interval,
        background_runner=background_runner,
        pause_callback=pause_callback,
    )
    app.run()


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="infera-tui", description="Launch the pure Infera Discovery TUI")
    parser.add_argument("--demo", action="store_true", default=True, help="Run calm live multi-domain showcase")
    parser.add_argument("--domain", choices=("ml", "chip", "bio", "quant"), default="ml")
    parser.add_argument("--tick", type=float, default=1.2, help="Demo tick interval in seconds (default: 1.2)")
    args = parser.parse_args(argv)
    run_tui(demo_mode=args.demo, initial_domain=args.domain, tick_interval=args.tick)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
