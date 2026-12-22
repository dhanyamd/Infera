"""Thread-safe reactive state & multi-domain models for the Infera TUI.

Preserves the exact visual hierarchy of ``code.html`` while generalizing every
slot cleanly across Inventions, Root-Cause Diagnoses, Empirical/Theoretical
Discoveries, and Leak/Confound Audits in ML, Chip Design, Bio/Pharma, and Quant.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple


# Keys that make an event an actual metric/visual payload rather than an empty tick.
_TELEMETRY_KEYS = (
    "step", "total_steps", "total", "primary", "primary_fmt", "loss", "val_loss",
    "secondary_fmt", "speed", "state", "telemetry_line", "watchdog", "matrix_2d",
    "delta", "sharpe", "ic50", "droop",
    "visual_path", "image_path", "figure_path", "plot_path", "svg_path", "svg",
)


@dataclass
class ToolItem:
    """Single high-signal action inside an agent's collapsible trace well."""

    kind: str  # "tool" | "edit" | "bash"
    text: str
    right_badge: str = ""
    right_color: str = "muted"  # "mint" | "rose" | "sky" | "lilac" | "muted"
    file_path: str = ""
    diff_text: str = ""


@dataclass
class AgentBlock:
    """One agent turn/pass inside a front's deep session stream."""

    block_id: str
    front_idx: int  # 1-based front lane
    role: str  # RESEARCHER | SCIENTIST | PLANNER | CODER | CRITIC | DISCOVERY | DIAGNOSIS | AUDIT
    subtitle: str
    role_color: str  # "lilac" | "sky" | "ink" | "mint" | "rose" | "amber"
    meta_right: str = ""
    active: bool = False
    awaiting_gate: bool = False
    tools: List[ToolItem] = field(default_factory=list)
    narrative: str = ""
    collapsed_summary: str = ""
    collapsed: bool = False
    started_at: float = field(default_factory=time.monotonic)
    thinking_label: str = ""
    fanout: int = 1
    """How many identical parallel workers this block stands for.

    The Explorer dispatches one reader per cluster, which produced one
    indistinguishable stream block per reader — ten rows of
    'CLUSTER_READER - initializing context' that pushed every real turn off
    screen. They collapse into a single block with a running count instead.
    """
    fanout_done: int = 0


@dataclass
class LiveRunItem:
    """One row in ``01 Live Runs`` and ``02 Live Results``."""

    exp_id: str
    front_idx: int
    front_tag: str
    name: str
    dot_color: str  # "sky" | "lilac" | "mint" | "rose" | "silver"
    step: int = 0
    total_steps: int = 100
    state: str = "LIVE"  # "LIVE" | "DONE" | "GATE" | "REF" | "FAIL"
    telemetry_line: str = ""
    watchdog_line: str = ""
    primary_val: float = 0.0
    primary_fmt: str = ""
    secondary_fmt: str = ""
    is_baseline: bool = False
    dashed: bool = False
    series_x: List[float] = field(default_factory=list)
    series_y: List[float] = field(default_factory=list)
    band_half: float = 0.0


@dataclass
class Matrix2DState:
    """State for the right-hand 5-column 2D diagnostic heatmap in ``02 Live Results``."""

    title: str = "Diagnostic Matrix"
    bound_label: str = "[0.88, 1.04]"
    col_headers: List[str] = field(default_factory=lambda: ["S1", "S2", "S3", "S4", "S5"])
    summary_header: str = "max"
    row_labels: List[str] = field(default_factory=lambda: ["L01", "L06", "L12", "L18", "L24"])
    values: List[List[float]] = field(default_factory=list)  # normalized [0, 1] or raw
    row_summaries: List[str] = field(default_factory=list)
    vmin: float = 0.65
    vmax: float = 1.04
    scale_min_label: str = "0.65"
    scale_max_label: str = "1.04 bound"


@dataclass
class VisualArtifactState:
    """State for any free-form figure/diagram (`.png`/`.svg`/SVG text) in ``02 Live Results``."""

    title: str = ""
    subtitle: str = ""
    path: str = ""
    svg: str = ""
    updated_at: float = 0.0


@dataclass
class BreakthroughItem:
    """Verified outcome in Tab ``[3] Breakthroughs`` (Invention, Diagnosis, Discovery, Audit)."""

    idx: int
    code: str  # "INV-01" | "DIAG-01" | "DISC-01" | "AUD-01"
    kind: str  # "INVENTION" | "DIAGNOSIS" | "DISCOVERY" | "AUDIT"
    accent: str  # "mint" | "sky" | "lilac" | "amber"
    name: str
    exp_id: str
    badge_right: str
    header_meta: str
    one_liner: str
    metric_left: str
    metric_right: str
    section_heading: str
    mechanism_text: str
    matrix_heading: str = ""
    matrix_cols: Tuple[str, str, str, str] = ("CANDIDATE", "PRIMARY", "SECONDARY", "DELTA")
    matrix_rows: List[Tuple[str, str, str, str, str]] = field(default_factory=list)
    artifact_path: str = ""
    artifact_badge: str = ""
    artifact_code: str = ""
    full_diff: str = ""


@dataclass
class GraphNodeBox:
    """Node card rendered in Tab ``[2] Graph Explorer``."""

    handle: str
    top_label: str
    bottom_label: str
    col: int  # 0..3 layered column
    row: int  # vertical slot
    border_color: str = "#22252E"
    top_color: str = "#D0D4DD"
    bottom_color: str = "#F5F6F8"
    dashed: bool = False
    raw_record: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GraphEdgeArrow:
    """Directed edge rendered in Tab ``[2] Graph Explorer``."""

    src: str
    dst: str
    color: str = "#8E95A3"
    dashed: bool = False
    kind: str = ""


@dataclass
class GateItem:
    """Pending front approval request."""

    front_idx: int
    front_handle: str
    front_name: str
    question: str
    estimate: str = "full autonomous wave"
    status: str = "pending"  # "pending" | "approved" | "overridden"


@dataclass
class FrontLane:
    """One parallel research front lane ``[F1..Fk]``."""

    idx: int
    handle: str
    short_name: str
    color: str  # "sky" | "lilac" | "rose" | "mint"
    compute_label: str = "local / modal"
    cost_usd: float = 0.0
    progress_ratio: float = 0.0
    gated: bool = False


class TUIStore:
    """Central thread-safe state store backing the 10-20 Hz live TUI."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.version: int = 1
        self.chart_version: int = 1
        self.graph_version: int = 1

        self.domain: str = "ml"
        self.target_summary: str = "Target: Autonomous Graph Discovery & Falsification"
        self.loop_badge: str = "[AUTO · ROUND 1/1]"
        self.paused: bool = False
        self.active_tab: str = "engine"  # "engine" | "graph" | "breakthroughs"
        self.selected_front: int = 1
        self.selected_breakthrough: int = 1
        self.session_meta: str = "deep session · 6 agents"

        # Metrics & table schema for 02 Live Results
        self.headline_result: str = "Initializing..."
        self.headline_delta: str = ""
        self.col_candidate: str = "CANDIDATE"
        self.col_primary: str = "METRIC"
        self.col_secondary: str = "SPEED"
        self.plot_title: str = "Primary Trajectory"
        self.plot_horizon: str = "steps"
        self.plot_y_min: float = 2.10
        self.plot_y_max: float = 2.42
        self.plot_lower_is_better: bool = True
        self.well_footer_left: str = "Awaiting verified belief promotion"
        self.well_footer_right: str = "Critic & null controls armed"

        # Compute & Cost (03)
        self.cost_usd: float = 0.0
        self.budget_usd: float = 50.0
        self.hardware_summary: str = "Local Sandbox + Modal GPU Ready"
        self.cost_breakdown: str = "GPU $0.00 · CLI $0.00 · Eval $0.00"
        self.footer_engine_line: str = "engine: infera-v0.1 · 0 inquiries · 0 breakthroughs promoted"
        self.registry_footer_left: str = "Baselines calibrated per regime"
        self.registry_footer_right: str = "Trackinizer Epistemic Graph"

        self.fronts: List[FrontLane] = []
        self.blocks: List[AgentBlock] = []
        self.runs: List[LiveRunItem] = []
        self.matrix: Matrix2DState = Matrix2DState()
        self.per_front_matrices: Dict[int, Matrix2DState] = {}
        self.visual: VisualArtifactState = VisualArtifactState()
        self.per_front_visuals: Dict[int, VisualArtifactState] = {}
        self.breakthroughs: List[BreakthroughItem] = []
        self.graph_nodes: List[GraphNodeBox] = []
        self.graph_edges: List[GraphEdgeArrow] = []
        self.total_inquiries: int = 0
        self.total_edges: int = 0

        self.gates: List[GateItem] = []
        self._gate_cv = threading.Condition(self.lock)
        self.steering_notes: List[str] = []
        self._tick_count: int = 0
        self._block_alias: Dict[str, str] = {}

        # Run clock. ``live`` flips to True the moment a real campaign event
        # lands, which is what distinguishes an actual run from the showcase.
        self.started_mono: float = time.monotonic()
        self.live: bool = False
        # An agent may name the shape it wants ``02 LIVE RESULTS`` to take;
        # empty means "infer it from the data".
        self.view_override: str = ""
        self.text_panels: List[Tuple[str, str, str]] = []
        self.round_index: int = 0
        self.rounds_total: int = 0
        self.turn_index: int = 0
        self.turns_budget: int = 0
        self._turn_seconds: List[float] = []
        self._last_turn_mono: float = time.monotonic()

    # ------------------------------------------------------------------
    # Run clock — "how long is this going to take?"
    # ------------------------------------------------------------------

    def started_mono_wall(self) -> float:
        """Wall-clock timestamp the run began, for replaying a spooled stream."""
        return time.time() - self.elapsed_seconds()

    def elapsed_seconds(self) -> float:
        return max(0.0, time.monotonic() - self.started_mono)

    def eta_seconds(self) -> Optional[float]:
        """Seconds left, projected from mean observed turn duration.

        Returns ``None`` until at least one turn has completed, because any
        earlier number would be invented rather than measured.
        """
        with self.lock:
            if not self._turn_seconds or self.turns_budget <= 0:
                return None
            remaining = max(0, self.turns_budget - self.turn_index)
            mean = sum(self._turn_seconds) / len(self._turn_seconds)
            rounds_left = max(0, self.rounds_total - self.round_index)
            return mean * (remaining + rounds_left * self.turns_budget)

    def clock_line(self) -> str:
        """One-line, honest answer to how long the engine has left to run."""
        with self.lock:
            if not self.live:
                return ""
            budget, turn = self.turns_budget, self.turn_index
            rnd, rounds = self.round_index, self.rounds_total
        elapsed = _fmt_duration(self.elapsed_seconds())
        eta = self.eta_seconds()
        stop = f"stops after turn {budget}" if budget else "stops when fronts close"
        if rounds > 1:
            stop = f"stops after round {rounds} · turn {budget}"
        if eta is None:
            return f"elapsed {elapsed} · ETA pending first turn · {stop}"
        return (f"elapsed {elapsed} · ETA ~{_fmt_duration(eta)} · "
                f"turn {turn}/{budget} · round {max(1, rnd)}/{max(1, rounds)} · {stop}")

    # ------------------------------------------------------------------
    # Dynamic ``02 LIVE RESULTS`` layout selection
    # ------------------------------------------------------------------

    def results_available(self) -> Dict[str, int]:
        """What the live results panel *could* show, and how much each needs.

        Returns a mapping of section -> minimum rows. The panel is not one of
        these at a time: it shows every section it has data for and room for.
        Absent sections simply have no data behind them yet.

        ``table``   two or more candidates measured on the same metric
        ``chart``   at least one series worth a trajectory
        ``matrix``  a value swept over two axes
        ``prose``   an agent wrote panels because numbers would not carry it
        """
        with self.lock:
            scored = [r for r in self.runs if r.primary_fmt not in ("", "-", "\u2014")]
            with_series = [r for r in self.runs if len(r.series_y) >= 2]
            mat = self.per_front_matrices.get(self.selected_front, self.matrix)
            vis = self.per_front_visuals.get(self.selected_front, self.visual)
            panels = len(self.text_panels)
            blocks = bool(self.blocks)

        out: Dict[str, int] = {}
        if len(scored) >= 2:
            # Header + rule + a row each. Baselines are the comparison, so the
            # table asks for room to show them rather than truncating to the
            # live candidates and leaving the chart's dashed lines unexplained.
            out["table"] = 2 + min(6, len(scored))
        if with_series:
            out["chart"] = 7                       # border + subtitle + 4 plot rows
        if vis.path or vis.svg:
            out["visual"] = 7
        if mat.values:
            out["matrix"] = 7
        if panels:
            out["prose"] = 6
        elif not out and blocks:
            out["prose"] = 6                       # nothing numeric yet
        return out

    def narrative_rows(self, limit: int = 6) -> List[Tuple[str, str, str]]:
        """Recent agent output as ``(accent, label, text)`` for the narrative view.

        Panels an agent published explicitly win over text scraped out of the
        turn stream, so a Critic can put its own verdict on screen verbatim.
        """
        rows: List[Tuple[str, str, str]] = []
        with self.lock:
            if self.text_panels:
                return list(self.text_panels[-limit:])[::-1]
            for blk in reversed(self.blocks):
                body = (blk.narrative or blk.collapsed_summary or "").strip()
                if not body:
                    continue
                rows.append((blk.role_color, f"{blk.role} · F{blk.front_idx}", body))
                if len(rows) >= limit:
                    break
        return rows

    def bump(self, *, chart: bool = False, graph: bool = False) -> None:
        with self.lock:
            self.version += 1
            if chart:
                self.chart_version += 1
            if graph:
                self.graph_version += 1

    # ------------------------------------------------------------------
    # Front-Only Interactive Approval Gate (blocks background runner only)
    # ------------------------------------------------------------------

    def request_front_approval(
        self, handles: Sequence[str], knowledge: Optional[Any] = None
    ) -> Tuple[str, ...]:
        """Pause after Scientist seals fronts until the user approves/overrides."""
        by_id: Dict[str, Dict[str, Any]] = {}
        if knowledge is not None and hasattr(knowledge, "records"):
            by_id = {str(r.get("id")): r for r in knowledge.records}

        colors = ("sky", "lilac", "rose", "mint")
        with self.lock:
            self.fronts.clear()
            self.gates.clear()
            for i, h in enumerate(handles, 1):
                rec = by_id.get(h, {})
                raw_title = str(rec.get("title") or h).strip()
                short = _short_front_title(raw_title, h)
                desc = str(rec.get("description") or rec.get("body") or raw_title).strip()
                first_line = next((ln.strip("#* ") for ln in desc.splitlines() if ln.strip()), raw_title)
                c = colors[(i - 1) % len(colors)]
                self.fronts.append(
                    FrontLane(
                        idx=i,
                        handle=h,
                        short_name=short,
                        color=c,
                        compute_label="autonomous sandbox",
                        gated=True,
                    )
                )
                self.gates.append(
                    GateItem(
                        front_idx=i,
                        front_handle=h,
                        front_name=short,
                        question=first_line[:180],
                        estimate="full autonomous wave (Researcher → Planner → Coder → Critic)",
                        status="pending",
                    )
                )
            if knowledge is not None:
                self._hydrate_graph_unlocked(knowledge)
            self.version += 1
            self.graph_version += 1

            while any(g.status == "pending" for g in self.gates):
                self._gate_cv.wait(timeout=0.25)

            approved = tuple(g.front_handle for g in self.gates if g.status == "approved")
            for f in self.fronts:
                gate = next((g for g in self.gates if g.front_handle == f.handle), None)
                f.gated = bool(gate and gate.status != "approved")
            self.version += 1
            self.graph_version += 1
            return approved

    def decide_current_gate(self, approve: bool, target: str = "") -> Optional[str]:
        """Approve or override the next pending front gate (or ``all`` / ``F1``)."""
        with self.lock:
            t = target.strip().upper()
            changed: List[str] = []
            for g in self.gates:
                if g.status != "pending":
                    continue
                if not t or t == "ALL" or t == f"F{g.front_idx}" or t == g.front_handle.upper():
                    g.status = "approved" if approve else "overridden"
                    for f in self.fronts:
                        if f.idx == g.front_idx:
                            f.gated = not approve
                    for r in self.runs:
                        if r.front_idx == g.front_idx and r.state == "GATE":
                            r.state = "LIVE" if approve else "FAIL"
                    changed.append(f"F{g.front_idx} ({g.front_name})")
                    if t not in ("ALL",):
                        break
            if changed:
                self._gate_cv.notify_all()
                self.version += 1
                self.chart_version += 1
                self.graph_version += 1
                verb = "approved · dispatched" if approve else "overridden"
                return f"{verb} {', '.join(changed)}"
            return None

    # ------------------------------------------------------------------
    # Live Knowledge Graph & Campaign Event Ingestion
    # ------------------------------------------------------------------

    def hydrate_from_knowledge(self, knowledge: Any) -> None:
        with self.lock:
            self._hydrate_graph_unlocked(knowledge)
            self.version += 1
            self.graph_version += 1

    def _hydrate_graph_unlocked(self, knowledge: Any) -> None:
        records = list(getattr(knowledge, "records", ()) or ())
        edges = list(getattr(knowledge, "edges", ()) or ())
        self.total_inquiries = len(records)
        self.total_edges = len(edges)
        by_id = {str(r.get("id")): r for r in records}

        # Populate breakthroughs from high-confidence proven Beliefs / Experiments if empty
        beliefs = [
            r for r in records
            if r.get("kind") == "Belief" and (
                str(r.get("verdict") or r.get("status")) in ("proven", "active")
                and float(r.get("confidence") or 0.0) >= 0.75
                and (r.get("description") or r.get("body"))
            )
        ]
        if beliefs and not self.breakthroughs:
            accents = ("mint", "sky", "lilac", "amber")
            for idx, b in enumerate(beliefs[-4:], 1):
                bid = str(b.get("id"))
                title = str(b.get("title") or bid)
                body = str(b.get("description") or b.get("body") or title)
                conf = float(b.get("confidence") or 0.8)
                kind, code_prefix = _classify_outcome_kind(title + " " + body)
                self.breakthroughs.append(
                    BreakthroughItem(
                        idx=idx,
                        code=f"{code_prefix}-{idx:02d}",
                        kind=kind,
                        accent=accents[(idx - 1) % len(accents)],
                        name=title[:44],
                        exp_id=bid,
                        badge_right=f"{bid} · {conf:.2f}",
                        header_meta=f"{bid} · conf {conf:.2f} · graph verified",
                        one_liner=body.splitlines()[0][:110] if body else title,
                        metric_left=f"conf {conf:.2f}",
                        metric_right=str(b.get("status") or "active"),
                        section_heading="MECHANISM, ROOT CAUSE & DERIVATION",
                        mechanism_text=body[:520],
                    )
                )

        # Build layered DAG nodes for Tab [2] Graph Explorer
        nodes: List[GraphNodeBox] = []
        dag_edges: List[GraphEdgeArrow] = []

        issues = [r for r in records if r.get("kind") == "Issue"]
        root_issue = issues[-1] if issues else (records[0] if records else {"id": "Corpus#1", "title": "Epistemic Graph"})
        root_id = str(root_issue.get("id", "Corpus#1"))
        nodes.append(
            GraphNodeBox(
                handle=root_id,
                top_label=f"{root_id} · ROOT",
                bottom_label=str(root_issue.get("title") or "Knowledge Corpus")[:22],
                col=0,
                row=1,
                border_color="#3A3F4D",
                top_color="#D0D4DD",
                raw_record=dict(root_issue),
            )
        )

        active_fronts = self.fronts[:3]
        if not active_fronts:
            for idx, iss in enumerate(issues[-3:], 1):
                iid = str(iss.get("id"))
                if iid == root_id:
                    continue
                active_fronts.append(
                    FrontLane(
                        idx=idx,
                        handle=iid,
                        short_name=_short_front_title(str(iss.get("title") or iid), iid),
                        color=("mint", "lilac", "sky")[(idx - 1) % 3],
                    )
                )

        for slot, fl in enumerate(active_fronts[:3]):
            rec = by_id.get(fl.handle, {"id": fl.handle, "title": fl.short_name})
            tcol = "#A7F3D0" if slot == 0 else ("#D8B4FE" if slot == 1 else "#BAE6FD")
            nodes.append(
                GraphNodeBox(
                    handle=fl.handle,
                    top_label=f"{fl.handle} · Front F{fl.idx}",
                    bottom_label=fl.short_name[:20],
                    col=1,
                    row=slot,
                    border_color="#22252E" if not fl.gated else "#D8B4FE",
                    top_color=tcol,
                    dashed=fl.gated,
                    raw_record=dict(rec),
                )
            )
            dag_edges.append(GraphEdgeArrow(src=root_id, dst=fl.handle, color="#8E95A3"))

        # Add live runs / experiments in col 2 and promoted beliefs in col 3
        for slot, run in enumerate([r for r in self.runs if not r.is_baseline][:3]):
            pass_ok = run.state in ("DONE", "LIVE")
            nid = run.exp_id
            nodes.append(
                GraphNodeBox(
                    handle=nid,
                    top_label=f"{run.name[:14]} · {'PASS' if run.state == 'DONE' else run.state}",
                    bottom_label=f"{nid} · {run.primary_fmt}",
                    col=2,
                    row=slot,
                    border_color="#A7F3D0" if run.state == "DONE" else ("#BAE6FD" if run.state == "LIVE" else "#3A3F4D"),
                    top_color="#A7F3D0" if pass_ok else "#FBCFE8",
                    dashed=run.state == "GATE",
                )
            )
            if slot < len(active_fronts):
                dag_edges.append(GraphEdgeArrow(src=active_fronts[slot].handle, dst=nid, color="#8E95A3"))

        for slot, bt in enumerate(self.breakthroughs[:3]):
            bid = bt.badge_right.split("·")[0].strip() or f"Belief#{slot+1}"
            nodes.append(
                GraphNodeBox(
                    handle=bid,
                    top_label=f"★ {bt.code} ({bt.badge_right})",
                    bottom_label=bt.name[:22],
                    col=3,
                    row=slot,
                    border_color="#A7F3D0" if bt.accent == "mint" else "#D8B4FE",
                    top_color="#A7F3D0" if bt.accent == "mint" else "#BAE6FD",
                )
            )
            non_ref = [r for r in self.runs if not r.is_baseline]
            if slot < len(non_ref):
                dag_edges.append(GraphEdgeArrow(src=non_ref[slot].exp_id, dst=bid, color="#A7F3D0"))

        self.graph_nodes = nodes
        self.graph_edges = dag_edges
        self.footer_engine_line = (
            f"engine: infera-v0.1 · {self.total_inquiries:,} inquiries · "
            f"{len(self.breakthroughs)} breakthroughs promoted"
        )

    def ingest_event(self, event: Dict[str, Any]) -> None:
        """Consume a live event emitted by ``Bench``, ``round.py``, or ``stream.py``."""
        etype = str(event.get("type") or "")
        with self.lock:
            self.live = True
            self._apply_view_payload_unlocked(event)
            if etype == "round_start":
                # Drop stale interrupted / quota-failed blocks so restarted rounds stay readable.
                kept: List[AgentBlock] = []
                for prev in self.blocks:
                    low_narr = (prev.narrative or "").lower()
                    if (
                        prev.active
                        or prev.meta_right == "interrupted"
                        or "usage limit was reached" in low_narr
                        or "refused twice" in low_narr
                    ):
                        continue
                    kept.append(prev)
                self.blocks = kept
                self._block_alias.clear()
                rnum = int(event.get("round", 1))
                rtotal = int(event.get("rounds", rnum))
                tbudget = int(event.get("turns", 24))
                self.round_index, self.rounds_total = rnum, rtotal
                self.turns_budget = tbudget
                self._last_turn_mono = time.monotonic()
                self.loop_badge = f"[{'PAUSED' if self.paused else 'AUTO'} · R{rnum}/{rtotal} · T0/{tbudget}]"
                if event.get("task"):
                    self.target_summary = f"Target: {str(event['task'])[:54]}"
                self.version += 1

            elif etype == "explorer_start":
                batches = int(event.get("batches", 1))
                if not self.fronts:
                    self.fronts = [FrontLane(idx=1, handle="Corpus", short_name="Graph Read", color="lilac")]
                self.blocks.append(
                    AgentBlock(
                        block_id="explorer-0",
                        front_idx=1,
                        role="EXPLORER",
                        subtitle=f"Parallel Full-DFS Graph Comprehension ({batches} batches)",
                        role_color="lilac",
                        active=True,
                        thinking_label="traversing all islands & cross-cluster edges",
                    )
                )
                self.version += 1

            elif etype == "explorer_end":
                cost = float(event.get("cost_usd", 0.0) or 0.0)
                self.cost_usd += cost
                for b in reversed(self.blocks):
                    if b.block_id == "explorer-0":
                        b.active = False
                        b.meta_right = f"{int(time.monotonic() - b.started_at)}s · 100% DFS"
                        b.narrative = f"Completed 100% topological DFS comprehension across {event.get('clusters', 0)} clusters."
                        b.collapsed_summary = b.narrative
                        break
                self.version += 1

            elif etype == "agent_start":
                role = str(event.get("role") or "AGENT").upper()
                fidx = self._resolve_front_idx_unlocked(str(event.get("front") or ""), str(event.get("cwd") or ""))
                bid = str(event.get("cwd") or f"{role}-{len(self.blocks)+1}")
                rc = _role_color(role)
                sub = str(event.get("subtitle") or _default_role_subtitle(role))
                sibling = next(
                    (b for b in reversed(self.blocks)
                     if b.active and b.role == role and b.front_idx == fidx),
                    None,
                )
                if sibling is not None:
                    # A second worker of the same role on the same front is a
                    # fan-out, not a new turn worth its own block.
                    sibling.fanout += 1
                    sibling.thinking_label = f"{sibling.fanout_done}/{sibling.fanout} batches read"
                    self._block_alias[bid] = sibling.block_id
                else:
                    self._block_alias.pop(bid, None)
                    for prev in self.blocks:
                        if prev.block_id == bid and prev.active:
                            prev.active = False
                            if not prev.meta_right:
                                prev.meta_right = time.strftime("%H:%M:%S")
                    default_think = (
                        "reading cluster DFS batch"
                        if role in ("CLUSTER_READER", "READER")
                        else ""
                    )
                    if role == "CODER":
                        for prev_b in self.blocks:
                            if prev_b.role == "CODER:DRAFT" and prev_b.front_idx == fidx and not prev_b.active:
                                prev_b.collapsed = True
                    self.blocks.append(
                        AgentBlock(
                            block_id=bid,
                            front_idx=fidx,
                            role=role,
                            subtitle=sub,
                            role_color=rc,
                            active=True,
                            thinking_label=str(event.get("thinking_label") or default_think),
                        )
                    )
                active_cnt = sum(1 for b in self.blocks if b.active)
                self.session_meta = f"deep session · {max(1, active_cnt)} active / {len(self.blocks)} turns"
                self.version += 1

            elif etype == "agent_thought":
                bid = str(event.get("cwd") or "")
                subj = " ".join(str(event.get("subject") or "").split()).strip()
                blk = self._find_block_unlocked(bid)
                if blk and subj:
                    blk.thinking_label = subj[:72]
                    if blk.active and len(subj) >= 16:
                        bullet = f"• {subj}"
                        lines = [ln for ln in (blk.narrative or "").splitlines() if ln.strip()]
                        if lines and lines[-1][:22].lower() == bullet[:22].lower():
                            lines[-1] = bullet
                        elif not lines or lines[-1] != bullet:
                            lines.append(bullet)
                        blk.narrative = "\n".join(lines[-6:])
                    self.version += 1

            elif etype == "agent_tool":
                bid = str(event.get("cwd") or "")
                blk = self._find_block_unlocked(bid)
                if blk:
                    item = ToolItem(
                        kind=str(event.get("kind") or "tool"),
                        text=str(event.get("text") or "")[:120],
                        right_badge=str(event.get("badge") or ""),
                        right_color=str(event.get("badge_color") or "muted"),
                        file_path=str(event.get("file_path") or ""),
                        diff_text=str(event.get("diff_text") or ""),
                    )
                    if not any(t.text == item.text for t in blk.tools[-4:]):
                        blk.tools.append(item)
                        if len(blk.tools) > 24:
                            blk.tools = blk.tools[-24:]
                    self.version += 1

            elif etype in ("telemetry_tick", "visual", "figure"):
                # An event may carry nothing but a view hint, visual figure, or text panel.
                # Without this guard the defaults below would reset the run to
                # step 0 of 100 at a metric of 0.0 and wipe the table.
                if "view" in event or "text_panels" in event:
                    self._apply_view_payload_unlocked(event)
                if any(k in event for k in _TELEMETRY_KEYS):
                    self._ingest_telemetry_unlocked(event)

            elif etype == "agent_end":
                bid = str(event.get("cwd") or "")
                blk = self._find_block_unlocked(bid)
                cost = float(event.get("cost_usd", 0.0) or 0.0)
                self.cost_usd += cost
                if blk:
                    blk.fanout_done += 1
                    secs = int(float(event.get("seconds") or (time.monotonic() - blk.started_at)))
                    if blk.fanout_done >= blk.fanout:
                        blk.active = False
                        blk.meta_right = (
                            f"{time.strftime('%H:%M:%S')} · {blk.fanout} batches · {secs}s"
                            if blk.fanout > 1
                            else f"{time.strftime('%H:%M:%S')} · {secs}s"
                        )
                        if blk.fanout > 1:
                            blk.thinking_label = f"{blk.fanout_done}/{blk.fanout} batches read"
                    else:
                        blk.thinking_label = f"{blk.fanout_done}/{blk.fanout} batches read"
                        blk.meta_right = f"{time.strftime('%H:%M:%S')} · {secs}s"
                    if blk.front_idx <= len(self.fronts):
                        fl = self.fronts[blk.front_idx - 1]
                        fl.cost_usd += cost
                        fl.progress_ratio = min(1.0, fl.progress_ratio + 0.25)
                self.cost_breakdown = f"Total ${self.cost_usd:.2f} · CLI/GPU live"
                self.version += 1

            elif etype == "turn_done":
                bid = str(event.get("cwd") or "")
                blk = self._find_block_unlocked(bid)
                thought = str(event.get("thought") or "").strip()
                tnum = int(event.get("turn_index", len(self.blocks)))
                tbudget = int(event.get("turns_budget", 24))
                rnum = int(event.get("round", 1))
                now = time.monotonic()
                self._turn_seconds.append(max(1.0, now - self._last_turn_mono))
                self._turn_seconds = self._turn_seconds[-8:]
                self._last_turn_mono = now
                self.turn_index, self.turns_budget = tnum, tbudget
                self.round_index = rnum
                self.rounds_total = max(self.rounds_total, rnum)
                self.loop_badge = f"[{'PAUSED' if self.paused else 'AUTO'} · R{rnum} · T{tnum}/{tbudget}]"
                if blk and thought:
                    blk.narrative = thought[:420]
                    blk.collapsed_summary = thought[:150]
                role_upper = str(event.get("role") or (blk.role if blk else "")).strip().upper()
                if role_upper in ("CRITIC", "SCIENTIST"):
                    for finding in event.get("findings") or ():
                        claim = str(finding.get("claim") or "")
                        checked = bool(finding.get("checked"))
                        filed_list = [str(x) for x in (finding.get("filed") or ()) if str(x)]
                        filed = ", ".join(filed_list)
                        if checked and claim:
                            kind, prefix = _classify_outcome_kind(claim)
                            idx = len(self.breakthroughs) + 1
                            self.breakthroughs.append(
                                BreakthroughItem(
                                    idx=idx,
                                    code=f"{prefix}-{idx:02d}",
                                    kind=kind,
                                    accent=("mint", "sky", "lilac", "amber")[(idx - 1) % 4],
                                    name=claim[:42],
                                    exp_id=filed or f"turn-{tnum}",
                                    badge_right=filed or "verified",
                                    header_meta=f"Front F{blk.front_idx if blk else 1} · {filed or 'checked'}",
                                    one_liner=claim[:120],
                                    metric_left="Critic/Scientist verified",
                                    metric_right=filed or "PASS",
                                    section_heading="MECHANISM, ROOT CAUSE & DERIVATION",
                                    mechanism_text=claim,
                                )
                            )
                self.footer_engine_line = (
                    f"engine: infera-v0.1 · {self.total_inquiries:,} inquiries · "
                    f"{len(self.breakthroughs)} breakthroughs promoted"
                )
                self.version += 1
                self.chart_version += 1
                self.graph_version += 1

    def _apply_view_payload_unlocked(self, ev: Dict[str, Any]) -> None:
        """Let the producer choose the ``02`` view and supply free-form panels.

        ``view``        one of table | chart | matrix | narrative | auto
        ``text_panels`` ``[{accent, label, body}, ...]`` rendered as prose
        """
        view = str(ev.get("view") or "").strip().lower()
        if view:
            self.view_override = "" if view == "auto" else view
            self.version += 1
        panels = ev.get("text_panels")
        if isinstance(panels, list):
            fresh: List[Tuple[str, str, str]] = []
            for item in panels:
                if not isinstance(item, dict):
                    continue
                body = str(item.get("body") or item.get("text") or "").strip()
                if not body:
                    continue
                fresh.append((
                    str(item.get("accent") or "sky"),
                    str(item.get("label") or "RESULT"),
                    body[:320],
                ))
            if fresh:
                self.text_panels = fresh[-4:]
                if self.headline_result == "Initializing...":
                    self.headline_result = "Awaiting CODER telemetry"
            self.version += 1

    def _ingest_telemetry_unlocked(self, ev: Dict[str, Any]) -> None:
        fidx = int(ev.get("front_idx") or self.selected_front or 1)
        vis_path = ""
        for key in ("visual_path", "image_path", "figure_path", "plot_path", "svg_path"):
            val = str(ev.get(key) or "").strip()
            if val:
                vis_path = val
                break
        vis_svg = str(ev.get("svg") or "").strip()
        if vis_path or vis_svg:
            vis = VisualArtifactState(
                title=str(ev.get("visual_title") or ev.get("title") or "Experiment Visual"),
                subtitle=str(ev.get("library") or ev.get("subtitle") or ev.get("kind") or "custom"),
                path=vis_path,
                svg=vis_svg,
                updated_at=float(ev.get("ts") or time.time()),
            )
            self.visual = vis
            self.per_front_visuals[fidx] = vis
            if ev.get("headline"):
                self.headline_result = str(ev["headline"])
            if ev.get("delta"):
                self.headline_delta = str(ev["delta"])

        has_run_fields = any(
            ev.get(k) is not None
            for k in (
                "step", "total_steps", "total", "primary", "primary_fmt", "loss",
                "val_loss", "telemetry_line", "watchdog", "state", "sharpe", "ic50", "droop",
            )
        )
        if has_run_fields:
            exp_id = str(ev.get("exp_id") or ev.get("run_id") or "exp-live")
            name = str(ev.get("name") or exp_id)
            step = int(ev.get("step") or 0)
            total = max(1, int(ev.get("total_steps") or ev.get("total") or 0) or 100)
            has_metric = any(ev.get(k) is not None for k in ("primary", "loss", "val_loss", "primary_fmt"))
            raw = ev.get("primary")
            if raw is None:
                raw = ev.get("loss", ev.get("val_loss", 0.0))
            pval = float(raw or 0.0)
            pfmt = str(ev.get("primary_fmt") or f"{pval:.3f}")
            sfmt = str(ev.get("secondary_fmt") or ev.get("speed") or "")
            if ev.get("primary_name"):
                self.col_primary = str(ev["primary_name"]).upper()[:9]
                self.plot_title = str(ev["primary_name"])
            if ev.get("secondary_name"):
                self.col_secondary = str(ev["secondary_name"]).upper()[:9]

            run = next((r for r in self.runs if r.exp_id == exp_id), None)
            if run is None:
                colors = ("sky", "lilac", "mint", "rose")
                run = LiveRunItem(
                    exp_id=exp_id,
                    front_idx=fidx,
                    front_tag=f"F{fidx}",
                    name=name,
                    dot_color=colors[(fidx - 1) % len(colors)],
                )
                self.runs.insert(0, run)

            if "step" in ev:
                run.step = step
            if ev.get("total_steps") or ev.get("total"):
                run.total_steps = total
            # A mis-parsed line must not render as "210%"; the horizon grows instead.
            run.total_steps = max(run.total_steps, run.step)
            run.state = str(ev.get("state") or ("DONE" if run.step >= run.total_steps else "LIVE"))
            if has_metric:
                run.primary_val = pval
                run.primary_fmt = pfmt
            if sfmt:
                run.secondary_fmt = sfmt
            run.telemetry_line = str(
                ev.get("telemetry_line")
                or f"{self.col_primary.lower()} {pfmt} · {sfmt} · step {step:,}/{total:,}"
            )
            if ev.get("watchdog"):
                run.watchdog_line = str(ev["watchdog"])
            # Only a real metric sample extends the curve. A partial event (a delta,
            # a view hint, a watchdog line) carries no measurement, and appending
            # its zero default would drag the auto-scaled y-axis to the floor.
            if has_metric:
                run.series_x.append(float(run.step))
                run.series_y.append(pval)
            if len(run.series_x) > 120:
                run.series_x = run.series_x[-120:]
                run.series_y = run.series_y[-120:]

            # Auto-scale y bounds smoothly
            all_y = [y for r in self.runs for y in r.series_y]
            if all_y:
                lo, hi = min(all_y), max(all_y)
                pad = max(1e-3, (hi - lo) * 0.14)
                self.plot_y_min = lo - pad
                self.plot_y_max = hi + pad
            self.plot_horizon = f"{run.total_steps:,} steps"
            best = self._best_candidate_unlocked()
            if best is not None:
                self.headline_result = f"{best.name} {best.primary_fmt}"
            if ev.get("delta"):
                self.headline_delta = str(ev["delta"])

        if isinstance(ev.get("matrix_2d"), dict):
            m = ev["matrix_2d"]
            mat = Matrix2DState(
                title=str(m.get("title") or self.matrix.title),
                bound_label=str(m.get("bound_label") or ""),
                col_headers=list(m.get("col_headers") or self.matrix.col_headers),
                summary_header=str(m.get("summary_header") or "max"),
                row_labels=list(m.get("row_labels") or self.matrix.row_labels),
                values=[list(map(float, row)) for row in (m.get("values") or [])],
                row_summaries=[str(x) for x in (m.get("row_summaries") or [])],
                vmin=float(m.get("vmin", 0.0)),
                vmax=float(m.get("vmax", 1.0)),
                scale_min_label=str(m.get("scale_min_label") or m.get("vmin", "0.0")),
                scale_max_label=str(m.get("scale_max_label") or m.get("vmax", "1.0")),
            )
            self.matrix = mat
            self.per_front_matrices[fidx] = mat

        self.version += 1
        self.chart_version += 1

    def _best_candidate_unlocked(self) -> Optional[LiveRunItem]:
        """The leading non-baseline run under the active metric's direction."""
        scored = [r for r in self.runs
                  if not r.is_baseline and r.primary_fmt not in ("", "—")]
        if not scored:
            return None
        return min(scored, key=lambda r: r.primary_val if self.plot_lower_is_better
                   else -r.primary_val)

    def _resolve_front_idx_unlocked(self, front_handle: str, cwd: str) -> int:
        if front_handle:
            for f in self.fronts:
                if f.handle == front_handle:
                    return f.idx
        for f in self.fronts:
            if f.handle.lower().replace("#", "-") in cwd.lower():
                return f.idx
        return self.selected_front or 1

    def _find_block_unlocked(self, bid: str) -> Optional[AgentBlock]:
        bid = self._block_alias.get(bid, bid)
        for b in reversed(self.blocks):
            if b.block_id == bid:
                return b
        for b in reversed(self.blocks):
            if b.active:
                return b
        return None

    # ------------------------------------------------------------------
    # Multi-Domain High-Speed Live Simulation Presets (/domain ml|chip|bio|quant)
    # ------------------------------------------------------------------

    def load_domain_showcase(self, domain: str = "ml") -> None:
        """Populate rich multi-front state across ML, Chip Design, Bio/Pharma, or Quant."""
        d = domain.strip().lower()
        with self.lock:
            self.domain = d
            self._tick_count = 0
            self.selected_front = 1
            self.selected_breakthrough = 1
            self.gates.clear()
            self.per_front_matrices.clear()

            if d == "chip":
                self._load_chip_showcase_unlocked()
            elif d == "bio":
                self._load_bio_showcase_unlocked()
            elif d == "quant":
                self._load_quant_showcase_unlocked()
            else:
                self.domain = "ml"
                self._load_ml_showcase_unlocked()

            self.version += 1
            self.chart_version += 1
            self.graph_version += 1

    def step_live_demo_tick(self) -> None:
        """Advance simultaneous live curves, tickers, and 2D heatmaps at 10-15 Hz."""
        with self.lock:
            if self.paused:
                return
            self._tick_count += 1
            t = self._tick_count

            for r in self.runs:
                if r.state != "LIVE":
                    continue
                inc = max(1, r.total_steps // 200)
                if r.step >= r.total_steps:
                    continue
                r.step = min(r.total_steps, r.step + inc)
                frac = r.step / max(1, r.total_steps)
                jitter = 0.003 * math.sin(t * 0.35 + r.front_idx * 1.7)

                if self.domain == "ml":
                    val = 2.38 - 0.235 * (1.0 - math.exp(-3.4 * frac)) + jitter
                    tok_s = int(184 + 6 * math.sin(t * 0.2 + r.front_idx))
                    gnorm = max(0.28, 0.58 - 0.18 * frac + abs(jitter) * 4)
                    r.primary_val = val
                    r.primary_fmt = f"{val:.3f}"
                    r.secondary_fmt = f"{1.18 + 0.08 * frac:.2f}x"
                    eta = max(1, int((1.0 - frac) * 18))
                    r.telemetry_line = f"val_loss {val:.3f} · {tok_s}k tok/s · gnorm {gnorm:.2f} · ETA {eta}m"
                    r.watchdog_line = f"watchdog: spectral bound {1.01 + jitter:.2f} OK · polling live"
                elif self.domain == "chip":
                    droop = 48.0 - 29.5 * (1.0 - math.exp(-3.1 * frac)) + jitter * 180
                    slack = -42.0 + 49.0 * (1.0 - math.exp(-2.9 * frac))
                    pwr = int(410 - 38 * frac)
                    r.primary_val = droop
                    r.primary_fmt = f"{droop:.1f}mV"
                    r.secondary_fmt = f"{slack:+.1f}ps"
                    r.telemetry_line = f"droop {droop:.1f}mV · slack {slack:+.1f}ps · {pwr}mW · DRC 0"
                    r.watchdog_line = "watchdog: di/dt rail resonance < 25mV ceiling · SPICE live"
                elif self.domain == "bio":
                    ic50 = 42.0 - 30.5 * (1.0 - math.exp(-3.0 * frac)) + abs(jitter) * 90
                    herg = 2.4 + 16.5 * frac
                    r.primary_val = ic50
                    r.primary_fmt = f"{ic50:.1f}nM"
                    r.secondary_fmt = f"{herg:.1f}uM"
                    r.telemetry_line = f"IC50 {ic50:.1f}nM · hERG {herg:.1f}uM · pKa {6.3 + jitter*4:.2f} · assay live"
                    r.watchdog_line = "watchdog: solubility control clear · patch-clamp QC OK"
                else:  # quant
                    sharpe = 0.45 + 1.62 * (1.0 - math.exp(-2.7 * frac)) + jitter * 6
                    tstat = sharpe * 1.85
                    r.primary_val = sharpe
                    r.primary_fmt = f"{sharpe:.2f}"
                    r.secondary_fmt = f"t={tstat:.2f}"
                    r.telemetry_line = f"OOS Sharpe {sharpe:.2f} · t-stat {tstat:.2f} · leak_corr 0.00 · fold {min(6, 1+int(frac*6))}/6"
                    r.watchdog_line = "watchdog: t+15m settlement guard active · 0 lookahead"

                # Rebuild smooth progressive curve up to r.step
                pts = max(4, min(36, int(frac * 36)))
                xs, ys = [], []
                for k in range(pts + 1):
                    fk = (k / max(1, pts)) * frac
                    xs.append(fk * r.total_steps)
                    wave = 0.004 * math.sin(k * 0.7 + t * 0.15)
                    if self.domain == "ml":
                        ys.append(2.38 - 0.235 * (1.0 - math.exp(-3.4 * fk)) + wave)
                    elif self.domain == "chip":
                        ys.append(48.0 - 29.5 * (1.0 - math.exp(-3.1 * fk)) + wave * 40)
                    elif self.domain == "bio":
                        ys.append(42.0 - 30.5 * (1.0 - math.exp(-3.0 * fk)) + wave * 30)
                    else:
                        ys.append(0.45 + 1.62 * (1.0 - math.exp(-2.7 * fk)) + wave * 4)
                r.series_x = xs
                r.series_y = ys

            # Gently animate active front's 2D diagnostic matrix simultaneously
            mat = self.per_front_matrices.get(self.selected_front, self.matrix)
            if mat.values:
                new_vals: List[List[float]] = []
                new_sums: List[str] = []
                span = max(1e-6, mat.vmax - mat.vmin)
                for r_i, row in enumerate(mat.values):
                    updated_row = []
                    for c_i, v in enumerate(row):
                        delta = 0.004 * span * math.sin(t * 0.25 + r_i * 1.1 + c_i * 0.8)
                        nv = min(mat.vmax, max(mat.vmin, v + delta))
                        updated_row.append(nv)
                    new_vals.append(updated_row)
                    new_sums.append(f"{max(updated_row):.2f}")
                mat.values = new_vals
                mat.row_summaries = new_sums
                self.matrix = mat

            self.cost_usd = min(self.budget_usd, self.cost_usd + 0.002)
            self.version += 1
            self.chart_version += 1

    def _load_ml_showcase_unlocked(self) -> None:
        self.target_summary = "Target: Beat AdamW (2.330) & Muon (2.242)"
        self.loop_badge = "[AUTO · LOOP 19/24]"
        self.session_meta = "deep session · 6 agents"
        self.headline_result = "ChebMuon-RMS 2.148"
        self.headline_delta = "(-4.2%)"
        self.col_candidate, self.col_primary, self.col_secondary = "CANDIDATE", "LOSS", "SPEED"
        self.plot_title, self.plot_horizon = "Val Loss", "5k steps"
        self.plot_y_min, self.plot_y_max, self.plot_lower_is_better = 2.12, 2.42, True
        self.well_footer_left = "Belief#89: ChebMuon-RMS (3/3 seeds ±0.004)"
        self.well_footer_right = "0 NaNs · BF16 verified"
        self.cost_usd, self.budget_usd = 18.40, 50.00
        self.hardware_summary = "8x H100 SXM (74% util) · 612/640 GB"
        self.cost_breakdown = "GPU $14.80 · Tok $3.10 · Eval $0.50"
        self.total_inquiries, self.total_edges = 1240, 3890
        self.registry_footer_left = "Baselines: Muon 2.242 · AdamW 2.330"
        self.registry_footer_right = "1.3B Llama · FineWeb-Edu"

        self.fronts = [
            FrontLane(1, "Issue#12", "Chebyshev", "sky", "4x H100", 10.20, 0.84, False),
            FrontLane(2, "Issue#19", "Trust Scaling", "lilac", "2x H100", 6.40, 0.52, False),
            FrontLane(3, "Issue#24", "Cayley", "rose", "2x H100", 1.80, 0.18, True),
        ]
        self.gates = [
            GateItem(
                3,
                "Issue#24",
                "Cayley Manifold Retraction",
                "Can exact Cayley manifold retraction stabilize deep MLP layers without Newton-Schulz drift? (est. 2.4 H100-hrs)",
                "2.4 H100-hrs",
                "pending",
            )
        ]
        self.blocks = [
            AgentBlock(
                "f1-res", 1, "RESEARCHER", "Literature & Repo Audit", "lilac", "14:16:10 · 42m read",
                tools=[
                    ToolItem("tool", "read_paper arXiv:2410.04192 (Muon) · 18pp · extracted NS-5 coeffs"),
                    ToolItem("tool", "read_repo priml/optim/muon.py (lines 1-312) · fused_ns_iter()"),
                    ToolItem("tool", "profile_nsight 1.3B_llama_ns5.json · matmul stall 18.4% step_time"),
                ],
                narrative="End-to-end audit of Muon, Bernstein et al. (Spectral Norm), and priml/optim/muon.py confirms 5-step Newton-Schulz matmuls saturate tensor-core issue slots for 18.4% of step time on 1.3B Llama. Spectral histogram shows 94% of singular values already lie in [0.65, 1.35] after step 2, making steps 3-5 redundant if paired with per-layer RMS rescaling.",
                collapsed_summary="Audited arXiv:2410.04192 + priml/optim/muon.py (3 tools, 42m): NS-5 matmuls cost 18.4% step time; steps 3-5 redundant under RMS rescaling.",
            ),
            AgentBlock(
                "f1-sci", 1, "SCIENTIST", "Mechanism Invention (ChebMuon-RMS)", "sky", "14:19:04",
                narrative="Derived 2-step Chebyshev polynomial P2(X) = 1.5X - 0.5X^3 paired with per-layer RMS spectral rescaling. Proof sketch confirms singular-value contraction stays within [0.88, 1.04] under BF16 while cutting orthogonalization FLOPs by 60%.",
            ),
            AgentBlock(
                "f1-cod", 1, "CODER", "Kernel Synthesis & Verification", "ink", "14:20:15",
                tools=[
                    ToolItem("edit", "priml/optim/kronos_muon.py", "(+42/-18)", "mint", "priml/optim/kronos_muon.py",
                             "--- a/priml/optim/muon.py\n+++ b/priml/optim/kronos_muon.py\n@@ -14,9 +14,12 @@\n-def newton_schulz_5(G, steps=5):\n-    for _ in range(steps):\n-        G = 3.4445 * G - 4.7750 * (G @ G.T @ G)\n+def cheb_ortho_p2(X, eps=1e-6):\n+    rms = X.pow(2).mean(dim=-1, keepdim=True).sqrt() + eps\n+    X = X / rms\n+    return 1.5 * X - 0.5 * (X @ X.transpose(-1, -2) @ X)\n"),
                    ToolItem("bash", "pytest tests/test_cheb_bf16.py -q", "exit 0 · drift 1.1e-4", "mint"),
                    ToolItem("bash", "torchrun --nproc=4 train.py --opt cheb_muon", "exp-142", "muted"),
                ],
                collapsed_summary="Edited priml/optim/kronos_muon.py (+42/-18), passed BF16 drift pytest (exit 0), and dispatched 3-seed run (exp-142).",
            ),
            AgentBlock(
                "f1-disc", 1, "INVENTION", "Promoted to Belief#89 (conf 0.94)", "mint", "14:22:08",
                narrative="ChebMuon-RMS converged at val_loss 2.148 (-4.2% vs Muon 2.242, -7.8% vs AdamW 2.330) with 1.18x step throughput and zero gradient spikes across all 3 seeds.",
            ),
            AgentBlock(
                "f1-live", 1, "SCIENTIST", "Live Follow-up Ablation", "sky", "● active", active=True,
                thinking_label="annealing cosine ortho cadence",
                narrative="Testing Cosine Ortho Cadence (exp-143): annealing orthogonalization from every step to every 4th step post-warmup to push throughput to 1.24x.",
            ),
            # Front 2 blocks (Root-Cause Diagnosis + Repair)
            AgentBlock(
                "f2-res", 2, "RESEARCHER", "Stability Failure Forensics", "lilac", "14:18:30 · 28m read",
                tools=[
                    ToolItem("tool", "read_paper arXiv:2305.14342 (Sophia) · Hessian EMA clipping"),
                    ToolItem("tool", "grep logs/exp-139_gnorm.csv · 8 failure traces @ 4.1k-4.3k"),
                ],
                narrative="Audited Sophia and 8 Trackinizer failure logs. Diagnosed coupled weight-decay + second-moment EMA resonance causing 4k-step gradient explosions when spectral clip scales down fast-changing layers.",
                collapsed_summary="Diagnosed coupled weight-decay + beta2 EMA resonance causing 4k-step spikes.",
            ),
            AgentBlock(
                "f2-crit", 2, "CRITIC", "Falsification & Root-Cause Diagnosis", "rose", "14:21:14",
                narrative="Aborted exp-139 at step 4,200 (gnorm 14.8). Confirmed root cause via null-decay control; Scientist derived Decoupled Dual-EMA Trust Radius isolating beta2 norm from spectral step clipping.",
            ),
            AgentBlock(
                "f2-cod", 2, "CODER", "Patch & Launch", "ink", "● active", active=True,
                tools=[
                    ToolItem("edit", "priml/optim/dual_ema_trust.py", "(+31/-9)", "mint", "priml/optim/dual_ema_trust.py",
                             "--- a/priml/optim/dual_ema_trust.py\n+++ b/priml/optim/dual_ema_trust.py\n@@ -22,3 +22,5 @@\n+trust = (m_fast.norm() / (v_slow.sqrt().norm() + 1e-8)).clamp(max=1.5)\n+param.add_(cheb_ortho_p2(m_fast), alpha=-lr * trust)\n"),
                    ToolItem("bash", "pytest tests/test_trust_radius.py -q", "exit 0 · 0 spikes", "mint"),
                    ToolItem("bash", "torchrun --nproc=2 train.py --opt dual_ema", "exp-144", "muted"),
                ],
                collapsed_summary="Patched dual_ema_trust.py (+31/-9), passed trust-radius tests, launched exp-144.",
            ),
            # Front 3 blocks (Awaiting Gate)
            AgentBlock(
                "f3-plan", 3, "PLANNER", "Manifold Hypothesis Proposal", "sky", "awaiting gate", awaiting_gate=True,
                tools=[
                    ToolItem("tool", "read_paper arXiv:2002.01113 (Cayley SGD on Stiefel)"),
                    ToolItem("tool", "profile_drift 24L_mlp_ns2.json · max ortho error 3.4e-2"),
                ],
                narrative="Proposed exact Cayley retraction on the Stiefel manifold for deep MLP projection matrices to eliminate polynomial approximation drift in 24-layer+ models (exp-145).",
                collapsed_summary="Proposed exact Cayley retraction on Stiefel manifold to eliminate 24L+ MLP drift (exp-145).",
            ),
            AgentBlock(
                "f3-cod", 3, "CODER", "Stiefel Kernel Staging", "ink", "14:23:02",
                tools=[
                    ToolItem("edit", "priml/optim/cayley_stiefel.py", "(+64/-0)", "mint", "priml/optim/cayley_stiefel.py",
                             "+def cayley_retract(W, G, alpha=0.02):\n+    A = G @ W.T - W @ G.T\n+    I = torch.eye(A.size(0), device=A.device, dtype=A.dtype)\n+    return torch.linalg.solve(I + 0.5 * alpha * A, I - 0.5 * alpha * A) @ W\n"),
                    ToolItem("bash", "pytest tests/test_cayley_ortho.py -q", "exit 0 · err < 1e-6", "mint"),
                    ToolItem("bash", "modal run --dry-run cayley_2xH100.py", "est. 2.4 H100-hrs", "rose"),
                ],
                collapsed_summary="Staged cayley_stiefel.py (+64/-0), passed orthogonality check (err < 1e-6), ready for gate.",
            ),
        ]
        self.runs = [
            LiveRunItem(
                "exp-142", 1, "F1", "ChebMuon-RMS", "mint", 5000, 5000, "DONE",
                "val_loss 2.148 · 176k tok/s · gnorm 0.39 · 3/3 seeds",
                "watchdog: 0 NaNs · BF16 verified",
                2.148, "2.148", "1.18x", False, False,
                [0, 1250, 2500, 3750, 5000], [2.38, 2.28, 2.21, 2.17, 2.148], 0.014,
            ),
            LiveRunItem(
                "exp-143", 1, "F1", "Cosine Ortho Cadence", "sky", 3420, 5000, "LIVE",
                "val_loss 2.156 · 184k tok/s · gnorm 0.42 · ETA 6m",
                "watchdog: spectral bound 1.02 OK · polling every 200 steps",
                2.156, "2.156", "1.24x", False, False,
                [0, 1100, 2200, 3420], [2.38, 2.29, 2.22, 2.156], 0.0,
            ),
            LiveRunItem(
                "exp-144", 2, "F2", "Decoupled Dual-EMA Trust", "lilac", 1180, 5000, "LIVE",
                "val_loss 2.254 · 92k tok/s · gnorm 0.61 · ETA 14m",
                "watchdog: beta2 stability OK · auto-abort if gnorm > 2.5",
                2.254, "2.254", "1.06x", False, False,
                [0, 600, 1180], [2.39, 2.31, 2.254], 0.0,
            ),
            LiveRunItem(
                "exp-145", 3, "F3", "Cayley Manifold Retraction", "rose", 0, 5000, "GATE",
                "Triton Stiefel kernel ready on 2x H100 · waiting approval",
                "watchdog: preflight err < 1e-6",
                0.0, "—", "—", False, False, [], [], 0.0,
            ),
            LiveRunItem(
                "ref-muon", 0, "REF", "Muon Baseline", "silver", 5000, 5000, "REF",
                "", "", 2.242, "2.242", "1.00x", True, True,
                [0, 1250, 2500, 3750, 5000], [2.39, 2.32, 2.28, 2.255, 2.242], 0.0,
            ),
            LiveRunItem(
                "ref-adamw", 0, "REF", "AdamW Baseline", "silver", 5000, 5000, "REF",
                "", "", 2.330, "2.330", "0.94x", True, True,
                [0, 1250, 2500, 3750, 5000], [2.40, 2.37, 2.35, 2.338, 2.330], 0.0,
            ),
        ]
        m1 = Matrix2DState(
            title="Spectral σ(W)", bound_label="[0.88, 1.04]",
            col_headers=["S1", "S2", "S3", "S4", "S5"], summary_header="σ_max",
            row_labels=["L01", "L06", "L12", "L18", "L24"],
            values=[
                [0.69, 0.78, 0.86, 0.94, 0.98],
                [0.72, 0.82, 0.90, 0.97, 1.01],
                [0.77, 0.84, 0.89, 0.92, 0.94],
                [0.70, 0.81, 0.93, 0.99, 1.03],
                [0.74, 0.85, 0.93, 0.97, 0.99],
            ],
            row_summaries=["0.98", "1.01", "0.94", "1.03", "0.99"],
            vmin=0.65, vmax=1.04, scale_min_label="0.65", scale_max_label="1.04 bound",
        )
        m2 = Matrix2DState(
            title="Grad Spike gnorm", bound_label="[<0.65 OK]",
            col_headers=["1k", "2k", "3k", "4k", "5k"], summary_header="peak",
            row_labels=["Attn", "MLP1", "MLP2", "Embed", "Head"],
            values=[
                [0.42, 0.45, 0.48, 0.51, 0.49],
                [0.50, 0.55, 0.58, 0.62, 0.57],
                [0.48, 0.52, 0.56, 0.60, 0.54],
                [0.31, 0.34, 0.36, 0.35, 0.33],
                [0.39, 0.44, 0.47, 0.52, 0.46],
            ],
            row_summaries=["0.51", "0.62", "0.60", "0.36", "0.52"],
            vmin=0.25, vmax=0.75, scale_min_label="0.25", scale_max_label="0.75 clip",
        )
        self.matrix = m1
        self.per_front_matrices = {1: m1, 2: m2, 3: m1}
        self.breakthroughs = [
            BreakthroughItem(
                1, "INV-01", "INVENTION", "mint", "ChebMuon-RMS", "exp-142",
                "Belief#89 · 0.94", "Front F1 · exp-142 · 3/3 seeds verified",
                "2-step Chebyshev polynomial + per-layer RMS spectral rescaling.",
                "val_loss 2.148 (-4.2% vs Muon)", "1.18x tok/s",
                "MECHANISM & FORMULATION",
                "Replaces Muon's 5-step Newton-Schulz iteration (18.4% step-time stall) with a 2-step Chebyshev polynomial P2(X) = 1.5X - 0.5X^3 paired with per-layer RMS spectral rescaling, keeping singular values bounded in [0.88, 1.04] under BF16 while cutting orthogonalization FLOPs by 60%.",
                "3-SEED BENCHMARK MATRIX (1.3B LLAMA · 10B TOKENS)",
                ("OPTIMIZER", "VAL LOSS", "THROUGHPUT", "DELTA VS MUON"),
                [
                    ("ChebMuon-RMS", "2.148", "1.18x", "-4.2% loss · +18%", "mint"),
                    ("Muon Baseline", "2.242", "1.00x", "0.0%", "soft"),
                    ("AdamW Baseline", "2.330", "0.94x", "+3.9%", "muted"),
                ],
                "priml/optim/kronos_muon.py", "BF16 drift < 1.2e-4 vs FP32",
                "def cheb_ortho_p2(X, eps=1e-6):\n    X = X / (X.pow(2).mean(dim=-1, keepdim=True).sqrt() + eps)\n    return 1.5 * X - 0.5 * (X @ X.transpose(-1, -2) @ X)",
            ),
            BreakthroughItem(
                2, "DISC-02", "DISCOVERY", "sky", "Cosine Ortho Cadence", "exp-143",
                "LIVE · 68%", "Front F1 · exp-143 · step 3,420 / 5,000",
                "Post-warmup spectral rank stabilizes so 4-step cadence matches every-step ortho.",
                "val_loss 2.156 (-3.8% vs Muon)", "1.24x tok/s",
                "DISCOVERY & SCALING LAW",
                "Empirical singular-value tracking reveals post-warmup Jacobian drift slows 4.1x after step 1,000; annealing orthogonalization frequency on a cosine schedule preserves conditioning while pushing throughput to 1.24x Muon.",
                "CADENCE ABLATION MATRIX",
                ("SCHEDULE", "VAL LOSS", "THROUGHPUT", "SV DRIFT"),
                [
                    ("Cosine 1->4", "2.156", "1.24x", "0.018", "sky"),
                    ("Fixed Every-1", "2.148", "1.18x", "0.011", "soft"),
                    ("Fixed Every-4", "2.219", "1.26x", "0.094 (spikes)", "rose"),
                ],
                "priml/optim/cosine_cadence.py", "184k tok/s · gnorm 0.42",
                "cadence = 1 + int(3 * 0.5 * (1 - math.cos(math.pi * progress)))\nif step % cadence == 0:\n    grad = cheb_ortho_p2(grad)",
            ),
            BreakthroughItem(
                3, "DIAG-03", "DIAGNOSIS", "lilac", "Decoupled Dual-EMA Trust", "exp-144",
                "Belief#87 · 0.89", "Front F2 · exp-144 · Root Cause & Fix Verified",
                "Diagnosed 4k-step spike resonance between weight decay & beta2 EMA inside spectral clip.",
                "0 grad spikes @ 10B tok", "gnorm < 0.65",
                "ROOT-CAUSE DIAGNOSIS & INTERVENTION",
                "Pinpointed 4.2k-step gradient explosions (gnorm 14.8) to coupled weight-decay + second-moment EMA resonance under spectral clipping; isolating an independent trust radius r_t outside the clip operator eliminates spikes completely.",
                "FAULT ISOLATION & CONTROL MATRIX",
                ("ARM", "SPIKES (N=8)", "MAX GNORM", "VERDICT"),
                [
                    ("Decoupled Trust r_t", "0 / 8", "0.62", "RESOLVED", "mint"),
                    ("Coupled Decay+Clip", "8 / 8", "14.80", "ROOT CAUSE", "rose"),
                    ("Zero-Decay Null Control", "0 / 8", "0.71", "CONTROL OK", "soft"),
                ],
                "priml/optim/dual_ema_trust.py", "0 spikes · watchdog verified",
                "trust = (m_fast.norm() / (v_slow.sqrt().norm() + 1e-8)).clamp(max=1.5)\nparam.add_(cheb_ortho_p2(m_fast), alpha=-lr * trust)",
            ),
        ]
        self._build_showcase_dag_unlocked("Issue#1", "Beat AdamW & Muon")

    def _load_chip_showcase_unlocked(self) -> None:
        self.target_summary = "Target: Fix N3 Tile -42ps STA Violation & Droop <25mV"
        self.loop_badge = "[AUTO · SIM 11/16]"
        self.session_meta = "deep session · 5 agents · RTL+SPICE"
        self.headline_result = "Staggered-Wake Skew 18.4mV"
        self.headline_delta = "(+7.2ps slack)"
        self.col_candidate, self.col_primary, self.col_secondary = "DESIGN ARM", "IR-DROP", "SLACK"
        self.plot_title, self.plot_horizon = "Dynamic Droop (mV)", "5ns wakeup"
        self.plot_y_min, self.plot_y_max, self.plot_lower_is_better = 14.0, 52.0, True
        self.well_footer_left = "Belief#41: Clock-Gater di/dt Root Cause (6/6 corners)"
        self.well_footer_right = "0 DRC · Iso-area verified"
        self.cost_usd, self.budget_usd = 11.20, 40.00
        self.hardware_summary = "16-core EDA Sandbox · Ngspice + Verilator"
        self.cost_breakdown = "SPICE $7.90 · CLI $2.80 · STA $0.50"
        self.total_inquiries, self.total_edges = 860, 2410
        self.registry_footer_left = "Baseline N3 Tile: 47.8mV droop · -42.0ps slack"
        self.registry_footer_right = "0.65V TT/SS0p6V Corners"

        self.fronts = [
            FrontLane(1, "Issue#412", "IR-Drop Root Cause", "sky", "SPICE 8w", 6.10, 0.88, False),
            FrontLane(2, "Issue#419", "DVFS Grid Mesh", "lilac", "STA 4w", 5.10, 0.45, False),
        ]
        self.blocks = [
            AgentBlock(
                "c1-sci", 1, "SCIENTIST", "Cross-Commit Timing & Power Diagnosis", "sky", "19:02:11",
                tools=[
                    ToolItem("tool", "graph.py path SimRun#412 Commit#88 · traced clock-gater merge"),
                    ToolItem("tool", "parse_waveform PowerTrace#19.vcd · 1.84x di/dt current spike @ t=1.2ns"),
                ],
                narrative="Connected SimRun#412 (-42ps slack collapse at 0.65V) to Commit#88 (merged 64 MAC clock-gaters) and PowerTrace#19: synchronized enable edges draw 1.84x peak di/dt, inducing 47.8mV local VDD droop.",
            ),
            AgentBlock(
                "c1-cod", 1, "CODER", "RTL Skew Insertion & SPICE Sweep", "ink", "● active", active=True,
                tools=[
                    ToolItem("edit", "rtl/mac_tile_clkgate.sv", "(+28/-6)", "mint", "rtl/mac_tile_clkgate.sv",
                             "+  // 4-phase 250ps staggered wake-enable ring\n+  assign cg_en_phase[g] = wake_req_q[g % 4];\n"),
                    ToolItem("bash", "ngspice -b spice/n3_pdn_transient.sp", "droop 18.4mV · +7.2ps", "mint"),
                ],
            ),
        ]
        self.runs = [
            LiveRunItem("sim-91", 1, "F1", "4-Phase Wake Skew", "sky", 360, 500, "LIVE",
                        "droop 18.4mV · slack +7.2ps · 382mW · DRC 0", "watchdog: di/dt < 25mV ceiling",
                        18.4, "18.4mV", "+7.2ps", False, False, [0, 150, 300, 360], [47.8, 31.0, 21.5, 18.4]),
            LiveRunItem("ref-n3", 0, "REF", "Merged Gater Baseline", "silver", 500, 500, "REF",
                        "", "", 47.8, "47.8mV", "-42.0ps", True, True, [0, 250, 500], [48.2, 47.9, 47.8]),
        ]
        self.matrix = Matrix2DState(
            title="Tile IR-Drop (mV)", bound_label="[<25mV spec]",
            col_headers=["T0", "T1", "T2", "T3", "T4"], summary_header="peak",
            row_labels=["RowA", "RowB", "RowC", "RowD", "RowE"],
            values=[[16.2, 17.4, 18.4, 17.1, 15.9], [17.0, 18.1, 18.9, 17.8, 16.4],
                    [15.8, 16.9, 17.5, 16.7, 15.5], [16.5, 17.7, 18.2, 17.0, 16.1],
                    [15.2, 16.1, 16.8, 15.9, 14.8]],
            row_summaries=["18.4", "18.9", "17.5", "18.2", "16.8"],
            vmin=14.0, vmax=30.0, scale_min_label="14mV", scale_max_label="25mV max",
        )
        self.per_front_matrices = {1: self.matrix, 2: self.matrix}
        self.breakthroughs = [
            BreakthroughItem(
                1, "DIAG-01", "DIAGNOSIS", "sky", "Clock-Gater di/dt Droop", "sim-91",
                "Belief#41 · 0.95", "Front F1 · sim-91 · 6/6 PVT corners verified",
                "Root-caused -42ps STA failure to synchronized clock-gater wakeup di/dt spike; 4-phase skew cuts droop 61% at iso-area.",
                "droop 18.4mV (-61.5%)", "slack +7.2ps (0 area)",
                "ROOT-CAUSE DIAGNOSIS & FIX",
                "Eliminated resistive-mesh hypothesis (M11 strap widening saved only 4.1mV at +3.2% area) and proved synchronized wakeup across Commit#88's 64 merged gaters caused 47.8mV inductive L*di/dt droop. Staggering wake-enable across 4x250ps phases restores +7.2ps positive slack at zero area cost.",
                "PVT CORNER & RIVAL MATRIX",
                ("INTERVENTION", "PEAK DROOP", "WNS SLACK", "AREA DELTA"),
                [
                    ("4-Phase Wake Skew", "18.4mV", "+7.2ps", "0.0%", "mint"),
                    ("2x M11 Power Straps", "43.7mV", "-34.1ps", "+3.2%", "rose"),
                    ("Commit#88 Baseline", "47.8mV", "-42.0ps", "0.0%", "muted"),
                ],
                "rtl/mac_tile_clkgate.sv", "0 DRC · +7.2ps WNS",
                "always_ff @(posedge clk) wake_pipe <= {wake_pipe[2:0], tile_wake_en};\nassign cg_en_bank[b] = wake_pipe[b]; // 250ps staggered di/dt",
            )
        ]
        self._build_showcase_dag_unlocked("Issue#400", "N3 Tile STA -42ps")

    def _load_bio_showcase_unlocked(self) -> None:
        self.target_summary = "Target: Potency IC50 <20nM with hERG Safety >10uM"
        self.loop_badge = "[AUTO · ASSAY 7/12]"
        self.session_meta = "deep session · 4 agents · ADMET+FEP"
        self.headline_result = "Ortho-F Pyridine 13.8nM"
        self.headline_delta = "(hERG 16.4uM)"
        self.col_candidate, self.col_primary, self.col_secondary = "ANALOG", "IC50", "hERG"
        self.plot_title, self.plot_horizon = "Target IC50 (nM)", "design steps"
        self.plot_y_min, self.plot_y_max, self.plot_lower_is_better = 10.0, 48.0, True
        self.well_footer_left = "Belief#63: Linker pKa Shift Drives hERG Cliff (p=0.002)"
        self.well_footer_right = "Solubility control clean"
        self.cost_usd, self.budget_usd = 9.60, 35.00
        self.hardware_summary = "RDKit + OpenMM GPU Docking Sandbox"
        self.cost_breakdown = "FEP $6.80 · CLI $2.40 · QC $0.40"
        self.total_inquiries, self.total_edges = 640, 1920
        self.registry_footer_left = "Batch#39 Cliff: IC50 15nM · hERG 0.9uM (toxic)"
        self.registry_footer_right = "Kinase Lead Series · ADMET"

        self.fronts = [FrontLane(1, "Issue#204", "hERG pKa Cliff", "sky", "OpenMM GPU", 9.60, 0.80, False)]
        self.blocks = [
            AgentBlock(
                "b1-sci", 1, "SCIENTIST", "hERG Cardiotoxicity Cliff Diagnosis", "sky", "16:10:04",
                narrative="Traced Batch#33->#39 hERG IC50 collapse (18uM -> 0.9uM) across Assay#204 + ChemEdit#12: linker rigidification raised amine basicity by +1.1 pKa units, protonating the ligand at physiological pH 7.4 and locking it into the hERG Tyr652 cation-pi pore.",
            ),
            AgentBlock(
                "b1-cod", 1, "CODER", "pKa-Matched Analog Screen", "ink", "● active", active=True,
                tools=[
                    ToolItem("bash", "python screen_ortho_fluoro_analogs.py --matched-logd", "IC50 13.8nM · hERG 16.4uM", "mint"),
                ],
            ),
        ]
        self.runs = [
            LiveRunItem("fep-22", 1, "F1", "Ortho-F Pyridine-4b", "sky", 75, 100, "LIVE",
                        "IC50 13.8nM · hERG 16.4uM · pKa 6.35", "watchdog: logD=2.8 matched · precipitation 0%",
                        13.8, "13.8nM", "16.4uM", False, False, [0, 25, 50, 75], [41.0, 26.5, 17.2, 13.8]),
            LiveRunItem("ref-b39", 0, "REF", "Batch#39 Rigid Linker", "silver", 100, 100, "REF",
                        "", "", 15.2, "15.2nM", "0.9uM", True, True, [0, 50, 100], [38.0, 22.0, 15.2]),
        ]
        self.matrix = Matrix2DState(
            title="Selectivity Index", bound_label="[>500x safe]",
            col_headers=["pH6.8", "pH7.0", "pH7.2", "pH7.4", "pH7.6"], summary_header="SI",
            row_labels=["Pyr-4b", "Pyr-4a", "Pyr-3c", "Batch39", "Ctrl"],
            values=[[0.82, 0.88, 0.93, 0.97, 0.98], [0.75, 0.80, 0.86, 0.90, 0.92],
                    [0.60, 0.65, 0.72, 0.78, 0.81], [0.22, 0.25, 0.28, 0.31, 0.35],
                    [0.50, 0.52, 0.55, 0.58, 0.60]],
            row_summaries=["1188x", "840x", "510x", "59x", "320x"],
            vmin=0.2, vmax=1.0, scale_min_label="50x", scale_max_label="1200x SI",
        )
        self.per_front_matrices = {1: self.matrix}
        self.breakthroughs = [
            BreakthroughItem(
                1, "DIAG-01", "DIAGNOSIS", "sky", "pKa-Decoupled Ortho-F Lead", "fep-22",
                "Belief#63 · 0.93", "Front F1 · fep-22 · logD-matched control",
                "Diagnosed protonation-driven hERG pore binding (+1.1 pKa shift); ortho-F inductive tuning restores 1,188x safety window.",
                "IC50 13.8nM (potent)", "hERG 16.4uM (18x safer)",
                "MECHANISM DIAGNOSIS & LEAD REDESIGN",
                "Ruled out patch-clamp precipitation artifact via nephelometry control and isolated pKa shift (7.4 -> 8.5) from ChemEdit#12. Ortho-fluorination lowers basicity back to pKa 6.35 at constant logD 2.8, retaining <15nM target binding while clearing hERG >16uM.",
                "ASSAY & CONTROL MATRIX",
                ("COMPOUND", "TARGET IC50", "hERG IC50", "pKa / logD"),
                [
                    ("Ortho-F Pyridine-4b", "13.8nM", "16.4uM", "6.35 / 2.8", "mint"),
                    ("Batch#39 Unsubstituted", "15.2nM", "0.9uM", "8.48 / 2.7", "rose"),
                ],
                "chem/screen_ortho_fluoro.py", "SI 1,188x · p=0.002",
                "mol = Chem.MolFromSmiles('Fc1cc(NCC2CC2)ccn1')  # inductive pKa -2.1 shift",
            )
        ]
        self._build_showcase_dag_unlocked("Assay#204", "hERG Cliff 0.9uM")

    def _load_quant_showcase_unlocked(self) -> None:
        self.target_summary = "Target: Audit 2025 Alpha Decay & Isolate Zero-Leak Signal"
        self.loop_badge = "[AUTO · FOLD 6/6]"
        self.session_meta = "deep session · 4 agents · Zero-Leak Audit"
        self.headline_result = "Dispersion-Residual 1.94"
        self.headline_delta = "(0.00 leak)"
        self.col_candidate, self.col_primary, self.col_secondary = "STRATEGY", "SHARPE", "T-STAT"
        self.plot_title, self.plot_horizon = "OOS Sharpe", "6 regime folds"
        self.plot_y_min, self.plot_y_max, self.plot_lower_is_better = 0.2, 2.3, False
        self.well_footer_left = "Belief#52: t+5m Settlement Lag Leak Falsified"
        self.well_footer_right = "Shuffled-date null Sharpe 0.03"
        self.cost_usd, self.budget_usd = 4.80, 25.00
        self.hardware_summary = "Vectorized DuckDB/NumPy Tick Sandbox"
        self.cost_breakdown = "Compute $1.90 · CLI $2.60 · Audit $0.30"
        self.total_inquiries, self.total_edges = 910, 2780
        self.registry_footer_left = "Raw Backtest#181: 2.90 -> 0.40 live"
        self.registry_footer_right = "2019-2026 Minute Bars · 6 Folds"

        self.fronts = [FrontLane(1, "Issue#181", "Settlement Leak Audit", "sky", "CPU 10c", 4.80, 0.92, False)]
        self.blocks = [
            AgentBlock(
                "q1-crit", 1, "CRITIC", "Timestamp Lookahead Leak Discovery", "rose", "11:04:19",
                tools=[
                    ToolItem("tool", "diff DataPR#52 ExecLog#91 · t0 bar ingested t+5m CME settlement print"),
                    ToolItem("bash", "pytest tests/test_shuffled_null_bars.py -q", "null Sharpe 0.03 · zero leak", "mint"),
                ],
                narrative="Falsified 'alpha crowding' story: DataPR#52 joined t+5m futures settlement prices onto t0 equity close bars. Under strict t+15m execution, raw overnight reversal collapses to 0.38, while vol-scaled cross-sector dispersion survives at OOS Sharpe 1.94 (t=3.58).",
            ),
        ]
        self.runs = [
            LiveRunItem("bt-204", 1, "F1", "Vol-Scaled Dispersion (t+15m)", "mint", 90, 100, "LIVE",
                        "OOS Sharpe 1.94 · t-stat 3.58 · leak_corr 0.00", "watchdog: strict causal asof-join verified",
                        1.94, "1.94", "t=3.58", False, False, [0, 30, 60, 90], [0.55, 1.28, 1.71, 1.94]),
            LiveRunItem("ref-raw", 0, "REF", "Leaky Reversal Fixed (t+15m)", "silver", 100, 100, "REF",
                        "", "", 0.38, "0.38", "t=0.71", True, True, [0, 50, 100], [0.44, 0.40, 0.38]),
        ]
        self.matrix = Matrix2DState(
            title="Fold OOS Sharpe", bound_label="[6 Regimes]",
            col_headers=["2021", "2022", "2023", "2024", "2025"], summary_header="mean",
            row_labels=["Disp+15m", "Disp+30m", "Raw+15m", "ShufNull", "Sector0"],
            values=[[1.82, 2.05, 1.91, 1.98, 1.94], [1.71, 1.89, 1.79, 1.84, 1.81],
                    [0.42, 0.35, 0.40, 0.36, 0.38], [0.05, -0.02, 0.04, 0.01, 0.03],
                    [1.10, 1.22, 1.15, 1.18, 1.14]],
            row_summaries=["1.94", "1.81", "0.38", "0.02", "1.16"],
            vmin=0.0, vmax=2.1, scale_min_label="0.0", scale_max_label="2.1 Sharpe",
        )
        self.per_front_matrices = {1: self.matrix}
        self.breakthroughs = [
            BreakthroughItem(
                1, "AUD-01", "AUDIT", "amber", "Settlement-Lag Leak + Dispersion Signal", "bt-204",
                "Belief#52 · 0.96", "Front F1 · bt-204 · 6/6 OOS folds + shuffled null",
                "Exposed t+5m futures settlement lookahead leak in DataPR#52 and isolated clean OOS Sharpe 1.94 dispersion residual.",
                "OOS Sharpe 1.94 (clean)", "Null Sharpe 0.02 (no leak)",
                "LEAK AUDIT & SURVIVING SIGNAL MECHANISM",
                "Proved 84% of Backtest#181's pre-2024 Sharpe 2.9 came from DataPR#52 joining t+5m CME settlement prints onto 16:00 close signals. Enforcing causal t+15m auction fills plus cross-sector vol dispersion recovers a genuine regime-stable OOS Sharpe 1.94 across 2021-2026.",
                "CAUSAL AUDIT MATRIX (6 REGIME FOLDS)",
                ("PIPELINE", "OOS SHARPE", "T-STAT", "LEAK STATUS"),
                [
                    ("Causal t+15m Dispersion", "1.94", "3.58", "CLEAN (verified)", "mint"),
                    ("Causal t+15m Raw Reversal", "0.38", "0.71", "COLLAPSED", "soft"),
                    ("Shuffled-Timestamp Null", "0.02", "0.11", "NULL OK", "muted"),
                ],
                "backtest/causal_asof_dispersion.py", "0 lookahead · 6/6 folds",
                "fills = pd.merge_asof(signals, prints, left_on='decision_ts_plus_15m', right_on='exchange_ts', direction='forward')",
            )
        ]
        self._build_showcase_dag_unlocked("Backtest#181", "Sharpe 2.9 -> 0.4")

    def _build_showcase_dag_unlocked(self, root_handle: str, root_sub: str) -> None:
        self.graph_nodes = [
            GraphNodeBox(root_handle, f"{root_handle} · ROOT", root_sub[:20], 0, 1, "#3A3F4D", "#D0D4DD"),
        ]
        self.graph_edges = []
        for slot, fl in enumerate(self.fronts[:3]):
            self.graph_nodes.append(
                GraphNodeBox(
                    fl.handle, f"{fl.handle} · Front F{fl.idx}", fl.short_name[:18],
                    1, slot, "#D8B4FE" if fl.gated else "#22252E",
                    "#A7F3D0" if slot == 0 else ("#D8B4FE" if slot == 1 else "#BAE6FD"),
                    dashed=fl.gated,
                )
            )
            self.graph_edges.append(GraphEdgeArrow(root_handle, fl.handle, "#8E95A3"))

        non_ref = [r for r in self.runs if not r.is_baseline][:3]
        for slot, r in enumerate(non_ref):
            self.graph_nodes.append(
                GraphNodeBox(
                    r.exp_id, f"{r.name[:13]} · {r.state}", f"{r.exp_id} · {r.primary_fmt}",
                    2, slot, "#A7F3D0" if r.state == "DONE" else ("#BAE6FD" if r.state == "LIVE" else "#D8B4FE"),
                    "#A7F3D0" if r.state in ("DONE", "LIVE") else "#FBCFE8",
                    dashed=r.state == "GATE",
                )
            )
            if slot < len(self.fronts):
                self.graph_edges.append(GraphEdgeArrow(self.fronts[slot].handle, r.exp_id, "#8E95A3"))

        for slot, bt in enumerate(self.breakthroughs[:3]):
            raw_bid = bt.badge_right.split("·")[0].strip()
            bid = bt.code if raw_bid.upper() in ("", "LIVE", "GATE", "REF") else raw_bid
            short_bt = bt.name.replace("Decoupled ", "")[:21]
            self.graph_nodes.append(
                GraphNodeBox(
                    bid, f"★ {bt.code} ({bt.kind[:4]})", short_bt,
                    3, slot, "#A7F3D0", "#A7F3D0",
                )
            )
            if slot < len(non_ref):
                self.graph_edges.append(GraphEdgeArrow(non_ref[slot].exp_id, bid, "#A7F3D0"))

        self.footer_engine_line = (
            f"engine: infera-v0.1 · {self.total_inquiries:,} inquiries · "
            f"{len(self.breakthroughs)} breakthroughs promoted"
        )


def _fmt_duration(seconds: float) -> str:
    total = int(max(0.0, seconds))
    if total < 60:
        return f"{total}s"
    if total < 3600:
        return f"{total // 60}m"
    hours, rest = divmod(total, 3600)
    return f"{hours}h{rest // 60:02d}m"


def _short_front_title(title: str, fallback: str) -> str:
    clean = title
    for prefix in ("Front 1:", "Front 2:", "Front 3:", "Front 4:", "Resolve ", "Diagnose ", "Test ", "Separate "):
        if clean.startswith(prefix):
            clean = clean[len(prefix):].strip()
    words = clean.split()
    return " ".join(words[:3])[:22] if words else fallback


def _classify_outcome_kind(text: str) -> Tuple[str, str]:
    low = text.lower()
    if any(k in low for k in ("leak", "lookahead", "confound", "audit", "contaminat", "seed bug")):
        return "AUDIT", "AUD"
    if any(k in low for k in ("root cause", "diagnos", "stems from", "caused by", "droop", "cliff", "explains why")):
        return "DIAGNOSIS", "DIAG"
    if any(k in low for k in ("phase transition", "scaling law", "impossibility", "bound", "dissociation", "crossover", "sign flip")):
        return "DISCOVERY", "DISC"
    if any(k in low for k in ("optimizer", "algorithm", "clipping", "architecture", "mechanism", "novel", "invent", "outperform")):
        return "INVENTION", "INV"
    return "FINDING", "FND"


def _role_color(role: str) -> str:
    r = role.upper()
    if r in ("RESEARCHER", "EXPLORER", "CLUSTER_READER", "READER"):
        return "lilac"
    if r in ("SCIENTIST", "PLANNER"):
        return "sky"
    if r in ("CRITIC",):
        return "rose"
    if r in ("INVENTION", "DIAGNOSIS", "DISCOVERY", "AUDIT", "FINDING"):
        return "mint"
    return "ink"


def _default_role_subtitle(role: str) -> str:
    return {
        "EXPLORER": "Full-Topology DFS Comprehension",
        "SCIENTIST": "Hypothesis & Mechanism Synthesis",
        "RESEARCHER": "Primary Literature & Repo Audit",
        "PLANNER": "Decisive Protocol & Control Design",
        "CODER": "Preflight, Synthesis & Execution",
        "CRITIC": "Falsification & Statistical Audit",
        "CLUSTER_READER": "Cluster DFS Read",
        "READER": "Corpus Read",
    }.get(role.upper(), "Autonomous Pass")
