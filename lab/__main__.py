"""Command-line entry point for running autonomous research campaigns.

Usage:
  uv run python -m lab --graph trackinizer/web/scripts/graph_structure.json --rounds 3
  uv run python -m lab --api --rounds 2 --cli claude --autonomy sandboxed
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable

from lab import campaign, reader, standard
from lab.tools import ASK, EDITS, SANDBOXED, Bench


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m lab",
        description="Run autonomous scientific discovery campaigns over a knowledge graph.",
    )
    parser.add_argument(
        "--graph",
        type=str,
        default="",
        help="Path to an offline graph JSON file (e.g. trackinizer/web/scripts/graph_structure.json).",
    )
    parser.add_argument(
        "--api",
        action="store_true",
        help="Read the graph live over HTTP via --url, TRACKINIZER_URL, or trax profile.",
    )
    parser.add_argument(
        "--url",
        type=str,
        default="",
        help="Trackinizer server URL (e.g. http://127.0.0.1:8813). Implies --api and wires TRACKINIZER_URL for agents.",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=3,
        help="Number of research rounds to run in this campaign (default: 3).",
    )
    parser.add_argument(
        "--turns",
        type=int,
        default=24,
        help="Maximum agent turn budget per round (default: 24).",
    )
    parser.add_argument(
        "--cli",
        choices=["claude", "gemini", "sagent"],
        default="claude",
        help="Underlying coding CLI runner (default: claude).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="",
        help="Model identifier to pass to the CLI (e.g. claude-3-7-sonnet).",
    )
    parser.add_argument(
        "--coder-cli",
        choices=["sagent", "claude", "gemini", "same", ""],
        default="sagent",
        help="CLI engine for CODER (default: sagent; pass 'same' or another CLI to override).",
    )
    parser.add_argument(
        "--coder-model",
        type=str,
        default="",
        help="Optional model override for CODER (e.g. anthropic/sonnet or openai/gpt-5).",
    )
    parser.add_argument(
        "--wesearch",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Wire wesearch.mcp.server into supported CLIs (default: enabled).",
    )
    parser.add_argument(
        "--reader-model",
        type=str,
        default="",
        help="Optional model override for parallel cluster-comprehension readers (defaults to --model).",
    )
    parser.add_argument(
        "--workdir",
        type=str,
        default=".",
        help="Workspace directory where agents write files and artifacts persist.",
    )
    parser.add_argument(
        "--context",
        action="append",
        default=[],
        help=(
            "Primary data/knowledge sources to ingest into the campaign's shared pkg-atlas MCP store "
            "before Round 1 (repeatable or comma-separated: local repos, PDF/paper dirs, vault:<dir>, "
            "openapi:<spec>, hf:<repo>, github:<o/r>, arxiv:<id>, doi:<doi>, pypi:/npm:/crates:/go:, or URLs)."
        ),
    )
    parser.add_argument(
        "--context-scope",
        type=str,
        default="",
        help="Optional comma-separated source scope filter isolating pkg-atlas queries to specific sources.",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="",
        help="Initial research question or objective for Round 1.",
    )
    parser.add_argument(
        "--autonomy",
        choices=[ASK, EDITS, SANDBOXED],
        default=SANDBOXED,
        help="Agent autonomy posture: ask, edits, or sandboxed (default: sandboxed).",
    )
    parser.add_argument(
        "--reliability",
        type=int,
        default=0,
        help="Auditor reading budget per round (default: 0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for referee side-assignment unlabelled pairs (default: 0).",
    )
    parser.add_argument(
        "--skill",
        type=str,
        default="",
        help="Path to an existing MUTATED_SKILL.md (defaults to workdir or latest sibling workdir_*).",
    )
    parser.add_argument(
        "--thinking",
        type=int,
        default=12000,
        help="Max thinking tokens per CLI turn (default: 12000).",
    )
    parser.add_argument(
        "--resume",
        default="",
        help=("Comma-separated handles of fronts ALREADY sealed in the graph "
              "(e.g. Issue#885,Issue#886). Starts the round at the "
              "specialists instead of re-opening them, so a round that died "
              "after its opening turn does not pay for that turn twice."),
    )
    parser.add_argument(
        "--resume-role",
        default="RESEARCHER",
        help=("Starting specialist role when --resume is set (default: "
              "RESEARCHER; e.g. PLANNER if external evidence is already "
              "filed in the graph)."),
    )
    parser.add_argument(
        "--resume-literature",
        action="store_true",
        help=("Mark resumed fronts' external-evidence ledger item satisfied when "
              "starting at a role after RESEARCHER."),
    )
    parser.add_argument(
        "--resume-executed",
        action="store_true",
        help=("Mark resumed fronts' sandbox-execution ledger item satisfied when "
              "starting at CRITIC/SCIENTIST after an observed completed CODER run."),
    )
    parser.add_argument(
        "--resume-reviewed",
        action="store_true",
        help=("Mark resumed fronts' Critic-review ledger item satisfied when "
              "starting at SCIENTIST after an observed CRITIC clearance."),
    )
    parser.add_argument(
        "--resume-carried",
        type=str,
        default="",
        help=("Optional path to a prior turn's JSON envelope to pass as "
              "carried context when resuming past RESEARCHER."),
    )
    parser.add_argument(
        "--resume-carried-from",
        type=str,
        default="",
        help="Role name that produced --resume-carried (e.g. RESEARCHER, PLANNER, CODER).",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=reader.BUDGET,
        help=(f"Inline prompt render character budget per agent "
              f"(default: {reader.BUDGET}). Below this an agent is shown a "
              f"clipped corpus and cannot find a question in the regions it "
              f"was never given."),
    )
    parser.add_argument(
        "--sequential",
        action="store_true",
        help="Run reader batches, parallel asks, and end-of-round referees sequentially (1 worker) instead of concurrently.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=3600,
        help="Per-agent subprocess timeout in seconds (default: 3600).",
    )
    parser.add_argument(
        "--gpu",
        choices=("", "modal"),
        default="",
        help="Optional compute backend hint exposed to sandboxed engineers (e.g. 'modal').",
    )
    parser.add_argument(
        "--tui",
        action="store_true",
        help="Launch the full-screen 12.5Hz interactive Infera Discovery TUI (terminal).",
    )
    parser.add_argument(
        "--watch",
        action="store_true",
        help="Attach --tui read-only to a running campaign's .infera-bus.jsonl spool.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run the interactive multi-domain live TUI showcase (zero paid API calls).",
    )
    parser.add_argument(
        "--domain",
        choices=("ml", "chip", "bio", "quant"),
        default="ml",
        help="Initial domain telemetry preset when running --tui --demo (default: ml).",
    )
    return parser.parse_args(argv)


def build_snapshot(args: argparse.Namespace) -> Callable[[], reader.Knowledge]:
    """Return a callable that snapshots the graph on demand.

    `--budget` below `reader.BUDGET` is reported rather than applied silently.
    That value is not a performance knob: `reader` sets it so a working agent
    sees essentially all of its corpus's own text, and an agent shown less
    cannot form a question about the part it was never given — it reasons from
    the fragment it received and reports as though it had the whole. This
    default was once lower than `reader`'s and overrode it unconditionally, so
    every run rendered a clipped corpus with nothing saying so, and the
    resulting partial reads looked exactly like agents choosing badly.
    """
    render_budget = int(getattr(args, "budget", 0) or 0)
    if 0 < render_budget < reader.BUDGET:
        print(f"WARNING: --budget {render_budget} is below the working-agent "
              f"render budget of {reader.BUDGET}; agents will be shown a "
              f"clipped corpus and may form questions about the visible part.")

    def _with_budget(k: reader.Knowledge) -> reader.Knowledge:
        if render_budget > 0 and hasattr(k, "budget"):
            k.budget = render_budget
        return k

    if args.graph:
        graph_path = Path(args.graph).resolve()
        if not graph_path.is_file():
            sys.exit(f"Error: graph file not found at {graph_path}")

        def _file_snapshot() -> reader.Knowledge:
            return _with_budget(reader.read_file(graph_path))

        return _file_snapshot

    if getattr(args, "url", "") or args.api:
        url = getattr(args, "url", "") or None

        def _api_snapshot() -> reader.Knowledge:
            return _with_budget(reader.read_api(base=url))

        return _api_snapshot

    # Default fallback: check if standard seeded graph exists
    seeded = Path(__file__).resolve().parent / "support" / "graph_structure.json"
    if seeded.is_file():
        def _default_file_snapshot() -> reader.Knowledge:
            return _with_budget(reader.read_file(seeded))

        return _default_file_snapshot

    # Fallback to reading API
    def _default_api_snapshot() -> reader.Knowledge:
        return _with_budget(reader.read_api())

    return _default_api_snapshot


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    workdir = Path(args.workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)

    if getattr(args, "tui", False) and getattr(args, "demo", False):
        from lab.tui.app import InferaTUIApp

        app = InferaTUIApp(demo_mode=True, initial_domain=getattr(args, "domain", "ml"))
        app.run()
        return 0

    snapshot = build_snapshot(args)

    print("═════════════════════════════════════════════════════════════════")
    print("      TRACKINIZER AUTONOMOUS RESEARCH CAMPAIGN RUNNER            ")
    print("═════════════════════════════════════════════════════════════════")
    print(f"CLI Engine:    {args.cli} {f'({args.model})' if args.model else ''}")
    effective_coder_cli = "" if getattr(args, "coder_cli", "") in ("", "same") else args.coder_cli
    if effective_coder_cli:
        cm = getattr(args, "coder_model", "")
        print(f"Coder Engine:  {effective_coder_cli} {f'({cm})' if cm else ''}")
    print(f"Rounds:        {args.rounds} (turn budget: {args.turns}/round)")
    print(f"Autonomy:      {args.autonomy}")
    print(f"Workdir:       {workdir}")
    print(f"Standard:      {standard.fingerprint()}")
    if args.task:
        print(f"Starting Task: {args.task}")
    print("─────────────────────────────────────────────────────────────────\n")

    initial_earned = ""
    if getattr(args, "skill", ""):
        sp = Path(args.skill).resolve()
        if not sp.is_file():
            sys.exit(f"Error: skill file not found at {sp}")
        raw_skill = sp.read_text()
        initial_earned = (raw_skill.split("## Operational Protocol", 1)[-1].strip()
                          if "## Operational Protocol" in raw_skill else raw_skill.strip())

    bench_env: dict[str, str] = {}
    if getattr(args, "url", ""):
        bench_env["TRACKINIZER_URL"] = args.url
    if getattr(args, "gpu", ""):
        bench_env["LAB_GPU"] = args.gpu

    # Provision campaign-scoped primary pkg-atlas store shared by every role in the discovery loop
    import os as _os
    atlas_store = _os.environ.get("PKG_ATLAS_STORE", "").strip() or str((workdir / ".pkg_atlas" / "context.sqlite").resolve())
    bench_env["PKG_ATLAS_STORE"] = atlas_store
    raw_ctx = [s.strip() for item in getattr(args, "context", []) for s in item.split(",") if s.strip()]
    if raw_ctx:
        bench_env["PKG_ATLAS_SOURCES"] = ",".join(raw_ctx)
        from lab.pkg_atlas.indexer import PackageAtlas
        ctx_atlas = PackageAtlas(store_path=Path(atlas_store))
        ing = ctx_atlas.index_sources(raw_ctx)
        total_files = sum(i.file_count for i in ing.indexed)
        total_chunks = sum(i.chunk_count for i in ing.indexed)
        print(f"Primary Store: {atlas_store} ({len(ing.indexed)} sources, {total_files} files, {total_chunks} chunks)")
        if ing.errors:
            print(f"Context Errors: {ing.errors}")
    if getattr(args, "context_scope", "").strip():
        bench_env["PKG_ATLAS_SCOPE"] = args.context_scope.strip()

    bench = Bench(cli=args.cli, model=args.model, autonomy=args.autonomy,
                  timeout=int(getattr(args, "timeout", 3600) or 3600),
                  env=bench_env or None, thinking=args.thinking,
                  sequential=bool(getattr(args, "sequential", False)),
                  coder_cli=effective_coder_cli,
                  coder_model=getattr(args, "coder_model", ""),
                  wesearch=bool(getattr(args, "wesearch", True)))

    resume_carried = ""
    if getattr(args, "resume_carried", ""):
        cp = Path(args.resume_carried).resolve()
        if not cp.is_file():
            sys.exit(f"Error: resume-carried file not found at {cp}")
        resume_carried = cp.read_text()

    resume_handles = tuple(h.strip() for h in args.resume.split(",") if h.strip())

    if getattr(args, "tui", False):
        import threading
        from lab.tui.app import InferaTUIApp
        from lab.tui.bus import EventBus
        from lab.tui.state import TUIStore

        store = TUIStore()
        # Everything the engine learns goes through the bus: an in-process
        # queue the TUI drains at 20 Hz, plus an append-only JSONL log beside
        # the run so a reopened TUI replays what it missed and anything sharing
        # the directory can stream into it.
        bus = EventBus.from_env(workdir)
        pause_ev = threading.Event()
        try:
            store.hydrate_from_knowledge(snapshot())
        except Exception:
            pass
        store.hardware_summary = (
            f"{args.cli.upper()} ({args.model or 'default'}) · "
            f"{'Modal GPU' if getattr(args, 'gpu', '') == 'modal' else 'Local Sandbox'}"
        )
        if getattr(args, "watch", False):
            app = InferaTUIApp(
                store=store,
                demo_mode=False,
                bus=bus,
                watch_bus=True,
            )
            try:
                app.run()
            finally:
                bus.close()
            return 0
        bench.on_event = bus.publish
        bench.front_gate = store.request_front_approval
        bench.pause_event = pause_ev

        def _toggle_pause(is_paused: bool) -> None:
            if is_paused:
                pause_ev.set()
            else:
                pause_ev.clear()

        def _bg_campaign(st: TUIStore) -> None:
            def _tracked_snapshot():
                k = snapshot()
                st.hydrate_from_knowledge(k)
                return k

            campaign.run(
                bench,
                snapshot=_tracked_snapshot,
                workdir=str(workdir),
                rounds=args.rounds,
                turns=args.turns,
                task=args.task,
                earned=initial_earned,
                seed=args.seed,
                reliability=args.reliability,
                resume=resume_handles,
                resume_role=getattr(args, "resume_role", "RESEARCHER"),
                resume_literature=bool(getattr(args, "resume_literature", False)),
                resume_executed=bool(getattr(args, "resume_executed", False)),
                resume_reviewed=bool(getattr(args, "resume_reviewed", False)),
                resume_carried=resume_carried,
                resume_carried_from=getattr(args, "resume_carried_from", ""),
                autonomy=args.autonomy,
                reader_model=getattr(args, "reader_model", ""),
            )

        app = InferaTUIApp(
            store=store,
            demo_mode=False,
            background_runner=_bg_campaign,
            pause_callback=_toggle_pause,
            bus=bus,
        )
        try:
            app.run()
        finally:
            bus.close()
        return 0

    from lab.tui.bus import EventBus

    headless_bus = EventBus.from_env(workdir)
    bench.on_event = headless_bus.publish
    try:
        campaign_result = campaign.run(
            bench,
            snapshot=snapshot,
            workdir=str(workdir),
            rounds=args.rounds,
            turns=args.turns,
            task=args.task,
            earned=initial_earned,
            seed=args.seed,
            reliability=args.reliability,
            resume=resume_handles,
            resume_role=getattr(args, "resume_role", "RESEARCHER"),
            resume_literature=bool(getattr(args, "resume_literature", False)),
            resume_executed=bool(getattr(args, "resume_executed", False)),
            resume_reviewed=bool(getattr(args, "resume_reviewed", False)),
            resume_carried=resume_carried,
            resume_carried_from=getattr(args, "resume_carried_from", ""),
            autonomy=args.autonomy,
            reader_model=getattr(args, "reader_model", ""),
        )
    finally:
        headless_bus.close()

    print("\n═════════════════════════════════════════════════════════════════")
    print("                   CAMPAIGN FINAL REPORT                         ")
    print("═════════════════════════════════════════════════════════════════\n")
    print(campaign_result.report())
    print("\nArtifacts Written:")
    print(f"  • {workdir / 'FEEDBACK_REPORT.md'}")
    print(f"  • {workdir / 'MUTATED_SKILL.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
