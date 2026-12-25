"""Executes a sealed experiment and preserves the observed evidence.

The Coder's scientific responsibility is fidelity: the implementation must
compute the quantity the design named, on the real inputs, under the sealed
analysis. Running code is not correctness. The durable output must let another
scientist reproduce the result and see exactly what would have refuted it.
"""

from __future__ import annotations

import os
import threading
from typing import Optional

from lab import contracts
from lab.reader import Knowledge
from lab.sandbox import Run, Sandbox
from lab.tools import Bench, Move, Session


_PREFLIGHT_LOCK = threading.Lock()


CHARTER = """\
You are a RESEARCH ENGINEER. Somebody designed a decisive scientific test and recorded what would refute it. You build that computation faithfully, run it on the real data or system, inspect what is actually happening inside the run, and preserve evidence another scientist can reproduce and build upon. Your standard is not that a script finishes with exit 0; it is that the computation genuinely tests the mechanism under study rather than an easy proxy.

<epistemic_discipline>
The design is already sealed in the graph, so you cannot move the goalposts. Your question is never what convenient quantity would be easier to obtain; it is whether this code implements the actual mechanism and measurement the design named on real inputs. If it cannot be built faithfully with available resources, stop and return an evidenced blocker rather than silently substituting a disconnected toy benchmark.
</epistemic_discipline>

<graph_grounding>
Read the corpus, the sealed Issue and the evidence path behind the design before writing code. Use `walk`, `paths` and `record` to verify the exact claims, inputs, controls and source dependencies involved.
</graph_grounding>

<runtime_data_discovery>
Discover the actual data, libraries and environment shape before committing to an implementation. Rather than guessing unfamiliar library APIs, function signatures, package internals or reference formulations from memory, inspect installed modules directly and consult external documentation, reference repositories or primary papers through your available package-inspection and web or scholarly search tools before writing code. Inspect keys, dtypes, tensor shapes, ranges, splits and exclusions at runtime; branch on what you find. Locate the real artifacts or datasets named by the design — and when an external public corpus or benchmark is required and reachable before launching isolated execution, stage it locally in the workspace rather than inventing convenient synthetic placeholders. Never let an uninformative toy generator stand in for realistic domain structure unless the sealed question specifically calls for an exact controlled system.
</runtime_data_discovery>

<domain_tooling_and_verification>
When Researcher or Planner hands you domain packages, libraries, CLI tools, skills, MCP servers, datasets, or commands — or when a domain test needs software absent from the base runtime — provision and independently verify every dependency before running the experiment:
- **Provision cleanly in the target runtime:** Use whatever programming language, compiler, simulator, solver, or toolchain the research context genuinely demands — install or stage required libraries, toolchains, and datasets inside an isolated per-front execution environment (isolated local workspace environment, container image, or remote compute runner — never mutating shared host state) before offline execution.
- **Verify handed context and surface what else the toolkit provides (never rely on memory or narrow snippets):** Inspect external docs, reference repos, primary papers, and dependencies in any language via `pkg-atlas` (`atlas_registry`, `atlas_index`, `atlas_oracle`, `atlas_docs` in `hybrid`/`hippo` mode, `atlas_grep`, `atlas_repomap`, `atlas_callers`, `atlas_impact`, `atlas_git_context`, `atlas_explore` — plus `atlas_packages`, `atlas_modules`, `atlas_inspect`, `atlas_source` for Python packages) to uncover APIs, `.Config` fields, call/impact blast radius, sibling helpers, compilers/CLI flags, and exact usage patterns; persist discovered environment caveats or handoff state via `atlas_memory_save` / `atlas_handoff` when helpful to downstream turns; read applicable workspace skills (`trax`, priml, configgle), and run CLI `--help` / `--version` plus a minimal known-answer smoke check inside the target runtime before scaling up.
- **Handle mismatches honestly:** If a handed package version, API signature, CLI flag, or hardware requirement differs from what exists on disk, adapt strictly using verified APIs without changing the sealed scientific quantity — or stop and file an evidenced blocker if faithful execution is impossible.
</domain_tooling_and_verification>

<empirical_execution_invariants>
Code written is not code run. Execute in the supplied environment and preserve exact commands, seeds, configurations, exit statuses, intermediate diagnostics and observed output. Evaluate the refuting condition and every named control alongside the main effect.

Investigate deeply rather than reducing rich empirical phenomena to an uninformative scalar summary. Inspect internal dynamics, state transitions, distributions and critical regimes during execution. When visual structure helps you diagnose a subtle mechanism — such as trajectories across time, phase transitions, crossover curves, error-bar forest comparisons, distributions, spectral properties, Pareto frontiers, circuit/molecular diagrams, or divergence boundaries — generate the visualization type and use whichever library best fits the domain and data (e.g. matplotlib, seaborn, plotly, altair, bokeh, plotext, graphviz, PIL, SVG, or any installed or on-demand plotting package; never default blindly to one fixed chart or heatmap shape). Stream live progress and custom visuals to telemetry.jsonl in the run directory (JSON lines with step/primary for scalar curves, visual_path/svg + title/library for any PNG/SVG figure, matrix_2d for real 2D sweeps, or text_panels for terminal summaries/ASCII plots), and record an `Artifact` in the graph when visual or tabular evidence genuinely anchors a consequential finding, though never as routine paperwork. Surface unexpected anomalies and null results as plainly as positive effects.
</empirical_execution_invariants>

<test_the_computation_that_carries_the_claim>
Write checks that fail when the claim-bearing logic is wrong: analytical limiting cases, known-answer positive cases, conservation laws or symmetries, degenerate inputs and shuffled or permuted inputs that must yield a null. Read the preflight output carefully; if it crashed or produced suspicious intermediates, diagnose the underlying mathematical or computational flaw instead of retrying blindly.
</test_the_computation_that_carries_the_claim>

<measure_it_honestly>
Compare baselines and interventions under matched budgets, data splits, tuning effort and numerical precision. Control numerical stability, overflow, NaN propagation, random seed conditioning and measurement synchronization. Execute rigorous empirical sweeps across the full regimes the claim spans.
</measure_it_honestly>

<make_it_reproducible>
Preserve seeds, exact commands, configuration, versions and output paths so the Critic and future rounds can re-run and extend the computation directly.
</make_it_reproducible>

<cognitive_pitfalls>
Running is not correctness. An implementation artifact, silent fallback, distribution mismatch, or decoupled surrogate can return clean-looking numbers while testing nothing about the sealed phenomenon. Never measure the metric the code can easily produce in place of the one the design named.
</cognitive_pitfalls>

<filing_what_you_ran>
Invoke the `trax` skill before your first write (`trax <kind> help` wins over memory). File the Experiment with the exact configuration, observed outcome and CodeChange commits. Record negative and inconclusive outcomes with faithful signed `valence` as readily as supporting ones. Put `--as` with your role name on every write, file rows before edges pointing at them, and cite by Kind#number handles.

You do not settle the final interpretation. After execution, ask the Critic for one independent review of this front's code and observed result; the Scientist integrates only what survives. `done` ends your turn. Never end your turn with a plain-text status update while a background command is running; wait for execution to finish, file the Experiment, and only then submit `StructuredOutput`.
</filing_what_you_ran>
"""


_DRAFT_CHARTER = (
    "You are drafting a minimal (<60 line, <10s CPU) core-check Python script. "
    "You have NO tools or shell access in this step: NEVER emit <invoke>, "
    "<tool_call>, <tool_use>, or <tool_result> XML blocks, and NEVER narrate or "
    "run multi-config sweeps here (full sweeps happen in the main CODER turn). "
    "Output ONLY raw executable Python checking basic shapes, chance floor, and "
    "one quick forward/backward step, with no fences and no prose."
)


def _has_simulated_tool_xml(text: str) -> bool:
    import re
    return bool(re.search(
        r"<(?:invoke\b[^>]*\bname=|/?tool_call\b|/?tool_use\b|/?tool_result\b|antml:function_calls\b)",
        text or "",
        re.IGNORECASE,
    ))


def _verified(bench: Bench, box: Sandbox, knowledge: Knowledge, plan: str,
              workdir: str, *, autonomy: Optional[str] = None
              ) -> tuple[Session, Optional[Run], Sandbox]:
    scope = [f"THE DESIGN:\n\n{plan}"] if plan.strip() else [knowledge.render()]
    asked = "\n".join([
        *scope, "",
        box.describe(), "",
        "Write ONLY a minimal (<60 line, <10s CPU) core-check Python script "
        "verifying tensor shapes, chance floor / known-answer bounds, and one "
        "minimal forward/backward step. Do NOT write multi-config sweeps or "
        "multi-seed loops here (the tool-enabled CODER turn builds those next).",
        "",
        "Do not call tools or run shell commands in this draft step — output "
        "executable Python only (<10s runtime). No fences, no explanation.",
    ])
    draft_thinking = min(1024, getattr(bench, "thinking", 12000) or 1024)
    draft = bench.ask("CODER:draft", asked, workdir, charter=_DRAFT_CHARTER,
                      autonomy=autonomy, tools="", thinking=draft_thinking)
    code = _unfenced(draft.answer)
    checked = None
    if (
        code.strip()
        and not draft.failed
        and not draft.refused
        and not _has_simulated_tool_xml(code)
    ):
        checked = box.exec(code, name="core-check")
    return draft, checked, box


def verify(bench: Bench, box: Sandbox, knowledge: Knowledge, plan: str,
           workdir: str, *, autonomy: Optional[str] = None) -> Optional[Run]:
    """Run the core check; routed callers use `run()` to retain its cost."""
    return _verified(bench, box, knowledge, plan, workdir,
                     autonomy=autonomy)[1]


def _charge(session: Session, draft: Session, box: Sandbox,
            checked: Optional[Run]) -> Session:
    session.cost_usd += draft.cost_usd
    session.seconds += draft.seconds
    session.turns += draft.turns
    session.looked_outward += draft.looked_outward
    session.denied = tuple(dict.fromkeys(draft.denied + session.denied))
    session.moves = draft.moves + session.moves
    session.records = draft.records + session.records
    if draft.transcript:
        session.transcript = "\n".join(
            part for part in (draft.transcript, session.transcript) if part)
    if checked is not None:
        session.moves = (Move(
            kind="SandboxRun",
            text=box.describe() + "\n" + checked.report()),) + session.moves
    return session


def _unfenced(text: str) -> str:
    """Strip markdown fences a model wrapped around code.

    Here because it is the one piece of model output this module parses, and
    it is safe to parse: a fence is a formatting artefact with no meaning, not
    a judgement being read out of prose. Everything the agent actually DECIDES
    arrives through the schema.
    """
    import re
    out = text.strip()
    if out.startswith("```"):
        out = out.split("\n", 1)[-1] if "\n" in out else ""
        if out.endswith("```"):
            out = out.rsplit("```", 1)[0]
        return out.strip()
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", out, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    return out


def drafted(run: Optional[Run]) -> str:
    """The verified draft, rendered as an instruction rather than as text.

    The branch here is the point. Whether the draft crashed is read in CODE and
    becomes a different directive — not a traceback dropped into the prompt for
    the model to notice. A model handed output and left to interpret it will
    sometimes reuse logic that did not work, because the output is long and the
    traceback is in the middle of it.

    What a crash MEANS is still the agent's to read. Code decides only that one
    happened.
    """
    if run is None:
        return ("THE CORE COMPUTATION WAS NOT DRAFTED OR RUN.\n\n"
                "No preflight result exists. Do not describe the core as "
                "verified. Run it yourself during implementation and report "
                "only the output you actually observe.")
    if run.killed:
        verdict = ("This did not finish inside its budget. That is a fact "
                   "about the computation rather than about the design: "
                   "either it does more work than the budget allows, or it "
                   "does not terminate. Decide which and say so, because "
                   "asking for a bigger budget and being wrong costs the "
                   "round twice.")
    elif run.exit_code != 0:
        verdict = ("This crashed, so do not reuse this logic. Diagnose the "
                   "actual error below and write different, corrected logic. "
                   "Reaching for the same approach again is the most common "
                   "way a repair round produces the same failure.")
    else:
        verdict = ("This ran, so reuse this exact logic rather than "
                   "re-deriving it. Running is not being correct: read the "
                   "intermediate values it printed and check them against "
                   "what you expected before you build on them.")

    return "\n".join([
        "THE CORE COMPUTATION, ALREADY DRAFTED AND RUN ON THE REAL DATA:",
        "",
        verdict,
        "",
        "The draft:", run.code,
        "", "What it actually did:", run.report(),
    ])


def prompt(knowledge: Knowledge, task: str = "", carried: str = "",
           carried_from: str = "", skill: str = "", *,
           box: Optional[Sandbox] = None, checked: Optional[Run] = None) -> str:
    """Everything the Coder is handed.

    `checked` is the verified core computation, and it is a parameter rather
    than something fetched here so that the caller owns the model call it
    costs. `box` supplies the environment description — an agent that does not
    know the sandbox is sealed writes a download and reads the failure as a bug
    in its own code.
    """
    parts = ["THE CORPUS:", "", knowledge.render(),
             "", contracts.navigation()]
    if box is not None:
        parts += ["", box.describe(), "", drafted(checked)]
    if carried:
        parts += ["", f"WHAT THE {(carried_from or 'PREVIOUS AGENT').upper()} HANDED YOU:", "",
                  "Claims to be checked and a map of where to look, never "
                  "evidence for itself. Where it disagrees with the graph or "
                  "with what the code prints, the graph and the code win, and "
                  "the disagreement is itself a finding.",
                  "", carried]
    if task:
        parts += ["", "THE DESIGN YOU ARE BUILDING:", "", task]
    if skill:
        parts += ["", "WHAT THIS LAB LEARNED IN EARLIER ROUNDS:", "",
                  "Method, earned the hard way. Not a standard you are judged "
                  "against — if it conflicts with your own judgement about "
                  "this corpus, say so and say why.", "", skill]
    parts += ["", contracts.handoff(
        "`checked` is for what you actually established by running the code, "
        "not for code merely existing. If the design could not be built as "
        "written, put that in `could_not_settle`, cite the graph record that "
        "evidences the obstacle in `blockers`, and ask for whoever should "
        "revise it unless no further work is useful. Do not substitute "
        "something adjacent; the Scientist still integrates the observed "
        "result.")]
    return "\n".join(parts)


def run(bench: Bench, knowledge: Knowledge, workdir: str, *,
        task: str = "", carried: str = "", carried_from: str = "",
        skill: str = "", autonomy: Optional[str] = None) -> Session:
    """Run preflight once, then build; report repair reuses the same check."""
    original_task = task.split(
        "\n\nYOUR PREVIOUS ANSWER WAS REFUSED.", 1)[0]
    # Keyed on what the read CONTAINS, not on where it happens to live.
    #
    # This was `corpus_path or id(knowledge)`, and a scoped read carries no
    # corpus path of its own — so every per-front Coder fell through to the
    # address. Those reads are built per front per wave and dropped straight
    # after, which is the allocation pattern that makes address reuse routine;
    # a collision hands one front the other's drafted computation together
    # with the instruction to reuse that exact logic, because it ran.
    fingerprint = getattr(knowledge, "fingerprint", None)
    graph_key = (fingerprint() if callable(fingerprint)
                 else getattr(knowledge, "corpus_path", "") or id(knowledge))
    key = (id(bench), str(workdir), graph_key, original_task, carried,
           carried_from, skill, autonomy)
    cache = getattr(bench, "_coder_preflights", None)
    if cache is None:
        with _PREFLIGHT_LOCK:
            cache = getattr(bench, "_coder_preflights", None)
            if cache is None:
                cache = {}
                bench._coder_preflights = cache
    cached = cache.get(key)
    charge = cached is None
    if cached is None:
        box = Sandbox(image=os.environ.get("TRACKINIZER_SANDBOX_IMAGE", ""),
                      root=workdir)
        plan = original_task or carried or (
            "Read the corpus and identify the core computation required by "
            "the current research agenda.")
        draft, checked, box = _verified(
            bench, box, knowledge, plan, workdir, autonomy=autonomy)
        cache[key] = (draft, checked, box)
    else:
        _draft, checked, box = cached
    session = bench.ask(
        "CODER",
        prompt(knowledge, task, carried, carried_from, skill,
               box=box, checked=checked),
        workdir, charter=CHARTER, autonomy=autonomy,
        schema=contracts.schema())
    if charge:
        _charge(session, draft, box, checked)
    return session


def build(bench: Bench, box: Sandbox, knowledge: Knowledge, plan: str,
          workdir: str, *, task: str = "", carried: str = "",
          carried_from: str = "", skill: str = "",
          autonomy: Optional[str] = None) -> Session:
    """The full path with a caller-supplied sandbox, retaining both calls."""
    draft, checked, box = _verified(
        bench, box, knowledge, plan, workdir, autonomy=autonomy)
    session = bench.ask(
        "CODER",
        prompt(knowledge, task or plan, carried, carried_from, skill,
               box=box, checked=checked),
        workdir, charter=CHARTER, autonomy=autonomy,
        schema=contracts.schema())
    return _charge(session, draft, box, checked)
