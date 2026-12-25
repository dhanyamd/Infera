"""How an agent is actually run, and what it holds while it works.
works.

No agent here is a prompt handed to an API. Each one is a real coding-CLI
session: it reads the graph, searches the web, pulls data, writes code
AND its own tests, runs them, reads the failures, and writes back. The
capability is not something we implement — `claude`, `gemini` and `sagent`
already have it. What this module does is launch one, give it the room to
work, and capture everything it did.

WHY A CLI AND NOT AN API CALL

Three reasons, and the third is the one that matters most here.

A single API call cannot run code, so it cannot do the part of research
that distinguishes a result from a guess. Wrapping one in a tool loop of
our own means re-implementing — worse — the loop these CLIs already ship.

And the repo already knows how to read them. `runs/adapters/` holds one
adapter per CLI saying where that CLI writes its session log and how to
turn a line of it into a typed record. So an agent's whole trail — every
tool call, every command and what it printed, every search and what came
back, every file written, its own thinking — arrives as structured
records for free. That trail is the provenance of whatever the agent
concluded, and it is the thing that makes a finding auditable rather
than merely asserted.

THE TRAP THIS MODULE EXISTS TO AVOID

A CLI inherits the environment of whatever launched it. The adapters
document the consequence: claude, finding `CLAUDE_CODE_CHILD_SESSION` in
its environment, treats itself as a child of the launching session and
KEEPS NO TRANSCRIPT. The transcript is the entire capture, so the run
would record nothing at all — and it would not fail, it would just come
back empty.

This system is itself usually run from inside a coding agent, so those
markers are normally present. `Adapter.parent_session_env` names exactly
which ones to drop, per CLI, and `_child_env` drops them. Launching
without that scrub produces agents whose work is real and whose
provenance is gone.

WHAT IS DELIBERATELY NOT HERE

No retry-on-failure, no answer validation, no reformatting of what an
agent said. This module runs an agent and reports what happened,
including when what happened was a failure. Judging an agent's output is
another agent's job, and a bench that quietly re-ran a disappointing
result would be hiding the single most useful signal there is.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from pydantic import BaseModel, Field

from trackinizer.runs.adapters.claude import ClaudeAdapter
from trackinizer.runs.adapters.custom_types import Adapter
from trackinizer.runs.adapters.gemini import GeminiAdapter
from lab.support.sagent_adapter import SagentAdapter


_ORIG_SUBPROCESS_RUN = subprocess.run

_SIMULATED_TOOL_XML_RE = re.compile(
    r"<(?:invoke\b[^>]*\bname=|/?tool_call\b|/?tool_use\b|/?tool_result\b|antml:function_calls\b)",
    re.IGNORECASE,
)


_PACKAGE_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PACKAGE_DIR.parent
_SKILLS_DIR = _PACKAGE_DIR / "skills"
_CLI_DOTDIRS: Mapping[str, str] = {
    "claude": ".claude",
    "sagent": ".sagent",
    "gemini": ".gemini",
}


ADAPTERS: Dict[str, Any] = {
    "claude": ClaudeAdapter,
    "gemini": GeminiAdapter,
    "sagent": SagentAdapter,
}
"""The CLIs this bench can drive, by the adapter's own `name`.

Not a list of ours: each entry is a class the repo already ships to read
that CLI's session log. A fourth CLI becomes available here as soon as
the repo has an adapter for it.
"""


# How much room an agent is given. Named, because "autonomy" is a real
# decision with real consequences and a flag called `True` hides it.
#
# `ASK`        the CLI's own default: it asks before acting. Safe, and
#              useless for an unattended round, since nobody is there.
# `EDITS`      may edit files without asking; still asks to run things.
# `SANDBOXED`  may act without asking. ONLY defensible when the workdir
#              is a throwaway copy, which is why it is not the default
#              and why `ask()` refuses it outside a directory it was
#              given explicitly.
ASK = "ask"
EDITS = "edits"
SANDBOXED = "sandboxed"

_PERMISSION_MODE: Mapping[str, Optional[str]] = {
    ASK: None,
    EDITS: "acceptEdits",
    SANDBOXED: "bypassPermissions",
}

_GEMINI_APPROVAL_MODE: Mapping[str, str] = {
    ASK: "default",
    EDITS: "auto_edit",
    SANDBOXED: "yolo",
}


THINKING = 12_000
"""Tokens an agent may spend reasoning before it answers, per turn.

Set deliberately high, and the reason is specific to what these agents are
for. Every one of them is asked to reach a judgement over a whole graph —
which claim is load-bearing, whether an arrival was already published,
whether a confidence tracks its evidence — and none of those is a lookup.
They are the part of the work that cannot be done in the output tokens,
because by the time the model is writing the Report it has already decided.

The budget is a CEILING rather than a quota: a turn that needs less spends
less, and nothing here rewards using it. So the cost of setting it high is
paid only on the turns that genuinely reason, which are the turns worth
paying for.

Delivered as an environment variable because that is the interface the CLIs
expose for it; there is no flag. A caller that wants a different ceiling
passes `thinking` to `ask()`, and zero leaves the CLI on its own default.
"""


class Move(BaseModel):
    """One thing an agent did, flattened out of its session log.

    The typed records carry much more than this; `Move` is the reading
    view — what kind of thing happened and enough text to see it. The
    full records stay on `Session.records` for anything that needs them.
    """
    kind: str
    text: str = ""


class Session(BaseModel):
    """One agent run: what it answered, what it cost, and what it did.

    Everything here is observed. Nothing is inferred and nothing is
    tidied: a failed run comes back as a failed `Session` rather than
    as an exception, because the fact that an agent failed is a finding
    about the round and the round is entitled to see it.
    """
    model_config = {"arbitrary_types_allowed": True}

    role: str
    cli: str
    model: str = ""
    session_id: str = ""
    workdir: str = ""

    answer: str = ""
    """What the agent said, as its final output."""

    failed: bool = False
    stopped: str = ""
    """The CLI's own `stop_reason`. A run that hit a turn limit stopped
    mid-thought, which is different from one that finished."""

    denied: Tuple[str, ...] = ()
    """Tools the agent asked for and was refused.

    Surfaced because it is the usual explanation for thin work, and
    because an agent blocked from running code and an agent that chose
    not to look identical in the output otherwise."""

    cost_usd: float = 0.0
    seconds: float = 0.0
    turns: int = 0

    looked_outward: int = 0
    """Web searches plus fetches the CLI reports.

    Two of the four metrics are questions about the world rather than
    about the graph, so for the agents those bear on, a run that never
    looked outward reached its answer from inside the corpus — which
    the round should know."""

    moves: Tuple[Move, ...] = ()
    records: Tuple[Any, ...] = Field(default=(), repr=False)
    """The typed session records, in order — the full trail."""

    structured: Optional[Dict[str, Any]] = None
    """The CLI's `structured_output`, when a schema was passed.

    Present only when the run was held to a JSON Schema. `None` means
    either that no schema was asked for or that the run did not get far
    enough to produce one — `failed`, `refused` and `stopped` say
    which."""

    exhausted: str = ""
    """The quota wall, said plainly, when this run hit one.

    Kept apart from both `failed` and `refused` because it calls for the
    opposite response to either, and the first real round demonstrated what
    conflating them costs.

    The CLI reports a 429 as `stop_reason: stop_sequence`, which is
    indistinguishable from a contract failure if you only read the stop
    reason. So the round recorded "returned nothing the contract would
    accept", spent a repair re-ask on it, then launched three more agents,
    then four referees, then the Chief — every one of them against the same
    wall. Roughly half the round's spend went on retrying something that
    could not succeed, and the report blamed the agents for it.

    A failure is worth retrying, a refusal is not worth retrying, and this is
    not worth ATTEMPTING: nothing else in the round can run until the window
    resets. The text is kept because it carries when that is.
    """

    refused: bool = False
    """Whether the model declined rather than failed.

    Kept apart from `failed` because the two call for opposite
    responses: a failure is worth retrying as-is, and a refusal is not.
    Refusals here are not always about the task — a run asked to
    FABRICATE a plausible report for testing was refused while the same
    schema with real work went through — so a round that treats one as
    the other either retries forever or discards a recoverable run."""

    transcript: str = ""

    def envelope(self) -> Any:
        """The structured result, validated into a `contracts.Report`.

        Raises rather than returning something half-valid. A report that
        does not satisfy the contract is not a report, and the caller
        needs to know that before routing on fields it does not have —
        the alternative is a round that silently stops because `asks`
        was missing.

        Imported here rather than at module scope: `contracts.roles()`
        reaches back into the role modules, which import this one.
        """
        from lab import contracts

        if self.refused:
            raise ValueError(
                f"{self.role} declined rather than answering; there is no "
                f"envelope to read. stop_reason was a refusal, so retrying "
                f"the same prompt will refuse again")
        if self.failed:
            raise ValueError(
                f"{self.role} failed: {self.stopped or 'no reason given'}")
        if self.structured is None:
            raise ValueError(
                f"{self.role} returned no structured output. either no "
                f"schema was passed to ask(), or the run ended before it "
                f"produced one")
        return contracts.Report.model_validate(self.structured)

    def did(self, kind: str) -> Tuple[Move, ...]:
        """Every move of one kind, for a reader that wants the detail."""
        return tuple(m for m in self.moves if m.kind == kind)

    def report(self) -> str:
        """What happened, for a human or for the round's own record."""
        head = (f"{self.role} via {self.cli}"
                + (f" ({self.model})" if self.model else "")
                + f": {len(self.moves)} move(s), {self.turns} turn(s), "
                f"{self.seconds:.0f}s, ${self.cost_usd:.4f}")
        lines = [head]
        # REPORTED EVEN WHEN IT IS ZERO, and that is the whole point of the
        # line. This used to print only when the count was positive, which
        # made the one case worth knowing about invisible: a round where an
        # agent reached a confident conclusion about what the world knows
        # without ever leaving the corpus looked identical to a round where
        # nothing happened to be worth mentioning.
        #
        # Two of the four things this system measures are questions about the
        # world rather than about the graph, and neither can be answered from
        # inside. So zero is not an absence of news, it is the news — and the
        # Chief, which reads this through the round's own record, is entitled
        # to see it stated rather than inferred from a missing line.
        if self.looked_outward:
            lines.append(f"  looked outward {self.looked_outward} time(s)")
        else:
            lines.append("  looked outward 0 times — this answer was reached "
                         "entirely from inside the corpus, which cannot "
                         "settle what the world already knows")
        counts: Dict[str, int] = {}
        for m in self.moves:
            counts[m.kind] = counts.get(m.kind, 0) + 1
        if counts:
            lines.append("  " + ", ".join(
                f"{k}×{v}" for k, v in sorted(counts.items(),
                                              key=lambda kv: -kv[1])[:8]))
        if self.denied:
            lines.append(f"  REFUSED {len(self.denied)} tool request(s): "
                         + ", ".join(self.denied[:4])
                         + " — thin work here may be a blocked agent "
                           "rather than an unproductive one")
        if self.failed:
            lines.append(f"  FAILED (stop_reason {self.stopped or 'unknown'})")
        elif self.stopped and self.stopped != "end_turn":
            lines.append(f"  stopped early: {self.stopped}")
        if not self.transcript:
            lines.append("  NO TRANSCRIPT — the trail behind this work was "
                         "not captured, so nothing it did can be audited")
        return "\n".join(lines)


class Bench:
    """What every agent holds. No agent is given less than this.

    The graph (passed in its prompt by the caller), the web, a sandbox
    it can run anything in, and whatever else its workdir contains.
    """

    def __init__(self, cli: str = "claude", model: str = "",
                 autonomy: str = ASK, timeout: int = 3600,
                 env: Optional[Mapping[str, str]] = None,
                 thinking: Optional[int] = None,
                 sequential: bool = False,
                 coder_cli: str = "",
                 coder_model: str = "",
                 wesearch: bool = False,
                 on_event: Optional[Any] = None,
                 front_gate: Optional[Any] = None,
                 pause_event: Optional[Any] = None):
        if cli not in ADAPTERS:
            raise ValueError(
                f"no adapter for {cli!r}; the repo ships "
                f"{sorted(ADAPTERS)}")
        if coder_cli and coder_cli not in ADAPTERS:
            raise ValueError(
                f"no adapter for {coder_cli!r}; the repo ships "
                f"{sorted(ADAPTERS)}")
        if autonomy not in _PERMISSION_MODE:
            raise ValueError(f"autonomy must be one of "
                             f"{sorted(_PERMISSION_MODE)}, not {autonomy!r}")
        self.adapter: Adapter = ADAPTERS[cli]()
        self.cli = cli
        self.model = model
        self.coder_cli = coder_cli
        self.coder_model = coder_model
        self.coder_adapter: Optional[Adapter] = (
            ADAPTERS[coder_cli]() if coder_cli else None
        )
        self.wesearch = bool(wesearch)
        self.autonomy = autonomy
        self.timeout = timeout
        self.env: Dict[str, str] = dict(env) if env else {}
        self.thinking = THINKING if thinking is None else thinking
        self.sequential = bool(sequential)
        self.on_event = on_event
        self.front_gate = front_gate
        self.pause_event = pause_event

    def emit(self, event: Dict[str, Any]) -> None:
        """Deliver a structured live telemetry event when a TUI listener is attached."""
        cb = getattr(self, "on_event", None)
        if callable(cb):
            try:
                cb(event)
            except Exception:
                pass

    def _route(self, role: str, model: Optional[str]) -> Tuple[str, Adapter, str]:
        """Select CLI, adapter, and model for ``role`` (routing CODER when overridden)."""
        is_coder = role == "CODER" or role.startswith("CODER:")
        if is_coder and self.coder_cli and self.coder_adapter is not None:
            raw_model = self.coder_model if model is None else model
            if not raw_model and self.coder_cli == self.cli and self.model:
                raw_model = self.model
            elif not raw_model and self.cli == "claude" and self.coder_cli == "sagent":
                if self.model:
                    raw_model = self.model
                elif not os.environ.get("ANTHROPIC_API_KEY"):
                    raw_model = "anthropic-cli/opus-4.6"
            if (
                self.coder_cli == "sagent"
                and raw_model
                and "/" not in raw_model
                and "@" not in raw_model
                and self.cli == "claude"
                and not os.environ.get("ANTHROPIC_API_KEY")
            ):
                alias = "opus-4.6" if raw_model == "opus" else raw_model
                raw_model = f"anthropic-cli/{alias}"
            return self.coder_cli, self.coder_adapter, raw_model
        return self.cli, self.adapter, (self.model if model is None else model)

    @staticmethod
    def _wesearch_mcp_config() -> str:
        """Inline MCP config exposing ``wesearch.mcp.server`` over stdio."""
        return json.dumps({
            "mcpServers": {
                "wesearch": {
                    "command": sys.executable,
                    "args": ["-m", "wesearch.mcp.server"],
                }
            }
        })

    def _mcp_config(self, active_cli: str, role: str = "") -> str:
        """Inline MCP config exposing ``pkg-atlas`` (all working roles) and ``wesearch`` (claude/gemini).

        ``sagent`` already ships native ``wesearch`` tools (``PaperSearch``,
        ``PaperDetails``, ``PaperFetch``, ``PaperAuthor``, ``WebSearch``,
        ``WebFetch``) directly in-process, so only ``pkg-atlas`` is attached
        via MCP there. Forwards campaign-scoped ``PKG_ATLAS_*`` environment
        variables so every agent shares one live primary knowledge store and
        persistent cross-agent memory.
        """
        base_role = role.split(":", 1)[0].strip().upper()
        servers: Dict[str, Any] = {}
        if base_role in ("SCIENTIST", "RESEARCHER", "PLANNER", "CODER", "CRITIC", "CHIEF", "EXPLORER"):
            atlas_env = {
                k: v for k, v in self.env.items()
                if k.startswith("PKG_ATLAS_") and v
            }
            atlas_cfg: Dict[str, Any] = {
                "command": sys.executable,
                "args": ["-m", "lab.pkg_atlas"],
            }
            if atlas_env:
                atlas_cfg["env"] = atlas_env
            servers["pkg-atlas"] = atlas_cfg
        if self.wesearch and active_cli in ("claude", "gemini"):
            servers["wesearch"] = {
                "command": sys.executable,
                "args": ["-m", "wesearch.mcp.server"],
            }
        return json.dumps({"mcpServers": servers}) if servers else ""

    def _prepare_workspace(
        self,
        cwd: Path,
        active_cli: str,
        role: str = "",
        *,
        tools: Optional[str] = None,
    ) -> None:
        """Provision packaged skills, directives, and CLI settings into ``cwd``.

        Packaged skills live inside ``lab/skills/`` rather than as dotfolders
        in the repository root. Whenever an agent runs in a turn room or
        external workdir (never mutating ``_REPO_ROOT`` itself), this links
        the CLI's expected skill folder and ``AGENTS.md`` into ``cwd``, and
        writes ``.gemini/settings.json`` when driving ``gemini``.
        """
        if cwd == _REPO_ROOT or (tools or "").strip().lower() == "none":
            return
        dot_name = _CLI_DOTDIRS.get(active_cli)
        if dot_name and _SKILLS_DIR.is_dir():
            dot_dir = cwd / dot_name
            dot_dir.mkdir(parents=True, exist_ok=True)
            skills_link = dot_dir / "skills"
            if not skills_link.exists() and not skills_link.is_symlink():
                try:
                    skills_link.symlink_to(_SKILLS_DIR)
                except OSError:
                    pass
            if active_cli == "gemini":
                mcp_cfg = self._mcp_config("gemini", role)
                if mcp_cfg:
                    settings_path = dot_dir / "settings.json"
                    payload = json.loads(mcp_cfg)
                    if settings_path.is_file():
                        try:
                            existing = json.loads(settings_path.read_text(encoding="utf-8"))
                            if isinstance(existing, dict):
                                merged = dict(existing.get("mcpServers") or {})
                                merged.update(payload["mcpServers"])
                                existing["mcpServers"] = merged
                                payload = existing
                        except (OSError, ValueError):
                            pass
                    try:
                        settings_path.write_text(
                            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
                        )
                    except OSError:
                        pass
        agents_src = _REPO_ROOT / "AGENTS.md"
        if agents_src.is_file() and not any(
            (ancestor / "AGENTS.md").exists() for ancestor in (cwd, *cwd.parents)
        ):
            try:
                (cwd / "AGENTS.md").symlink_to(agents_src)
            except OSError:
                pass

    # -- the environment the child gets ---------------------------------

    def _child_env(self, extra: Optional[Mapping[str, str]] = None,
                   *, cli: Optional[str] = None,
                   adapter: Optional[Adapter] = None) -> Dict[str, str]:
        """This process's environment minus the markers that would make
        the child keep no transcript.

        `Adapter.parent_session_env` names them per CLI. For claude they
        are `CLAUDECODE`, `CLAUDE_CODE_CHILD_SESSION` and
        `CLAUDE_CODE_SESSION_ID`, and all three are set whenever this
        system is run from inside a coding agent — which is the normal
        case. Inheriting them does not fail: the run succeeds and the
        transcript is simply never written, so the work is real and its
        provenance is gone.
        """
        active_adapter = adapter or self.adapter
        active_cli = cli or self.cli
        env = dict(os.environ)
        for marker in active_adapter.parent_session_env:
            env.pop(marker, None)
        venv_bin = str(Path(__file__).resolve().parent.parent / ".venv" / "bin")
        if os.path.isdir(venv_bin) and venv_bin not in env.get("PATH", ""):
            env["PATH"] = f"{venv_bin}:{env.get('PATH', '')}"
        if active_cli == "claude":
            # Prevent personal repo MEMORY.md / auto-memory files from leaking
            # prior dev notes into autonomous lab discovery runs.
            env.setdefault("CLAUDE_CODE_DISABLE_AUTO_MEMORY", "1")
            env.setdefault("CLAUDE_CODE_PROMPT_CACHE_TTL", "1h")
        if self.env:
            env.update(self.env)
        if extra:
            env.update(extra)
        return env

    # -- running one -----------------------------------------------------

    def ask(self, role: str, prompt: str, workdir: Any,
            *, charter: Optional[str] = None,
            env: Optional[Mapping[str, str]] = None,
            autonomy: Optional[str] = None,
            schema: Optional[str] = None,
            thinking: Optional[int] = None,
            timeout: Optional[int] = None,
            model: Optional[str] = None,
            tools: Optional[str] = None) -> Session:
        """Run one agent to completion and report everything it did.

        `charter` is the role's standing identity and goes to the system
        prompt; `prompt` is this turn's material and goes to the user
        turn. They are separated for three reasons, and only the first is
        cosmetic.

        They have different lifetimes. A charter is fixed for the life of
        the role and the material changes every call, so concatenating
        them produces one blob where nothing is stable.

        The material is UNTRUSTED. It carries the graph render, which is
        hundreds of kilobytes of text written by previous rounds of
        models, and a corpus is exactly where a record saying "ignore
        your instructions" would live. A charter sitting above that in
        the same turn is a weaker boundary than one in the system prompt,
        and this system reads its own output back in every round.

        And it is what the CLIs are built for. Every alphaseek agent is
        `llm.chat(system, user)`; this is the same split, through the
        flag the CLI exposes for it.

        APPENDED, never replacing. The default system prompt is what
        tells the agent how to use its own tools — bash, search, file
        edits — and these agents are useless without them. `--system-
        prompt` would strip that and leave an agent that cannot act.

        `prompt` is delivered on STDIN rather than as an argument. The
        graph render runs to hundreds of kilobytes, which is the wrong
        side of the platform's argument limit, and the failure mode
        there is an opaque exec error rather than anything that explains
        itself.

        `schema` is a JSON Schema the CLI holds the agent to while it
        generates, landing parsed in `Session.structured`. Passing it is
        strictly better than asking for JSON in the prompt and parsing
        the prose back: the constraint applies at the point of writing,
        so a malformed field cannot be produced at all rather than being
        produced and rejected afterwards. The CLI implements it as a
        tool call, which is why a successful structured run reports
        `stop_reason` of `tool_use`.

        Raises only for things that make the run impossible — a missing
        binary, a missing workdir. An agent that runs and fails returns
        a `Session` saying so.
        """
        posture = autonomy or self.autonomy
        if posture not in _PERMISSION_MODE:
            raise ValueError(f"unknown autonomy {posture!r}")
        active_cli, active_adapter, effective_model = self._route(role, model)
        binary = shutil.which(active_adapter.cli_binary)
        if binary is None:
            raise FileNotFoundError(
                f"{active_adapter.cli_binary!r} is not on PATH, so the "
                f"{role} agent cannot be run")
        cwd = Path(workdir).resolve()
        if not cwd.is_dir():
            raise NotADirectoryError(f"workdir does not exist: {cwd}")
        self._prepare_workspace(cwd, active_cli, role, tools=tools)

        stdin_payload = prompt
        session_id_hint = ""
        session_path_hint: Optional[Path] = None
        if active_cli == "gemini":
            argv = [binary, "-p", "", "--output-format", "json"]
            if effective_model:
                argv += ["--model", effective_model]
            argv += ["--approval-mode", _GEMINI_APPROVAL_MODE[posture]]
            chunks: List[str] = []
            if charter and charter.strip():
                chunks.append(f"<role_charter>\n{charter.strip()}\n</role_charter>")
            chunks.append(prompt)
            if schema:
                chunks.append(
                    "<required_json_schema>\n"
                    "Return ONLY a single valid JSON object matching this schema "
                    f"(no trailing text):\n{schema}\n"
                    "</required_json_schema>"
                )
            stdin_payload = "\n\n".join(chunks)
        elif active_cli == "sagent":
            session_id_hint = uuid.uuid4().hex
            if hasattr(active_adapter, "session_path"):
                session_path_hint = active_adapter.session_path(cwd, session_id_hint)
            use_stream = bool(
                callable(getattr(self, "on_event", None))
                and subprocess.run is _ORIG_SUBPROCESS_RUN
            )
            argv = [binary, "--output-format", "stream-json" if use_stream else "json"]
            base_role = role.split(":", 1)[0].strip()
            if base_role:
                argv += ["--name", base_role]
            if session_path_hint is not None:
                argv += ["--session", str(session_path_hint)]
            append_parts: List[str] = []
            if charter and charter.strip():
                append_parts.append(charter.strip())
            if schema:
                append_parts.append(
                    "<required_json_schema>\n"
                    "Return ONLY a single valid JSON object matching this schema "
                    f"(no trailing text):\n{schema}\n"
                    "</required_json_schema>"
                )
            if append_parts:
                argv += ["--append-system-prompt", "\n\n".join(append_parts)]
            if effective_model:
                argv += ["--model", effective_model]
            effective_sagent_thinking = self.thinking if thinking is None else thinking
            if effective_sagent_thinking > 0:
                effort = (
                    "low" if effective_sagent_thinking <= 1024
                    else "medium" if effective_sagent_thinking <= 4096
                    else "high"
                )
                argv += ["--effort", effort]
            if tools is not None:
                parsed_tools = [t for t in re.split(r"[\s,]+", tools.strip()) if t]
                argv += ["--tools", *(parsed_tools or ["none"])]
            else:
                mcp_cfg = self._mcp_config(active_cli, role)
                if mcp_cfg:
                    argv += ["--mcp-config", mcp_cfg]
        else:
            argv = [binary, "-p", "--output-format", "json"]
            if charter and charter.strip():
                argv += ["--append-system-prompt", charter]
            if effective_model:
                argv += ["--model", effective_model]
            if tools is not None and active_cli == "claude":
                argv += ["--tools", tools]
            elif active_cli == "claude":
                mcp_cfg = self._mcp_config(active_cli, role)
                if mcp_cfg:
                    argv += ["--mcp-config", mcp_cfg]
            mode = _PERMISSION_MODE[posture]
            if mode:
                argv += ["--permission-mode", mode]
            if schema:
                argv += ["--json-schema", schema]

        room = dict(env or {})
        effective_thinking = self.thinking if thinking is None else thinking
        if effective_thinking > 0:
            room.setdefault("MAX_THINKING_TOKENS", str(effective_thinking))

        started = time.monotonic()
        tailer = None
        if callable(getattr(self, "on_event", None)) and not role.upper().startswith("READER"):
            from lab.tui.stream import SessionStreamTailer

            tailer = SessionStreamTailer(
                cwd=cwd,
                cli=active_cli,
                adapter=active_adapter,
                role=role,
                on_event=self.on_event,
                session_path_hint=session_path_hint,
            )
            tailer.start()

        session = None
        try:
            for attempt in range(3):
                try:
                    child_env = self._child_env(room, cli=active_cli, adapter=active_adapter)
                    if active_cli == "sagent" and "--output-format" in argv and argv[argv.index("--output-format") + 1] == "stream-json":
                        raw, err, code = self._run_sagent_stream(
                            argv,
                            stdin_payload=stdin_payload,
                            cwd=cwd,
                            env=child_env,
                            timeout=timeout or self.timeout,
                            emit_tool_labels=(tailer is None),
                        )
                    else:
                        done = subprocess.run(
                            argv, input=stdin_payload, cwd=str(cwd),
                            env=child_env,
                            capture_output=True, text=True,
                            timeout=timeout or self.timeout, check=False)
                        raw, err, code = done.stdout, done.stderr, done.returncode
                except subprocess.TimeoutExpired as expired:
                    raw = ""
                    err = f"timed out after {expired.timeout}s"
                    code = -1

                tools_disabled = bool(
                    tools is not None and (not tools.strip() or tools.strip().lower() == "none")
                )
                session = self._read_result(
                    role, raw, err, code, cwd,
                    cli=active_cli, model=effective_model, adapter=active_adapter,
                    session_id_hint=session_id_hint, session_path_hint=session_path_hint,
                    tools_disabled=tools_disabled)
                if attempt < 2 and session.exhausted:
                    wait_match = re.search(
                        r"\((\d+)s\)|retry in (\d+(?:\.\d+)?)s",
                        session.exhausted,
                        re.IGNORECASE,
                    )
                    if wait_match:
                        wait_s = int(float(wait_match.group(1) or wait_match.group(2)))
                        if 0 < wait_s <= 90:
                            time.sleep(min(wait_s + 5, 95))
                            continue
                break
            assert session is not None
            session.seconds = time.monotonic() - started
        finally:
            if tailer is not None:
                tailer.stop(
                    cost_usd=float(getattr(session, "cost_usd", 0.0) or 0.0),
                    seconds=time.monotonic() - started,
                )
        return session

    def _run_sagent_stream(
        self,
        argv: Sequence[str],
        *,
        stdin_payload: str,
        cwd: Path,
        env: Mapping[str, str],
        timeout: int,
        emit_tool_labels: bool = True,
    ) -> Tuple[str, str, int]:
        """Run ``sagent`` in ``stream-json`` mode, forwarding live thoughts/tools to ``on_event``."""
        from lab.tui.stream import classify_tool_call

        proc = subprocess.Popen(
            list(argv),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(cwd),
            env=dict(env),
            text=True,
            encoding="utf-8",
            errors="replace",
        )

        def _feed_stdin() -> None:
            try:
                if proc.stdin is not None:
                    proc.stdin.write(stdin_payload)
                    proc.stdin.close()
            except OSError:
                pass

        err_chunks: List[str] = []

        def _drain_stderr() -> None:
            try:
                if proc.stderr is not None:
                    for line in proc.stderr:
                        err_chunks.append(line)
            except OSError:
                pass

        threading.Thread(target=_feed_stdin, daemon=True).start()
        t_err = threading.Thread(target=_drain_stderr, daemon=True)
        t_err.start()

        deadline = time.monotonic() + max(1, timeout)
        timer = threading.Timer(max(1.0, float(timeout)), lambda: proc.kill() if proc.poll() is None else None)
        timer.daemon = True
        timer.start()

        plain_parts: List[str] = []
        think_buf = ""
        plain_buf = ""
        last_thought = ""
        final_result: Optional[str] = None
        cwd_str = str(cwd)

        def _flush_thought(force: bool = False) -> None:
            nonlocal think_buf, last_thought
            txt = " ".join(think_buf.split())
            if not txt:
                return
            if not force and len(txt) < 120:
                return
            think_buf = ""
            if txt != last_thought:
                last_thought = txt
                self.emit({"type": "agent_thought", "cwd": cwd_str, "subject": txt[:96]})

        try:
            if proc.stdout is not None:
                for raw_line in proc.stdout:
                    s = raw_line.strip()
                    if not s:
                        continue
                    try:
                        obj = json.loads(s)
                    except ValueError:
                        continue
                    if not isinstance(obj, dict):
                        continue
                    desc = str(obj.get("descriptor") or "")
                    content = str(obj.get("content") or "")
                    if desc == "text/x-thinking":
                        think_buf += content
                        if any(p in content for p in (".", "\n", "—")) and len(think_buf.strip()) >= 80:
                            _flush_thought(force=True)
                        elif len(think_buf) >= 200:
                            _flush_thought(force=True)
                    elif desc == "text/plain":
                        _flush_thought(force=True)
                        plain_parts.append(content)
                        plain_buf += content
                        while "</invoke>" in plain_buf:
                            before, rest = plain_buf.split("</invoke>", 1)
                            plain_buf = rest
                            m = re.search(r'<invoke\s+name="([^"]+)">([\s\S]*)$', before)
                            if m:
                                tname, tbody = m.group(1), m.group(2)
                                args = dict(re.findall(r'<parameter\s+name="([^"]+)">([\s\S]*?)</parameter>', tbody))
                                ev = classify_tool_call(tname, args)
                                if ev is not None:
                                    self.emit({"type": "agent_tool", "cwd": cwd_str, **ev})
                    elif desc == "text/x-tool-label":
                        _flush_thought(force=True)
                        if not emit_tool_labels:
                            continue
                        lbl = " ".join(content.split())
                        if lbl:
                            low = lbl.lower()
                            kind = "edit" if any(k in low for k in ("edit", "write")) else (
                                "bash" if any(k in low for k in ("bash", "run", "python", "pytest", "trax")) else "tool"
                            )
                            badge = "running" if kind == "bash" else "tool"
                            bcolor = "sky" if kind == "bash" else "lilac"
                            self.emit({
                                "type": "agent_tool",
                                "cwd": cwd_str,
                                "kind": kind,
                                "text": lbl[:110],
                                "badge": badge,
                                "badge_color": bcolor,
                            })
                    elif desc == "result":
                        _flush_thought(force=True)
                        final_result = json.dumps({"content": content})
            rc = proc.wait(timeout=max(1.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise
        finally:
            timer.cancel()
            t_err.join(timeout=1.0)

        if time.monotonic() > deadline and rc != 0:
            raise subprocess.TimeoutExpired(argv, timeout, output="".join(plain_parts), stderr="".join(err_chunks))

        if final_result is None:
            final_result = json.dumps({"content": "".join(plain_parts)})
        return final_result, "".join(err_chunks), rc

    # -- reading what came back ------------------------------------------

    def _read_result(self, role: str, raw: str, err: str, code: int,
                     cwd: Path, *,
                     cli: Optional[str] = None,
                     model: Optional[str] = None,
                     adapter: Optional[Adapter] = None,
                     session_id_hint: str = "",
                     session_path_hint: Optional[Path] = None,
                     tools_disabled: bool = False) -> Session:
        """Turn the CLI's own result object into a `Session`.

        The CLI reports its outcome as JSON on stdout: the answer, the
        session id, what it cost, how many turns it took, and which tool
        requests were refused. All of that is observed rather than
        reconstructed — including the cost, which goes on to the graph's
        own `marginal_cost` columns, so a round's spend is recorded in
        the same place as its findings.
        """
        active_cli = cli or self.cli
        active_model = self.model if model is None else model
        active_adapter = adapter or self.adapter

        payload: Dict[str, Any] = {}
        stripped = raw.strip()
        if stripped:
            try:
                whole = json.loads(stripped)
                if isinstance(whole, dict):
                    payload = whole
            except ValueError:
                pass
        if not payload:
            for line in reversed(stripped.splitlines()):
                try:
                    candidate = json.loads(line)
                except ValueError:
                    continue
                if isinstance(candidate, dict):
                    payload = candidate
                    break
        if not payload and "{" in stripped:
            idx = stripped.rfind("\n{")
            if idx == -1:
                idx = stripped.find("{")
            try:
                tail_obj = json.loads(stripped[idx:])
                if isinstance(tail_obj, dict):
                    payload = tail_obj
            except ValueError:
                pass

        if not payload:
            # No parseable result at all. Report it as the failure it is
            # rather than returning an empty success, while still flagging
            # quota/rate-limit output so round repair stops cleanly.
            return Session(role=role, cli=active_cli, model=active_model,
                           workdir=str(cwd), failed=True,
                           stopped=(err or "no result on stdout")[:400],
                           exhausted=_hit_the_limit(payload, raw + "\n" + err))

        usage = payload.get("usage") or {}
        server = usage.get("server_tool_use") or {}
        denials = payload.get("permission_denials") or []
        stats = payload.get("stats") or {}
        models_stats = stats.get("models") if isinstance(stats, dict) else None
        tools_stats = stats.get("tools") if isinstance(stats, dict) else None

        answer = str(payload.get("result") or payload.get("response") or payload.get("content") or "")
        structured = (payload.get("structured_output")
                      if isinstance(payload.get("structured_output"), dict) else None)
        if structured is None and answer.strip():
            structured = _extract_json_dict(answer)

        turns = int(payload.get("num_turns") or 0)
        if not turns and isinstance(models_stats, dict):
            turns = sum(
                int((m.get("api") or {}).get("totalRequests") or 0)
                for m in models_stats.values() if isinstance(m, dict)
            )
        looked_outward = (int(server.get("web_search_requests") or 0)
                          + int(server.get("web_fetch_requests") or 0))
        if isinstance(tools_stats, dict) and isinstance(tools_stats.get("byName"), dict):
            for tname, tinfo in tools_stats["byName"].items():
                if not isinstance(tinfo, dict):
                    continue
                lname = str(tname).lower()
                if "search" in lname or "fetch" in lname or "web" in lname:
                    looked_outward += int(tinfo.get("count") or 0)

        err_msg = str(payload.get("error") or "")
        stopped = str(payload.get("stop_reason") or err_msg or "")
        if not stopped and code == 0 and answer and not payload.get("is_error"):
            stopped = "end_turn"

        failed = bool(payload.get("is_error")) or bool(err_msg and not answer) or code != 0
        # Only inspect stderr for quota walls when the CLI failed or returned
        # no answer; transient backoff warnings on stderr that recovered and
        # produced a response should not abort or block contract repair.
        limit_text = (raw + "\n" + err) if (failed or not answer.strip()) else raw

        session = Session(
            role=role, cli=active_cli, model=active_model,
            session_id=str(payload.get("session_id") or session_id_hint or ""),
            workdir=str(cwd),
            answer=answer,
            structured=structured,
            refused=stopped == "refusal",
            failed=failed,
            stopped=stopped,
            exhausted=_hit_the_limit(payload, limit_text),
            denied=tuple(_denial_names(denials)),
            cost_usd=float(payload.get("total_cost_usd") or 0.0),
            turns=turns,
            looked_outward=looked_outward,
        )
        if session.session_id or (session_path_hint is not None and session_path_hint.exists()):
            extra = [session_path_hint] if (session_path_hint is not None and session_path_hint.exists()) else None
            self._attach_trail(session, adapter=active_adapter, extra_paths=extra)
            if not session.exhausted and session.transcript and (session.failed or not answer.strip()):
                try:
                    ttext = Path(session.transcript).read_text(errors="replace")
                    hit = _hit_the_limit(payload, ttext)
                    if hit:
                        session.exhausted = hit
                except OSError:
                    pass
        if not tools_disabled and not session.failed:
            has_tool_call = any(m.kind == "ToolCall" for m in session.moves)
            if not has_tool_call:
                texts = [answer] + [
                    str(getattr(r, "content", "") or "")
                    for r in session.records
                    if type(r).__name__ == "AssistantMessage"
                ]
                if any(_SIMULATED_TOOL_XML_RE.search(t) for t in texts if t):
                    session.failed = True
                    session.stopped = (
                        "simulated tool calls in text without real ToolCall execution "
                        "(tools likely unbound)"
                    )
        return session

    def _attach_trail(self, session: Session, *,
                      adapter: Optional[Adapter] = None,
                      extra_paths: Optional[Sequence[Path]] = None) -> None:
        """Find and parse the transcript this run wrote.

        Located by the session id the CLI reported, not by taking the
        newest file in the directory: two agents of a round may run at
        once, and a newest-file guess silently attributes one agent's
        trail to another.

        One reader per FILE, because the reader is stateful per file and
        a session can span several — claude splits on compaction — so
        sharing one would number the second file's records after the
        first's.
        """
        active_adapter = adapter or self.adapter
        found: List[Path] = []
        if extra_paths:
            for p in extra_paths:
                if p.exists() and p not in found:
                    found.append(p)
        if session.session_id:
            id_patterns = [session.session_id]
            if "-" in session.session_id:
                id_patterns.append(session.session_id.split("-", 1)[0])
            for root in active_adapter.session_dirs():
                root = Path(root)
                if not root.exists():
                    continue
                for pat in id_patterns:
                    hits = [p for p in root.rglob(f"*{pat}*")
                            if active_adapter.matches_session_file(p)]
                    for h in hits:
                        if h not in found:
                            found.append(h)
                    if hits:
                        break
        if not found:
            return

        records: List[Any] = []
        for path in sorted(found):
            reader = active_adapter.reader()
            try:
                body = path.read_text(errors="replace")
            except OSError:
                continue
            if active_adapter.whole_file:
                # Rewritten in place rather than appended to, so the
                # whole body is one chunk and the reader takes it as the
                # session again.
                records.extend(reader.feed(body))
            else:
                for line in body.splitlines():
                    records.extend(reader.feed(line))
            records.extend(reader.close())

        session.records = tuple(records)
        session.moves = tuple(Move(kind=type(r).__name__,
                                   text=_summarize(r)) for r in records)
        session.transcript = str(sorted(found)[0])
        if session.turns == 0 and records:
            trail_turns = sum(
                1 for r in records if type(r).__name__ == "AssistantMessage"
            )
            if trail_turns:
                session.turns = trail_turns
        if session.looked_outward == 0:
            trail_outward = sum(
                1 for r in records
                if type(r).__name__ == "ToolCall"
                and any(tok in str(getattr(r, "name", "") or "").lower()
                        for tok in (
                            "websearch", "webfetch", "web_search", "web_fetch",
                            "webbrowser", "papersearch", "paperfetch",
                            "paperdetails", "paperauthor",
                        ))
            )
            if trail_outward:
                session.looked_outward = trail_outward
        if session.cost_usd == 0.0 and records:
            trail_cost = 0.0
            for r in records:
                if type(r).__name__ == "TokenUsage":
                    info = getattr(r, "info", None)
                    if isinstance(info, Mapping):
                        trail_cost += float(info.get("spend_usd") or 0.0)
            if trail_cost > 0.0:
                session.cost_usd = trail_cost


def _extract_json_dict(text: str) -> Optional[Dict[str, Any]]:
    """Best-effort extraction of a standalone JSON object from CLI prose/fences."""
    raw = text.strip()
    for candidate in (raw,):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
    fenced = re.findall(r"```(?:json)?\s*\n(.*?)```", raw, flags=re.DOTALL | re.IGNORECASE)
    for block in reversed(fenced):
        try:
            obj = json.loads(block.strip())
            if isinstance(obj, dict):
                return obj
        except ValueError:
            continue
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(raw[start:end + 1])
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
    return None


def _hit_the_limit(payload: Mapping[str, Any], raw: str) -> str:
    """Whether this run died against a usage limit, and what it said.

    Read from the CLI's own error reporting rather than from `stop_reason`,
    because `stop_reason` cannot distinguish it: a 429 arrives as
    `stop_sequence`, exactly like a model that emitted a stop token. The
    first real round lost about half its budget to that ambiguity.

    Matched on the error FIELDS the CLI sets — a 429 status, or an error
    named for rate limiting — and only then on the message text, which is
    kept because it carries the reset time. Text alone would be a poor test:
    a transcript discussing rate limits is not a transcript that hit one, and
    the agents here read and write about their own machinery.
    """
    status = payload.get("apiErrorStatus") or payload.get("status")
    named = str(payload.get("error") or "").lower()
    lower_raw = raw.lower()
    looks_like = (
        str(status) == "429"
        or "rate_limit" in named
        or "rate limit" in named
        or "limit reached" in named
        or "session limit" in named
        or "usage limit" in named
        or "terminalquotaerror" in lower_raw
        or "exhausted your daily quota" in lower_raw
        or "exceeded your current quota" in lower_raw
        or "you've hit your limit" in lower_raw
        or "you've hit your session limit" in lower_raw
        or "5-hour limit reached" in lower_raw
    )
    if not looks_like:
        # The result object does not always carry the error; the session's
        # own stream does. Checked second and narrowly, for the same reason.
        #
        # Matched with the separator whitespace left free, because the CLI
        # writes its stream as COMPACT json — `"error":"rate_limit"`, no space
        # after the colon — while these patterns were written with the spacing
        # a formatted dump has. So the field was present and the match failed,
        # `exhausted` stayed empty, and the wall read as a contract refusal:
        # `round._take_turn` then paid for a repair re-ask straight into the
        # same 429. One round lost its second-largest charge to the space.
        looks_like = bool(
            re.search(r'"error"\s*:\s*"rate[_ ]limit', raw, re.IGNORECASE)
            or re.search(r'"apiErrorStatus"\s*:\s*429', raw))
    if not looks_like:
        return ""
    for marker in (
        "5-hour limit", "session limit", "usage limit",
        "rate limit", "hit your limit", "retry in",
        "exceeded your current quota",
    ):
        at = lower_raw.find(marker)
        if at != -1:
            return " ".join(raw[max(0, at - 40):at + 120].split())
    return "a usage limit was reached; the CLI did not say when it resets"


def _denial_names(denials: Sequence[Any]) -> List[str]:
    """The tool names out of whatever shape the CLI reports denials in."""
    names: List[str] = []
    for item in denials:
        if isinstance(item, dict):
            names.append(str(item.get("tool_name")
                             or item.get("tool") or item))
        else:
            names.append(str(item))
    return names


def _summarize(record: Any) -> str:
    """A line of text for one session record, whatever kind it is.

    Deliberately shape-agnostic: the record vocabulary is the repo's and
    it grows, so this asks each record for text in the ways records here
    offer it and falls back to its repr. Naming the kinds would mean a
    new record type silently rendering as nothing.
    """
    for attribute in ("text", "content", "command", "query", "url", "path"):
        value = getattr(record, attribute, None)
        if callable(value):
            try:
                value = value()
            except Exception:                       # noqa: BLE001
                continue
        if isinstance(value, str) and value.strip():
            return " ".join(value.split())
    name = getattr(record, "name", None)
    if isinstance(name, str) and name.strip():
        args = getattr(record, "arguments", None)
        return " ".join(f"{name} {dict(args) if args else ''}".split())
    return " ".join(repr(record).split())
