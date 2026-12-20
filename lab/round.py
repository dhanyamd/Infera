"""One pass of work, and the router that shapes it.

There is no pipeline in here. The router reads the `asks` on the envelopes the
last wave handed back, runs the ready siblings concurrently, and hands each
agent its own parent's envelope. The shape of a round is therefore whatever the
work turned out to need: a round that only sharpened a question never runs a
Critic, and a design that came back broken can go to the Critic twice.

HOW A ROLE IS INVOKED

Through `contracts.runner()`, which reads the same discovery scan that decides
whether an agent may ASK for a role. One registry, so a name that validates on
an `Ask` is a name that can be run — true by construction rather than asserted
at startup.

That took a correction. The first version kept a hand-written table here,
because the three `run()` functions took different arguments. The arguments
were the bug: the Critic's `under_review` and the Scientist's `settled` held
the SAME BYTES — the previous agent's envelope — under two names, because each
charter frames it differently. Framing belongs in the prompt, and the framing
depends on who SENT the envelope rather than who receives it. So every role
takes one `carried` plus `carried_from`, the table is gone, and the guard that
used to check the two registries agreed is gone with it.

WHY A ROUTER AND NOT A DIAGRAM

A fixed SCIENTIST -> CRITIC -> CODER chain is wrong in both directions at once.
It runs agents whose turn adds nothing, which costs money and fills the
transcript with text nobody needed. And it cannot run an agent twice, which is
exactly what a returned design requires. Neither failure is visible from inside
the chain, because a pipeline that completed looks the same as a pipeline that
helped.

WHAT STOPS IT

An agent says `done` and nothing else is queued. That ends the turn, not
necessarily the round. The queue draining is checked against the research-front
ledger: one or more sealed Issues, external evidence for each, independent
Critic review (plus observed successful execution whenever empirical code is
run on that front), and final Scientist integration — or an evidenced blocker
with Scientist integration. The model decides which fronts need coding
experiments and which settle analytically; only the full ledger closes a
discovery round. Anything else is recorded as incomplete.

The budget runs out. A real stop, recorded as one — a round cut off mid-work is
not a round that finished, and the difference has to survive into the result or
the next round will read a truncated corpus as a completed one.

The asks run out. Every ask an agent makes is queued in the order it named
them, so a round ends when nothing is left to follow. Siblings from one envelope
run together; work that depends on their results forms the next wave.

The asks start repeating. Two agents can hand work back and forth forever,
each perfectly reasonably, and nobody inside the exchange can see it, because
each turn looks like progress to the agent making it. `_looping` compares what
is being asked rather than only who is being asked, since the same pair of
roles trading two DIFFERENT questions is a real conversation and the same
question twice is not. A repeat is dropped and the agent's other asks are
still followed; only a turn that leaves the queue empty ends the round.

WHAT THE SELF-IMPROVEMENT ACTUALLY IS

Not the graph growing. The graph grows in the worst rounds too.

It is `earned`: the method this lab learned, carried into the next round's
prompts. A round that produced a finding and no lesson leaves the next round to
rediscover its own approach, so the system does the same work repeatedly and
climbs nothing. The lesson is written by whoever reconciles the round, it is
offered to the next round rather than imposed on it, and it is kept SEPARATE
from the four standards — a standard the system can rewrite is not a standard.

WHAT DOES NOT GO IN THE GRAPH

Evaluation output. Ever.

The referees compare the graph before against the graph after, so if a verdict
is filed into the corpus then round n+1 is grading a corpus that contains round
n's grades. The climb then measures itself and rises without anything being
discovered. `Round` holds the before/after snapshots and the work; grading
happens outside it, against those snapshots, and comes back as a separate
object.
"""

from __future__ import annotations

import re
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import (Any, Callable, Dict, List, NamedTuple, Optional,
                    Sequence, Tuple)

from pydantic import BaseModel, Field

from lab import contracts, explorer
from lab.contracts import Handle, Report
from lab.reader import Knowledge
from lab.tools import Bench


OPENS_WITH = "SCIENTIST"
"""Who moves first.

Not an ordering of the others — only a starting point, and it has a reason. The
Scientist is the one role that owns FINDING something; every other role supports
that. Opening with the Researcher would survey a field before anyone had a
question, and opening with the Critic would review an empty board.
"""


class Turn(BaseModel):
    """One agent's turn: what it was asked, and what came back."""
    model_config = {"arbitrary_types_allowed": True}

    role: str
    because: str = ""
    front: str = ""
    session: Any = Field(repr=False)
    envelope: Optional[Report] = None
    repaired: bool = False
    """Whether this turn needed a second ask before it produced a report.

    Surfaced rather than hidden because it is a fact about the prompt, not
    about the agent: a role that repeatedly needs repair is a role whose
    output contract is not landing, and that is fixable here rather than
    endlessly paid for at runtime.
    """

    broke: str = ""
    """Why this turn produced no usable envelope, if it did not.

    A turn that refused, failed, or returned something the contract would not
    accept is kept in the record rather than dropped. A round that spent four
    turns and used one is a fact about the round, and a loop that silently
    discarded the other three would report a clean three-turn round that never
    happened.
    """

    @property
    def usable(self) -> bool:
        return self.envelope is not None


class FrontProgress(BaseModel):
    """Observed closure evidence for one sealed research front."""

    handle: Handle
    literature: bool = False
    execution_requested: bool = False
    executed: bool = False
    reviewed: bool = False
    integrated: bool = False
    blocker: str = ""
    conceded: str = ""
    """The leader this front named and did not surpass.

    Set from the integrating `Finding`, cleared the moment a later finding on
    the same front states a margin. It is the one closure condition that is
    about the WORK rather than about the process: a front that put up its own
    mechanism, watched an incumbent stay ahead, and filed that as a completed
    result is the exact failure this ledger could not previously see — every
    other field was satisfied, so the round closed and the climb recorded a
    win. Satisfied by surpassing the leader, by bounding it, or by an evidenced
    blocker saying why the next cycle could not run; never by stopping.
    """

    def missing(self) -> Tuple[str, ...]:
        out: List[str] = []
        if not self.literature:
            out.append("external evidence")
        if self.conceded and not self.blocker:
            out.append(
                f"another design cycle against {self.conceded}, which still "
                f"leads, or an evidenced blocker explaining why one could "
                f"not run")
        if self.blocker:
            if not self.integrated:
                out.append("Scientist integration of the evidenced blocker")
        else:
            if self.execution_requested and not self.executed:
                out.append("an observed successful execution")
            if not self.reviewed:
                out.append(
                    "independent Critic review of the executed result"
                    if self.execution_requested
                    else "independent Critic review")
            if not self.integrated:
                out.append("Scientist integration")
        return tuple(out)


class Round(BaseModel):
    """One pass of work, with the graph either side of it."""
    model_config = {"arbitrary_types_allowed": True}

    number: int = 0
    before: Any = Field(default=None, repr=False)
    after: Any = Field(default=None, repr=False)
    turns: Tuple[Turn, ...] = ()
    fronts: Tuple[FrontProgress, ...] = ()
    complete: bool = False
    stopped: str = ""
    """Why the round ended, in words, always set.

    "the scientist said done" and "the budget ran out" are different rounds and
    the difference changes how the result should be read, so this is never left
    for a caller to infer from the turn count.
    """
    earned: str = ""
    """What this round learned about HOW to work, for the next one."""


    exhausted: str = ""
    """The usage limit this round hit, if it hit one.

    Read by the campaign to decide whether to grade at all. Grading a round
    that was cut off by a quota wall means four referee calls and a Chief
    call against the same wall, and the first real round made all five.
    """
    explorer_cost_usd: float = 0.0

    def cost_usd(self) -> float:
        return sum(t.session.cost_usd for t in self.turns) + self.explorer_cost_usd

    def repaired(self) -> int:
        """Turns that needed a second ask to produce a valid report.

        A diagnostic on the PROMPTS rather than on the agents. Zero is the
        expected steady state; a number that climbs means an output contract
        has drifted from what the briefs actually ask for, and that is cheaper
        to fix once than to pay for every round.
        """
        return sum(1 for t in self.turns if t.repaired)

    def findings(self) -> Tuple[Any, ...]:
        """Every finding across the round, in the order they were made."""
        out: List[Any] = []
        for t in self.turns:
            if t.envelope:
                out.extend(t.envelope.findings)
        return tuple(out)

    def checked(self) -> int:
        return sum(1 for f in self.findings() if f.checked)

    def unchecked(self) -> int:
        """Findings no check closed on, plus every abandoned candidate.

        The denominator a round cannot lower by looking away. Reported beside
        `checked()` so that a round claiming three findings out of three and
        one claiming three out of forty do not read identically.
        """
        return sum(t.envelope.unchecked() for t in self.turns if t.envelope)

    def obligations(self) -> Tuple[str, ...]:
        """What still prevents this round from counting as completed research."""
        if not self.fronts:
            return ("at least one ranked research front",)
        out: List[str] = []
        for front in self.fronts:
            out.extend(f"{front.handle}: {missing}" for missing in front.missing())
        return tuple(out)

    def report(self) -> str:
        """What happened, for a human or for the round's own record."""
        head = (f"round {self.number}: {len(self.turns)} turn(s), "
                f"${self.cost_usd():.4f} — {self.stopped}")
        lines = [head]
        for i, t in enumerate(self.turns, start=1):
            mark = ("" if t.usable else "  [no envelope]") + (
                "  [repaired]" if t.repaired else "")
            lines.append(f"  {i}. {t.role}{mark}"
                         + (f" — asked: {t.because[:60]}" if t.because else "")
                         + (f" — front {t.front}" if t.front else ""))
            if t.broke:
                lines.append(f"       {t.broke[:100]}")
            elif t.envelope:
                lines.append(f"       {len(t.envelope.findings)} finding(s), "
                             f"{len(t.envelope.objections())} objection(s), "
                             f"asks {[a.role for a in t.envelope.asks] or '—'}")
        if self.fronts:
            lines.append("  research fronts:")
            for front in self.fronts:
                state = ("blocked: " + front.blocker if front.blocker
                         else "executed" if front.executed
                         else "not executed" if front.execution_requested
                         else "analytical")
                lines.append(
                    f"    {front.handle}: {state}; literature "
                    f"{'observed' if front.literature else 'missing'}; review "
                    f"{'cleared' if front.reviewed else 'missing'}; integration "
                    f"{'filed' if front.integrated else 'missing'}")
        lines.append(f"  checked {self.checked()} / unchecked "
                     f"{self.unchecked()}")
        if not self.complete:
            lines.append("  NOT A COMPLETED DISCOVERY ROUND: "
                         + ("; ".join(self.obligations()) or self.stopped))
        return "\n".join(lines)


def _repair(role: str, broke: str) -> str:
    """The nudge appended to a re-ask after a refused envelope.

    A structurally-valid answer that the contract refuses is the case that
    silently costs a round: the run succeeded, the model is unaware anything
    is wrong, and a loop that simply logs the failure throws away a turn it
    paid for. One re-ask with the refusal stated AS AN INSTRUCTION recovers
    most of them, because the validators say exactly what is missing and the
    model has already done the work.

    One, not many. A second failure after being told precisely what was wrong
    is not a parsing accident, and re-asking further spends real money on an
    agent that is not going to comply.
    """
    return ("\n\nYOUR PREVIOUS ANSWER WAS REFUSED.\n\n"
            f"You already did the work; the report itself did not satisfy the "
            f"contract, so none of it was recorded. This is the exact "
            f"objection:\n\n{broke}\n\n"
            f"Do not redo the research. Return the SAME findings as a report "
            f"that satisfies the contract. Two things account for almost every "
            f"refusal here: a finding marked `checked` without naming the "
            f"outcome that would have refuted it, and a report that is neither "
            f"`done` nor carrying an `asks`. Re-read the worked example above "
            f"and answer again as {role}.")


def _merge_sessions(first: Any, second: Any) -> Any:
    for field in ("cost_usd", "seconds", "turns", "looked_outward"):
        if hasattr(first, field) and hasattr(second, field):
            setattr(second, field, getattr(first, field) + getattr(second, field))
    for field in ("moves", "records", "denied"):
        if hasattr(first, field) and hasattr(second, field):
            setattr(second, field, getattr(first, field) + getattr(second, field))
    if getattr(first, "transcript", "") and getattr(second, "transcript", ""):
        second.transcript = first.transcript + "\n" + second.transcript
    elif getattr(first, "transcript", ""):
        second.transcript = first.transcript
    return second


def _looping(history: List[Tuple[str, str]], nxt: Tuple[str, str]) -> bool:
    """Whether this ask has already been made.

    Compares the role AND the reason. Two agents trading different questions
    are working; the same question twice means the exchange has stopped moving
    and neither participant can tell, because each turn still looks like
    progress from inside it.

    Matched on the WHOLE reason, normalised for whitespace and case only.

    An earlier version compared the first eighty characters, which is a
    similarity judgement with an arbitrary cut in it: two genuinely different
    requests sharing an opening clause were called a loop and a productive
    exchange was stopped. Exact repetition is a fact and code can assert it;
    near-repetition is a judgement and code should not. The cost of the strict
    version is that a reworded repeat slips through, and that is the right way
    round to fail — the turn budget still bounds it, and wrongly stopping work
    is worse than paying for one more turn.
    """
    role, because = nxt
    key = (role, " ".join(because.lower().split()))
    return key in {(r, " ".join(b.lower().split())) for r, b in history}


def _successful_run(session: Any) -> bool:
    """Whether the system observed a completed sandbox execution."""
    for move in getattr(session, "moves", ()):
        if getattr(move, "kind", "") != "SandboxRun":
            continue
        text = str(getattr(move, "text", ""))
        if "KILLED" not in text and re.search(r"(?m)^exit 0(?:\s|$)", text):
            return True
    return False



def _external_work(turn: Turn) -> bool:
    """External work must be both reported and visible in the session trail."""
    env = turn.envelope
    if env is None or not env.searched:
        return False
    if int(getattr(turn.session, "looked_outward", 0) or 0) > 0:
        return True
    return any(
        "websearch" in str(getattr(move, "kind", "")).lower()
        or "webfetch" in str(getattr(move, "kind", "")).lower()
        for move in getattr(turn.session, "moves", ()))


def _observe(fronts: Dict[str, FrontProgress], turn: Turn) -> None:
    """Update the ledger from roles and observed actions, never from prose alone."""
    env = turn.envelope
    if env is None:
        return
    front = fronts.get(turn.front)
    if front is not None:
        if turn.role == "RESEARCHER" and _external_work(turn):
            front.literature = True
        if turn.role == "CODER":
            front.execution_requested = True
            front.reviewed = False
            front.integrated = False
            if _successful_run(turn.session):
                front.executed = True
        if turn.role == "CRITIC" and env.findings:
            if env.objections():
                front.reviewed = False
                front.integrated = False
            elif (front.executed or not front.execution_requested) and any(
                    f.checked for f in env.clearances()):
                front.reviewed = True
    for ask in env.asks:
        if ask.role == "CODER" and ask.front in fronts:
            fronts[ask.front].execution_requested = True
    for blocker in env.blockers:
        if blocker.front in fronts:
            fronts[blocker.front].blocker = blocker.because
            fronts[blocker.front].integrated = False
    for finding in env.findings:
        target = fronts.get(finding.front or "")
        if target is None or not finding.leader.strip():
            continue
        target.conceded = (
            "" if finding.surpassed_by.strip() else finding.leader.strip())

    if turn.role == "SCIENTIST" and env.done:
        for finding in env.findings:
            target = fronts.get(finding.front or "")
            if target is None or not finding.filed:
                continue
            if target.conceded and not target.blocker:
                continue
            if target.literature and (
                    target.blocker or (
                        target.reviewed and (
                            target.executed or not target.execution_requested))):
                target.integrated = True


def _closed(fronts: Dict[str, FrontProgress]) -> bool:
    if not fronts:
        return False
    return all(
        f.literature and f.integrated
        and not (f.conceded and not f.blocker)
        and (f.blocker or (
            f.reviewed and (f.executed or not f.execution_requested)))
        for f in fronts.values())


def _unfinished(rnd: Round, fronts: Dict[str, FrontProgress], reason: str) -> None:
    rnd.fronts = tuple(fronts.values())
    rnd.complete = False
    missing = rnd.obligations()
    rnd.stopped = reason
    if missing:
        rnd.stopped += " Outstanding: " + "; ".join(missing) + "."


class _Pending(NamedTuple):
    role: str
    because: str
    task: str
    carried: str
    carried_from: str
    within: str = ""
    front: str = ""


def _scoped(current: Knowledge, within: str) -> Knowledge:
    """The corpus this turn works in, as the asking agent asked for it.

    The agent names a region and the loop honours it; nothing here decides
    what is worth reading, which is the whole point. A rule in this file
    saying which families deserve an agent would be this module having an
    opinion about the science, and it would be the same opinion on every
    corpus — while the graph this runs against belongs to whoever is running
    it and may be about anything at all.

    So the only judgements made here are the two a loop is entitled to make:
    an unrecognised region falls back to the whole corpus, and a region is
    only worth carving out if it is actually smaller than the corpus. Both
    fail toward MORE context rather than less, because an agent given too
    much pays in tokens and an agent given too little reaches a confident
    conclusion from a corpus it could not see, and reports the parts that
    were withheld as gaps in the field.
    """
    if not within:
        return current
    try:
        from lab import atlas
        for family in atlas.families(current)[0]:
            if family.key != within:
                continue
            if len(family.members) >= len(current.records):
                return current
            return current.within(
                family.members,
                f"Scoped to the family rooted at {family.key}, which is the "
                f"region the agent that asked for you named as this front.")
    except Exception:
        # A scoping failure must never cost the turn. The whole corpus is
        # always a correct answer to "what should this agent read"; it is
        # merely a more expensive one.
        return current
    return current


def _room(workdir: str, number: int, index: int, role: str,
          corpus_path: str = "") -> str:
    root = Path(workdir).resolve() / "turns"
    root.mkdir(parents=True, exist_ok=True)
    room = tempfile.mkdtemp(
        prefix=f"round-{number:03d}-turn-{index:03d}-{role.lower()}-", dir=root)
    if corpus_path:
        gtool = Path(corpus_path) / "graph.py"
        if gtool.is_file():
            dest = Path(room) / "graph.py"
            if not dest.exists():
                try:
                    dest.symlink_to(gtool.resolve())
                except Exception:
                    pass
    return room


def _take_turn(run: Any, bench: Bench, current: Knowledge, room: str,
               item: _Pending, earned: str, allow_repair: bool) -> Turn:
    if hasattr(current, "model_copy") and (Path(room) / "graph.py").exists():
        current = current.model_copy(update={"local_tool": True})
    session = run(bench, current, room, task=item.task, skill=earned,
                  carried=item.carried, carried_from=item.carried_from)
    turn = Turn(role=item.role, because=item.because, front=item.front,
                session=session)
    try:
        turn.envelope = session.envelope()
    except Exception as exc:
        turn.broke = f"{type(exc).__name__}: {exc}"
        # A quota wall is not worth a repair re-ask. The work was never done,
        # the prompt was never the problem, and the re-ask hits the same wall
        # — which on the first real round cost a second billed call for every
        # agent that failed this way.
        if getattr(session, "exhausted", ""):
            turn.broke = (f"the usage limit was reached: "
                          f"{getattr(session, 'exhausted', '')}")
        elif not session.refused and allow_repair:
            turn.repaired = True
            first = turn.session
            again = run(bench, current, room,
                        task=item.task + _repair(item.role, turn.broke),
                        skill=earned, carried=item.carried,
                        carried_from=item.carried_from)
            turn.session = _merge_sessions(first, again)
            try:
                turn.envelope = again.envelope()
                turn.broke = ""
            except Exception as second:
                turn.broke = (f"refused twice; first {turn.broke}, then "
                              f"{type(second).__name__}: {second}")
    return turn


def _coverage_problem(knowledge: Knowledge) -> str:
    reader = getattr(knowledge, "runtime_graph_reading", None)
    if not callable(reader):
        return ""
    try:
        reading = reader()
    except Exception as exc:
        return (f"runtime graph reading failed before any agent turn: "
                f"{type(exc).__name__}: {exc}. No paid turn was started")
    coverage = reading.get("coverage") if isinstance(reading, dict) else None
    if not isinstance(coverage, dict):
        return ("runtime graph reading returned no coverage report. No paid "
                "turn was started")
    if not coverage.get("complete"):
        details = ", ".join(
            f"{name}={coverage.get(name)}" for name in (
                "duplicate_records", "unresolved_edges", "source_truncated",
                "incomplete_clusters"))
        return ("runtime graph coverage is incomplete before any agent turn: "
                f"{details}. No research fronts were accepted and no paid "
                "turn was started")
    if not coverage.get("records"):
        return ("runtime graph reading found no records to research. No "
                "research fronts were accepted and no paid turn was started")
    return ""


def _display_payload(env: Any) -> Dict[str, Any]:
    """Forward an agent's chosen results view onto the live event.

    The agent reasons about how its result should be shown; this only carries
    that decision to the panel. An agent that stayed silent leaves the panel on
    its data-driven inference.
    """
    display = getattr(env, "display", None)
    if display is None or not getattr(display, "panels", ()):
        return {}
    accent = _ROLE_ACCENT.get(str(getattr(env, "role", "")).upper(), "sky")
    return {
        "view": "narrative",
        "text_panels": [
            {"label": p.label, "body": p.body, "accent": accent} for p in display.panels
        ],
    }


_ROLE_ACCENT = {
    "RESEARCHER": "lilac", "EXPLORER": "lilac",
    "SCIENTIST": "sky", "PLANNER": "sky",
    "CRITIC": "rose", "CODER": "ink",
}


def work(bench: Bench, knowledge: Knowledge, workdir: str,
         *, task: str = "", earned: str = "", turns: int = 24,
         number: int = 0, opens_with: str = OPENS_WITH,
         resume: Sequence[str] = (),
         resume_role: str = "RESEARCHER",
         resume_literature: bool = False,
         resume_executed: bool = False,
         resume_reviewed: bool = False,
         resume_carried: str = "",
         resume_carried_from: str = "",
         refresh: Optional[Callable[[], Knowledge]] = None,
         reader_model: str = "") -> Round:
    """Run one round's work in concurrent waves of independent asks.

    `turns` is a budget on agent turns, not a plan. Siblings from one envelope
    run together because neither depends on the other's result. Their children
    form the next wave, and every queued ask retains the envelope that caused
    it rather than inheriting whichever sibling happened to finish last.

    `resume` names fronts that are ALREADY SEALED in the graph, and starts the
    round at the specialists instead of re-opening them. It exists because a
    round that died after its opening turn leaves its fronts behind as real
    records, and re-running the Scientist over them re-derives work that is
    already filed — spending the opening turn's whole cost to arrive back where
    the graph already was. Worse, it is the opening turn that is expensive, so
    a rate-limited round restarted from the top dies in the same place every
    time and the specialists that execute and REVIEW the work never get a turn.

    Resuming seeds one literature ask per named front and pre-populates the
    closure ledger with them, so the obligations are the same ones the sealed
    Issues already carry. The Scientist still integrates at the end, routed to
    by the Critic's clearance exactly as in a round that opened normally — the
    role is not skipped, only its opening turn is, because that turn's product
    is sitting in the corpus.

    `refresh` re-reads the graph once before each later wave, so every role in
    that wave sees the same filed state. Each turn gets a separate workdir;
    graph writes remain shared through `trax`, while local edits cannot collide.

    Does not grade and does not snapshot the result. Both belong outside: the
    caller holds `before`, calls this, re-reads the graph into `after`, and
    grades the pair. Keeping evaluation out here is what stops a verdict being
    filed into the corpus it is a verdict about.
    """
    rnd = Round(number=number, before=knowledge, earned=earned)
    history: List[Tuple[str, str]] = []
    log: List[Turn] = []
    fronts: Dict[str, FrontProgress] = {}
    coder_attempts: Dict[str, int] = {}
    scientist_pivots: Dict[str, int] = {}
    pending: List[_Pending] = [_Pending(opens_with, "", task, "", "")]
    if resume:
        start_role = (resume_role or "RESEARCHER").strip().upper()
        lit_done = bool(resume_literature and start_role != "RESEARCHER")
        exec_done = bool(resume_executed and start_role not in ("RESEARCHER", "PLANNER", "CODER"))
        rev_done = bool(resume_reviewed and start_role == "SCIENTIST")
        fronts = {
            h: FrontProgress(
                handle=h, literature=lit_done,
                execution_requested=exec_done, executed=exec_done,
                reviewed=rev_done)
            for h in resume}
        active = ", ".join(resume)
        if start_role == "RESEARCHER":
            pending = [
                _Pending(
                    "RESEARCHER",
                    f"resuming {h}: establish the external frontier for the "
                    f"sealed question before anything is executed",
                    (f"Resuming ONLY sealed research front {h}. The active front "
                     f"ledger for this round is strictly [{active}]. Focus your "
                     f"analysis and live external WebSearch/WebFetch verification "
                     f"strictly on {h} (existing graph WebSearch notes alone do "
                     f"not satisfy this turn's live verification check). Route "
                     f"every entry in `asks` with `front: \"{h}\"` (never route "
                     f"asks to other Issues in the graph), and emit either `asks` "
                     f"OR `done` (never both)."
                     + (f"\n\n{task}" if task else "")),
                    "", "", "", h)
                for h in resume]
        else:
            pending = [
                _Pending(
                    start_role,
                    f"resuming {h} at {start_role}: external frontier already "
                    f"verified in graph",
                    (f"Resuming ONLY sealed research front {h} at {start_role}. "
                     f"The active front ledger for this round is strictly [{active}]. "
                     f"External literature for {h} has already been verified and "
                     f"filed in the corpus; inspect its latest Beliefs/Papers before "
                     f"acting. Route every entry in `asks` with `front: \"{h}\"` "
                     f"(never route asks to other Issues in the graph), and "
                     f"emit either `asks` OR `done` (never both)."
                     + (f"\n\n{task}" if task else "")),
                    resume_carried, resume_carried_from or "RESEARCHER", "", h)
                for h in resume]
        rnd.fronts = tuple(fronts.values())
    current = knowledge
    overridden_fronts: set[str] = set()
    if hasattr(bench, "emit"):
        bench.emit({"type": "round_start", "round": number or 1, "rounds": number or 1, "turns": turns, "task": task})

    while pending:
        pause_ev = getattr(bench, "pause_event", None)
        while pause_ev is not None and getattr(pause_ev, "is_set", lambda: False)():
            time.sleep(0.12)

        if len(log) >= turns:
            first = pending[0]
            _unfinished(
                rnd, fronts,
                f"the budget of {turns} turn(s) ran out while {first.role} "
                f"was still to run — this round was cut off, not finished")
            break

        wave = pending[:turns - len(log)]
        pending = pending[turns - len(log):]
        if refresh is not None and log:
            current = refresh()

        problem = _coverage_problem(current)
        if problem:
            _unfinished(rnd, fronts, problem)
            break
        materialize = getattr(current, "materialize", None)
        if callable(materialize):
            materialize(workdir)
        if (not log and not resume
                and getattr(current, "corpus_path", "")
                and not getattr(current, "cluster_map", "")):
            if hasattr(bench, "emit"):
                bench.emit({"type": "explorer_start", "batches": 1})
            cmap, exp_cost, exp_exhausted, _ = explorer.comprehend(
                bench, current, workdir, reader_model=reader_model)
            rnd.explorer_cost_usd += exp_cost
            if hasattr(bench, "emit"):
                bench.emit({"type": "explorer_end", "cost_usd": exp_cost})
            if exp_exhausted:
                _unfinished(rnd, fronts,
                            f"the usage limit was reached: {exp_exhausted}")
                break
            if cmap:
                current = (current.model_copy(update={"cluster_map": cmap})
                           if hasattr(current, "model_copy") else current)
                if not hasattr(current, "model_copy"):
                    current.cluster_map = cmap

        prepared: List[Tuple[Knowledge, _Pending]] = []
        for item in wave:
            scoped = _scoped(current, item.within)
            if scoped is not current:
                problem = _coverage_problem(scoped)
                if problem:
                    _unfinished(rnd, fronts, problem)
                    break
            prepared.append((scoped, item))
        if rnd.stopped:
            break

        cpath = getattr(current, "corpus_path", "")
        jobs = []
        for offset, (scoped, item) in enumerate(prepared):
            index = len(log) + offset + 1
            jobs.append((contracts.runner(item.role),
                         _room(workdir, number, index, item.role, cpath), scoped, item,
                         len(log) + offset + 1 < turns))

        if len(jobs) == 1 or getattr(bench, "sequential", False):
            results = []
            for run, room, scoped, item, allow_repair in jobs:
                turn = _take_turn(run, bench, scoped, room, item, earned,
                                  allow_repair)
                results.append(turn)
                if getattr(turn, "exhausted", ""):
                    break
        else:
            with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
                futures = [pool.submit(_take_turn, run, bench, scoped, room,
                                       item, earned, allow_repair)
                           for run, room, scoped, item, allow_repair in jobs]
                results = [future.result() for future in futures]
        log.extend(results)
        if hasattr(bench, "emit"):
            for idx_offset, turn in enumerate(results):
                env_obj = turn.envelope
                bench.emit(
                    {
                        "type": "turn_done",
                        "role": turn.role,
                        "front": turn.front,
                        "cwd": getattr(turn.session, "workdir", ""),
                        "turn_index": len(log) - len(results) + idx_offset + 1,
                        "turns_budget": turns,
                        "round": number or 1,
                        "thought": getattr(env_obj, "thought", "") if env_obj is not None else turn.broke,
                        **_display_payload(env_obj),
                        "findings": [
                            {
                                "claim": f.claim,
                                "checked": f.checked,
                                "filed": list(f.filed),
                                "front": f.front,
                            }
                            for f in (getattr(env_obj, "findings", ()) if env_obj is not None else ())
                        ],
                    }
                )

        if fronts:
            for turn in results:
                _observe(fronts, turn)
                if turn.front and turn.front in fronts:
                    if turn.role == "CODER":
                        coder_attempts[turn.front] = coder_attempts.get(turn.front, 0) + 1
                    elif turn.role == "CRITIC" and fronts[turn.front].reviewed:
                        coder_attempts[turn.front] = 0
            rnd.fronts = tuple(fronts.values())
        elif all(turn.envelope is not None for turn in results):
            opening = next((turn.envelope for turn in results
                            if turn.role == "SCIENTIST" and turn.envelope.fronts),
                           None)
            if opening is not None:
                proposed = list(opening.fronts)
                gate_fn = getattr(bench, "front_gate", None)
                if callable(gate_fn):
                    snap_for_gate = refresh() if refresh is not None else current
                    approved_set = set(gate_fn(tuple(proposed), snap_for_gate))
                    overridden_fronts = {h for h in proposed if h not in approved_set}
                    proposed = [h for h in proposed if h in approved_set]
                    if not proposed:
                        _unfinished(
                            rnd, fronts,
                            "all proposed research fronts were overridden at the operator gate")
                        break
                fronts = {h: FrontProgress(handle=h) for h in proposed}
                rnd.fronts = tuple(fronts.values())
                for turn in results:
                    _observe(fronts, turn)

        # THE WALL ENDS THE ROUND, AND SAYS SO AS A WALL.
        #
        # Recorded separately from a contract failure because the two mean
        # opposite things to whoever reads the round afterwards: one is the
        # agents failing to deliver, the other is the round being cut off
        # with nothing wrong with it. The first real round reported the
        # second as the first, and so read as four agents that could not
        # produce a valid report when in fact three of them never ran.
        spent = next((t for t in results
                      if getattr(t.session, "exhausted", "")), None)
        if spent is not None:
            rnd.exhausted = getattr(spent.session, "exhausted", "")
            _unfinished(
                rnd, fronts,
                f"the usage limit was reached during {spent.role} — "
                f"{rnd.exhausted}. This round was CUT OFF, not finished, and "
                f"the turns that did complete are real. Nothing further was "
                f"attempted, because nothing further could have run.")
            break

        broken = next((turn for turn in results if turn.envelope is None), None)
        if broken is not None:
            _unfinished(
                rnd, fronts,
                f"{broken.role} returned nothing the contract would accept, "
                f"so there was no ask to follow")
            break

        if not fronts:
            _unfinished(
                rnd, fronts,
                "no Scientist opened a research-front ledger, so literature "
                "or graph auditing alone cannot complete this round")
            break

        following: List[_Pending] = []
        last_repeats = 0
        for item, turn in zip(wave, results):
            env = turn.envelope
            assert env is not None
            effective_env_fronts = tuple(h for h in env.fronts if h not in overridden_fronts)
            if effective_env_fronts and effective_env_fronts != tuple(fronts):
                if (turn.role == "SCIENTIST" and len(effective_env_fronts) > len(fronts)
                        and effective_env_fronts[:len(fronts)] == tuple(fronts)):
                    for h in effective_env_fronts[len(fronts):]:
                        fronts[h] = FrontProgress(handle=h)
                    rnd.fronts = tuple(fronts.values())
                else:
                    _unfinished(
                        rnd, fronts,
                        f"{turn.role} changed the round's research fronts; the "
                        f"original sealed Issues remain the ledger")
                    break
            if env.done:
                continue
            raw_asks = [a for a in env.asks if a.front not in overridden_fronts]
            fresh = [ask for ask in raw_asks
                     if not _looping(history, (ask.role, ask.because))]
            last_repeats += len(raw_asks) - len(fresh)
            unknown = next((ask.front for ask in fresh
                            if ask.front and ask.front not in fronts), None)
            if unknown:
                _unfinished(
                    rnd, fronts,
                    f"{turn.role} routed work to {unknown}, which is not one "
                    f"of the round's sealed research fronts")
                break
            handed = env.model_dump_json(indent=2)
            for ask in fresh:
                front_key = ask.front or ""
                attempts = coder_attempts.get(front_key, 0) if front_key else 0
                if turn.role == "SCIENTIST" and front_key in fronts and attempts >= 3:
                    # Scientist audited the failed mechanism and is launching a revised cycle.
                    coder_attempts[front_key] = 0
                    attempts = 0
                if ask.role == "CODER" and front_key in fronts and attempts >= 3:
                    pivots = scientist_pivots.get(front_key, 0)
                    if pivots >= 2:
                        blocker_msg = (
                            f"Circuit breaker: {front_key} exhausted {pivots} Scientist "
                            f"mechanism revisions and {attempts} execution attempts without "
                            f"Critic clearance. Record as an evidenced blocker."
                        )
                        fronts[front_key].blocker = fronts[front_key].blocker or blocker_msg
                        fronts[front_key].integrated = False
                        history.append(("SCIENTIST", blocker_msg))
                        following.append(_Pending(
                            "SCIENTIST", blocker_msg, blocker_msg,
                            handed, item.role, ask.within, front_key))
                    else:
                        scientist_pivots[front_key] = pivots + 1
                        audit_msg = (
                            f"[SYSTEM NOTE: {attempts} consecutive CODER/PLANNER cycles on "
                            f"{front_key} failed without Critic clearance (revision {pivots + 1}/2). "
                            f"Audit whether the underlying hypothesis, mechanism, or formulation "
                            f"itself is flawed — not just the experimental plan. Either (1) revise "
                            f"the mechanism or derive a new formulation from the accumulated "
                            f"evidence and route to PLANNER/RESEARCHER, or (2) if the evidence "
                            f"establishes a genuine impossibility or hard blocker, explicitly "
                            f"file an evidenced `blocker` explaining why no alternative formulation "
                            f"is warranted.]"
                        )
                        history.append(("SCIENTIST", audit_msg))
                        following.append(_Pending(
                            "SCIENTIST", audit_msg, audit_msg,
                            handed, item.role, ask.within, front_key))
                    continue
                next_question = ask.question or item.task
                if ask.role == "PLANNER" and front_key in fronts and attempts >= 1:
                    reframe = (
                        f"[SYSTEM NOTE: {attempts} prior CODER attempt(s) on {front_key} "
                        f"failed without Critic clearance. Using both the Scientist's "
                        f"sealed goal and Coder's full diagnostics, diff every variable "
                        f"between what failed and any baseline or diagnostic that "
                        f"succeeded — revise the experimental setup or control design "
                        f"itself rather than only tuning parameters inside the same "
                        f"failing setup.]\n\n"
                    )
                    next_question = reframe + next_question
                history.append((ask.role, ask.because))
                following.append(_Pending(
                    ask.role, ask.because, next_question,
                    handed, item.role, ask.within, front_key))
        if rnd.stopped:
            break

        pending.extend(following)
        if not pending:
            last = results[-1]
            env = last.envelope
            assert env is not None
            if env.done:
                reason = (f"{last.role} finished its turn after "
                          f"{len(log)} turn(s)")
            else:
                reason = (
                    f"{last.role} asked for {last_repeats} thing(s), all of "
                    f"them already asked — the exchange stopped moving, so "
                    f"the round was stopped rather than left to repeat")
            rnd.fronts = tuple(fronts.values())
            rnd.complete = _closed(fronts)
            if rnd.complete:
                rnd.stopped = (
                    f"{reason}; every research front then had external "
                    f"evidence, observed execution where empirical code was run "
                    f"or evidenced blocker where blocked, independent review, "
                    f"and Scientist integration")
            else:
                _unfinished(rnd, fronts, reason + "; the round did not complete")
            break

    rnd.turns = tuple(log)
    rnd.fronts = tuple(fronts.values())
    if not rnd.stopped:
        _unfinished(
            rnd, fronts,
            f"every ask was followed and no agent asked for anything further, "
            f"after {len(log)} turn(s)")
    return rnd
