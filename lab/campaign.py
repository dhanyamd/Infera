"""Rounds back to back, and whether the corpus actually climbed.

One round is `lab.round.work`. This is what makes a series of them mean
something, and the three decisions that takes are the whole of this file.

THE LESSON ALWAYS CARRIES FORWARD

An earlier version gated it: `earned` advanced only if no standard regressed,
and otherwise the incumbent method stood. That was imported from a scored
benchmark where the gate protected an incumbent prompt in a competition, and
it is wrong here.

The goal is to climb. A round where a standard fell produces the MOST useful
lesson available — it is the only round that knows what the method cost — and
refusing that lesson throws it away to preserve a tidier accounting. So the
Chief writes the method knowing what regressed, and the next round works under
it. Which standard fell is reported as a fact, never used as a gate.

THE SIDES ARE RANDOMISED, AND THE ASSIGNMENT IS RECORDED

If the newer graph were always on the right, a referee would learn that across
a campaign and the whole unlabelled-pair discipline would be theatre. So the
assignment is drawn per round from a seeded generator: random to the referee,
reproducible to us, and written down so any verdict can be re-read afterwards
in the right orientation.

WHAT IT REPORTS

Where each standard sat each round, what the method cost in standards that fell,
and what the referees' reliability was. Not a single number — a campaign
summarised into one figure is a campaign nobody can diagnose.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from pydantic import BaseModel, Field

from lab import auditor, chief, graders, round as one_round, standard
from lab.tools import Bench


class Pass(BaseModel):
    """One round, end to end: the work, the readings, and what was learned."""
    model_config = {"arbitrary_types_allowed": True}

    number: int
    work: Any = Field(default=None, repr=False)
    reading: Any = Field(default=None, repr=False)
    audit: Any = Field(default=None, repr=False)
    reckoning: Any = Field(default=None, repr=False)

    newer_on: str = "right"
    """Which side the round's RESULT was shown on, drawn per round.

    Recorded because a verdict is uninterpretable without it: "right is one
    state above left" means opposite things depending on which side was the
    newer corpus, and a campaign that did not write this down could not re-read
    its own history.
    """

    unreconciled: str = ""
    """Why this round has no reckoning, when it has none.

    A round whose Chief failed and a round whose Chief found nothing to learn
    both arrive with no lesson, and they are not the same round: the first
    should be re-reconciled and the second should not. Recorded rather than
    inferred from an absence, because an absence is what both look like.
    """

    fell: Tuple[str, ...] = ()
    """Standards that regressed this round, reported and not acted on.

    A fact about what the method cost, which is what makes the round's lesson
    worth having. Nothing gates on it.
    """

    cost_usd: float = 0.0

    def climbed(self) -> Dict[str, Optional[int]]:
        """Stages gained per standard, oriented so positive always means better.

        The orientation is applied HERE rather than asked of the referee. The
        referee reports left and right because it does not know which is which,
        and it must not: a referee that could tell would find improvement in
        the newer one. So the un-flipping happens on this side, from the
        assignment this round recorded.
        """
        out: Dict[str, Optional[int]] = {}
        for metric in standard.METRICS:
            verdict = (getattr(self.reading, "verdicts", {}) or {}).get(metric)
            if verdict is None:
                out[metric] = None
                continue
            gap = auditor.apart(verdict)
            if gap is None:
                out[metric] = None
                continue
            out[metric] = gap if self.newer_on == "right" else -gap
        return out


class Campaign(BaseModel):
    """Every round, and what happened across them."""
    model_config = {"arbitrary_types_allowed": True}

    standard: str
    passes: Tuple[Pass, ...] = ()
    earned: str = ""
    """The method currently in force — the last lesson the Chief wrote."""

    def cost_usd(self) -> float:
        return sum(p.cost_usd for p in self.passes)

    def reliability(self) -> Any:
        """Every round's audit as one, which is the only level it means anything.

        A per-round audit buys one repeat pair per metric, and the chance
        correction needs a distribution of answers rather than two of them —
        so a per-round kappa can only come out `None` or exactly -1.0 whatever
        the referee actually did. Pooled across the campaign it becomes a real
        estimate, which is why reliability is reported here and not only beside
        each round.
        """
        return auditor.pool([p.audit for p in self.passes
                             if p.audit is not None])

    def trajectory(self) -> Dict[str, List[Optional[int]]]:
        """Stages gained per standard, per round, oriented so positive is better.

        The thing a campaign exists to produce. Reported per standard and never
        summed: four trajectories say what the method traded, and one average
        says nothing anybody can act on.
        """
        out: Dict[str, List[Optional[int]]] = {m: [] for m in standard.METRICS}
        for p in self.passes:
            gained = p.climbed()
            for metric in standard.METRICS:
                out[metric].append(gained[metric])
        return out

    def report(self) -> str:
        lines = [f"campaign of {len(self.passes)} round(s) against standard "
                 f"{self.standard} — ${self.cost_usd():.2f}", ""]
        moves = self.trajectory()
        header = "  " + "standard".ljust(13) + "".join(
            f"r{p.number}".rjust(7) for p in self.passes)
        lines.append(header)
        for metric in standard.METRICS:
            cells = "".join(
                ("     —" if g is None else f"{g:+6d}").rjust(7)
                for g in moves[metric])
            lines.append("  " + metric.ljust(13) + cells)
        lines.append("")
        for p in self.passes:
            cost = (f"cost {', '.join(p.fell)}" if p.fell else "cost nothing")
            lines.append(f"  r{p.number}: newer shown on the {p.newer_on}, "
                         f"{len(getattr(p.work, 'turns', ()))} turn(s), {cost}")
            if p.audit is not None:
                for metric in standard.METRICS:
                    rel = (p.audit.by_metric or {}).get(metric)
                    if rel and rel.readings:
                        lines.append("    " + rel.render().strip())
        if any(p.audit is not None for p in self.passes):
            lines += ["", "  POOLED OVER EVERY ROUND — the level at which the "
                          "chance correction means anything:", ""]
            lines += ["  " + line for line in
                      self.reliability().report().splitlines()]
        lines.append("")
        lines.append("  Positive means the corpus improved. No total is "
                     "reported: four trajectories say what the method traded, "
                     "and one average says nothing anybody can act on.")
        return "\n".join(lines)


REFEREE_BUDGET = 50_000
"""What one side of a referee's pair may render to.

Lower than a working agent's, because a referee is shown TWO graphs at once
and is therefore the binding context constraint in the system. At the agent's
own budget the pair came to roughly 303,000 tokens — past any context it could
be read in, and the failure arrives after every agent turn in the round has
already been paid for.

It costs the referee less of the corpus's prose and none of its structure:
every family with its kind mix, every contested claim, every load-bearing
record and every crossing edge are in the map at any budget, and the complete
local corpus answers anything else with one command. Which suits what a
referee actually does — it is placing two graphs relative to each other, not
hunting for a question nobody has asked yet.
"""


def _render(graph: Any, workdir: str, *, budget: int = 0) -> str:
    materialize = getattr(graph, "materialize", None)
    if callable(materialize):
        materialize(workdir)
    return graph.render(budget=budget or None)


def run(bench: Bench, *, snapshot: Callable[[], Any], workdir: str,
        rounds: int = 3, task: str = "", earned: str = "",
        turns: int = 8, seed: int = 0,
        reliability: int = 0, resume: Sequence[str] = (),
        resume_role: str = "RESEARCHER",
        resume_literature: bool = False,
        resume_executed: bool = False,
        resume_reviewed: bool = False,
        resume_carried: str = "",
        resume_carried_from: str = "",
        autonomy: Optional[str] = None,
        reader_model: str = "") -> Campaign:
    """Run rounds back to back and report whether the corpus climbed.

    `snapshot` is a callable returning the graph as it stands NOW. A callable
    rather than a value because the whole measurement is before-against-after:
    the campaign has to re-read the corpus itself, and a caller that passed a
    stale read would produce a climb that measured nothing.

    `reliability` is how many extra readings per round to spend on auditing the
    referees — zero by default, because it costs real model calls and a caller
    is entitled to decide that rather than discover it. One is enough for the
    cheapest and most damning check: a graph against itself has not moved, and
    a referee that says otherwise is measuring something else.

    `seed` fixes the side assignment. Random to the referee, reproducible to
    us.
    """
    if not earned:
        candidates = [Path(workdir) / "MUTATED_SKILL.md"]
        parent = Path(workdir).resolve().parent
        if parent.is_dir():
            siblings = [p for p in parent.glob("workdir_*/MUTATED_SKILL.md")
                        if p.parent.resolve() != Path(workdir).resolve()]
            siblings.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            candidates.extend(siblings)
        candidates.append(Path(__file__).resolve().parent.parent / "AGENTS.md")
        for persisted_skill in candidates:
            try:
                if not persisted_skill.exists():
                    continue
                text = persisted_skill.read_text()
                if "## Operational Protocol" in text:
                    body = text.split("## Operational Protocol", 1)[-1].strip()
                else:
                    body = text.strip()
                if body:
                    earned = body
                    break
            except Exception:
                continue

    out = Campaign(standard=standard.fingerprint(), earned=earned)
    sides = random.Random(seed)
    history: List[Pass] = []

    for number in range(1, rounds + 1):
        before = snapshot()
        # Resume applies to the FIRST round only. A later round inherits the
        # graph the earlier one left, so re-seeding it with the same handles
        # would hand already-integrated fronts back to the specialists.
        work = one_round.work(bench, before, workdir, task=task,
                              earned=out.earned, turns=turns, number=number,
                              resume=resume if number == 1 else (),
                              resume_role=resume_role if number == 1 else "RESEARCHER",
                              resume_literature=resume_literature if number == 1 else False,
                              resume_executed=resume_executed if number == 1 else False,
                              resume_reviewed=resume_reviewed if number == 1 else False,
                              resume_carried=resume_carried if number == 1 else "",
                              resume_carried_from=resume_carried_from if number == 1 else "",
                              refresh=snapshot,
                              reader_model=reader_model)
        after = snapshot()

        # A ROUND CUT OFF BY A QUOTA WALL IS NOT GRADED.
        #
        # Four referees and a Chief against a wall that has just refused the
        # agents is five billed calls that cannot succeed, and the first real
        # round made all five — then reported four standards as "unread",
        # which reads as a measurement failure rather than as a round that
        # never finished. Those are different facts and only one of them is
        # about the corpus.
        #
        # The work that did complete is kept and reported. Grading resumes
        # when there is a round to grade.
        if getattr(work, "exhausted", ""):
            done = Pass(number=number, work=work, newer_on="right",
                        cost_usd=work.cost_usd(),
                        unreconciled=f"the usage limit was reached: "
                                     f"{work.exhausted}")
            history.append(done)
            out.passes = tuple(history)
            try:
                (Path(workdir) / "FEEDBACK_REPORT.md").write_text(
                    chief.feedback(None, None, work=work))
            except Exception:
                pass
            break

        if not getattr(work, "complete", False):
            done = Pass(number=number, work=work, newer_on="right",
                        cost_usd=work.cost_usd(),
                        unreconciled=(
                            "the round did not satisfy the discovery-closure "
                            f"contract: {work.stopped}"))
            history.append(done)
            out.passes = tuple(history)
            try:
                (Path(workdir) / "FEEDBACK_REPORT.md").write_text(
                    chief.feedback(None, None, work=work))
            except Exception:
                pass
            break

        newer_on = sides.choice(("left", "right"))
        left, right = ((before, after) if newer_on == "right"
                       else (after, before))
        established = graders.facts(
            after, [t.envelope for t in work.turns if t.envelope])
        shown = (_render(left, workdir, budget=REFEREE_BUDGET),
                 _render(right, workdir, budget=REFEREE_BUDGET))
        reading = graders.read(
            bench, shown[0], shown[1], workdir,
            established=established, autonomy=autonomy)

        done = Pass(number=number, work=work, reading=reading,
                    newer_on=newer_on,
                    cost_usd=work.cost_usd())
        if reliability:
            done.audit = _reliability(bench, after, workdir, reliability,
                                      established, autonomy,
                                      pair=shown, against=reading)
        lesson = _reckon(bench, done, workdir, out.earned, autonomy,
                         promised=_last_seal(history))
        if lesson:
            out.earned = lesson
            try:
                skill_path = Path(workdir) / "MUTATED_SKILL.md"
                aimed = ", ".join(getattr(done.reckoning, "aimed_at", ()) or ())
                shows = getattr(done.reckoning, "shows_it_worked", "")
                skill_path.write_text(
                    f"# Mutated Research Method — Round {number}\n\n"
                    f"- **Targeted Standards:** {aimed or 'General'}\n"
                    f"- **Success Measurement:** {shows or 'Improvement'}\n\n"
                    f"## Operational Protocol\n\n{lesson}\n"
                )
            except Exception:
                pass

        # THE ROUND ALWAYS LEAVES A REPORT, and it used to be conditional on
        # the Chief having succeeded.
        #
        # That is the wrong condition twice over. The report's substantive
        # half — what each agent actually investigated, searched, filed and
        # abandoned, and where the four referees placed the corpus — comes
        # from the work and the readings, both of which exist and both of
        # which were paid for. Only the last two sections need a reckoning.
        # So a Chief that returned malformed JSON used to erase the entire
        # record of a round that had otherwise gone fine, and the next round
        # began with nothing to read.
        #
        # `chief.feedback` already reads every reckoning field through
        # `getattr` with a default, so a missing one costs those sections and
        # nothing else. The round says it was unreconciled rather than
        # presenting itself as a round that simply learned no lesson — those
        # are different rounds, and only one of them is worth re-reconciling.
        if getattr(done, "reading", None) is not None:
            try:
                report_path = Path(workdir) / "FEEDBACK_REPORT.md"
                body = chief.feedback(done.reading, done.reckoning,
                                      newer_on=newer_on,
                                      work=getattr(done, "work", None))
                if done.unreconciled:
                    body += (
                        f"\n\n\nTHIS ROUND WAS NOT RECONCILED\n\n"
                        f"  {done.unreconciled}\n\n"
                        f"  The work above and the four readings are real and "
                        f"complete; what is missing is the\n"
                        f"  synthesis across the standards and the method for "
                        f"the next round. The previous\n"
                        f"  method therefore still stands. This is a failure "
                        f"of the last step, not of the round,\n"
                        f"  and it is worth re-running that step rather than "
                        f"re-running the research.\n")
                report_path.write_text(body)
            except Exception:
                pass

        history.append(done)
        out.passes = tuple(history)

    return out


def _last_seal(history: Sequence[Pass]) -> Any:
    """The most recent reckoning that actually sealed a prediction.

    Walked backwards rather than taken from `history[-1]`, because a round can
    end unreconciled — a Chief cut off mid-JSON leaves a Pass with no
    reckoning while the previous method stays in force. The seal that needs
    assessing is the one belonging to the method this round worked under, and
    that is the last lesson actually written, not the last round attempted.
    """
    for earlier in reversed(tuple(history)):
        reckoning = getattr(earlier, "reckoning", None)
        if reckoning is not None and (getattr(reckoning, "earned", "") or "").strip():
            return reckoning
    return None


def _reckon(bench: Bench, done: Pass, workdir: str, earned_before: str,
            autonomy: Optional[str], promised: Any = None) -> Optional[str]:
    """Reconcile the round and return the method the next one works under.

    Returns `None` only when the round could not be reconciled at all — which
    leaves the previous method standing because there is no new one, not
    because a new one was refused.

    A FAILING CHIEF MUST NOT DESTROY THE ROUND, and it used to. `chief.reckon`
    raises on a refusal, a failure or a malformed answer — correctly, because a
    reckoning invented from a failed run would become the next round's method
    and a fabricated lesson is worse than none since it will be followed. But
    nothing caught it here, so the exception travelled out through
    `campaign.run` and killed the campaign at its very last step, discarding
    every agent turn and all four referee readings that had already been paid
    for. That is the most expensive failure the system can have and it is
    reached by the Chief's output being cut off mid-JSON, which is a routine
    occurrence rather than an exotic one.

    So the reckoning is attempted, and a failure is recorded as a round that
    could not be reconciled. The work survives, the readings survive, the
    previous method stands, and the reason is on the Pass where a reader can
    see it. The round is worse for it; it is not lost.
    """
    try:
        session = chief.run(bench, done.reading, workdir,
                            earned_before=earned_before, autonomy=autonomy,
                            work=getattr(done, "work", None),
                            promised=promised)
        done.reckoning = chief.reckon(session)
    except Exception as exc:
        done.unreconciled = f"{type(exc).__name__}: {exc}"
        return None
    done.fell = tuple(m.metric for m in done.reckoning.regressions())
    return done.reckoning.earned or None


def _reliability(bench: Bench, graph: Any, workdir: str, budget: int,
                 established: Sequence[Any],
                 autonomy: Optional[str],
                 pair: Optional[Tuple[str, str]] = None,
                 against: Optional[Any] = None) -> Any:
    """Spend a small budget measuring whether the referees can be believed.

    The identical pair first, every time, because it is the cheapest check in
    the system and the only one that needs no second reading: a graph compared
    against itself has not moved, and a referee reporting movement is
    measuring something other than the corpus.

    A second reading of that same pair is a REPEAT, and it measures flip rate
    and chance-corrected agreement.

    A SWAP IS A DIFFERENT MEASUREMENT AND THIS GOT IT WRONG. The previous
    version read `(body, body)` a second time and filed the result as a swap.
    Both sides were the same string, so nothing had been exchanged — and the
    arithmetic then made the error invisible rather than loud. On an identical
    pair the distance is zero and the state names match, so `_inverted` finds
    `0 == -0` and the states trading places trivially true: every reading
    counted as correctly inverted, and position bias reported 0.0% no matter
    how the referee actually behaved. A measurement that cannot fail, printed
    beside the real ones, reassuring.

    Worse, `repeats` was never passed to the auditor at all, so flip rate and
    agreement were never computed — while the auditor's own reasoning is that
    high test-retest coexists with substantial position bias, and reporting
    either alone licenses confidence the pair would have refused. The audit was
    reporting one real number and one that was always zero.

    So: the second identical reading is filed as the repeat it is, and a swap
    is measured on the round's REAL pair with the sides exchanged, compared
    against the reading already taken. That needs a pair that actually differs,
    which is why it takes the round's own `pair` and `against` rather than
    inventing one here — a swap on an unchanged graph is not a weak measurement
    of position bias, it is not a measurement of it.
    """
    body = _render(graph, workdir, budget=REFEREE_BUDGET)
    same = graders.read(bench, body, body, workdir, established=established,
                        autonomy=autonomy)
    identical = list((same.verdicts or {}).values())

    repeats: List[Tuple[Any, Any]] = []
    if budget >= 2:
        again = graders.read(bench, body, body, workdir,
                             established=established, autonomy=autonomy)
        for metric, first in (same.verdicts or {}).items():
            second = (again.verdicts or {}).get(metric)
            if second is not None:
                repeats.append((first, second))

    swaps: List[Tuple[Any, Any]] = []
    if budget >= 3 and pair is not None and against is not None:
        left, right = pair
        if left != right:
            flipped = graders.read(bench, right, left, workdir,
                                   established=established, autonomy=autonomy)
            for metric, first in (against.verdicts or {}).items():
                second = (flipped.verdicts or {}).get(metric)
                if second is not None:
                    swaps.append((first, second))
    return auditor.audit(identical=identical, swaps=swaps, repeats=repeats)
