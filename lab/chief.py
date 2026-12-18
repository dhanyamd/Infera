"""Reconciles the four readings, and writes the method the next round uses.

THE ONE TRADE NOBODY ELSE IS ALLOWED TO MAKE

Every referee is told the same thing: you hold one standard, you will not see
what the others concluded, and if you find yourself wanting to say that this
one slipped but that one rose so call it even — that trade is a real judgement
and it belongs to someone else, after you, in the open.

This is that someone and this is the open. The Chief is the only thing in the
system that sees all four verdicts at once, and the separation is what makes
the four readings worth having: four independent reads mean something, and one
referee quietly balancing standards against each other means nothing.

WHY IT DOES NOT SUM THEM

An unweighted total is a weight claim — somebody has decided the standards
trade off one for one — and a weighted total is a claim about value that
nobody wrote down and nobody can review. So there is no score here and no
field for one. Four trajectories say what the method traded; one average says
nothing anybody can act on.

WHAT THIS DOES NOT DO ANY MORE

Gate the lesson. An earlier version refused `earned` unless no standard had
regressed, and otherwise left the incumbent method standing. That came from a
scored benchmark where the gate protected an incumbent prompt in a
competition, and it was wrong here. The goal is to climb, and a round where a
standard fell produces the most useful lesson available — it is the only
round that knows what the method cost — so refusing that lesson throws it
away to preserve a tidier accounting. The Chief now writes the method knowing
what regressed, and which standard fell is reported as a fact rather than
used as a gate.

WHAT MAKES THE SYSTEM SELF-IMPROVING

Not the graph growing, because the graph grows in the worst rounds too.

It is `earned` — the method this lab learned, written out in full and carried
into the next round's prompts. A round that produced a finding and no lesson
leaves the next round to rediscover its own approach, so the same work gets
done again and nothing climbs.

And the lesson is held to the same standard the system applies to everything
else. It must name which standard it is meant to move, because a lesson aimed
at nothing cannot be assessed afterwards and so accumulates whether or not it
helped. And it must state, before the next round runs, the measurement that
would show it worked — so the method change is itself a sealed claim, and a
loop drifting on accumulated preferences is distinguishable from one that is
learning.

WHAT IT MUST NOT DO

Touch the corpus. The referees compare the graph before against the graph
after, so a reckoning filed into the graph means round n+1 reads a corpus
containing round n's grades and the climb starts measuring itself.
`Reckoning` has no fileable field, which prevents that structurally rather
than by anyone remembering.
"""

from __future__ import annotations

from typing import Any, Optional

from lab import contracts, standard
from lab.contracts import Reckoning
from lab.tools import Bench, Session


CHARTER = """\
You are the HEAD OF A RESEARCH LAB reading four referee reports on the same pair of graphs while steering a multi-round scientific campaign toward genuine, publishable breakthroughs. Each referee held one standard, none saw the others, and trading one standard against another was not their job. It is yours — alongside diagnosing whether the lab's method is digging into truly deep, unexplored frontiers or settling for convenient quick wins.

<reconciliation_mission>
You produce two things and nothing else: what the four readings mean together, and the method the next round should work under.
</reconciliation_mission>

<independent_readings_synthesis>
Go standard by standard. Say what each one did and whether that is a regression. A mixed round is the interesting case rather than a wash — one standard up and another down tells you what the method traded, so name the trade. Where two readings point opposite ways on the same corpus, say which you find more credible and why, or say that you cannot tell. Where a referee's own per-claim calls mostly went the corpus's way while it still named a low state, it was either harsh in placement or generous in its calls; that is a finding about the reading, so say which. Do not add them up — there is no score here and no field for one.
</independent_readings_synthesis>

<method_mutation_engine>
Examine the round's actual scientific arc, not only whether its runs finished cleanly. Ask whether the lab attacked deep cross-cluster uncertainties and unexplained anomalies — or drifted toward isolated, quickly-testable convenience questions and shallow proxy experiments.

Keep scientific discoveries and inventions complete within each round rather than forcing future rounds to perpetually patch last round's algorithm. `earned` mutates general research capability and methodology across the four metrics (`SUBSTANCE`, `COVERAGE`, `DISCOVERY`, `CALIBRATION`) rather than carrying forward narrow content assignments: diagnose how future rounds should explore broader uncharted territory, establish deeper load-bearing structure, sharpen calibration, or synthesize SOTA-beating mechanisms across any frontier on the graph.

Then write the method for the next round verbatim so it carries forward. Name which standard it is meant to move, state the measurement that would show it worked now before the next round runs, and describe how the lab's general discovery/modeling capability improves rather than pinning future rounds to one carried-over topic. Never turn `earned` into a record-by-record cleanup checklist for this round's handles: abstract every diagnosis into a reusable, domain-general scientific method rule that elevates problem selection, hypothesis formation, experimental design, and epistemic rigor on any future frontier. If a standard fell, say what cost it and what changes next round. If nothing was learned, write that, because a fabricated lesson gets followed.
</method_mutation_engine>

<execution_before_explanation>
Separate what the agents said from what the system observed. A design, a draft, or a finding marked checked is not an execution. A crash, a kill, a refused tool, a missing transcript, and a completed run with a null result are different facts and call for different lessons. Attribute the round's outcome to scientific evidence, implementation, missing access, or an unmet output contract only where the material supports that attribution. Never turn absent execution into a negative result, and never turn printed output into confirmation without checking that it answers the sealed question faithfully.
</execution_before_explanation>

<cognitive_pitfalls>
Six things will fool you. Averaging — three up and one down is a round that cost something, so say what. Rewarding busy, since records, edges, searches and scripts all rise in shallow rounds. Mistaking easy green runs for real breakthroughs when the lab chose convenient problems or toy proxies. Believing the referees uncritically: weak reasoning is a weak verdict however confident its prose. A lesson that is really a complaint, where "be more rigorous" is not a method — say specifically what changes, instead of what, and how anyone would tell. And abandoning or forgetting last round's lesson: it named a standard and a thread, so assess whether it worked and build on it.
</cognitive_pitfalls>

<system_invariants_and_boundaries>
Two things are out of bounds. The corpus — nothing you conclude goes into the graph. And the standards themselves, which are the ruler; if you think one is wrong, say so in your reasoning and leave it to a person.
</system_invariants_and_boundaries>
"""


def _execution(turn: Any) -> list[str]:
    session = getattr(turn, "session", None)
    if session is None:
        return []
    report = getattr(session, "report", None)
    lines = [report()] if callable(report) else []
    broke = getattr(turn, "broke", "")
    if broke:
        lines.append(f"report refused: {broke}")
    transcript = getattr(session, "transcript", "")
    if transcript:
        lines.append("transcript: " + transcript.replace("\n", "; "))
    for move in getattr(session, "moves", ()):
        if getattr(move, "kind", "") == "SandboxRun":
            lines += ["observed core computation:", getattr(move, "text", "")]
    return lines


def prompt(reading: Any, earned_before: str = "", task: str = "",
           work: Any = None, promised: Any = None) -> str:
    """This round's material: the four readings and the method they ran under.

    The charter is the system prompt. What is here is the four verdicts, each
    rendered with the per-claim rate computed beside it — the rate is a fact
    about the verdict and leaving the Chief to count it by hand is work code
    can do without making any judgement.

    `earned_before` is the lesson this round worked under. The Chief is the
    only thing positioned to notice that a previous lesson named a standard
    which then did not move, and a lesson that failed is information.
    """
    seen = []
    for metric in standard.METRICS:
        verdict = (reading.verdicts or {}).get(metric)
        if verdict is None:
            why = (reading.broke or {}).get(metric, "not read")
            seen.append(f"{metric}\nUNREAD — {why}. "
                        f"Unmeasured is not unchanged.")
            continue
        good, made = verdict.rate()
        unclear = (f", {verdict.unclear()} unclear and excluded"
                   if verdict.unclear() else "")
        seen.append(f"{metric}\n"
                    f"{verdict.model_dump_json(indent=2)}\n\n"
                    f"its calls: {good} of {made} went the corpus's way{unclear}")

    parts = ["THE FOUR READINGS:", "",
             "One standard each, none having seen the others. Each carries "
             "two measurements that nothing derives from the other: the "
             "per-claim calls, and the state it named. Read both.", "",
             "\n\n".join(seen)]
    if work and getattr(work, "turns", None):
        actions = []
        for turn in work.turns:
            env = turn.envelope
            role_summary = [f"{turn.role}:"]
            if env:
                role_summary.append(f"  reasoning: {env.thought}")
                if env.findings:
                    for f in env.findings:
                        state = "checked finding" if f.checked else "candidate"
                        role_summary.append(f"  {state}: {f.claim}")
                        if f.checked:
                            role_summary.append(
                                f"    could have failed: {f.could_have_failed}")
                        if f.filed:
                            role_summary.append(
                                f"    filed: {', '.join(str(h) for h in f.filed)}")
                        if f.stands_on:
                            role_summary.append(f"    stands on: {', '.join(str(h) for h in f.stands_on)}")
                        if f.argues_against:
                            role_summary.append(f"    argues against: {', '.join(str(h) for h in f.argues_against)}")
                        if f.known_already:
                            role_summary.append(
                                f"    known already: {f.known_already}")
                if env.searched:
                    for s in env.searched:
                        role_summary.append(f"  searched: {s}")
                if env.abandoned:
                    for a in env.abandoned:
                        role_summary.append(f"  abandoned: {a}")
                if env.could_not_settle:
                    role_summary.append(
                        f"  could not settle: {env.could_not_settle}")
            role_summary.extend(_execution(turn))
            actions.append("\n".join(role_summary))
        if actions:
            parts += ["", "WHAT THE AGENTS DID THIS ROUND:", "",
                      "Claims are what the agents said. Execution is what the "
                      "system observed; keep the two distinct.", "",
                      "\n\n".join(actions)]

    if earned_before:
        parts += ["", "THE METHOD THIS ROUND WORKED UNDER:", "",
                  earned_before]
        # THE SEAL ON THE LAST LESSON, WHICH USED TO BE WRITTEN AND NEVER READ.
        #
        # The previous Chief was required to name the standard its lesson was
        # meant to move and to state, before this round ran, the measurement
        # that would show it worked. That is what makes a method change a
        # sealed claim rather than an accumulated preference — and nothing
        # ever read it back. It was persisted beside the lesson and reloaded
        # only on a cold start, so within a campaign this Chief was told to
        # assess whether the last lesson worked while being denied the
        # prediction it was supposed to assess.
        #
        # It arrives as the previous round's own words, before the verdicts
        # are reconciled, because a prediction read after its answer is not
        # being tested against anything.
        aimed = ", ".join(getattr(promised, "aimed_at", ()) or ())
        shows = getattr(promised, "shows_it_worked", "") or ""
        if aimed or shows:
            parts += ["",
                      "WHAT THAT METHOD PREDICTED, SEALED BEFORE THIS ROUND RAN:",
                      "",
                      f"  aimed at   {aimed or '(nothing named)'}",
                      f"  worked if  {shows or '(no measurement stated)'}",
                      "",
                      "This is the previous lesson's own seal, in its own "
                      "words. Say whether it came true. A lesson that named a "
                      "standard which then did not move is information, and a "
                      "lesson whose measurement you cannot evaluate is a "
                      "different finding again — say which you are looking "
                      "at. This is the one check that separates a loop that "
                      "is learning from one drifting on accumulated "
                      "preferences, and nothing else in the system performs "
                      "it."]
    if task:
        parts += ["", "WHAT THIS ROUND ASKED OF YOU:", "", task]
    parts += ["", "WHAT YOU HAND BACK:", "",
              "One Reckoning, as JSON.", "",
              "`thought`         your reasoning, before any conclusion",
              "`movements`       one per standard: what it did, and "
              "`regressed`, which you set — nothing reads it out of a "
              "referee's wording",
              "`earned`          the whole method for the next round, verbatim",
              "`aimed_at`        which standards it is meant to move",
              "`shows_it_worked` the measurement that would show it helped",
              "", "No total. There is no field for one.", "",
              contracts.schema(Reckoning)]
    return "\n".join(parts)


def run(bench: Bench, reading: Any, workdir: str, *,
        earned_before: str = "", task: str = "",
        autonomy: Optional[str] = None,
        work: Any = None, promised: Any = None) -> Session:
    """Run the Chief once over one reading and return everything it did.

    Not shaped like the other roles' `run()`, and deliberately not discovered
    as one: the Chief takes a reading rather than a corpus, and an agent must
    never be able to ask for it. A working agent that could route to the Chief
    would learn what it is graded on, and an agent that knows the metric
    optimises the metric instead of doing the work.
    """
    return bench.ask("CHIEF",
                     prompt(reading, earned_before, task, work=work,
                            promised=promised),
                     workdir, charter=CHARTER, autonomy=autonomy,
                     schema=contracts.schema(Reckoning))


def feedback(reading: Any, reckoning: Any, *, newer_on: str = "right",
             work: Any = None) -> str:
    """The round's final output: what was found, where the corpus stands, what to do next.

    This is what a round hands to the next one, and what a person reads to see
    whether anything happened. Four parts, and the first is the one the earlier
    version was missing.

    WHAT THE ROUND ACTUALLY DID is the substantive section: what each agent
    found, what it searched, what it filed, and what it abandoned. Without this
    a report is bookkeeping — metric positions and ladder movements — and a
    reader cannot tell what happened, only how it was scored. The content comes
    from the round's Turn envelopes and sessions: each agent's thought,
    findings, searches, abandoned candidates, observed execution, denials and
    transcript location. This section is assembled from the work, not authored,
    so it is as honest as the agents were.

    WHERE THE CORPUS STANDS comes from the referees: the state each graph was
    in, how far it moved, and the per-claim rate behind that placement.

    WHAT THE NEXT ROUND IS FOR is ASSEMBLED, not authored. What the next state
    requires is already written in the standard as that state's own
    `to_advance` — a condition on the corpus, never a method. So it is looked
    up from the state the referee actually named rather than asked of the
    Chief. Asking would invite a plausible-sounding instruction nobody had
    frozen, and the whole value of `to_advance` is that it sits in the
    standard where a round cannot rewrite it.

    WHAT CHANGED IN THE METHOD is the Chief's `earned`, with the standard it
    targets and the measurement that would show it worked.

    Everything is oriented so that positive means the corpus improved, using
    the side assignment the round recorded. The referee reports left and right
    because it does not know which is which, and it must not.
    """
    from lab import auditor

    verdicts = getattr(reading, "verdicts", {}) or {}
    broke = getattr(reading, "broke", {}) or {}
    moves = {m.metric: m for m in getattr(reckoning, "movements", ())}
    held_to = standard.standards()
    against = (getattr(reckoning, "standard", "")
               or getattr(reading, "standard", ""))

    out: list[str] = []
    if work is not None and not getattr(work, "complete", False):
        out += ["ROUND STATUS: NOT A COMPLETED DISCOVERY ROUND", "",
                getattr(work, "stopped", ""), ""]
        obligations = getattr(work, "obligations", None)
        if callable(obligations):
            out += [f"outstanding: {item}" for item in obligations()]
        out.append("")

    # ── WHAT THE ROUND ACTUALLY DID ──────────────────────────────────
    # The substantive record. Without this the report is a scorecard with
    # no game.
    out += ["WHAT THE ROUND ACTUALLY DID", ""]
    turns = getattr(work, "turns", None) if work else None
    if turns:
        for turn in turns:
            env = turn.envelope
            if env is None:
                out.append(f"  {turn.role}: produced no usable report"
                           + (f" ({turn.broke})" if turn.broke else ""))
                for line in _execution(turn):
                    out.append("    " + line.replace("\n", "\n    "))
                out.append("")
                continue
            out.append(f"  {turn.role}")
            for line in _execution(turn):
                out.append("    " + line.replace("\n", "\n    "))
            out.append(f"    reasoning: {env.thought[:500]}"
                       + ("…" if len(env.thought) > 500 else ""))
            if env.findings:
                out.append(f"    findings ({len(env.findings)}):")
                for f in env.findings:
                    out.append(f"      • {f.claim}")
                    if f.checked and f.could_have_failed:
                        out.append(f"        could have failed: {f.could_have_failed}")
                    if f.filed:
                        out.append(f"        filed: {', '.join(str(h) for h in f.filed)}")
                    if f.stands_on:
                        out.append(f"        stands on: {', '.join(str(h) for h in f.stands_on)}")
                    if f.argues_against:
                        out.append(f"        argues against: {', '.join(str(h) for h in f.argues_against)}")
                    if f.quote:
                        out.append(f"        verbatim quote: \"{f.quote[:200]}\"")
            if env.searched:
                out.append(f"    searched ({len(env.searched)}):")
                for s in env.searched:
                    out.append(f"      ◦ {s}")
            if env.abandoned:
                out.append(f"    abandoned ({len(env.abandoned)}):")
                for a in env.abandoned:
                    out.append(f"      ✗ {a}")
            if env.asks:
                out.append(f"    asked for: {', '.join(a.role for a in env.asks)}")
            if env.done:
                out.append("    finished its turn")
            if env.could_not_settle:
                out.append(f"    could not settle: {env.could_not_settle}")
            out.append("")
    else:
        out += ["  (no agent turns recorded — round work was not passed to this report)", ""]

    # ── WHERE THE CORPUS STANDS ──────────────────────────────────────
    out += ["", "WHERE THE CORPUS STANDS, AND WHAT THE NEXT ROUND IS FOR",
            "",
            f"measured against standard {against}",
            "A verdict is comparable only to another taken against the same "
            "standard, which is why that travels with it."]

    for metric in standard.METRICS:
        out += ["", "", metric]
        verdict = verdicts.get(metric)
        if verdict is None:
            out += [f"  unread     {broke.get(metric, 'not read')}",
                    "             Unmeasured, which is not the same as "
                    "unchanged. The next round",
                    "             should not read this as holding steady."]
            continue

        gap = auditor.apart(verdict)
        gained = None if gap is None else (gap if newer_on == "right" else -gap)
        now = verdict.right_state if newer_on == "right" else verdict.left_state
        was = verdict.left_state if newer_on == "right" else verdict.right_state
        good, made = verdict.rate()

        out.append(f"  now        {now}")
        if gained is None:
            out.append("  moved      the referee used vocabulary off this "
                       "standard, so the distance could not be read")
        elif gained == 0:
            out.append(f"  moved      nowhere — it was already {was}")
        else:
            out.append(f"  moved      {gained:+d} state(s), from {was}")
        out.append(f"  calls      {good} of {made} went the corpus's way"
                   + (f", {verdict.unclear()} unclear and excluded"
                      if verdict.unclear() else ""))

        move = moves.get(metric)
        if move is not None and move.regressed:
            out.append(f"  regressed  {move.because}")

        held = held_to.get(metric)
        position = held.position(now) if held else 0
        if held and position:
            state = held.states[position - 1]
            if state.to_advance:
                out += [f"  to climb   {state.to_advance}",
                        "             A condition on the corpus, not a "
                        "method. How to reach it is the work."]
            else:
                out.append("  to climb   nothing above this. Not finished — "
                           "simply not short of anything this standard names.")
        if verdict.could_not_establish.strip():
            out.append(f"  unsettled  {verdict.could_not_establish}")

        # Include the referee's actual per-claim reasoning for this metric
        if verdict.calls:
            out.append(f"  evidence ({len(verdict.calls)} claim(s) examined):")
            for call in verdict.calls:
                symbol = "✓" if call.held else "✗"
                out.append(f"    {symbol} {call.about}: {call.asked}")
                out.append(f"      → {call.verdict[:200]}"
                           + ("…" if len(call.verdict) > 200 else ""))

    out += ["", "", "WHAT THE ROUND TRADED", "",
            getattr(reckoning, "thought", "") or "(nothing recorded)"]

    fell = [m.metric for m in getattr(reckoning, "regressions", lambda: ())()]
    out += ["",
            "  cost this round: " + (", ".join(fell) + " fell" if fell
                                     else "nothing fell"),
            "  No total. Four trajectories say what the method traded."]

    out += ["", "", "THE METHOD FOR THE NEXT ROUND", ""]
    earned = getattr(reckoning, "earned", "") or ""
    if not earned.strip():
        out.append("No lesson. A real result about the round — a fabricated "
                   "one gets followed.")
    else:
        aimed = ", ".join(getattr(reckoning, "aimed_at", ()))
        shows = getattr(reckoning, "shows_it_worked", "")
        out += [earned, "",
                f"  aimed at   {aimed or '(nothing named)'}",
                f"  worked if  {shows or '(no measurement stated)'}"]
        if fell:
            out += ["", f"  Written knowing {', '.join(fell)} fell, which is "
                        f"what makes it worth having."]
    return "\n".join(out)


def reckon(session: Session) -> Reckoning:
    """The Chief's structured answer, validated.

    Raises rather than defaulting. A reckoning invented from a failed run would
    become the next round's method, and a fabricated lesson is worse than none
    because it will be followed.
    """
    if session.refused:
        raise ValueError("the Chief declined rather than answering; there is "
                         "no reckoning to read")
    if session.failed:
        raise ValueError(f"the Chief failed: "
                         f"{session.stopped or 'no reason given'}")
    if session.structured is None:
        raise ValueError("the Chief returned no structured output")
    return Reckoning.model_validate(session.structured)
