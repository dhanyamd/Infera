"""The campaign, pinned.

Driven with scripted envelopes and verdicts rather than live agents,
because what is being checked is the three decisions that make a SERIES
of rounds mean something: what gets rolled back when a round fails, how
the sides are assigned, and how a verdict about `left` and `right` is
turned back into a statement about better and worse.

None of those involve a model, and all of them are the kind of thing
that is silently wrong for a long time.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import pytest

from lab import campaign, chief, graders, round as one_round, standard
from lab.contracts import Finding, Movement, Reckoning, Report, Verdict
from lab.tools import Move, Session


RUNGS = {m: standard.standards()[m].names() for m in standard.METRICS}


def verdict(metric: str, left: int, right: int) -> Verdict:
    return Verdict(metric=metric, standard=standard.fingerprint(),
                   thought="read both",
                   left_state=RUNGS[metric][left],
                   right_state=RUNGS[metric][right])


class _Graph:
    """A corpus that renders to a marker, so prompts can be checked."""

    def __init__(self, body: str) -> None:
        self.body = body
        self.records: tuple = ()

    def render(self, *a: Any, **kw: Any) -> str:
        return self.body

    def record(self, rid: object) -> None:
        return None


class _Session:
    def __init__(self, structured: Optional[dict]) -> None:
        self.structured = structured
        self.refused = False
        self.failed = False
        self.stopped = ""
        self.cost_usd = 0.5

    def envelope(self) -> Report:
        assert self.structured is not None
        return Report.model_validate(self.structured)


@pytest.fixture
def wired(monkeypatch: pytest.MonkeyPatch):
    """Scripts the whole chain: work, readings, and the reckoning.

    Everything below the campaign is replaced, because the campaign's job
    is sequencing and orientation — not any one round's content.
    """
    def make(*, gaps: Dict[str, int], regressed: Tuple[str, ...] = (),
             lesson: str = "search the claim, not its words",
             snapshots: Optional[List[str]] = None,
             complete: bool = True):
        seen: Dict[str, Any] = {"readings": [], "earned_seen": [],
                                "earned_to_round": [], "snapshots": 0}

        done = Report(role="SCIENTIST", thought="t", done=True)

        def work(bench, k, wd, **kw):
            seen["earned_to_round"].append(kw.get("earned", ""))
            return one_round.Round(
                number=kw.get("number", 0), before=k, stopped="done",
                complete=complete,
                turns=(one_round.Turn(role="SCIENTIST", session=_Session(None),
                                      envelope=done),))
        monkeypatch.setattr(one_round, "work", work)

        def read(bench, left, right, wd, **kw):
            seen["readings"].append((left, right))
            seen["earned_seen"].append(kw.get("earned", ""))
            out = graders.Reading(standard=standard.fingerprint())
            for metric, gap in gaps.items():
                out.verdicts[metric] = verdict(metric, 0, gap)
            return out
        monkeypatch.setattr(graders, "read", read)
        monkeypatch.setattr(graders, "facts", lambda *a, **kw: ())

        monkeypatch.setattr(chief, "run", lambda *a, **kw: _Session({}))
        monkeypatch.setattr(chief, "reckon", lambda s: Reckoning(
            standard=standard.fingerprint(), thought="reconciled",
            movements=tuple(
                Movement(metric=m, moved="moved", regressed=m in regressed,
                         because="it fell" if m in regressed else "")
                for m in standard.METRICS),
            earned=lesson, aimed_at=["DISCOVERY"],
            shows_it_worked="unchecked candidates fall"))

        bodies = snapshots or ["GRAPH-BEFORE", "GRAPH-AFTER"]

        def snapshot() -> _Graph:
            body = bodies[min(seen["snapshots"], len(bodies) - 1)]
            seen["snapshots"] += 1
            return _Graph(body)

        return snapshot, seen
    return make


class _B:
    cli = "fake"


# ═════════════════ THE LESSON ALWAYS CARRIES FORWARD


def test_the_lesson_carries_forward_even_when_a_standard_fell(wired) -> None:
    """The gate is gone, and this is why.

    An earlier version advanced `earned` only if nothing regressed. That
    came from a scored benchmark where the gate protected an incumbent
    prompt in a competition, and it is wrong when the goal is to climb:
    a round where a standard fell produces the MOST useful lesson
    available, because it is the only round that knows what the method
    cost. Refusing it preserves tidier accounting and throws away the
    lesson.
    """
    snapshot, _ = wired(gaps={"DISCOVERY": 2}, regressed=("COVERAGE",),
                        lesson="stop adding records without sources")
    out = campaign.run(_B(), snapshot=snapshot, workdir="/tmp", rounds=1)
    assert out.earned == "stop adding records without sources", (
        "the lesson from a round that cost a standard must still carry")
    assert out.passes[0].fell == ("COVERAGE",), (
        "which standard fell is reported as a fact")


def test_what_fell_is_reported_and_never_gated_on(wired) -> None:
    """A fact about what the method cost, which is what makes the
    round's lesson worth having. Nothing branches on it."""
    import inspect
    fields = set(campaign.Pass.model_fields)
    for gate in ("admitted", "refused", "refused_because", "rejected",
                 "accepted"):
        assert gate not in fields, f"the gate is back as {gate!r}"

    src = inspect.getsource(campaign)
    assert "holds()" not in src, (
        "the campaign is branching on domination again; `holds()` is a "
        "fact the Chief reports, not a gate the loop applies")

    snapshot, _ = wired(gaps={"SUBSTANCE": 1}, regressed=())
    clean = campaign.run(_B(), snapshot=snapshot, workdir="/tmp", rounds=1)
    assert clean.passes[0].fell == ()
    assert "cost nothing" in clean.report()

    snapshot, _ = wired(gaps={"SUBSTANCE": 1}, regressed=("DISCOVERY",))
    costly = campaign.run(_B(), snapshot=snapshot, workdir="/tmp", rounds=1)
    assert "cost DISCOVERY" in costly.report()


def test_a_refused_round_keeps_its_work(wired) -> None:
    """The agents filed records, ran code and quoted sources. None of
    that becomes wrong because a standard fell."""
    snapshot, _ = wired(gaps={"DISCOVERY": 1}, regressed=("SUBSTANCE",))
    out = campaign.run(_B(), snapshot=snapshot, workdir="/tmp", rounds=1)
    assert out.passes[0].work is not None and out.passes[0].work.turns


def test_an_unreconciled_round_leaves_the_previous_method_standing(
        wired, monkeypatch) -> None:
    """Not because a new method was refused — because there is no new
    one. The distinction matters: one is a judgement, the other is a
    missing input.

    And the round SURVIVES it. This test used to require the opposite: it
    asserted that a Chief which returned nothing usable raised out through
    `campaign.run`, which meant every agent turn and all four referee
    readings — already run, already billed — were discarded at the last step
    of the round. The assertion contradicted this test's own docstring, which
    says the previous method stands; a method cannot stand in a campaign that
    no longer exists.

    The Chief's own refusal to invent a reckoning is right and unchanged: a
    fabricated lesson becomes the next round's method and gets followed. What
    is fixed is who pays for it. The work survives, the readings survive, the
    incumbent method stands, and the reason is recorded where a reader can
    see that this round was unreconciled rather than uneventful.
    """
    snapshot, _ = wired(gaps={"DISCOVERY": 1})
    monkeypatch.setattr(chief, "reckon",
                        lambda s: (_ for _ in ()).throw(
                            ValueError("no structured output")))
    out = campaign.run(_B(), snapshot=snapshot, workdir="/tmp", rounds=1,
                       earned="the standing method")

    assert out.earned == "the standing method", (
        "a round that could not be reconciled must leave the incumbent "
        "method in force, since there is no new one to replace it")
    assert len(out.passes) == 1, (
        "the round's work and readings were paid for and must not be "
        "thrown away because its last step failed")
    done = out.passes[0]
    assert done.reckoning is None
    assert "no structured output" in done.unreconciled, (
        "a round with no reckoning because the Chief failed and one with no "
        "reckoning because nothing was learned are different rounds, and "
        "only one of them is worth re-reconciling")
    assert done.reading is not None, (
        "the four readings are the expensive part and survive regardless")


# ═════════════════════ SIDES: RANDOM, BUT RECORDED


def test_an_incomplete_round_is_not_graded_or_used_to_mutate_the_method(
        wired, tmp_path) -> None:
    snapshot, seen = wired(gaps={"DISCOVERY": 1}, complete=False)
    out = campaign.run(_B(), snapshot=snapshot, workdir=str(tmp_path),
                       rounds=3, earned="the standing method")

    assert len(out.passes) == 1
    assert out.passes[0].reading is None
    assert out.passes[0].reckoning is None
    assert "discovery-closure contract" in out.passes[0].unreconciled
    assert out.earned == "the standing method"
    assert seen["readings"] == []
    assert not (tmp_path / "MUTATED_SKILL.md").exists()
    assert "NOT A COMPLETED DISCOVERY ROUND" in (
        tmp_path / "FEEDBACK_REPORT.md").read_text()


# ═════════════════════ SIDES: RANDOM, BUT RECORDED


def test_the_sides_are_drawn_per_round_and_reproducible(wired) -> None:
    """If the newer graph were always on the right a referee would learn
    that across a campaign, and the whole unlabelled-pair discipline
    would be theatre. Drawn from a seeded generator: random to the
    referee, reproducible to us."""
    snapshot, _ = wired(gaps={"DISCOVERY": 1})
    first = campaign.run(_B(), snapshot=snapshot, workdir="/tmp",
                         rounds=6, seed=11)
    snapshot, _ = wired(gaps={"DISCOVERY": 1})
    again = campaign.run(_B(), snapshot=snapshot, workdir="/tmp",
                         rounds=6, seed=11)
    assert [p.newer_on for p in first.passes] == \
        [p.newer_on for p in again.passes], "the same seed must replay"

    snapshot, _ = wired(gaps={"DISCOVERY": 1})
    other = campaign.run(_B(), snapshot=snapshot, workdir="/tmp",
                         rounds=6, seed=4)
    assert len({p.newer_on for p in first.passes}) == 2, (
        "across six rounds both assignments must occur, or the draw is "
        "not doing anything")
    assert [p.newer_on for p in other.passes] != \
        [p.newer_on for p in first.passes], "a different seed must differ"


def test_the_referee_is_handed_the_sides_the_round_recorded(wired) -> None:
    """The assignment has to be the one actually used, or every verdict
    in the history is being re-read in the wrong orientation."""
    snapshot, seen = wired(gaps={"DISCOVERY": 1},
                           snapshots=["OLD", "NEW"])
    out = campaign.run(_B(), snapshot=snapshot, workdir="/tmp",
                       rounds=1, seed=3)
    left, right = seen["readings"][0]
    if out.passes[0].newer_on == "right":
        assert (left, right) == ("OLD", "NEW")
    else:
        assert (left, right) == ("NEW", "OLD")


def test_a_verdict_is_oriented_back_into_better_and_worse(wired) -> None:
    """The referee reports left and right because it does not know which
    is which, and it must not. So the un-flipping happens on this side,
    from the assignment the round recorded — and positive always means
    the corpus improved."""
    snapshot, _ = wired(gaps={"DISCOVERY": 3})
    out = campaign.run(_B(), snapshot=snapshot, workdir="/tmp",
                       rounds=1, seed=0)
    p = out.passes[0]
    gained = p.climbed()["DISCOVERY"]
    assert gained == (3 if p.newer_on == "right" else -3), (
        "a +3 reading means the corpus improved only if the newer graph was "
        "on the right; on the left the same reading means it fell")


def test_an_unread_standard_reports_as_unknown_not_as_flat(wired) -> None:
    """A missing reading is a gap in what is known. Reporting it as zero
    would make an unread standard indistinguishable from one that did not
    move, which is the difference between ignorance and a measurement."""
    snapshot, _ = wired(gaps={"DISCOVERY": 1})
    out = campaign.run(_B(), snapshot=snapshot, workdir="/tmp", rounds=1)
    gained = out.passes[0].climbed()
    assert gained["DISCOVERY"] == 1 or gained["DISCOVERY"] == -1
    for metric in standard.METRICS:
        if metric != "DISCOVERY":
            assert gained[metric] is None
    assert "—" in out.report(), "an unread standard must render as unmeasured"


# ═══════════════════════ WHAT IT REPORTS


def test_the_campaign_reports_no_total(wired) -> None:
    """Four trajectories say what the method traded. One average says
    nothing anybody can act on, and an unweighted one is a weight claim
    nobody wrote down."""
    fields = set(campaign.Campaign.model_fields) | set(campaign.Pass.model_fields)
    for total in ("score", "total", "sum", "average", "mean", "overall",
                  "points", "rank"):
        assert total not in fields, f"the campaign carries {total!r}"

    snapshot, _ = wired(gaps={"DISCOVERY": 1, "SUBSTANCE": 2})
    out = campaign.run(_B(), snapshot=snapshot, workdir="/tmp", rounds=2)
    text = out.report()
    assert "No total is reported" in text
    for metric in standard.METRICS:
        assert metric in text, f"{metric} has no row in the report"


def test_the_chief_sees_claims_and_observed_execution_separately() -> None:
    session = Session(
        role="CODER", cli="fake", transcript="ran the sealed computation",
        denied=("Bash",), moves=(Move(
            kind="SandboxRun", text="isolation NONE\neffect=0.00\ncontrol=1.00"),))
    envelope = Report(
        role="CODER", thought="the computation distinguishes the arms",
        findings=(
            Finding(claim="the effect is zero", checked=True,
                    could_have_failed="a nonzero effect outside the noise band"),
            Finding(claim="the mechanism is X", checked=False),
        ), done=True)
    turn = one_round.Turn(role="CODER", session=session, envelope=envelope)
    failed = one_round.Turn(
        role="SCIENTIST", broke="no structured output",
        session=Session(role="SCIENTIST", cli="fake", failed=True,
                        stopped="max_turns", transcript="partial reasoning"))
    reading = graders.Reading(standard=standard.fingerprint())
    text = chief.prompt(
        reading, work=one_round.Round(turns=(turn, failed)))

    assert "checked finding: the effect is zero" in text
    assert "candidate: the mechanism is X" in text
    assert "could have failed: a nonzero effect" in text
    assert "observed core computation:" in text
    assert "isolation NONE" in text and "control=1.00" in text
    assert "REFUSED 1 tool request(s): Bash" in text
    assert "transcript: ran the sealed computation" in text
    assert "report refused: no structured output" in text
    assert "FAILED (stop_reason max_turns)" in text


def test_feedback_keeps_execution_when_a_turn_has_no_envelope() -> None:
    turn = one_round.Turn(
        role="CODER", broke="report contract refused",
        session=Session(
            role="CODER", cli="fake", denied=("Bash",),
            transcript="the sandbox was denied",
            moves=(Move(kind="SandboxRun", text="VOID: execution never ran"),)))
    reading = graders.Reading(standard=standard.fingerprint())
    reckoning = Reckoning(
        standard=standard.fingerprint(), thought="execution never happened")
    text = chief.feedback(
        reading, reckoning, work=one_round.Round(turns=(turn,)))

    assert "produced no usable report" in text
    assert "VOID: execution never ran" in text
    assert "REFUSED 1 tool request(s): Bash" in text
    assert "transcript: the sandbox was denied" in text


def test_the_trajectory_is_per_standard_and_per_round(wired) -> None:
    snapshot, _ = wired(gaps={"DISCOVERY": 2})
    out = campaign.run(_B(), snapshot=snapshot, workdir="/tmp", rounds=3)
    moves = out.trajectory()
    assert set(moves) == set(standard.METRICS)
    assert all(len(v) == 3 for v in moves.values()), (
        "every standard needs an entry per round, even an unmeasured one")


def test_the_corpus_is_re_read_after_the_work(wired) -> None:
    """A climb measured against a stale read measures nothing, which is
    why `snapshot` is a callable and not a value."""
    snapshot, seen = wired(gaps={"DISCOVERY": 1}, snapshots=["A", "B"])
    campaign.run(_B(), snapshot=snapshot, workdir="/tmp", rounds=1)
    assert seen["snapshots"] == 2, (
        "the corpus must be read before the work and again after it")


def test_the_standing_method_reaches_the_round(wired) -> None:
    """A lesson that does not reach the agents is a lesson nobody is
    working under."""
    snapshot, seen = wired(gaps={"DISCOVERY": 1})
    campaign.run(_B(), snapshot=snapshot, workdir="/tmp", rounds=1,
                 earned="prefer the cheap check first")
    assert seen["earned_to_round"][0] == "prefer the cheap check first"


def test_the_standing_method_never_reaches_the_referees(wired) -> None:
    """The other half of the same rule, and it used to go the other way.

    A referee is not judged and has no method to work under, so the lesson
    buys it nothing — while costing the one thing `PROTOCOL` is built to
    protect. The Chief writes `earned` having seen all four verdicts, knowing
    which standard fell, under instructions to name the standard it means to
    move and the measurement that would show it worked. Handing that to the
    referee holding that standard is handing over the implied answer, and it
    is the first of the four things `PROTOCOL` says are deliberately kept
    from a referee: the researchers' own account of what they achieved.
    """
    snapshot, seen = wired(gaps={"DISCOVERY": 1})
    campaign.run(_B(), snapshot=snapshot, workdir="/tmp", rounds=2,
                 earned="prefer the cheap check first")
    assert seen["earned_seen"], "the referees were never read"
    assert not any(seen["earned_seen"]), (
        "a referee was handed the round's method; it cannot be allowed to "
        "learn what the round was trying to move")


# ═══════════════════════ RELIABILITY IS OPT-IN


def test_auditing_the_referees_costs_calls_and_is_not_assumed(wired) -> None:
    """It spends real model calls, so a caller decides rather than
    discovers. Zero by default."""
    snapshot, seen = wired(gaps={"DISCOVERY": 1})
    quiet = campaign.run(_B(), snapshot=snapshot, workdir="/tmp", rounds=1)
    assert quiet.passes[0].audit is None
    assert len(seen["readings"]) == 1, "no extra readings were taken"

    snapshot, seen = wired(gaps={"DISCOVERY": 1})
    audited = campaign.run(_B(), snapshot=snapshot, workdir="/tmp",
                           rounds=1, reliability=1)
    assert audited.passes[0].audit is not None
    assert len(seen["readings"]) == 2, (
        "the identical-pair check is one extra reading")


def test_the_identical_pair_check_shows_a_phantom_referee(wired) -> None:
    """The cheapest check in the system: a graph compared against itself
    has not moved, and a referee saying otherwise is measuring something
    other than the corpus."""
    snapshot, _ = wired(gaps={"DISCOVERY": 2})
    out = campaign.run(_B(), snapshot=snapshot, workdir="/tmp",
                       rounds=1, reliability=1)
    rel = out.passes[0].audit.by_metric["DISCOVERY"]
    assert rel.phantom_movement() == 1.0, (
        "the scripted referee reports two states between a graph and "
        "itself, which is exactly what this check exists to catch")
    assert "phantom" in out.report()


# ═══════════════════════ THE SEAL ON THE LESSON


def test_the_previous_lessons_seal_reaches_the_next_chief() -> None:
    """The Chief is told to assess whether the last lesson worked. It used
    to be denied the prediction it was meant to assess.

    `aimed_at` and `shows_it_worked` exist so a method change is a sealed
    claim rather than an accumulated preference — the one thing that
    separates a loop that is learning from one drifting. They were written,
    persisted beside the lesson, and then read back only on a cold start,
    so within a campaign nothing ever evaluated them.
    """
    f = standard.fingerprint()
    sealed = Reckoning(standard=f, thought="t", earned="seal the control first",
                       aimed_at=("DISCOVERY",),
                       shows_it_worked="unchecked candidates fall below a third")
    asked = chief.prompt(graders.Reading(standard=f),
                         earned_before="seal the control first",
                         promised=sealed)
    assert "DISCOVERY" in asked
    assert "unchecked candidates fall below a third" in asked, (
        "the measurement the last lesson promised must be in front of the "
        "Chief that is supposed to judge whether it came true")
    assert asked.index("THE METHOD THIS ROUND WORKED UNDER") < asked.index(
        "WHAT YOU HAND BACK"), "the seal belongs with the material, not the form"


def test_no_seal_is_invented_when_there_was_no_prediction() -> None:
    """A first round has no previous lesson, and a Chief shown an empty
    seal would be assessing a prediction nobody made."""
    f = standard.fingerprint()
    asked = chief.prompt(graders.Reading(standard=f), earned_before="x",
                         promised=None)
    assert "SEALED BEFORE THIS ROUND RAN" not in asked


def test_the_seal_in_force_survives_an_unreconciled_round() -> None:
    """A Chief cut off mid-JSON leaves a round with no reckoning while the
    previous method stays in force, so the seal that needs assessing is the
    last one actually WRITTEN rather than the last round attempted."""
    f = standard.fingerprint()
    sealed = Reckoning(standard=f, thought="t", earned="L1",
                       aimed_at=("SUBSTANCE",), shows_it_worked="M1")
    first = campaign.Pass(number=1)
    first.reckoning = sealed
    died = campaign.Pass(number=2)
    assert campaign._last_seal([first, died]) is sealed
    silent = campaign.Pass(number=3)
    silent.reckoning = Reckoning(standard=f, thought="t", earned="")
    assert campaign._last_seal([first, died, silent]) is sealed, (
        "a round that learned nothing does not replace the seal in force")
    assert campaign._last_seal([]) is None


def test_campaign_does_not_leak_sibling_skill(tmp_path, monkeypatch) -> None:
    prev = tmp_path / "workdir_round5_test"
    prev.mkdir()
    (prev / "MUTATED_SKILL.md").write_text(
        "# Round 5\n\n## Operational Protocol\n\nCarry 2x2 ablation forward.\n")
    fresh = tmp_path / "workdir_round6_test"
    fresh.mkdir()
    seen = {}

    def fake_work(bench, before, workdir, *, task="", earned="", **kw):
        seen["earned"] = earned
        return campaign.one_round.Round(number=1, complete=False, stopped="done")

    monkeypatch.setattr(campaign.one_round, "work", fake_work)
    campaign.run(campaign.Bench(cli="claude"), snapshot=lambda: None,
                 workdir=str(fresh), rounds=1)
    assert "Carry 2x2 ablation forward." not in seen["earned"]


def test_campaign_falls_back_to_agents_rules_when_no_mutated_skill(tmp_path, monkeypatch) -> None:
    fresh = tmp_path / "cold_workdir"
    fresh.mkdir()
    seen = {}

    def fake_work(bench, before, workdir, *, task="", earned="", **kw):
        seen["earned"] = earned
        return campaign.one_round.Round(number=1, complete=False, stopped="done")

    monkeypatch.setattr(campaign.one_round, "work", fake_work)
    campaign.run(campaign.Bench(cli="gemini"), snapshot=lambda: None,
                 workdir=str(fresh), rounds=1)
    assert "Multi-Channel External Discovery" in seen["earned"]


def test_completed_round_persists_only_feedback_report_and_reloads_method(
        wired, tmp_path, monkeypatch) -> None:
    lesson = "Pre-register matched controls before launching regime sweeps."
    snapshot, _ = wired(gaps={"DISCOVERY": 1}, lesson=lesson)
    out = campaign.run(_B(), snapshot=snapshot, workdir=str(tmp_path), rounds=1)

    report_path = tmp_path / "FEEDBACK_REPORT.md"
    assert out.earned == lesson
    assert report_path.exists()
    assert not (tmp_path / "MUTATED_SKILL.md").exists()

    # Next campaign in the same workdir extracts ONLY the distilled lesson from FEEDBACK_REPORT.md.
    seen = {}

    def fake_work(bench, before, workdir, *, task="", earned="", **kw):
        seen["earned"] = earned
        return campaign.one_round.Round(number=1, complete=False, stopped="done")

    monkeypatch.setattr(campaign.one_round, "work", fake_work)
    campaign.run(campaign.Bench(cli="gemini"), snapshot=lambda: None,
                 workdir=str(tmp_path), rounds=1)
    assert seen["earned"] == lesson


def test_extract_method_ignores_no_lesson_and_incomplete_reports() -> None:
    empty_report = (
        "WHAT THE ROUND ACTUALLY DID\n\n"
        "THE METHOD FOR THE NEXT ROUND\n\n"
        "No lesson. A real result about the round — a fabricated one gets followed.\n"
    )
    assert campaign.extract_method_from_report(empty_report) == ""
    assert campaign.extract_method_from_report(
        "ROUND STATUS: NOT A COMPLETED DISCOVERY ROUND\n\naborted\n"
    ) == ""
    assert campaign.extract_method_from_report(
        "WHAT THE ROUND ACTUALLY DID\n\n"
        "THE METHOD FOR THE NEXT ROUND\n\n"
        "Line one.\nLine two.\n\n"
        "  aimed at   DISCOVERY\n"
        "  worked if  checks hold\n"
    ) == "Line one.\nLine two."
