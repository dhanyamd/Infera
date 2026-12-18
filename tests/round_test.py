"""The round, pinned.

Tested with a fake bench rather than live agents: what is being checked
is the ROUTING — which role runs next, and when the loop stops — and
that is decided entirely by the envelopes, so real agents would only
make the tests slow and non-deterministic without exercising anything
extra.

The scripted-reply helper is the whole fixture. Each test writes the
sequence of envelopes the agents "return" and then asserts on the shape
of the round that produced.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest

from lab import contracts, round as rnd
from lab.contracts import Ask, Blocker, Finding, Report
from lab.tools import Move


FRONTS = ("Issue#81", "Issue#82", "Issue#83")


class _Session:
    """Stands in for a real `Session`, including its observed trail."""

    def __init__(self, role: str, envelope: Optional[Report],
                 broke: str = "", refused: bool = False, *,
                 moves: Tuple[Move, ...] = (),
                 looked_outward: int = 0) -> None:
        self.role = role
        self._envelope = envelope
        self._broke = broke
        self.refused = refused
        self.failed = bool(broke)
        self.cost_usd = 0.25
        self.moves = moves
        self.looked_outward = looked_outward
        self.exhausted = ""

    def envelope(self) -> Report:
        if self._broke:
            raise ValueError(self._broke)
        assert self._envelope is not None
        return self._envelope


class _Bench:
    """Replays a script of envelopes, recording how each role was called."""

    def __init__(self, script: List[Any]) -> None:
        self.script = list(script)
        self.calls: List[Tuple[str, Dict[str, Any]]] = []
        self.knowledges: List[Any] = []
        self.lock = threading.Lock()

    def runner(self, role: str):
        def run(bench: Any, knowledge: Any, workdir: str,
                **kwargs: Any) -> _Session:
            with self.lock:
                self.calls.append((role, kwargs))
                self.knowledges.append(knowledge)
                nxt = self.script.pop(0) if self.script else None
            if isinstance(nxt, str):
                # "refused: ..." marks a MODEL refusal, which must not be
                # re-asked; a bare string is a refused REPORT, which must.
                if nxt.startswith("refused:"):
                    return _Session(role, None, broke=nxt, refused=True)
                return _Session(role, None, broke=nxt)
            if isinstance(nxt, _Session):
                nxt.role = role
                return nxt
            return _Session(role, nxt)
        return run


@pytest.fixture
def bench(monkeypatch: pytest.MonkeyPatch):
    """Replays one script through the single role registry.

    Patched at `contracts.runner`, which is the only way the round
    invokes anything now. There used to be a table in `round` to patch
    instead, and the fact that this fixture got simpler is the same
    simplification the loop got.
    """
    def make(script: List[Any]) -> _Bench:
        b = _Bench(script)
        monkeypatch.setattr(contracts, "runner",
                            lambda role: b.runner(role))
        return b
    return make


def _done(role: str, **over: Any) -> Report:
    base: Dict[str, Any] = dict(role=role, thought="t", done=True)
    if role == "SCIENTIST":
        base["fronts"] = FRONTS
    base.update(over)
    return Report(**base)


def _asks(role: str, who: str, because: str = "need it",
          front: str = "", **over: Any) -> Report:
    base: Dict[str, Any] = dict(
        role=role, thought="t",
        asks=[Ask(role=who, because=because, front=front or None)])
    if role == "SCIENTIST":
        base["fronts"] = FRONTS
    base.update(over)
    return Report(**base)


# ═══════════════════════════════ ROUTING, NOT A PIPELINE


def test_the_round_follows_the_asks_rather_than_an_order(bench) -> None:
    """The property the whole file exists for. Nothing in the loop knows
    that a Critic usually follows a Scientist; it knows only that the
    Scientist asked for one."""
    b = bench([_asks("SCIENTIST", "RESEARCHER", "prior art on Z"),
               _asks("RESEARCHER", "CRITIC", "check my reading"),
               _done("CRITIC")])
    r = rnd.work(_B(), _K(), "/tmp", task="go")
    assert [t.role for t in r.turns] == ["SCIENTIST", "RESEARCHER", "CRITIC"]
    assert [c[0] for c in b.calls] == ["SCIENTIST", "RESEARCHER", "CRITIC"]
    assert r.turns[1].because == "prior art on Z", (
        "each turn must record WHY it was run, or a round cannot be read "
        "back afterwards")


def test_an_unasked_for_role_never_runs(bench) -> None:
    """A pipeline runs every stage whether or not it helps. A round that
    only sharpened a question has nothing for a Critic to review, and
    the Critic's turn would cost money and add text nobody needed."""
    bench([_done("SCIENTIST")])
    r = rnd.work(_B(), _K(), "/tmp")
    assert [t.role for t in r.turns] == ["SCIENTIST"]
    assert "round did not complete" in r.stopped


def test_a_role_can_run_twice(bench) -> None:
    """The failure a fixed chain cannot express: work sent back to the
    agent that produced it. Allowed, because a returned design needs the
    author again and not the next stage."""
    b = bench([_asks("SCIENTIST", "CRITIC", "review this design"),
               _asks("CRITIC", "SCIENTIST", "the control is missing"),
               _asks("SCIENTIST", "CRITIC", "added the control, re-check"),
               _done("CRITIC")])
    r = rnd.work(_B(), _K(), "/tmp")
    assert [t.role for t in r.turns] == [
        "SCIENTIST", "CRITIC", "SCIENTIST", "CRITIC"]
    assert len(b.calls) == 4


def test_every_role_is_invoked_the_same_way() -> None:
    """The fix for a drift that should never have been possible.

    Two registries used to exist: `contracts.roles()` deciding whether an
    agent may ASK for a role, and a hand-written table in `round`
    deciding how to invoke it. They could disagree, and the disagreement
    was silent in the worst direction -- a role an agent could ask for
    but the loop could not call had its work dropped.

    The cause was the signatures: the Critic's `under_review` and the
    Scientist's `settled` held the same bytes under two names. Now every
    role takes the same arguments, one registry answers both questions,
    and this test is what keeps it that way.
    """
    import inspect
    sigs = {name: inspect.signature(contracts.runner(name))
            for name in contracts.roles()}
    assert len(set(str(s) for s in sigs.values())) == 1, (
        f"role signatures have diverged again: "
        f"{ {n: str(s) for n, s in sigs.items()} }")
    expected = {"bench", "knowledge", "workdir", "task", "carried",
                "carried_from", "skill", "autonomy"}
    for name, sig in sigs.items():
        assert set(sig.parameters) == expected, (
            f"{name}.run takes {set(sig.parameters)}, not {expected}")


def test_asking_and_running_cannot_disagree() -> None:
    """Every askable role is runnable and vice versa -- now true by
    construction rather than asserted at round start, because both come
    off the same discovery scan."""
    for name in contracts.roles():
        assert callable(contracts.runner(name))
    with pytest.raises(KeyError, match="no role named"):
        contracts.runner("FILER")


def test_the_opening_role_is_a_starting_point_not_an_order() -> None:
    """Opening with the Scientist has a reason -- it is the one role
    that owns finding something -- but it must be a parameter rather
    than a built-in first stage, or the round is a pipeline with one
    step named."""
    assert rnd.OPENS_WITH == "SCIENTIST"
    assert "opens_with" in rnd.work.__code__.co_varnames


# ═══════════════════════════════════ WHAT STOPS IT


def test_the_loop_guard_catches_a_repeated_ask(bench) -> None:
    """Two agents can hand work back and forth forever, each perfectly
    reasonably, and nobody inside the exchange can see it: every turn
    looks like progress to the agent making it."""
    b = bench([_asks("SCIENTIST", "CRITIC", "review this design"),
               _asks("CRITIC", "SCIENTIST", "fix the control"),
               _asks("SCIENTIST", "CRITIC", "review this design"),
               _done("CRITIC")])
    r = rnd.work(_B(), _K(), "/tmp")
    assert len(r.turns) == 3, "the fourth turn should never have been run"
    assert "already" in r.stopped and "stopped moving" in r.stopped
    assert len(b.calls) == 3


def test_the_guard_compares_the_question_and_not_only_the_role(bench) -> None:
    """The same pair of roles trading DIFFERENT questions is a real
    conversation. A guard keyed on the role alone would cut off the
    second exchange in every round."""
    bench([_asks("SCIENTIST", "CRITIC", "review the design"),
           _asks("CRITIC", "SCIENTIST", "control missing"),
           _asks("SCIENTIST", "CRITIC", "now review the measurement"),
           _done("CRITIC")])
    r = rnd.work(_B(), _K(), "/tmp")
    assert len(r.turns) == 4, (
        "a different question to the same role is not a loop")
    assert "round did not complete" in r.stopped


def test_a_repeat_is_matched_through_rewording(bench) -> None:
    """An agent re-asking rarely words it identically, so an exact match
    would catch almost none of the real loops."""
    bench([_asks("SCIENTIST", "CRITIC", "Review  this   DESIGN"),
           _asks("CRITIC", "SCIENTIST", "fix it"),
           _asks("SCIENTIST", "CRITIC", "review this design"),
           _done("CRITIC")])
    r = rnd.work(_B(), _K(), "/tmp")
    assert len(r.turns) == 3
    assert "stopped moving" in r.stopped


def test_the_budget_stop_is_recorded_as_being_cut_off(bench) -> None:
    """A round cut off mid-work is not a round that finished, and the
    difference has to survive into the result -- otherwise the next
    round reads a truncated corpus as a completed one."""
    bench([_asks("SCIENTIST", "CRITIC", f"q{i}") for i in range(6)])
    r = rnd.work(_B(), _K(), "/tmp", turns=2)
    assert len(r.turns) == 2
    assert "budget" in r.stopped and "cut off, not finished" in r.stopped


def test_every_round_says_why_it_ended(bench) -> None:
    """Never left for a caller to infer from the turn count: "the
    scientist said done" and "the budget ran out" are different rounds
    and change how the result should be read."""
    for script in ([_done("SCIENTIST")],
                   [_asks("SCIENTIST", "CRITIC")] * 3,
                   ["refused"]):
        bench(list(script))
        assert rnd.work(_B(), _K(), "/tmp", turns=2).stopped.strip()


# ═══════════════════════ A BAD ENVELOPE DOES NOT LOSE THE ROUND


def test_a_broken_envelope_is_kept_in_the_record(bench) -> None:
    """One agent refusing is a fact about the round. Dropping the turn
    would report a clean round that never happened, and raising would
    lose the spend of every turn before it."""
    bench([_asks("SCIENTIST", "CRITIC", "review"),
           "refused: declined rather than answering"])
    r = rnd.work(_B(), _K(), "/tmp")
    assert len(r.turns) == 2
    assert r.turns[0].usable and not r.turns[1].usable
    assert "declined" in r.turns[1].broke
    assert "nothing the contract would accept" in r.stopped
    assert r.cost_usd() == pytest.approx(0.50), (
        "a refused turn still cost money and must still be counted")


def test_a_round_with_no_usable_envelope_still_reports(bench) -> None:
    """The degenerate case has to produce a readable round rather than
    an exception, because a caller needs to know what was spent."""
    bench(["failed: no result on stdout"])
    r = rnd.work(_B(), _K(), "/tmp")
    assert r.turns and not r.turns[0].usable
    assert r.findings() == () and r.checked() == 0
    assert "round 0" in r.report()


# ═══════════════════════════ WHAT A ROUND ADDS UP TO


def test_findings_and_the_unchecked_denominator_are_both_reported(bench)\
        -> None:
    """A round claiming three findings out of three and one claiming
    three out of forty must not read identically. The denominator is the
    one a round cannot lower by looking away."""
    good = Finding(claim="X raises Y", checked=True,
                   could_have_failed="no difference at n=400",
                   filed=["Belief#9"])
    guess = Finding(claim="maybe X and W", checked=False)
    bench([_asks("SCIENTIST", "CRITIC", "review",
                 findings=[good, guess], abandoned=["W was two quantities"]),
           _done("CRITIC", findings=[good])])
    r = rnd.work(_B(), _K(), "/tmp")
    assert len(r.findings()) == 3
    assert r.checked() == 2
    assert r.unchecked() == 2, "one unchecked finding plus one abandoned"
    assert "checked 2 / unchecked 2" in r.report()


def test_the_round_holds_the_before_snapshot_and_not_a_verdict() -> None:
    """Evaluation stays outside. If a verdict were filed into the corpus
    then round n+1 would grade a corpus containing round n's grades, and
    the climb would measure itself."""
    fields = set(rnd.Round.model_fields)
    assert {"before", "after"} <= fields
    for banned in ("verdict", "score", "state", "grade", "metrics",
                   "substance", "coverage", "discovery", "calibration"):
        assert banned not in fields, (
            f"{banned!r} on the round pulls evaluation inside the loop")


# ═══════════════════════════ WHAT THE SELF-IMPROVEMENT IS


def test_earned_method_reaches_every_agent_in_the_round(bench) -> None:
    """The actual self-improvement: not the graph growing -- it grows in
    the worst rounds too -- but the method carrying forward. A round
    that produced a finding and no lesson leaves the next round to
    rediscover its own approach."""
    b = bench([_asks("SCIENTIST", "CRITIC", "review"), _done("CRITIC")])
    rnd.work(_B(), _K(), "/tmp", earned="search the claim, not the words")
    assert len(b.calls) == 2
    for role, kwargs in b.calls:
        assert kwargs["skill"] == "search the claim, not the words", (
            f"{role} did not receive the earned method")


def test_the_earned_method_is_not_part_of_the_standard() -> None:
    """A standard the system can rewrite is not a standard. The method
    is revisable; the four standards are not, and they live in a different
    module with a fingerprint precisely so a climb cannot be produced by
    moving the thing it was measured against."""
    from lab import standard
    assert "earned" in rnd.Round.model_fields
    assert not hasattr(rnd, "METRICS")
    assert standard.fingerprint() == standard.fingerprint()


# ═══════════════════ WHAT IS CARRIED BETWEEN TURNS


def test_the_envelope_is_carried_with_the_name_of_who_sent_it(bench)\
        -> None:
    """One slot, not one per role -- the bytes are identical and only
    the framing differs. And the framing depends on who SENT it: a
    Researcher's envelope arriving at the Scientist is prior art, a
    Critic's is work sent back. So the sender travels with it.
    """
    b = bench([_asks("SCIENTIST", "CRITIC", "review this"),
               _asks("CRITIC", "SCIENTIST", "fix the control"),
               _done("SCIENTIST")])
    rnd.work(_B(), _K(), "/tmp")
    first, second, third = b.calls
    assert first[1]["carried"] == "" and first[1]["carried_from"] == "", (
        "nothing precedes the first turn")
    assert '"role": "SCIENTIST"' in second[1]["carried"]
    assert second[1]["carried_from"] == "SCIENTIST", (
        "the Critic must know the envelope came from the Scientist")
    assert '"role": "CRITIC"' in third[1]["carried"]
    assert third[1]["carried_from"] == "CRITIC", (
        "work sent back must be distinguishable from prior art")


def test_a_question_on_the_ask_becomes_the_next_task(bench) -> None:
    """An ask carrying a specific question is how one agent narrows
    another's turn. Dropping it would send the next agent the original
    round task and waste the narrowing."""
    b = bench([Report(role="SCIENTIST", thought="t", fronts=FRONTS,
                      asks=[Ask(role="RESEARCHER", because="prior art",
                                question="has anyone measured Z above 40?")]),
               _done("RESEARCHER")])
    rnd.work(_B(), _K(), "/tmp", task="the broad round task")
    assert b.calls[0][1]["task"] == "the broad round task"
    assert b.calls[1][1]["task"] == "has anyone measured Z above 40?"


def test_an_ask_with_no_question_keeps_the_round_task(bench) -> None:
    """Without a narrowing question the next agent should still know
    what the round is for, rather than receiving an empty task."""
    b = bench([_asks("SCIENTIST", "CRITIC", "review"), _done("CRITIC")])
    rnd.work(_B(), _K(), "/tmp", task="the broad round task")
    assert b.calls[1][1]["task"] == "the broad round task"


def test_later_turns_receive_fresh_materialized_snapshots(bench) -> None:
    class Snapshot(_K):
        def __init__(self, body: str) -> None:
            self.body = body
            self.materialized: List[str] = []

        def render(self, *a: Any, **kw: Any) -> str:
            return self.body

        def materialize(self, workdir: str) -> None:
            self.materialized.append(workdir)

    opening = Snapshot("OPENING")
    refreshed = [Snapshot("AFTER SCIENTIST"), Snapshot("AFTER RESEARCHER")]
    remaining = iter(refreshed)
    reads: List[str] = []

    def reload_graph() -> Snapshot:
        current = next(remaining)
        reads.append(current.body)
        return current

    b = bench([_asks("SCIENTIST", "RESEARCHER", "prior art"),
               _asks("RESEARCHER", "CRITIC", "review"),
               _done("CRITIC")])
    rnd.work(_B(), opening, "/tmp/work", refresh=reload_graph)

    assert reads == ["AFTER SCIENTIST", "AFTER RESEARCHER"]
    assert b.knowledges == [opening, *refreshed]
    assert opening.materialized == ["/tmp/work"]
    assert [row.materialized for row in refreshed] == [["/tmp/work"], ["/tmp/work"]]


def test_report_repair_reuses_the_current_snapshot(bench) -> None:
    class Snapshot(_K):
        def __init__(self, body: str) -> None:
            self.body = body
            self.materialized = 0

        def render(self, *a: Any, **kw: Any) -> str:
            return self.body

        def materialize(self, workdir: str) -> None:
            self.materialized += 1

    opening = Snapshot("OPENING")
    current = Snapshot("CURRENT")
    reads: List[str] = []

    def reload_graph() -> Snapshot:
        reads.append("read")
        return current

    b = bench([_asks("SCIENTIST", "CRITIC", "review"),
               "bad report", _done("CRITIC")])
    rnd.work(_B(), opening, "/tmp/work", refresh=reload_graph)

    assert reads == ["read"]
    assert b.knowledges == [opening, current, current]
    assert opening.materialized == 1
    assert current.materialized == 1


# ═══════════════════════════════════════════ HELPERS


class _K:
    def render(self, *a: Any, **kw: Any) -> str:
        return "THE GRAPH"


class _Read(_K):
    def __init__(self, *, complete: bool = True, records: int = 1,
                 error: Optional[Exception] = None,
                 events: Optional[List[str]] = None) -> None:
        self.complete = complete
        self.records = records
        self.error = error
        self.events = events if events is not None else []
        self.materialized: List[str] = []

    def runtime_graph_reading(self) -> dict:
        self.events.append("read")
        if self.error is not None:
            raise self.error
        return {"coverage": {
            "complete": self.complete, "records": self.records,
            "duplicate_records": 0, "unresolved_edges": 0,
            "source_truncated": False, "incomplete_clusters": []}}

    def materialize(self, workdir: str) -> None:
        self.events.append("materialize")
        self.materialized.append(workdir)


class _B:
    """Stands in for a `Bench`. The round only passes it through."""
    cli = "fake"


# ═══════════════════════════ ONE RE-ASK, AND ONLY ONE


def test_incomplete_runtime_reading_stops_before_any_paid_turn(bench, tmp_path) -> None:
    graph = _Read(complete=False)
    b = bench([])
    result = rnd.work(_B(), graph, str(tmp_path))

    assert result.turns == () and b.calls == []
    assert graph.events == ["read"]
    assert graph.materialized == []
    assert "runtime graph coverage is incomplete" in result.stopped
    assert "No research fronts were accepted" in result.stopped


def test_runtime_reading_finishes_before_materialization_and_agent_call(
        bench, tmp_path) -> None:
    events: List[str] = []
    graph = _Read(events=events)
    b = bench([_done("SCIENTIST")])
    result = rnd.work(_B(), graph, str(tmp_path))

    assert result.turns and b.calls[0][0] == "SCIENTIST"
    assert events == ["read", "materialize"]


def test_reader_failure_and_empty_graph_fail_closed(bench, tmp_path) -> None:
    for graph, message in (
            (_Read(error=ValueError("broken traversal")), "ValueError: broken traversal"),
            (_Read(records=0), "found no records to research")):
        b = bench([])
        result = rnd.work(_B(), graph, str(tmp_path))
        assert result.turns == () and b.calls == []
        assert graph.events == ["read"] and graph.materialized == []
        assert message in result.stopped
        assert "no paid turn was started" in result.stopped.lower()


def test_refreshed_and_scoped_snapshots_must_also_be_complete(
        bench, monkeypatch, tmp_path) -> None:
    opening = _Read()
    refreshed = _Read(complete=False)
    b = bench([_asks("SCIENTIST", "RESEARCHER", "prior art")])
    result = rnd.work(_B(), opening, str(tmp_path), refresh=lambda: refreshed)
    assert [call[0] for call in b.calls] == ["SCIENTIST"]
    assert refreshed.events == ["read"] and refreshed.materialized == []
    assert "runtime graph coverage is incomplete" in result.stopped

    opening = _Read()
    scoped = _Read(complete=False)
    monkeypatch.setattr(rnd, "_scoped",
                        lambda current, within: scoped if within else current)
    b = bench([Report(
        role="SCIENTIST", thought="t", fronts=FRONTS,
        asks=[Ask(role="RESEARCHER", because="prior art", within="Issue#81")])])
    result = rnd.work(_B(), opening, str(tmp_path))
    assert [call[0] for call in b.calls] == ["SCIENTIST"]
    assert scoped.events == ["read"] and scoped.materialized == []
    assert "runtime graph coverage is incomplete" in result.stopped


def test_a_refused_report_is_re_asked_once_with_the_objection(bench) -> None:
    """The case that silently costs a round: the run succeeded, the
    model does not know anything is wrong, and the contract refused the
    report. The work is already done, so a loop that only logs it throws
    away a turn it paid for.

    The re-ask carries the validator's own objection as an INSTRUCTION,
    which is what makes it recoverable -- the model is told exactly what
    is missing rather than asked to guess.
    """
    b = bench(["could_have_failed is required when checked is true",
               _done("SCIENTIST")])
    r = rnd.work(_B(), _K(), "/tmp", task="the round task")
    assert len(r.turns) == 1, "the repair is part of the same turn"
    assert r.turns[0].usable, "the second ask produced a valid report"
    assert r.turns[0].repaired is True
    assert r.repaired() == 1
    assert not r.turns[0].broke, "a repaired turn carries no failure"

    second = b.calls[1][1]["task"]
    assert second.startswith("the round task"), (
        "the re-ask must keep the original task; the agent is being asked "
        "to re-report, not to re-research")
    assert "YOUR PREVIOUS ANSWER WAS REFUSED" in second
    assert "could_have_failed is required" in second, (
        "the validator's own objection is the whole value of the re-ask")
    assert "Do not redo the research" in second, (
        "without this the agent spends another full round on work it has "
        "already done")


def test_a_model_refusal_is_not_re_asked(bench) -> None:
    """A refusal is not a parsing accident. The same prompt refuses
    again, so re-asking spends money to reach the same place -- which is
    exactly why `refused` is a separate field from `failed`."""
    b = bench(["refused: declined rather than answering"])
    r = rnd.work(_B(), _K(), "/tmp")
    assert len(b.calls) == 1, "a refusal must not be re-asked"
    assert r.turns[0].repaired is False
    assert "declined" in r.turns[0].broke


def test_a_second_refusal_is_not_re_asked_again(bench) -> None:
    """Told precisely what was wrong and still refused is not a
    recoverable case. Both objections are kept, because the pair is what
    tells you whether the prompt or the agent is at fault."""
    b = bench(["checked without could_have_failed",
               "still checked without could_have_failed"])
    r = rnd.work(_B(), _K(), "/tmp")
    assert len(b.calls) == 2, "exactly one re-ask, never two"
    assert not r.turns[0].usable
    assert "refused twice" in r.turns[0].broke
    assert "first" in r.turns[0].broke and "then" in r.turns[0].broke


def test_the_repair_does_not_run_past_the_budget(bench) -> None:
    """A re-ask is a real call and must be paid for out of the same
    budget. Otherwise a round of refusals costs double what the budget
    says it can."""
    b = bench(["refused report", _done("SCIENTIST")])
    r = rnd.work(_B(), _K(), "/tmp", turns=1)
    assert len(b.calls) == 1, (
        "with a budget of one turn there is no room for a re-ask")
    assert r.turns[0].repaired is False


def test_repair_count_is_reported_as_a_prompt_diagnostic(bench) -> None:
    """Zero is the expected steady state. A number that climbs means an
    output contract has drifted from what the briefs ask for, and that
    is cheaper to fix once than to pay for every round."""
    bench([_asks("SCIENTIST", "CRITIC", "review"), _done("CRITIC")])
    clean = rnd.work(_B(), _K(), "/tmp")
    assert clean.repaired() == 0
    assert "[repaired]" not in clean.report()

    bench(["bad report", _done("SCIENTIST")])
    fixed = rnd.work(_B(), _K(), "/tmp")
    assert "[repaired]" in fixed.report()


def test_sibling_asks_overlap_and_keep_their_own_handoff(
        monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    both_started = threading.Barrier(3)
    release = threading.Event()
    calls: List[Tuple[str, Dict[str, Any], str]] = []
    lock = threading.Lock()

    def runner(role: str):
        def run(bench: Any, knowledge: Any, workdir: str,
                **kwargs: Any) -> _Session:
            if role == "SCIENTIST":
                return _Session(role, Report(role=role, thought="t", fronts=FRONTS, asks=[
                    Ask(role="RESEARCHER", because="check prior art",
                        question="literature question"),
                    Ask(role="PLANNER", because="design the check",
                        question="computation question")]))
            with lock:
                calls.append((role, kwargs, workdir))
            if role in ("RESEARCHER", "PLANNER"):
                both_started.wait(timeout=5)
                assert release.wait(timeout=5)
            asks = []
            if role == "RESEARCHER":
                asks = [Ask(role="CRITIC", because="review the literature")]
            elif role == "PLANNER":
                asks = [Ask(role="CODER", because="build the computation")]
            if asks:
                return _Session(role, Report(role=role, thought="t", asks=asks))
            return _Session(role, _done(role))
        return run

    monkeypatch.setattr(contracts, "runner", runner)
    result: List[Any] = []

    def run_round() -> None:
        result.append(rnd.work(_B(), _K(), str(tmp_path), turns=5))

    thread = threading.Thread(target=run_round)
    thread.start()
    both_started.wait(timeout=5)
    release.set()
    thread.join(timeout=5)

    assert not thread.is_alive(), "sibling asks did not run concurrently"
    assert [turn.role for turn in result[0].turns] == [
        "SCIENTIST", "RESEARCHER", "PLANNER", "CRITIC", "CODER"]
    assert {role for role, _kwargs, _room in calls} == {
        "RESEARCHER", "PLANNER", "CRITIC", "CODER"}
    rooms = {role: room for role, _kwargs, room in calls}
    assert len(set(rooms.values())) == 4, "parallel editors shared a workdir"
    for role, kwargs, _room in calls:
        assert kwargs["skill"] == ""
        if role in ("RESEARCHER", "PLANNER"):
            assert kwargs["carried_from"] == "SCIENTIST"
            assert '"role": "SCIENTIST"' in kwargs["carried"]
        elif role == "CRITIC":
            assert kwargs["carried_from"] == "RESEARCHER"
            assert '"role": "RESEARCHER"' in kwargs["carried"]
            assert '"role": "PLANNER"' not in kwargs["carried"]
        elif role == "CODER":
            assert kwargs["carried_from"] == "PLANNER"
            assert '"role": "PLANNER"' in kwargs["carried"]
            assert '"role": "RESEARCHER"' not in kwargs["carried"]


def test_a_parallel_wave_refreshes_once_before_all_siblings(
        monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    opening = _K()
    refreshed = _K()
    seen: List[Any] = []
    reads: List[str] = []

    def runner(role: str):
        def run(bench: Any, knowledge: Any, workdir: str,
                **kwargs: Any) -> _Session:
            seen.append(knowledge)
            if role == "SCIENTIST":
                return _Session(role, Report(role=role, thought="t", fronts=FRONTS, asks=[
                    Ask(role="RESEARCHER", because="prior art"),
                    Ask(role="PLANNER", because="design")]))
            return _Session(role, _done(role))
        return run

    def reload_graph() -> Any:
        reads.append("refresh")
        return refreshed

    monkeypatch.setattr(contracts, "runner", runner)
    rnd.work(_B(), opening, str(tmp_path), refresh=reload_graph)
    assert reads == ["refresh"]
    assert seen == [opening, refreshed, refreshed]


def test_every_ask_is_followed_not_only_the_first(bench) -> None:
    """An agent may need two things, and both get a turn.

    The router used to read `asks[0]` and drop the rest on the floor. A
    Scientist needing both a Researcher (is this already published) and a
    Planner (design the test) is asking for the ordinary thing, so the common
    case was an agent naming two needs, getting one, and nothing anywhere
    recording that the other was discarded. It looked like a round that
    simply chose not to search.
    """
    b = bench([
        Report(role="SCIENTIST", thought="t", fronts=FRONTS, asks=[
            Ask(role="RESEARCHER", because="is this already published"),
            Ask(role="PLANNER", because="design the test")]),
        _done("RESEARCHER"),
        _done("PLANNER")])
    r = rnd.work(_B(), _K(), "/tmp", turns=6)

    assert [role for role, _ in b.calls] == [
        "SCIENTIST", "RESEARCHER", "PLANNER"], (
        f"an ask was dropped; only {[c[0] for c in b.calls]} ran")
    assert len(r.turns) == 3
    assert "PLANNER finished its turn" in r.stopped, (
        "the round should end on the LAST queued agent finishing, not on "
        f"the first one to say done; got {r.stopped!r}")
    assert "round did not complete" in r.stopped


def test_a_repeated_ask_is_dropped_without_losing_the_others(bench) -> None:
    """A repeat ends nothing by itself.

    Stopping the whole round on one repeat would throw away the agent's other
    requests, which were not repeats and which it is entitled to have
    followed. Only a turn that leaves nothing queued ends the round.
    """
    b = bench([
        _asks("SCIENTIST", "CRITIC", "check the null"),
        Report(role="CRITIC", thought="t", asks=[
            Ask(role="CRITIC", because="check the null"),
            Ask(role="CODER", because="rebuild it")]),
        _done("CODER")])
    r = rnd.work(_B(), _K(), "/tmp", turns=6)

    assert [role for role, _ in b.calls] == [
        "SCIENTIST", "CRITIC", "CODER"], (
        f"the repeat should be dropped and the CODER still run; got "
        f"{[c[0] for c in b.calls]}")
    assert "already asked" not in r.stopped, (
        "the round ended on the repeat instead of following the live ask")


def test_a_turn_whose_asks_are_all_repeats_ends_the_round(bench) -> None:
    """The loop guard still has to be able to stop something.

    Dropping repeats cannot mean ignoring them, or two agents trading one
    question forever would run until the turn budget paid for it. A turn that
    leaves the queue empty ends the round, and the reason says so.
    """
    b = bench([
        _asks("SCIENTIST", "CRITIC", "check the null"),
        _asks("CRITIC", "CRITIC", "check the null")])
    r = rnd.work(_B(), _K(), "/tmp", turns=8)

    assert [role for role, _ in b.calls] == ["SCIENTIST", "CRITIC"]
    assert "already asked" in r.stopped
    assert "stopped moving" in r.stopped


# ═══════════════════════ THE DISCOVERY-CLOSURE CONTRACT


def test_a_clearance_before_execution_does_not_count_as_result_review() -> None:
    """A cleared plan is not a reviewed result. When execution was requested
    on a front, only a checked clearance after an observed successful run
    can satisfy its obligation."""
    fronts = {FRONTS[0]: rnd.FrontProgress(
        handle=FRONTS[0], literature=True, execution_requested=True)}
    clearance = Finding(
        claim="the sealed design could answer the question",
        checked=True,
        could_have_failed="the named control cannot separate the rivals",
        front=FRONTS[0])
    envelope = _done("CRITIC", findings=[clearance])
    rnd._observe(fronts, rnd.Turn(
        role="CRITIC", front=FRONTS[0], envelope=envelope,
        session=_Session("CRITIC", envelope)))
    assert not fronts[FRONTS[0]].reviewed

    coder_envelope = _done("CODER")
    rnd._observe(fronts, rnd.Turn(
        role="CODER", front=FRONTS[0], envelope=coder_envelope,
        session=_Session(
            "CODER", coder_envelope,
            moves=(Move(kind="SandboxRun", text="exit 0 in 0.01s"),))))
    assert fronts[FRONTS[0]].executed
    assert not fronts[FRONTS[0]].reviewed

    rnd._observe(fronts, rnd.Turn(
        role="CRITIC", front=FRONTS[0], envelope=envelope,
        session=_Session("CRITIC", envelope)))
    assert fronts[FRONTS[0]].reviewed


def _executed_script(*, external: bool = True,
                     run_text: Optional[str] = "exit 0 in 0.01s",
                     integrate: bool = True) -> List[Any]:
    script: List[Any] = [_asks("SCIENTIST", "RESEARCHER", asks=[
        Ask(role="RESEARCHER", because=f"prior art for {front}", front=front)
        for front in FRONTS])]
    for front in FRONTS:
        script.append(_Session(
            "RESEARCHER",
            _asks("RESEARCHER", "CODER", because=f"execute {front}",
                  front=front, searched=["the sealed mechanism — 3 hits"]),
            looked_outward=1 if external else 0))
    for front in FRONTS:
        moves = (() if run_text is None else
                 (Move(kind="SandboxRun", text=run_text),))
        script.append(_Session(
            "CODER",
            _asks("CODER", "CRITIC", because=f"review {front}", front=front,
                  findings=[Finding(
                      claim="the sealed computation completed",
                      checked=True,
                      could_have_failed="the arms would be indistinguishable",
                      front=front)]),
            moves=moves))
    for front in FRONTS:
        finding = Finding(
            claim="the computation distinguishes the sealed rivals",
            checked=True,
            could_have_failed="the confidence intervals would overlap",
            front=front)
        if front == FRONTS[0]:
            script.append(_asks(
                "CRITIC", "SCIENTIST", because=f"integrate {front}",
                front=front, findings=[finding]))
        else:
            script.append(_done("CRITIC", findings=[finding]))
    script.append(_done("SCIENTIST", findings=[
        Finding(
            claim=f"the checked result for {front}",
            checked=True,
            could_have_failed="the control would move with the treatment",
            front=front,
            filed=(f"Belief#{index}",))
        for index, front in enumerate(FRONTS, start=1)
    ] if integrate else []))
    return script


def _blocked_script(*, external: bool = True,
                    integrate_blocked: bool = True) -> List[Any]:
    blocked = FRONTS[1:]
    script: List[Any] = [_asks("SCIENTIST", "RESEARCHER", asks=[
        Ask(role="RESEARCHER", because=f"prior art for {front}", front=front)
        for front in FRONTS])]
    for front in FRONTS:
        searched = ["the external account — 2 hits"]
        if front == FRONTS[-1]:
            envelope = _done("RESEARCHER", searched=searched)
        else:
            who = "CODER" if front == FRONTS[0] else "SCIENTIST"
            envelope = _asks("RESEARCHER", who, because=f"advance {front}",
                             front=front, searched=searched)
        script.append(_Session(
            "RESEARCHER", envelope,
            looked_outward=1 if external else 0))
    script.append(_Session(
        "CODER",
        _asks("CODER", "CRITIC", because=f"review {FRONTS[0]}",
              front=FRONTS[0]),
        moves=(Move(kind="SandboxRun", text="exit 0 in 0.02s"),)))
    script.append(_done(
        "SCIENTIST",
        blockers=[Blocker(front=front,
                          because="the required raw measurement is not published",
                          evidence=(f"Experiment#{index}",))
                  for index, front in enumerate(blocked, start=90)],
        findings=[Finding(
            claim=f"the missing measurement blocks {front}",
            checked=True,
            could_have_failed="the source would publish the raw measurement",
            front=front,
            filed=(f"Belief#{index}",))
                  for index, front in enumerate(blocked, start=4)]
        if integrate_blocked else []))
    script.append(_asks(
        "CRITIC", "SCIENTIST", because=f"integrate {FRONTS[0]}",
        front=FRONTS[0],
        findings=[Finding(
            claim="the executed control separates the rivals",
            checked=True,
            could_have_failed="the control would follow the treatment",
            front=FRONTS[0])]))
    script.append(_done("SCIENTIST", findings=[Finding(
        claim="the executed result for the first front",
        checked=True,
        could_have_failed="the null would survive the control",
        front=FRONTS[0],
        filed=("Belief#3",))]))
    return script


def test_a_round_closes_only_after_every_front_is_executed_reviewed_and_filed(
        bench) -> None:
    bench(_executed_script())
    r = rnd.work(_B(), _K(), "/tmp", turns=12)

    assert r.complete
    assert r.obligations() == ()
    assert [f.handle for f in r.fronts] == list(FRONTS)
    assert all(f.literature and f.executed and f.reviewed and f.integrated
               for f in r.fronts)
    assert "every research front then had external evidence" in r.stopped


def test_literature_alone_cannot_complete_a_round(bench) -> None:
    b = bench([_asks("SCIENTIST", "RESEARCHER", asks=[
        Ask(role="RESEARCHER", because=f"prior art for {front}", front=front)
        for front in FRONTS]),
        *[_Session("RESEARCHER", _done(
            "RESEARCHER", searched=["the literature — 4 hits"]),
            looked_outward=1) for _ in FRONTS]])
    r = rnd.work(_B(), _K(), "/tmp", turns=8)

    assert not r.complete
    assert [t.role for t in r.turns] == ["SCIENTIST"] + ["RESEARCHER"] * 3
    assert all(f.literature for f in r.fronts)
    assert sum("independent Critic review" in o for o in r.obligations()) == 3
    assert sum("Scientist integration" in o for o in r.obligations()) == 3
    assert "NOT A COMPLETED DISCOVERY ROUND" in r.report()


def test_a_round_requires_at_least_one_ranked_front(bench) -> None:
    bench([_done("SCIENTIST", fronts=())])
    r = rnd.work(_B(), _K(), "/tmp")

    assert not r.complete
    assert len(r.turns) == 1
    assert "at least one ranked research front" in r.obligations()


@pytest.mark.parametrize("count", [2, 5])
def test_a_round_accepts_flexible_front_counts(bench, count) -> None:
    fronts = tuple(f"Issue#{index}" for index in range(81, 81 + count))
    bench([_done("SCIENTIST", fronts=fronts)])
    r = rnd.work(_B(), _K(), "/tmp")

    assert [f.handle for f in r.fronts] == list(fronts)
    assert "at least one ranked research front" not in r.obligations()


def test_external_evidence_must_be_observed_not_merely_reported(bench) -> None:
    bench(_executed_script(external=False))
    r = rnd.work(_B(), _K(), "/tmp", turns=12)

    assert not r.complete
    assert all(not f.literature for f in r.fronts)
    assert sum("external evidence" in obligation
               for obligation in r.obligations()) == 3


def test_a_claimed_run_without_a_sandbox_record_does_not_count(bench) -> None:
    bench(_executed_script(run_text=None))
    r = rnd.work(_B(), _K(), "/tmp", turns=12)

    assert not r.complete
    assert not any(f.executed for f in r.fronts)
    assert all(f.execution_requested for f in r.fronts)
    assert sum("an observed successful execution" in o
               for o in r.obligations()) == 3


@pytest.mark.parametrize("text, successful", [
    ("exit 0 in 0.01s", True),
    ("exit 1 in 0.01s", False),
    ("exit 0 in 0.01s — KILLED by the wall-clock budget", False),
    ("the agent said the computation succeeded", False),
])
def test_only_an_observed_successful_run_counts(text, successful) -> None:
    session = _Session("CODER", None,
                       moves=(Move(kind="SandboxRun", text=text),))
    assert rnd._successful_run(session) is successful


def test_external_work_requires_a_report_and_an_observed_outward_move() -> None:
    envelope = _done("RESEARCHER", searched=["the mechanism — 2 hits"])
    turn = rnd.Turn(role="RESEARCHER", session=_Session("RESEARCHER", envelope),
                    envelope=envelope)
    assert not rnd._external_work(turn)

    turn.session.looked_outward = 1
    assert rnd._external_work(turn)

    turn.session.looked_outward = 0
    turn.session.moves = (Move(kind="WebFetch", text="opened the source"),)
    assert rnd._external_work(turn)


def test_scientist_integration_is_required_for_every_executed_front(bench) -> None:
    bench(_executed_script(integrate=False))
    r = rnd.work(_B(), _K(), "/tmp", turns=12)

    assert not r.complete
    assert all(f.literature and f.executed and f.reviewed for f in r.fronts)
    assert all(not f.integrated for f in r.fronts)
    assert sum("Scientist integration" in obligation
               for obligation in r.obligations()) == 3


def test_evidenced_blockers_close_fronts_but_do_not_replace_all_execution(
        bench) -> None:
    bench(_blocked_script())
    r = rnd.work(_B(), _K(), "/tmp", turns=12)

    assert r.complete
    assert r.fronts[0].executed and r.fronts[0].reviewed
    assert all(f.blocker and f.integrated for f in r.fronts[1:])
    assert all(f.literature for f in r.fronts)


def test_a_blocked_front_still_needs_external_evidence(bench) -> None:
    bench(_blocked_script(external=False))
    r = rnd.work(_B(), _K(), "/tmp", turns=12)

    assert not r.complete
    assert all(not f.literature for f in r.fronts)


def test_a_blocked_front_still_needs_scientist_integration(bench) -> None:
    bench(_blocked_script(integrate_blocked=False))
    r = rnd.work(_B(), _K(), "/tmp", turns=12)

    assert not r.complete
    assert all(f.blocker and not f.integrated for f in r.fronts[1:])
    assert sum("integration of the evidenced blocker" in obligation
               for obligation in r.obligations()) == 2


def test_analytical_and_blocked_rounds_can_close_without_forced_coder(
        bench) -> None:
    """When no front requests Coder execution, rigorous theoretical/analytical
    fronts (literature + Critic review + Scientist integration) and evidenced-
    blocked fronts close cleanly without forcing dummy Python runs."""
    analytical_script: List[Any] = [
        _asks("SCIENTIST", "RESEARCHER", asks=[
            Ask(role="RESEARCHER", because=f"prior art for {front}", front=front)
            for front in FRONTS]),
        *[_Session(
            "RESEARCHER",
            _asks("RESEARCHER", "CRITIC", because=f"verify theory for {front}",
                  front=front, searched=["primary theorem — 2 hits"]),
            looked_outward=1) for front in FRONTS],
        *[(_asks("CRITIC", "SCIENTIST", because=f"integrate {front}",
                 front=front, findings=[Finding(
                     claim=f"analytical bound holds for {front}",
                     checked=True,
                     could_have_failed="counterexample violates lemma",
                     front=front)])
           if front == FRONTS[0] else
           _done("CRITIC", findings=[Finding(
               claim=f"analytical bound holds for {front}",
               checked=True,
               could_have_failed="counterexample violates lemma",
               front=front)]))
          for front in FRONTS],
        _done("SCIENTIST", findings=[
            Finding(
                claim=f"settled theory for {front}",
                checked=True,
                could_have_failed="counterexample violates lemma",
                front=front,
                filed=(f"Belief#{index}",))
            for index, front in enumerate(FRONTS, start=1)
        ]),
    ]
    bench(analytical_script)
    r = rnd.work(_B(), _K(), "/tmp", turns=12)

    assert r.complete
    assert r.obligations() == ()
    assert all(f.literature and not f.execution_requested and not f.executed
               and f.reviewed and f.integrated for f in r.fronts)

    blocked_fronts = {front: rnd.FrontProgress(
        handle=front, literature=True, integrated=True,
        blocker="the source lacks the required measurement")
        for front in FRONTS}
    assert rnd._closed(blocked_fronts)
    assert rnd.Round(fronts=tuple(blocked_fronts.values())).obligations() == ()


def test_routing_to_an_unsealed_front_stops_the_round(bench) -> None:
    b = bench([_asks("SCIENTIST", "RESEARCHER", asks=[
        Ask(role="RESEARCHER", because="prior art", front="Issue#99")])])
    r = rnd.work(_B(), _K(), "/tmp")

    assert not r.complete
    assert len(b.calls) == 1
    assert "not one of the round's sealed research fronts" in r.stopped


@pytest.mark.parametrize("changed", [
    FRONTS[:2] + ("Issue#84",),
    tuple(reversed(FRONTS)),
])
def test_a_later_turn_cannot_change_the_sealed_fronts_or_their_rank(
        bench, changed) -> None:
    b = bench([_asks("SCIENTIST", "CRITIC", because="review",
                     asks=[Ask(role="CRITIC", because="review",
                               front=FRONTS[0])]),
               _done("CRITIC", fronts=changed)])
    r = rnd.work(_B(), _K(), "/tmp")

    assert not r.complete
    assert len(b.calls) == 2
    assert [f.handle for f in r.fronts] == list(FRONTS)
    assert "changed the round's research fronts" in r.stopped


def test_a_critic_objection_withdraws_clearance_and_integration() -> None:
    fronts = {FRONTS[0]: rnd.FrontProgress(
        handle=FRONTS[0], literature=True, executed=True,
        reviewed=True, integrated=True)}
    envelope = _done("CRITIC", findings=[Finding(
        claim="the control follows the treatment",
        checked=True,
        could_have_failed="the control would remain independent",
        argues_against=("Belief#3",))])
    rnd._observe(fronts, rnd.Turn(
        role="CRITIC", front=FRONTS[0], envelope=envelope,
        session=_Session("CRITIC", envelope)))

    assert not fronts[FRONTS[0]].reviewed
    assert not fronts[FRONTS[0]].integrated


def test_turn_room_exposes_graph_tool_without_raw_jsonl_files(tmp_path) -> None:
    from lab import reader

    cdir = tmp_path / "corpus"
    cdir.mkdir()
    (cdir / "graph.py").write_text("print('ok')\n", encoding="utf-8")
    for raw in ("records.jsonl", "edges.jsonl", "history.jsonl", "series.jsonl"):
        (cdir / raw).write_text("", encoding="utf-8")

    room = Path(rnd._room(str(tmp_path), 1, 1, "SCIENTIST", str(cdir)))

    assert (room / "graph.py").is_symlink()
    assert sorted(p.name for p in room.iterdir()) == ["graph.py"]

    k = reader.Knowledge(
        records=[], edges=[], source="fixture", at="2026-11-27T00:00:00Z",
        per_kind={}, legend=reader.LEGEND, corpus_path=str(cdir))
    seen: List[str] = []

    def fake_run(bench, current, cwd, **kwargs):
        seen.extend(current.corpus_instructions())
        return _Session("SCIENTIST", _done("SCIENTIST"))

    rnd._take_turn(fake_run, _B(), k, str(room),
                   rnd._Pending("SCIENTIST", "", "go", "", ""), "", False)
    joined = "\n".join(seen)
    assert "python graph.py clusters" in joined
    assert str(cdir) not in joined


def test_resuming_fronts_tells_researcher_which_fronts_are_sealed_in_this_round(
        bench) -> None:
    b = bench([_Session(
        "RESEARCHER",
        _done("RESEARCHER", searched=["live check — 1 hit"]),
        looked_outward=1)])
    rnd.work(_B(), _K(), "/tmp", resume=("Issue#876",))

    assert len(b.calls) == 1
    role, kwargs = b.calls[0]
    assert role == "RESEARCHER"
    assert "Resuming ONLY sealed research front Issue#876" in kwargs["task"]
    assert "strictly [Issue#876]" in kwargs["task"]


def test_resuming_at_planner_with_completed_literature_closes_cleanly(
        bench) -> None:
    b = bench([
        _asks("PLANNER", "CODER", because="run paired check", front="Issue#876",
              fronts=()),
        _Session("CODER", _asks(
            "CODER", "CRITIC", because="review run", front="Issue#876",
            fronts=()),
            moves=(Move(kind="SandboxRun", text="exit 0 in 0.01s"),)),
        _asks("CRITIC", "SCIENTIST", because="integrate Issue#876",
              front="Issue#876", fronts=(), findings=[Finding(
                  claim="verified run separates rivals",
                  checked=True,
                  could_have_failed="control moves with treatment",
                  front="Issue#876")]),
        _done("SCIENTIST", fronts=(), findings=[Finding(
            claim="integrated Issue#876",
            checked=True,
            could_have_failed="control moves with treatment",
            front="Issue#876",
            filed=("Belief#643",))]),
    ])
    r = rnd.work(_B(), _K(), "/tmp", resume=("Issue#876",),
                 resume_role="PLANNER", resume_literature=True,
                 resume_carried='{"role":"RESEARCHER"}')

    assert r.complete
    assert [t.role for t in r.turns] == ["PLANNER", "CODER", "CRITIC", "SCIENTIST"]
    assert r.fronts[0].literature and r.fronts[0].executed
    assert r.fronts[0].reviewed and r.fronts[0].integrated
    assert "at PLANNER" in b.calls[0][1]["task"]
    assert b.calls[0][1]["carried"] == '{"role":"RESEARCHER"}'


def test_coder_planner_failure_escalates_to_scientist_for_mechanism_audit_and_pivot(
        bench) -> None:
    b = bench([
        # Attempt 1: CODER fails -> PLANNER gets re-frame note
        _Session("CODER", _asks("CODER", "PLANNER", because="v1 failed", front="Issue#876", fronts=())),
        _asks("PLANNER", "CODER", because="run v2", front="Issue#876", fronts=()),
        # Attempt 2: CODER fails -> PLANNER gets re-frame note
        _Session("CODER", _asks("CODER", "PLANNER", because="v2 failed", front="Issue#876", fronts=())),
        _asks("PLANNER", "CODER", because="run v3", front="Issue#876", fronts=()),
        # Attempt 3: CODER fails -> PLANNER asks CODER again -> intercepted & routed to SCIENTIST
        _Session("CODER", _asks("CODER", "PLANNER", because="v3 failed", front="Issue#876", fronts=())),
        _asks("PLANNER", "CODER", because="run v4", front="Issue#876", fronts=()),
        # SCIENTIST audits mechanism (no pre-set blocker!) and pivots to revised PLANNER -> CODER -> CRITIC -> SCIENTIST
        _asks("SCIENTIST", "PLANNER", because="revised mechanism v2", front="Issue#876", fronts=()),
        _asks("PLANNER", "CODER", because="test revised mechanism", front="Issue#876", fronts=()),
        _Session("CODER", _asks("CODER", "CRITIC", because="review revised mechanism", front="Issue#876", fronts=()),
                 moves=(Move(kind="SandboxRun", text="exit 0 in 0.01s"),)),
        _asks("CRITIC", "SCIENTIST", because="cleared revised mechanism", front="Issue#876", fronts=(),
              findings=[Finding(claim="revised mechanism passed", checked=True,
                                could_have_failed="baseline matched", front="Issue#876")]),
        _done("SCIENTIST", fronts=(), findings=[Finding(
            claim="integrated revised mechanism", checked=True,
            could_have_failed="baseline matched", front="Issue#876", filed=("Belief#700",))]),
    ])
    r = rnd.work(_B(), _K(), "/tmp", resume=("Issue#876",),
                 resume_role="CODER", resume_literature=True, turns=16)

    assert r.complete
    roles = [t.role for t in r.turns]
    assert roles == [
        "CODER", "PLANNER", "CODER", "PLANNER", "CODER", "PLANNER",
        "SCIENTIST", "PLANNER", "CODER", "CRITIC", "SCIENTIST",
    ]
    # PLANNER got re-frame note on its first revision after CODER attempt #1
    assert "diff every variable" in b.calls[1][1]["task"]
    assert "Scientist's sealed goal" in b.calls[1][1]["task"]
    # SCIENTIST got mechanism-audit prompt instead of a pre-filled blocker
    assert "Audit whether the underlying hypothesis, mechanism, or formulation" in b.calls[6][1]["task"]
    assert not r.fronts[0].blocker
    assert r.fronts[0].reviewed and r.fronts[0].integrated
