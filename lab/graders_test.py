"""The referees, pinned.

The line this file guards is the one that took an argument to get right:
CODE ESTABLISHES FACTS AND DOES ARITHMETIC, THE MODEL MAKES EVERY
JUDGEMENT. The design this borrows from refuses candidates in code before
any model call -- cheaper, and also code grading, because something has
decided that an unresolvable citation disqualifies a finding. Here the
referee is told the citation does not resolve and decides what it costs.

So the tests below mostly assert that code did NOT decide something.
"""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from lab import contracts, graders, standard
from lab.contracts import Call, Finding, Report, Verdict


class _K:
    """A corpus with two rows, enough to resolve handles and quotes."""

    records = [
        {"kind": "Paper", "seq": 7,
         "description": "All measurements derive from the single calibration "
                        "described in Section 2."},
        {"kind": "Belief", "seq": 9, "title": "X raises Y under Z"},
    ]

    def record(self, rid: object) -> None:
        return None

    def handles(self) -> dict:
        return {}


def _finding(**over: object) -> Finding:
    base = dict(claim="c", checked=True, could_have_failed="a null result")
    base.update(over)
    return Finding(**base)  # type: ignore[arg-type]


def _report(*findings: Finding) -> Report:
    return Report(role="SCIENTIST", thought="t", done=True,
                  findings=list(findings))


def _verdict(**over: object) -> Verdict:
    base = dict(metric="DISCOVERY", standard="abc", thought="read both",
                left_state="nothing new", right_state="consolidations only",
                direction="right is one state above left")
    base.update(over)
    return Verdict(**base)  # type: ignore[arg-type]


# ═══════════════════════ FACTS, AND ONLY FACTS


def test_a_fabricated_handle_is_caught_for_free() -> None:
    """A citation to a row that is not there is the cheapest way for a
    round to look well-evidenced, and it costs one lookup to catch.
    `Handle` validates SHAPE at the contract boundary and cannot know
    about existence; this is where existence is established."""
    found = graders.facts(_K(), [_report(
        _finding(stands_on=["Paper#7"], argues_against=["Belief#404"]))])
    existence = {f.about: f.holds for f in found
                 if f.asked == "does this row exist?"}
    assert existence == {"Paper#7": True, "Belief#404": False}


def test_a_quote_is_matched_through_rewrapping() -> None:
    """Either the sentence is in the record or it is not -- a substring
    test, which is why it is code and not a brief. Compared on
    normalised whitespace, because a quote re-wrapped by an editor is
    still the same sentence and failing it for a newline would teach the
    agent to distrust the check."""
    rewrapped = ("All measurements derive from the single\n   calibration "
                 "described in Section 2.")
    found = graders.facts(_K(), [_report(
        _finding(quote=rewrapped, stands_on=["Paper#7"]))])
    verbatim = [f for f in found if f.asked == "is the quote verbatim?"]
    assert len(verbatim) == 1 and verbatim[0].holds
    assert "found in Paper#7" in verbatim[0].says


def test_a_quote_in_no_cited_source_is_reported_as_such() -> None:
    """The subtlest fabrication available: a real identifier, real
    authors, and a sentence the source does not contain."""
    found = graders.facts(_K(), [_report(
        _finding(quote="The effect reverses above 40 degrees.",
                 stands_on=["Paper#7"]))])
    verbatim = [f for f in found if f.asked == "is the quote verbatim?"]
    assert verbatim and not verbatim[0].holds
    assert "in none of the records" in verbatim[0].says


def test_a_finding_with_no_quote_produces_no_fact_at_all() -> None:
    """Not a failing one. Quoting is optional on purpose -- a finding
    resting on a computation has nothing to quote, and a required field
    gets filled with something irrelevant to satisfy it."""
    found = graders.facts(_K(), [_report(_finding(stands_on=["Paper#7"]))])
    assert not [f for f in found if f.asked == "is the quote verbatim?"]


def test_facts_carry_no_verdict_and_no_score() -> None:
    """The whole distinction. A `Fact` says what holds and what it saw;
    it has no field in which to say what that is worth, so code cannot
    accidentally grade."""
    fields = set(graders.Fact.model_fields)
    assert fields == {"about", "asked", "holds", "says"}
    for banned in ("score", "weight", "severity", "verdict", "penalty",
                   "disqualifies", "refused"):
        assert banned not in fields, (
            f"a Fact can carry {banned!r}, which makes it a judgement")


def test_nothing_is_refused_before_a_referee_sees_it() -> None:
    """The departure from the borrowed design, stated as a test.

    A floor that refuses is cost control AND code grading. Here every
    cited handle -- resolving or not -- reaches the referee, and the
    brief tells it the judgement is its own.
    """
    found = graders.facts(_K(), [_report(
        _finding(stands_on=["Paper#7"], argues_against=["Belief#404"]))])
    assert any(f.about == "Belief#404" for f in found), (
        "the unresolvable citation was dropped instead of reported")
    rendered = graders.prompt("L", "R", found)
    assert "Belief#404" in rendered, (
        "a fact established about a citation must reach the referee")
    assert "Facts, not verdicts" in rendered
    assert "that judgement is not code's to make" in rendered


def test_a_reader_whose_surface_moved_does_not_flood_false_findings() -> None:
    """The reader's shape is the thing here most likely to change, and a
    grader that silently indexed nothing would report every handle as
    unresolved -- turning a refactor into a flood of findings against
    the corpus."""
    class _Empty:
        records: tuple = ()

        def record(self, rid: object) -> None:
            return None

    found = graders.facts(_Empty(), [_report(_finding(stands_on=["Paper#7"]))])
    assert len(found) == 1 and not found[0].holds, (
        "with no index every handle reads unresolved; the honest outcome "
        "is one reported miss, not a silent pass")


# ═══════════════════ ARITHMETIC OVER THE MODEL'S OWN ANSWERS


def test_the_rate_counts_what_the_referee_said() -> None:
    """No threshold, no weighting. Addition over the model's answers."""
    v = _verdict(calls=[
        Call(about="Belief#1", asked="known outside?",
             verdict="no prior statement found", held=True),
        Call(about="Belief#2", asked="known outside?",
             verdict="no prior statement found", held=True),
        Call(about="Belief#3", asked="known outside?",
             verdict="yes, published 2019", held=False),
    ])
    assert v.rate() == (2, 3)


def test_the_rate_never_parses_the_referees_prose() -> None:
    """The first version of `rate()` decided what a call meant by
    checking whether its prose began with "no". That is code
    interpreting a sentence -- it guesses, it is silent when it guesses
    wrong, and it was backwards: "no prior statement found" is a call
    that went the corpus's WAY.

    So `held` is a field the referee sets, and these two calls have
    opposite wording and the same meaning.
    """
    same = _verdict(calls=[
        Call(about="Belief#1", asked="q", verdict="no prior art", held=True),
        Call(about="Belief#2", asked="q", verdict="novel", held=True),
    ])
    assert same.rate() == (2, 2)
    import inspect
    src = inspect.getsource(contracts.Verdict.rate)
    for parse in ("startswith", "lower()", "in verdict", "verdict =="):
        assert parse not in src, (
            f"rate() is reading the referee's prose via {parse!r}")


def test_an_abstention_leaves_the_rate_alone() -> None:
    """An unclear call is excluded from BOTH sides. Scoring it against
    the corpus means a referee having a bad day grades the corpus down,
    and a model outage grades everything to the floor -- which is the
    exact bug that shipped in the system this borrows from, where an
    unparseable judge call returned a zero."""
    v = _verdict(calls=[
        Call(about="Belief#1", asked="q", verdict="no prior statement",
             held=True),
        Call(about="Belief#2", asked="q", verdict="", unclear=True,
             because="no full text available"),
    ])
    assert v.rate() == (1, 1), "the abstention is in neither numerator nor denominator"
    assert v.unclear() == 1, "and is reported separately so it is not invisible"


def test_an_unexplained_abstention_is_refused() -> None:
    """An abstention costs the corpus nothing, so an unexplained one is
    indistinguishable from a referee skipping work."""
    with pytest.raises(ValidationError, match="gives no reason"):
        Call(about="Belief#1", asked="q", verdict="", unclear=True)


def test_the_state_is_never_computed_from_the_rate() -> None:
    """Any mapping between them would be a threshold somebody chose, and
    the states exist so that nobody has to choose one. Two measurements,
    independent, and a disagreement between them is information."""
    import inspect
    src = inspect.getsource(graders) + inspect.getsource(contracts.Verdict)
    for leak in ("left_state =", "right_state =", "if rate", "rate() >",
                 "rate() <", "RUNG_FOR", "THRESHOLD"):
        assert leak not in src, (
            f"{leak!r} suggests a state is being derived from a rate")
    assert "Nothing maps between them" in (contracts.Verdict.__doc__ or "")


def test_a_verdict_must_name_a_state_for_each_side() -> None:
    """The standard is the vocabulary a verdict is expressed in. A verdict
    naming no state cannot be argued with or compared to the next one."""
    with pytest.raises(ValidationError, match="right_state is empty"):
        Verdict(metric="DISCOVERY", standard="a", thought="t",
                left_state="nothing new")


# ═══════════════════════ WHAT THE REFEREE IS TOLD


def test_the_sides_are_unlabelled_and_said_to_be() -> None:
    """A referee that knows which graph came out of a round of work
    finds improvement in it, because that is the implied answer."""
    p = graders.prompt("LEFTBODY", "RIGHTBODY")
    assert "LEFTBODY" in p and "RIGHTBODY" in p
    assert "LABELLED NEUTRALLY" in p
    assert "you should not try to work it out" in p
    assert "may also be the same graph" in p
    # The protocol legitimately says which graph is newer is WITHHELD, so
    # the check is for a label on a side, not for the word appearing at all.
    for leak in ("LEFT is the", "RIGHT is the", "left graph is older",
                 "right is newer", "LEFT (before", "RIGHT (after"):
        assert leak not in p, f"the prompt labels a side: {leak!r}"


def test_the_material_carries_the_graphs_and_not_the_standard() -> None:
    """The referee's split: the standard is its system prompt, the two graphs
    are its material.

    This replaced an ordering assertion inside one concatenated prompt. The
    graphs are the untrusted half — hundreds of kilobytes written by earlier
    rounds of models, and a corpus is where a record claiming to be the
    improved graph would live — so the standard a referee is held to belongs
    on the other side of that boundary.
    """
    import inspect

    p = graders.prompt("LEFTBODY", "RIGHTBODY")
    assert "LEFTBODY" in p and "RIGHTBODY" in p
    for metric in standard.METRICS:
        assert standard.grader(metric) not in p, (
            f"the {metric} standard is concatenated into the material")
    assert "charter=standard.grader(metric)" in inspect.getsource(graders.run), (
        "the referee is never handed its standard as a system prompt")


def test_each_referee_gets_one_standard_and_not_the_others() -> None:
    """Four independent reads mean something; one referee trading standards
    off against each other means nothing."""
    for metric in standard.METRICS:
        held = standard.grader(metric)
        assert f"holding one standard: {metric}" in held
        for other in standard.METRICS:
            if other != metric:
                assert f"holding one standard: {other}" not in held, (
                    f"the {metric} referee can see {other}")


def test_the_referee_is_asked_for_many_small_calls_not_one_big_one() -> None:
    """The reason the evaluation side is shaped this way at all: a
    single holistic judgement drifts between identical readings by more
    than a round of real work moves anything, so it cannot see the climb
    it exists to measure."""
    p = graders.prompt("L", "R")
    assert "Make many small calls rather than one sweeping one" in p
    assert "drifts between identical readings" in p
    assert "Never a score. Never a decimal." in p
    assert '"left_state"' in p, "the Verdict schema is not reaching the prompt"


def test_an_unknown_metric_is_refused_loudly() -> None:
    class _B:
        cli = "fake"

    with pytest.raises(KeyError, match="no such metric"):
        graders.run(_B(), "ELEGANCE", "L", "R", "/tmp")  # type: ignore[arg-type]


# ═══════════════ EVALUATION STAYS OUT OF THE GRAPH


def test_a_verdict_has_nothing_to_file_with() -> None:
    """Structural, not remembered. The referees compare before against
    after, so a verdict written into the corpus means the next round
    grades a corpus containing the last round's grades and the climb
    measures itself."""
    fields = set(Verdict.model_fields) | set(Call.model_fields)
    for fileable in ("filed", "asks", "writes", "produced", "done"):
        assert fileable not in fields, (
            f"a Verdict can carry {fileable!r}, which lets evaluation "
            f"output re-enter the corpus it is a verdict about")


def test_a_reading_records_a_failed_referee_as_unread() -> None:
    """A missing verdict is honest; one invented from a failure would
    quietly become a regression nobody caused."""
    r = graders.Reading(standard="abc")
    r.verdicts["SUBSTANCE"] = _verdict(metric="SUBSTANCE")
    r.broke["COVERAGE"] = "ValueError: the COVERAGE referee declined"
    out = r.report()
    assert "nothing new" in out and "declined" in out
    assert "not read" in out, "the two unrun referees must show as unread"


def test_every_verdict_carries_the_standard_it_was_measured_against() -> None:
    """"DISCOVERY climbed" means nothing unless a reader can tell
    whether the standard moved underneath it."""
    assert "standard" in Verdict.model_fields
    r = graders.Reading(standard=standard.fingerprint())
    assert standard.fingerprint() in r.report()


def test_the_worked_verdict_shape_round_trips() -> None:
    """The schema handed to the referee must accept what a referee would
    plausibly return, or the first real reading is refused at the
    boundary for a reason the prompt caused."""
    blob = json.loads(contracts.schema(Verdict))
    assert set(blob["properties"]) == set(Verdict.model_fields)
    assert Verdict.model_validate(json.loads(_verdict().model_dump_json()))


def test_an_off_standard_reading_is_surfaced_without_the_audit(monkeypatch) -> None:
    """The alarm must not depend on `--reliability`, and it used to.

    A referee naming states the standard does not have places nothing:
    `auditor.apart` resolves both names to position 0 and returns `None`, so
    the campaign trajectory renders an em-dash — indistinguishable from a
    corpus that genuinely held still. The only place it was counted was
    `Reliability.off_standard`, behind a flag that defaults to off, so the
    instrument could stop measuring and nothing said a word.

    `Reading.off_standard` is populated in `read`, which always runs, so the
    failure is loud at `reliability=0` exactly as it is at `reliability=3`.
    """
    invented = Verdict(metric="DISCOVERY", standard=standard.fingerprint(),
                       thought="read both",
                       left_state="paradigm expansion",
                       right_state="foundational breakthrough")
    assert not graders._on_standard(invented)

    note = graders._off_standard_note(invented)
    assert "OFF STANDARD" in note
    assert "must not be read as no movement" in note, (
        "the note has to say what the reading is NOT, or a reader takes the "
        "em-dash at face value")
    for name in standard.standards()["DISCOVERY"].names():
        assert name in note, (
            "the allowed vocabulary must travel with the complaint")

    r = graders.Reading(standard=standard.fingerprint())
    r.verdicts["DISCOVERY"] = invented
    r.off_standard["DISCOVERY"] = note
    assert "OFF STANDARD" in r.report(), (
        "a reading that places nothing must not render as a quiet row")


def test_a_restatement_cannot_shop_for_a_better_verdict() -> None:
    """The re-ask is for the vocabulary only. It must not re-render the
    graphs, because a referee handed the material again is reconsidering
    rather than restating, and a verdict that can be re-rolled is not a
    measurement."""
    import inspect
    src = inspect.getsource(graders._restate)
    assert "left, right" not in src and "shown" not in src, (
        "the restatement is being handed the graphs again")
    for name in standard.standards()["SUBSTANCE"].names():
        assert name not in src, "the states are read off the standard, not inlined"
