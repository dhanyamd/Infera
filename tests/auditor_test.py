"""The auditor, pinned.

Three reliability failures are checked here, and the reason there are
three rather than one is the finding that motivates the whole file: each
of them HIDES the others. A referee can be perfectly repeatable and
still decide on position. One that never reports phantom movement can
still flip on everything else. Reporting any single number licenses
confidence the set would have refused.

The fourth property pinned is the absence of a threshold, which is the
thing most likely to be added by someone trying to be helpful.
"""

from __future__ import annotations

import inspect

from lab import auditor, standard
from lab.auditor import apart, audit, pool
from lab.contracts import Verdict


RUNGS = {m: standard.standards()[m].names() for m in standard.METRICS}


def v(metric: str, left: str, right: str) -> Verdict:
    return Verdict(metric=metric, standard="s", thought="read it",
                   left_state=left, right_state=right)


def state(metric: str, n: int) -> str:
    return RUNGS[metric][n]


# ═══════════════════════ DISTANCE IS DERIVED, NOT ASKED FOR


def test_distance_comes_off_the_standard_not_out_of_prose() -> None:
    """The standard is an ordered closed vocabulary, so how far apart two
    graphs are is a FACT about the names the referee chose. No field had
    to be added to carry it and nothing reads `direction`, which is
    prose and would have to be guessed at."""
    assert apart(v("DISCOVERY", state("DISCOVERY", 0), state("DISCOVERY", 4))) == 4
    assert apart(v("DISCOVERY", state("DISCOVERY", 4), state("DISCOVERY", 0))) == -4
    assert apart(v("DISCOVERY", state("DISCOVERY", 2), state("DISCOVERY", 2))) == 0

    src = inspect.getsource(auditor)
    assert ".direction" not in src, (
        "the auditor is reading the referee's prose; a comparable number "
        "was already available from the state names")


def test_off_standard_vocabulary_is_surfaced_and_not_averaged_in() -> None:
    """A referee naming a state the standard does not have has answered a
    different question. Folding that into a reliability figure would
    make it look better the more often it happened."""
    assert apart(v("DISCOVERY", "brilliant", "superb")) is None
    rel = audit(identical=[v("DISCOVERY", "brilliant", "superb")]
                ).by_metric["DISCOVERY"]
    assert rel.off_standard == 1
    assert rel.phantom_movement() is None, (
        "an unusable reading must not produce a reliability number")
    assert "off-standard" in rel.render()


def test_an_unusable_reading_does_not_flatter_the_denominator() -> None:
    """A real bug, found by running it.

    `identical_pairs` was incremented before the reading was checked, so
    an off-standard verdict could never reach the numerator but still
    swelled the denominator — pushing the phantom rate DOWN and making a
    referee that used the wrong vocabulary look MORE reliable than one
    that answered the question.
    """
    rel = audit(identical=[
        v("DISCOVERY", "brilliant", "superb"),
        v("DISCOVERY", state("DISCOVERY", 0), state("DISCOVERY", 4)),
    ]).by_metric["DISCOVERY"]
    assert rel.identical_pairs == 1, "only the usable reading is a pair"
    assert rel.off_standard == 1
    assert rel.phantom_movement() == 1.0, (
        "one usable pair, and it reported phantom movement — 100%, not the "
        "50% an inflated denominator would have reported")


# ═══════════════════════ THE THREE FAILURES, SEPARATELY


def test_phantom_movement_is_the_cheapest_and_most_damning_check() -> None:
    """A graph compared against itself has not moved. One reading
    settles it: no second model call, no ground truth, no
    interpretation."""
    broken = audit(identical=[v("DISCOVERY", state("DISCOVERY", 1),
                                state("DISCOVERY", 3))]).by_metric["DISCOVERY"]
    assert broken.phantom_movement() == 1.0

    sound = audit(identical=[v("DISCOVERY", state("DISCOVERY", 1),
                               state("DISCOVERY", 1))]).by_metric["DISCOVERY"]
    assert sound.phantom_movement() == 0.0


def test_position_bias_is_checked_as_a_mirror_not_as_a_preference() -> None:
    """2026 judges reversed the DIRECTION of position bias, so a check
    written against first-position preference clears a judge that is
    still deciding on slot. What is measured is whether the verdict
    followed the CONTENT: swap the sides and it must mirror."""
    left, right = state("SUBSTANCE", 0), state("SUBSTANCE", 2)
    proper = audit(swaps=[(v("SUBSTANCE", left, right),
                           v("SUBSTANCE", right, left))])
    assert proper.by_metric["SUBSTANCE"].position_bias() == 0.0

    # Same verdict both times: the sides changed and the answer did not.
    stuck = audit(swaps=[(v("SUBSTANCE", left, right),
                          v("SUBSTANCE", left, right))])
    assert stuck.by_metric["SUBSTANCE"].position_bias() == 1.0

    # Biased the OTHER way — still caught, because the test is the mirror.
    other = audit(swaps=[(v("SUBSTANCE", right, left),
                          v("SUBSTANCE", right, left))])
    assert other.by_metric["SUBSTANCE"].position_bias() == 1.0


def test_flip_rate_ignores_prose_and_compares_the_verdict() -> None:
    """Two readings of the same pair will always word their reasoning
    differently without the verdict having changed, so `thought` is not
    compared. The states and the derived distance are."""
    a, b = state("COVERAGE", 1), state("COVERAGE", 3)
    same = Verdict(metric="COVERAGE", standard="s", thought="one wording",
                   left_state=a, right_state=b)
    also = Verdict(metric="COVERAGE", standard="s", thought="quite another",
                   left_state=a, right_state=b)
    assert audit(repeats=[(same, also)]).by_metric["COVERAGE"].flip_rate() == 0.0

    moved = v("COVERAGE", a, state("COVERAGE", 2))
    assert audit(repeats=[(same, moved)]
                 ).by_metric["COVERAGE"].flip_rate() == 1.0


def test_each_number_is_reported_because_it_hides_the_others() -> None:
    """The finding the file exists for. A referee that is perfectly
    repeatable and still decides on position would pass a test-retest
    check alone, and reporting that alone licenses confidence the pair
    would have refused."""
    left, right = state("CALIBRATION", 0), state("CALIBRATION", 3)
    repeatable_but_biased = audit(
        repeats=[(v("CALIBRATION", left, right),
                  v("CALIBRATION", left, right))],
        swaps=[(v("CALIBRATION", left, right),
                v("CALIBRATION", left, right))])
    rel = repeatable_but_biased.by_metric["CALIBRATION"]
    assert rel.flip_rate() == 0.0, "perfectly repeatable"
    assert rel.position_bias() == 1.0, "and entirely position-driven"
    out = rel.render()
    assert "flip" in out and "position" in out, (
        "both must appear on the same line, or one gets quoted alone")


# ═══════════════════════ CHANCE-CORRECTED, OR NOT REPORTED


def test_raw_agreement_is_never_reported() -> None:
    """Two referees who both say "no movement" most of the time agree
    most of the time while discriminating nothing, so a raw figure
    overstates discrimination by however often the common answer comes
    up."""
    flat = [(v("DISCOVERY", state("DISCOVERY", 0), state("DISCOVERY", 0)),
             v("DISCOVERY", state("DISCOVERY", 0), state("DISCOVERY", 0)))] * 9
    one_real = [(v("DISCOVERY", state("DISCOVERY", 0), state("DISCOVERY", 3)),
                 v("DISCOVERY", state("DISCOVERY", 0), state("DISCOVERY", 1)))]
    rel = audit(repeats=flat + one_real).by_metric["DISCOVERY"]

    assert rel.agreed_on_repeat / rel.repeated_pairs == 0.9, (
        "raw agreement is 90% and means almost nothing here")
    kappa = rel.agreement()
    assert kappa is not None and kappa < 0.9, (
        f"chance-corrected agreement must be well below the raw 90%; got "
        f"{kappa}")
    assert "raw is not reported" in audit(repeats=flat).report()


def test_chance_comes_from_the_answers_actually_given() -> None:
    """Not from an assumption about how many answers exist. A referee
    that says "no movement" nine times in ten agrees with itself nine
    times in ten by chance alone, and a correction assuming a uniform
    spread would credit that as discrimination."""
    flat = [(v("DISCOVERY", state("DISCOVERY", 0), state("DISCOVERY", 0)),
             v("DISCOVERY", state("DISCOVERY", 0), state("DISCOVERY", 0)))] * 10
    rel = audit(repeats=flat).by_metric["DISCOVERY"]
    assert rel.expected_by_chance == 1.0, (
        "one answer given every time means chance agreement is total")
    assert rel.agreement() is None, (
        "with no variation there is nothing above chance to measure, and a "
        "number here would be a division by zero dressed as reliability")


# ═══════════════════════════ NO THRESHOLD, EVER


def test_the_audit_refuses_to_say_good_enough() -> None:
    """The thing most likely to be added by someone being helpful.

    How reliable a reading must be before a climb is believable depends
    entirely on what the climb is for, so a cut-off here would be a
    number somebody chose standing in for a judgement nobody made.
    """
    src = inspect.getsource(auditor)
    for banned in ("0.6", "0.7", "0.8", "0.05", "RELIABLE", "acceptable",
                   "passes", "good_enough", "threshold ="):
        assert banned not in src, f"a cut-off appeared: {banned!r}"

    fields = set(auditor.Reliability.model_fields)
    for verdict in ("verdict", "reliable", "usable", "grade", "score",
                    "passed", "ok"):
        assert verdict not in fields, (
            f"Reliability can carry {verdict!r}, which makes it a judgement")

    assert "No threshold is applied" in audit().report()


def test_a_metric_never_measured_says_so() -> None:
    """Silence is not reliability. An unmeasured referee must read as
    unmeasured, never as sound."""
    out = audit().report()
    for metric in standard.METRICS:
        assert f"{metric:<12}not measured" in out


def test_the_audit_carries_the_standard_it_was_taken_against() -> None:
    """Reliability figures are only comparable across rounds that were
    read against the same standards."""
    assert standard.fingerprint() in audit().report()


# ═══════════════════════ POOLED, BECAUSE ONE ROUND CANNOT


def test_one_rounds_budget_cannot_produce_a_usable_kappa() -> None:
    """The degeneracy that made the statistic worthless, stated.

    `_reliability` buys ONE repeat pair per metric per round, so chance is
    estimated from two observations: agree and it returns 1.0, so
    `agreement()` refuses to divide; disagree and it returns 0.5 against
    observed 0, so kappa is exactly -1.0. Those were the only two outputs a
    campaign could ever print, whatever the referee actually did.
    """
    agreed = audit(repeats=[(v("DISCOVERY", state("DISCOVERY", 0),
                               state("DISCOVERY", 0)),
                             v("DISCOVERY", state("DISCOVERY", 0),
                               state("DISCOVERY", 0)))]).by_metric["DISCOVERY"]
    assert agreed.agreement() is None
    assert agreed.chance_is_degenerate(), (
        "a single pair must be reported as too thin, not as a number")
    assert "thin" in agreed.render()

    split = audit(repeats=[(v("DISCOVERY", state("DISCOVERY", 0),
                              state("DISCOVERY", 1)),
                            v("DISCOVERY", state("DISCOVERY", 0),
                              state("DISCOVERY", 3)))]).by_metric["DISCOVERY"]
    assert split.agreement() == -1.0, "the other of the only two outputs"
    assert split.chance_is_degenerate()


def test_pooling_rounds_turns_it_into_a_real_estimate() -> None:
    """Rates pool by addition; chance is RE-ESTIMATED from the merged tally
    rather than averaged, because the average of two chance estimates is not
    the chance estimate of the merged sample."""
    rounds = [
        audit(identical=[v("DISCOVERY", state("DISCOVERY", 0),
                           state("DISCOVERY", 0))],
              repeats=[(v("DISCOVERY", state("DISCOVERY", 0), state("DISCOVERY", a)),
                        v("DISCOVERY", state("DISCOVERY", 0), state("DISCOVERY", b)))])
        for a, b in ((0, 0), (1, 3), (2, 2), (0, 0))
    ]
    assert all(r.by_metric["DISCOVERY"].chance_is_degenerate() for r in rounds)

    merged = pool(rounds).by_metric["DISCOVERY"]
    assert not merged.chance_is_degenerate()
    assert merged.repeated_pairs == 4
    assert merged.identical_pairs == 4, "rates pool by addition"
    kappa = merged.agreement()
    assert kappa is not None and -1.0 < kappa < 1.0, (
        f"a pooled kappa must be a real estimate, not an endpoint; got {kappa}")
    assert f"n={merged.repeated_pairs}" in merged.render(), (
        "what the kappa rests on must travel with it")


def test_pooling_keeps_off_standard_out_of_every_rate() -> None:
    """A referee cannot improve its own reliability figure by using the
    wrong vocabulary more often."""
    merged = pool([
        audit(identical=[v("DISCOVERY", "brilliant", "superb")]),
        audit(identical=[v("DISCOVERY", state("DISCOVERY", 0),
                           state("DISCOVERY", 2))]),
    ]).by_metric["DISCOVERY"]
    assert merged.off_standard == 1
    assert merged.identical_pairs == 1, "only the usable reading is a pair"
    assert merged.phantom_movement() == 1.0


def test_pooling_nothing_is_not_an_error() -> None:
    assert pool([]).by_metric == {}
    assert pool([None]).by_metric == {}


def test_a_pooled_audit_says_when_the_standard_moved_under_it() -> None:
    """Pooling readings taken against different standards would hide the
    one thing the fingerprint exists to surface."""
    a = audit(identical=[v("DISCOVERY", state("DISCOVERY", 0),
                           state("DISCOVERY", 0))])
    b = audit(identical=[v("DISCOVERY", state("DISCOVERY", 0),
                           state("DISCOVERY", 0))])
    b.standard = "deadbeefdeadbeef"
    assert "MIXED" in pool([a, b]).standard
