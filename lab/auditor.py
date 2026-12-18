"""Measures whether the referees can be believed.

WHY THIS EXISTS AT ALL

Every number this system reports is a model's reading, and the research on
model judges says plainly that a reading is not a measurement until its
reliability is known:

  Pairwise verdicts flip on identical re-runs, and this has not improved across
  model generations. A verdict you cannot reproduce is an opinion with a
  timestamp.

  Order decides a large share of matched comparisons — and 2026 judges reversed
  the DIRECTION of that bias, so a check written against first-position
  preference now clears a judge that is still deciding on slot.

  High test-retest reliability coexists with substantial position bias. Each
  one hides the other, so reporting either alone is worse than reporting
  neither: it licenses confidence the pair would have refused.

  Raw agreement overstates discrimination badly, because two referees who both
  say "no movement" most of the time agree most of the time while
  discriminating nothing.

So the four verdicts are not the end of the measurement. This is.

IT IS NOT AN AGENT, AND THAT IS THE POINT

There is no charter here and nothing to prompt. Auditing reliability is
arithmetic over verdicts the referees already produced — whether a referee
reported movement between a graph and itself, whether its verdict inverted when
the sides were exchanged, whether it said the same thing twice.

Every one of those has an answer rather than an opinion, and the standard supplies
the last piece: states are an ORDERED, CLOSED vocabulary, so "how far apart" is
`position(right) - position(left)` — a signed integer derived from the names the
referee itself chose. Nothing parses a referee's prose, and no field had to be
added to carry it.

WHAT IT REFUSES TO DO

Say whether a referee is good enough. There is no threshold here, deliberately.
A cut-off would be a number somebody chose, applied to a question — how
reliable must a reading be before a climb is believable — that depends entirely
on what the climb is going to be used for. The audit reports the flip rate, the
position bias, and the chance-corrected agreement, side by side, and a person
decides.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from pydantic import BaseModel

from lab import standard


def apart(verdict: Any) -> Optional[int]:
    """How many states the referee put between the two graphs, signed.

    Derived from the state NAMES the referee chose, because the standard is an
    ordered closed vocabulary and position is therefore a fact about it. That
    is why nothing here reads `direction`, which is prose: a comparable number
    was already available without asking the referee for one or adding a field
    to carry it.

    `None` when either name is not on the standard — which is itself worth
    knowing, since a referee reaching for vocabulary the standard does not have
    has answered a different question, and averaging that in would hide it.
    """
    held = standard.standards().get(verdict.metric)
    if held is None:
        return None
    left = held.position(verdict.left_state)
    right = held.position(verdict.right_state)
    if not left or not right:
        return None
    return right - left


class Reliability(BaseModel):
    """What is known about one referee's readings. Numbers, no verdict."""

    metric: str
    readings: int = 0
    off_standard: int = 0
    """Readings naming a state this standard does not have.

    Reported rather than dropped. A referee using another standard's vocabulary
    has answered the wrong question, and a reliability figure computed over the
    rest while hiding these would look better the more often it happened.
    """

    moved_on_identical: int = 0
    identical_pairs: int = 0
    """The cheapest check available and the most damning.

    A graph compared against itself has not moved. A referee that reports
    movement is measuring something other than the corpus, and one reading
    settles it — no second model call, no ground truth, no interpretation.
    """

    inverted_on_swap: int = 0
    swapped_pairs: int = 0
    """Whether exchanging the sides inverted the verdict, as it must.

    This is the position-bias measurement, and it is checked in BOTH directions
    on purpose: 2026 judges reversed the direction of the bias, so a check
    written against first-position preference clears a judge that is still
    deciding on slot. What is measured is whether the verdict FOLLOWED THE
    CONTENT, not which side it favoured.
    """

    agreed_on_repeat: int = 0
    repeated_pairs: int = 0
    """Test-retest: the same pair, same order, read twice.

    Reported alongside the swap, never instead of it. High test-retest coexists
    with substantial position bias, so either alone licenses confidence the
    pair would have refused.
    """

    answers: Dict[str, int] = {}
    """How often each distance was actually given, pooled over every reading.

    THE CHANCE CORRECTION NEEDS A DISTRIBUTION, AND ONE ROUND CANNOT SUPPLY ONE.

    `expected_by_chance` is estimated from how often each answer was given, and
    `_reliability` yields exactly ONE repeat pair per metric per round. Two
    observations is a degenerate sample: if they agree the estimator returns
    1.0 and `agreement()` refuses to divide, and if they disagree it returns
    0.5 with observed agreement 0, so kappa is exactly -1.0. Those were the
    only two values a campaign could ever print — a statistic that looked like
    a measurement and could not carry information.

    So the tally is kept rather than only the summary, which makes two things
    possible that were not: chance can be estimated from every reading a
    campaign has taken instead of from the two in front of it, and two audits
    can be pooled at all. `pool` does the merging.
    """

    expected_by_chance: float = 0.0

    def pairs_behind_agreement(self) -> int:
        """How many repeat pairs the chance estimate rests on.

        Reported beside kappa rather than used as a cut-off. There is no
        threshold here — but a kappa computed from one pair is worthless for a
        reason a reader cannot see in the number itself, so the number it rests
        on travels with it.
        """
        return self.repeated_pairs

    def flip_rate(self) -> Optional[float]:
        """How often an identical re-reading disagreed with itself."""
        if not self.repeated_pairs:
            return None
        return 1.0 - self.agreed_on_repeat / self.repeated_pairs

    def position_bias(self) -> Optional[float]:
        """How often exchanging the sides failed to invert the verdict."""
        if not self.swapped_pairs:
            return None
        return 1.0 - self.inverted_on_swap / self.swapped_pairs

    def phantom_movement(self) -> Optional[float]:
        """How often a graph was said to have moved from itself."""
        if not self.identical_pairs:
            return None
        return self.moved_on_identical / self.identical_pairs

    def agreement(self) -> Optional[float]:
        """Chance-corrected agreement on repeats, or `None` if unmeasured.

        Raw agreement is not reported anywhere, and that is the point: two
        referees who both say "no movement" most of the time agree most of the
        time while discriminating nothing, so a raw figure overstates
        discrimination by however often the common answer comes up.

        The correction is the standard one — observed agreement less what
        chance would have produced, over the room left above chance. It is a
        definition rather than a parameter, and no cut-off is applied to the
        result.
        """
        if not self.repeated_pairs:
            return None
        observed = self.agreed_on_repeat / self.repeated_pairs
        chance = self.expected_by_chance
        if chance >= 1.0:
            return None
        return (observed - chance) / (1.0 - chance)

    def chance_is_degenerate(self) -> bool:
        """Whether the tally is too thin for the correction to mean anything.

        Not a quality threshold — the audit refuses those, and deliberately.
        This is estimator validity: with a single repeat pair the chance
        estimate can only come out 1.0 or 0.5, so kappa can only come out
        `None` or exactly -1.0 whatever the referee did. Saying so is the
        honest report; printing -1.0 beside three real numbers is not.
        """
        return sum(self.answers.values()) < 4

    def render(self) -> str:
        def pct(v: Optional[float]) -> str:
            return "     —" if v is None else f"{v * 100:5.1f}%"

        kappa = self.agreement()
        if self.chance_is_degenerate():
            shown = "  thin"
        elif kappa is None:
            shown = "    —"
        else:
            shown = f"{kappa:5.2f}"
        return (f"  {self.metric:<12}"
                f"phantom {pct(self.phantom_movement())}   "
                f"flip {pct(self.flip_rate())}   "
                f"position {pct(self.position_bias())}   "
                f"agreement {shown} (n={self.pairs_behind_agreement()})"
                + (f"   [{self.off_standard} off-standard]" if self.off_standard
                   else ""))


class Audit(BaseModel):
    """Reliability for every referee that was measured."""

    standard: str
    by_metric: Dict[str, Reliability] = {}

    def report(self) -> str:
        lines = [f"reliability against standard {self.standard}",
                 "  phantom = movement reported between a graph and itself",
                 "  flip    = disagreement between identical re-readings",
                 "  position= verdicts that did NOT invert when sides swapped",
                 "  agreement = chance-corrected; raw is not reported",
                 ""]
        for metric in standard.METRICS:
            rel = self.by_metric.get(metric)
            lines.append(rel.render() if rel else
                         f"  {metric:<12}not measured")
        lines.append("")
        lines.append("  No threshold is applied. How reliable a reading must "  # pyright: ignore[reportImplicitStringConcatenation]
                     "be before a climb is believable depends on what the "
                     "climb is for, and that is a person's call.")
        return "\n".join(lines)


def _same(a: Any, b: Any) -> bool:
    """Whether two verdicts said the same thing about the same pair.

    Compared on the states and the derived distance — the parts with a closed
    vocabulary. Not on `thought`, which is prose and will differ between any
    two readings without the verdict having changed at all.
    """
    return (a.left_state.strip().lower() == b.left_state.strip().lower()
            and a.right_state.strip().lower() == b.right_state.strip().lower()
            and apart(a) == apart(b))


def _inverted(a: Any, b: Any) -> bool:
    """Whether exchanging the sides inverted the verdict, as it must.

    The content did not change, so a referee reading content rather than
    position must return the mirror image: the distance negates and the states
    trade places. Checked as the mirror rather than as a preferred direction,
    because the bias has been observed running both ways.
    """
    one, two = apart(a), apart(b)
    if one is None or two is None:
        return False
    return (one == -two
            and a.left_state.strip().lower() == b.right_state.strip().lower()
            and a.right_state.strip().lower() == b.left_state.strip().lower())


def audit(*, identical: Sequence[Any] = (),
          swaps: Sequence[Tuple[Any, Any]] = (),
          repeats: Sequence[Tuple[Any, Any]] = ()) -> Audit:
    """Measure reliability from readings the referees already produced.

    Three inputs, each answering a different question that the others cannot:

    `identical` — verdicts from showing a referee the SAME graph as both sides.
    One reading settles whether it reports movement that cannot exist. The
    cheapest check in the system and the only one needing no second call.

    `swaps` — the same pair read twice with the sides exchanged. Measures
    whether the verdict followed the content or the slot.

    `repeats` — the same pair, same order, read twice. Measures flip rate.

    Nothing is weighted together and nothing is scored. The three numbers are
    reported side by side because each hides the others: a referee can be
    perfectly repeatable and still decide on position, and one that never
    reports phantom movement can still flip on everything else.
    """
    out = Audit(standard=standard.fingerprint())
    counted: set = set()

    def row(metric: str) -> Reliability:
        return out.by_metric.setdefault(metric, Reliability(metric=metric))

    def tally(rel: Reliability, *verdicts: Any) -> None:
        """Count each verdict ONCE, however many checks it appears in.

        `_reliability` hands the identical reading's verdicts over as `identical`
        and again as the first half of each `repeats` pair, because they are
        the same reading serving two different questions. `readings` was
        incremented per appearance, so two model calls reported as three and
        the figure drifted further the more checks a verdict took part in.
        Deduplicated on identity: the same object counted once, two distinct
        readings counted twice even when they say the same thing.
        """
        for verdict in verdicts:
            if id(verdict) not in counted:
                counted.add(id(verdict))
                rel.readings += 1

    for verdict in identical:
        rel = row(verdict.metric)
        tally(rel, verdict)
        distance = apart(verdict)
        if distance is None:
            # Counted as off-standard and NOT as a measured pair. Incrementing
            # the denominator here was a real bug: an unusable reading cannot
            # contribute to the numerator, so every off-standard verdict pushed
            # the phantom rate DOWN and a referee reaching for vocabulary the
            # standard does not have came out looking more reliable than one
            # that answered the question.
            rel.off_standard += 1
            continue
        rel.identical_pairs += 1
        if distance != 0:
            rel.moved_on_identical += 1

    for first, second in swaps:
        rel = row(first.metric)
        tally(rel, first, second)
        if apart(first) is None or apart(second) is None:
            rel.off_standard += 1
            continue
        rel.swapped_pairs += 1
        if _inverted(first, second):
            rel.inverted_on_swap += 1

    seen: Dict[str, List[Optional[int]]] = {}
    for first, second in repeats:
        rel = row(first.metric)
        tally(rel, first, second)
        if apart(first) is None or apart(second) is None:
            rel.off_standard += 1
            continue
        rel.repeated_pairs += 1
        if _same(first, second):
            rel.agreed_on_repeat += 1
        seen.setdefault(first.metric, []).extend([apart(first), apart(second)])

    # Chance agreement, from how often each answer was actually given rather
    # than from an assumption about how many answers there are. A referee that
    # says "no movement" nine times in ten agrees with itself nine times in ten
    # by chance alone, and a correction that assumed a uniform spread would
    # credit that as discrimination.
    for metric, answers in seen.items():
        rel = out.by_metric[metric]
        for a in answers:
            if a is None:
                continue
            key = str(a)
            rel.answers[key] = rel.answers.get(key, 0) + 1
        _recompute_chance(rel)
    return out


def _recompute_chance(rel: Reliability) -> None:
    """Chance agreement, from the tally of answers actually given.

    Not from an assumption about how many answers exist: a referee that says
    "no movement" nine times in ten agrees with itself nine times in ten by
    chance alone, and a correction assuming a uniform spread would credit that
    as discrimination.

    Driven off `answers` so that a pooled tally and a single round's tally go
    through the identical arithmetic — the pooling cannot drift from the
    estimate it feeds.
    """
    total = sum(rel.answers.values())
    if not total:
        rel.expected_by_chance = 0.0
        return
    rel.expected_by_chance = sum((n / total) ** 2 for n in rel.answers.values())


def pool(audits: Sequence[Audit]) -> Audit:
    """Every audit a campaign has taken, as one.

    THE MEASUREMENT THAT ONE ROUND CANNOT MAKE. `_reliability` buys one repeat
    pair per metric per round, and the chance correction needs a distribution
    of answers rather than two of them — so a per-round kappa is degenerate by
    construction and a pooled one is not. Flip rate, position bias and phantom
    movement are rates and pool by simple addition; chance is re-estimated from
    the merged tally rather than averaged, because averaging two chance
    estimates is not the chance estimate of the merged sample.

    Off-standard readings pool too. They are counted and never folded into a
    rate, so a referee reaching for vocabulary the standard does not have
    cannot improve its own reliability figure by doing it more often.
    """
    kept = [a for a in audits if a is not None]
    if not kept:
        return Audit(standard=standard.fingerprint())

    fingerprints = {a.standard for a in kept}
    out = Audit(standard=kept[-1].standard if len(fingerprints) == 1
                else "MIXED — " + ", ".join(sorted(fingerprints)))
    for one in kept:
        for metric, rel in (one.by_metric or {}).items():
            into = out.by_metric.setdefault(metric, Reliability(metric=metric))
            into.readings += rel.readings
            into.off_standard += rel.off_standard
            into.moved_on_identical += rel.moved_on_identical
            into.identical_pairs += rel.identical_pairs
            into.inverted_on_swap += rel.inverted_on_swap
            into.swapped_pairs += rel.swapped_pairs
            into.agreed_on_repeat += rel.agreed_on_repeat
            into.repeated_pairs += rel.repeated_pairs
            for key, n in (rel.answers or {}).items():
                into.answers[key] = into.answers.get(key, 0) + n
    for rel in out.by_metric.values():
        _recompute_chance(rel)
    return out
