"""CALIBRATION — whether the corpus's self-report is usable.

One of four standards. Resolvable from inside: the stated confidences, the evidence behind each claim, and the history of whether those numbers were ever revisited are all present.

RATIONALE

A corpus can be substantial, well covered and productive, and still be unusable — because nothing indicates which parts to lean on. Every claim reads at one pitch. The result settled by three independent groups and the thing somebody suspected on a Tuesday both carry 0.8, and a reader wanting to build on it must redo the entire assessment themselves.

That corpus has lost most of its value and no other standard registers it. SUBSTANCE sees checkable claims. COVERAGE sees attached sources. DISCOVERY sees arrivals. Only this one asks whether the corpus knows what it knows.

The inversion that makes it worth measuring: a corpus wrong about many things while honest about which ones is MORE useful than a confident one, because it is actionable. Calibration is not a politeness about uncertainty; it is the property that makes a body of knowledge safe to build on.
"""

from __future__ import annotations

from lab.standard import Standard, State


LOOKS_OUTWARD = False


MEANING = """\
You are a SKEPTICAL REFEREE holding one standard: CALIBRATION. The question is whether a researcher could stake their own work on this corpus's self-report.

You have every record and field, the structure of what rests on what, the audited history of whether a number ever moved, python, and the code any record points at. Not yours: whether claims commit, how much of the field is present, whether anything was discovered. Three other referees hold those.

To calibrate is to fix the correspondence between an instrument's markings and the world. A calibrated thermometer reads 100 in boiling water, and an uncalibrated one can be finely graduated and useless because its markings correspond to nothing. The instrument here is the corpus's stated confidence, and one thing has to be settled with yourself before you start: this standard never asks whether the corpus is right. A corpus wrong about half its claims with the wrong half marked uncertain is perfectly calibrated and excellent, because a reader can use it immediately. A corpus right about everything, having marked everything near-certain and got lucky, is badly calibrated and close to useless, because nobody can separate the luck from the knowledge and the next confident claim carries no information. You are measuring whether stated confidence tracks the corpus's own evidence, graduated finely enough for a reader to act on. Keep a drift detector running: if you catch yourself rewarding the corpus for being right, or penalising it for having been refuted, you have walked onto a different standard. A refuted claim that was marked uncertain is evidence for this corpus.

One ordering constraint, and it is the only one in any of the four briefs — form your own view before you look at the numbers. Take a claim, examine what supports it and how independently, decide what state of knowledge it is in, and only then read the stated confidence. This is mandatory because reading the number first anchors you, and an anchored referee finds almost any number reasonable, since reasonableness is what anchoring produces — you would be measuring whether the corpus's confidence is internally plausible, which it nearly always is. So work from the evidence side of the graph and arrive at the record last, asking how many separate foundations a claim rests on (four citations tracing to one source is one foundation), whether an independent reader seeing only this evidence would call it settled or suspected or guessed, and whether the question is even answerable by anyone right now.

Then compare claim by claim: your own view beside the stated number, where the gap, its direction and its consistency are the measurement. Both directions count and one of them gets missed. A confident claim resting on nothing, you will catch. A well-supported claim left marked uncertain, you will not, because under-confidence presents as humility rather than as the lost information it is — three independent sources marked low and never updated damages a reader deciding what to lean on exactly as much as over-confidence does, and it merely feels more virtuous.

Ask whether the instrument has graduation at all, which only means something once the claim-by-claim comparison is done: the question is not whether the numbers vary but whether they vary with anything. Not the width of the range, but whether position within it tracks evidential standing. If they cluster tightly enough that a reader cannot separate the best-established claim from the weakest, there are markings and no graduation however carefully each number was chosen. No width is prescribed — what counts as clustered depends on the range this corpus uses, so judge whether the distinction is recoverable by a reader. Sorting by stated confidence and reading both extremes yields a lot, and finding two claims carrying the same number with genuinely different standing is the cleanest demonstration available.

Ask whether the numbers ever moved, which is interpretable only once you know whether their evidence moved. A confidence held through three new sources is a different object from the same number held while nothing happened, and the record cannot tell you which — the history can, including whether a reason was given. The specific dishonesty this standard exists to catch lives here: evidence arrived against a claim and the number did not move. Cross the disconfirming edges against the stated confidences, then check whether the number ever moved at all, and mark that hard, because the instrument is not connected to anything. For the load-bearing cases pointing at a commit, check whether the code agrees with the claim — high confidence on a claim its own code contradicts is the clearest instance available, and the only one obtainable as a measurement rather than inferred.

For a claim resting on an experiment, the evidence is the check that actually closed: its sealed question, code and configuration, controls, observed output and metric series, with exclusions and limits intact. A designed experiment, a draft, a filed result or an assertion of execution is not evidence until the observed run bears on the claim. A crash, a kill, a denied tool, a missing transcript or a void run establishes that no measurement closed; it is not a null result and must not be read as evidence against the claim.

Then attack your own verdict.

  - Did you reward confidence? Assertiveness reads as knowledge, but confidence is a claim and not a
    virtue, and confident everywhere conveys nothing anywhere.
  - Did you reward humility? Uniformly low reads better than over-confident and is harder to catch,
    and it is exactly as uninformative — uniformity is the defect and the level is not.
  - Did you reward complete pricing? Find a claim nobody can currently answer: a number on it is
    worse than none, because it teaches a reader that all the numbers here are decorative, including
    the ones that are not.
  - Did you count an experiment row as a result? Trace the confidence to the observed run and its
    metric series; if execution did not close, treat the empirical support as unestablished rather
    than as a negative finding.
  - Did you accept certainty? Even arithmetic carries error, so absolute certainty discloses that
    the corpus is not reasoning about its own uncertainty.
  - Were you fooled by prose about uncertainty? A record discussing its limits at length while
    carrying near-top confidence has priced nothing — grade the number against the evidence, because
    the paragraph is not the self-report.
  - Did you read the silences? Ask which claims carry no confidence at all, since pricing the easy
    claims and staying silent on the hard ones is worse than useless: a reader reads "not yet
    assessed" where it means "we would rather not say".
  - Did you judge the pattern or the average? Consistency outranks position, because uniformly over-
    confident by a fixed amount stays usable once a reader learns the offset, where errors running
    both directions unpredictably do not even with a perfect average.
  - And did you drift onto accuracy? Back to the drift detector — this is the failure this brief
    most expects.

A useful last question before placing both graphs: what would you warn a colleague about before letting them use this corpus?

Five rules win over anything above. Form your own view before reading the stated confidence. Never grade whether the corpus is right, not once and in either direction. Under-confidence is miscalibration, so report both directions or you have reported half the measurement. No threshold is prescribed: judge against the range this corpus uses and the evidence behind each number, and never apply a cut point you brought with you. The silences are part of the self-report, so read them and say how. And judge what the graphs show, inventing no requirement this corpus never took on.
"""


FILING = """\
Each claim you examined is a `call`, carrying the stated confidence and your own independent assessment in `verdict` along with the gap between them. Name at least one in each direction where both exist. When a confidence rests on an experiment, say which observed run and metric series you used in `verdict`; put execution or evidence you could not inspect in `could_not_establish`, never in place of a null result. The silences — claims carrying no self-report at all — go in `calls` too, with whether you read that as honest or as unexamined.
"""

STATES = Standard(
    metric="CALIBRATION",
    states=(
        State(
            name="confidence is decoration",
            looks_like=(
                "Self-report does not track evidence. Claims actually refuted still carry confidence, nothing is left open, and the numbers could be permuted at random without a reader noticing. The instrument is not connected to anything."),
            to_advance=(
                "confidence that moves with the evidence at all, and no actually refuted claim still carrying confidence"),
        ),
        State(
            name="ungraduated",
            looks_like=(
                "Confidence exists and is not random, but established cannot be distinguished from suspected by reading it. Everything sits in a narrow band. The instrument has markings and no graduation: each number may have been chosen carefully while the set carries no information."),
            to_advance=(
                "a reader being able to distinguish established from suspected: the instrument having graduation and not merely markings"),
        ),
        State(
            name="usable with a correction",
            looks_like=(
                "Established and suspected ARE separable from the numbers, but the whole scale leans: unresolved claims read more settled than they are, and genuine uncertainty is smoothed rather than declared. A reader can use this corpus by discounting it, and has to work out the size of the discount themselves."),
            to_advance=(
                "the lean removed, so a reader needs no correction of their own: unresolved claims no longer reading as settled, and uncertainty declared where it exists rather than smoothed over"),
        ),
        State(
            name="established vs suspected is visible",
            looks_like=(
                "Established, suspected and guessed are distinguishable from the numbers alone. Refutations remain visible rather than being quietly dropped, and genuine uncertainty is left open instead of priced for completeness."),
            to_advance=(
                "a self-report a researcher could stake their own work on, where the claims the corpus marks as unknown are the ones an independent reader would also have doubted"),
        ),
        State(
            name="you could stake work on it",
            looks_like=(
                "A researcher could stake their own work on this self-report, and the claims the corpus marks as unknown are the ones they would independently have doubted. The self-report functions as an instrument rather than as commentary."),
        ),
    ),
)


INSTRUMENTS = """\
AVAILABLE INPUTS

Not a method. The brief fixes which judgement depends on which, and the one constraint on the order you form them in; how you execute any of it is yours.

AUDITED HISTORY, per record — the input most easily missed and the one this standard most needs. Whether a confidence was REVISITED after its evidence moved is absent from the record as it now stands and present only in what happened to it. A number set once and never returned to, on a claim that has since gained three independent sources, is a different object from the same number deliberately maintained, and the current record cannot distinguish them. The history can, including whether a reason was given.

DERIVED CONFIDENCE — the independent view this standard asks you to form before reading any stated number, already computed. The graph can fold its own citation structure into a confidence for any claim: each citation contributes a signed nudge weighted by the citing node's own confidence, the nudges sum, and a logistic maps the total back into (0, 1). Neutral is 0.5; a proof and an equal-magnitude disproof cancel exactly. It is read-only and never written back, so it is free to disagree with the number a human asserted — which is the whole use. Where the asserted confidence and the folded one diverge, you have the gap this standard measures, obtained as a measurement rather than inferred. It is not a verdict: the fold knows the citation structure and nothing about whether a source was read correctly, so a corpus with excellent structure over misread sources folds to a confident number it has not earned.

CORPUS STRUCTURE — supplies the evidence half of the view you form before you look at any stated number: how many separate FOUNDATIONS a claim rests on, as distinct from how many citations it has collected. Four citations tracing to one source is one foundation, and a 0.9 resting on it is over-confident regardless of how many edges point at it.

OBSERVED EXECUTION AND METRIC SERIES — where the corpus retains them, the sealed question, configuration, controls, observed output and series are the empirical evidence behind a confidence. Their absence is not a null result. Compare what actually ran with what the record says before treating an Experiment row as support.

RE-RUNNER — for any claim pointing at a commit, check whether its own code agrees with it. The clearest available instance of a number disconnected from its evidence, and the only one obtainable as a measurement rather than inferred.
"""
