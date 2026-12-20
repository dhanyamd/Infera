"""The envelope every agent fills in, and the routing it carries.

WHAT THIS IS NOT

Not a second place to put the content. An earlier sketch had the Scientist
emitting a `Design` carrying its question, its method and its prediction, which
the Critic would then read. That is two vocabularies for one thing: the graph
already has `Issue.validation` for a pre-registration, `Experiment.config` and
`.outcome` for a run, `Belief.judgement` and `.confidence` for a conclusion. A
parallel copy drifts from the graph the moment either side is edited, and then
nobody can say which one the round actually meant.

So the content goes in the graph, in the graph's own kinds, and what travels
between agents is a thin envelope: WHAT I FILED, WHAT STATE IT IS IN, AND WHO I
NEED NEXT. The graph is the medium; this is the routing slip.

WHY THERE IS AN ENVELOPE AT ALL

Because routing needs a decision, and the decision should not be a pipeline.

A hardcoded SCIENTIST -> CRITIC -> CODER chain is wrong twice over: it runs
agents whose turn adds nothing (a round that only sharpened a question has
nothing for a Critic to review), and it cannot run an agent twice when that is
exactly what is needed (a design that came back broken needs the Critic again,
not the next stage). So the next agent is named by the agent that just finished,
in `Ask`, with its reason — and the router follows requests rather than a
diagram. The shape of the round is then whatever the work turned out to need.

WHAT IS CONSTRAINED, AND WHAT DELIBERATELY IS NOT

Constrained: the things that are checkable facts rather than judgements. A
`Handle` must look like a real reference, so a fabricated citation fails at the
boundary instead of three agents later. An `Ask` must name a role that EXISTS,
derived from which modules are actually implemented — not from a list of
handoff kinds I guessed at.

Not constrained: everything the agent concluded. Every content field here is
free text in the agent's own words. There is no enum of outcome types, no
taxonomy of finding kinds, no scored fields. An enum is a list of answers, and
an agent handed one files the nearest available option instead of what it
actually found.

The one structural distinction is `checked`, and it is definitional rather than
arbitrary: a candidate is a place a result might be, a result is a candidate a
check closed on. Everything in this system that can inflate without limit
inflates by blurring exactly that line, so it is the one thing the envelope
makes you state separately.
"""

from __future__ import annotations

import re
from typing import Annotated, Any, Dict, Optional, Tuple

from pydantic import (BaseModel, Field, StringConstraints, field_validator,
                      model_validator)


HANDLE_PATTERN = r"^[A-Z][A-Za-z]*#\d+$"
"""`Kind#number`, which is how every record in a rendered graph is named.

Not a guess at a format: the reading brief tells every agent to cite in
this form, so a string that does not match it was not read off the graph.
"""

HANDLE = re.compile(HANDLE_PATTERN)

Handle = Annotated[str, StringConstraints(pattern=HANDLE_PATTERN,
                                          strip_whitespace=True)]
"""One reference into the graph — a constrained string, not a wrapper.

A hallucinated citation is the cheapest way for a round to look
well-evidenced, so the shape is checked. The reason it is a patterned
`str` rather than a model with a `ref` field is worth recording, because
the first version got it wrong in both available ways at once.

As a `BaseModel` it rendered into the handed-out schema as an OBJECT, so
an agent had to wrap every citation as `{"ref": "Belief#9"}` — more to
get right, for nothing. And the pattern lived in a Python validator,
which meant it did not appear in the schema at all: the CLI enforcing
structured output could not see the constraint, so a malformed handle
was generated happily and only rejected later on our side. As a
constrained string the pattern travels INTO the schema, and the
generating model is held to it at the point of writing.

Shape only. Whether the row exists is a question for the store, and a
caller holding one should resolve it before trusting it — which is what
`Report.handles()` is for.
"""


def _candidates() -> Tuple[str, ...]:
    """Every module in this package that might hold a role.

    Globbed rather than listed. A hand-written list is one more thing to
    remember when a role is added, and the failure is silent in the direction
    that matters: the new role exists, works, and is simply never discovered,
    so no agent can route to it and nothing says why.
    """
    import pathlib
    here = pathlib.Path(__file__).parent
    return tuple(sorted(
        p.stem for p in here.glob("*.py")
        if not p.stem.startswith("_")
        and not p.stem.endswith("_test")
        and p.stem not in ("contracts", "standard", "tools", "round",
                           "conftest")))


def _discovered() -> Dict[str, Any]:
    """Role name to the module that implements it — the single registry.

    There is exactly one of these on purpose. An earlier version had two: this
    scan answering "may an agent ask for this", and a hand-written table in the
    round answering "how do I invoke it". Two registries over one set of facts
    drift, and the drift was silent in the worst direction — a role an agent
    could ask for but the loop could not call would have its work dropped. The
    guard added for it was a patch on a design that should not have had the
    hole.

    They were two because the three `run()` functions took different arguments,
    which was itself the mistake: the Critic's `under_review` and the
    Scientist's `settled` were the SAME BYTES, the previous agent's envelope,
    under two names because each charter frames it differently. Framing belongs
    in the prompt. So every role now takes one `carried` plus `carried_from`,
    one registry serves both questions, and there is nothing left to disagree.

    A role is routable when its module imports, exposes a charter, and exposes
    a `run` that ACCEPTS THE LOOP'S HANDOFF — the uniform working-agent
    signature. That last condition is the one doing real work, and it was added
    because the Chief tripped the guard that checks signatures agree.

    The Chief has a charter and a `run`, so a name-blind check discovered it
    and made it askable. It must not be: it takes a reading rather than a
    corpus, it answers with a Reckoning rather than a Report, and above all an
    agent that could route work to it would learn what it is graded on — and an
    agent that knows the metric optimises the metric instead of doing the work.

    Excluding it by name would have been the hand-written list again. The honest
    distinction is structural: a routable role is one that takes the corpus and
    hands back a Report, and evaluation-side agents do neither. So the shape is
    the test, and any future evaluation agent is excluded the day it is written
    without anyone remembering to.
    """
    found: Dict[str, Any] = {}
    for name in _candidates():
        try:
            mod = __import__(f"lab.{name}", fromlist=["x"])
        except NotImplementedError:
            continue
        if not getattr(mod, "CHARTER", None):
            continue
        run = getattr(mod, "run", None)
        if not callable(run) or not _takes_the_handoff(run):
            continue
        found[name.upper()] = mod
    return found


HANDOFF = ("bench", "knowledge", "workdir", "task", "carried", "carried_from",
           "skill", "autonomy")
"""The arguments the loop hands every working agent.

One shape, so the router needs no table of how to invoke each role — and so
"may an agent ask for this" and "how do I call it" are the same question.
"""


def _takes_the_handoff(run: Any) -> bool:
    """Whether this `run` accepts what the loop passes to a working agent."""
    import inspect
    try:
        return tuple(inspect.signature(run).parameters) == HANDOFF
    except (TypeError, ValueError):
        return False


def roles() -> Dict[str, str]:
    """Which agent roles exist, by name, with what each owns."""
    return {name: (mod.__doc__ or "").strip().splitlines()[0]
            for name, mod in _discovered().items()}


def runner(role: str) -> Any:
    """The callable that runs one role.

    Reads the same scan `roles()` does, so a name that validates on an `Ask`
    is a name that can be invoked. That equivalence is the point: it used to be
    asserted at round start and is now true by construction.
    """
    found = _discovered()
    if role not in found:
        raise KeyError(
            f"no role named {role!r}; have {sorted(found)}")
    return found[role].run


class Ask(BaseModel):
    """A request for another agent's turn — the routing signal.

    The agent that just finished names who it needs and why. That is the whole
    of the routing logic: no diagram, no stage counter, and no rule that each
    role runs once.

    `because` is not paperwork. A request with no stated reason cannot be
    refused on its merits, so without it the router either honours everything
    (and the round fans out until it runs out of budget) or applies some
    threshold of its own, which is a policy nobody wrote down.
    """

    role: str
    because: str
    question: str = ""

    within: str = ""
    """The family this work belongs to, as the handle of its root record.

    What makes a round genuinely parallel rather than merely concurrent. An
    agent asked to work one front does not need the whole corpus, and handing
    it the whole corpus is not generosity — the whole graph renders to around
    ninety thousand tokens where one family renders to twenty with every
    description and every edge note intact. The scoped read is both cheaper
    and SHARPER, which is the part worth noticing: a complete reading of the
    region a question lives in beats a trimmed reading of everything.

    Optional, and empty means the whole graph, which is the right answer for a
    question that genuinely spans families — a contradiction between two
    lines of inquiry cannot be investigated from inside either one.

    Not validated against the live families here, deliberately. The boundary
    can check shape and this is a question about the graph, which the boundary
    does not hold; the round resolves it and falls back to the whole corpus if
    it does not match, because narrowing a read to nothing would starve an
    agent silently and a slightly-too-wide read only costs tokens.
    """

    front: Optional[Handle] = None
    """The sealed Issue handle this turn advances.

    `within` narrows the reading region; `front` identifies the scientific
    obligation. They can differ when a front draws evidence from another
    family. Empty is allowed for genuinely cross-front work, but that work
    cannot by itself close any front.
    """

    @field_validator("role")
    @classmethod
    def _exists(cls, v: str) -> str:
        v = v.strip().upper()
        have = roles()
        if v not in have:
            raise ValueError(
                f"no role named {v!r}. the roles that exist right now are "
                f"{sorted(have)} — a request for anything else cannot be run, "
                f"and routing to a role that is still a mandate silently "
                f"drops the work")
        return v

    @field_validator("because")
    @classmethod
    def _reasoned(cls, v: str) -> str:
        if not v.strip():
            raise ValueError(
                "an ask with no reason cannot be weighed against any other "
                "ask, so the router would have to honour it or invent a "
                "policy of its own")
        return v.strip()


class Blocker(BaseModel):
    """Why one front could not be executed, with graph evidence for it."""

    front: Handle
    because: str
    evidence: Tuple[Handle, ...] = ()

    @field_validator("because")
    @classmethod
    def _explained(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("a blocker must say what prevented the work")
        return v.strip()

    @model_validator(mode="after")
    def _evidenced(self) -> "Blocker":
        if not self.evidence:
            raise ValueError(
                "a blocker must cite the graph record that evidences it; "
                "without one it is an explanation, not an observed obstacle")
        return self


class Finding(BaseModel):
    """One thing the round concluded, as a pointer into the graph.

    Every field but `claim` is a handle or a sentence about handles. The claim
    itself is restated here in the agent's own words for one reason: a reader
    holding the envelope should be able to tell what was found without
    resolving the graph first, and an agent that cannot restate its own claim
    without the record in front of it usually does not have one.

    `checked` and `could_have_failed` are the candidate/result line. They are
    separate fields because an agent asked for both in one breath writes a
    sentence that sounds like a check and is not.

    `leader` and `surpassed_by` are the same separation applied to a contest.
    An agent that proposed a mechanism of its own and reports the comparison in
    one sentence writes prose in which a tie, a loss and a win are
    indistinguishable, and the honest reading of such a sentence is always the
    flattering one.
    """

    claim: str
    checked: bool = Field(
        description="True only when a check actually closed on this claim.")
    could_have_failed: str = Field(
        default="", description="The observed outcome that would have refuted a checked claim.")
    quote: str = ""
    """A sentence copied VERBATIM out of whatever this rests on.

    Here because it is the only check on fabrication that costs nothing and
    cannot be argued with: either the string occurs in the source record's own
    text or it does not, and that is a pure function rather than a judgement.
    Everything else about a citation needs a model to assess it; this needs a
    substring test, so it runs before any model call is spent and a candidate
    that fails it is refused for free.

    Deliberately not required. A finding whose support is a computation rather
    than a source has nothing to quote, and demanding one would teach the agent
    to paste something irrelevant to satisfy the field. But a finding that
    claims to rest on a RECORD and quotes nothing from it cannot be checked
    cheaply, and the grader is entitled to treat it as unverified.
    """
    filed: Tuple[Handle, ...] = ()
    stands_on: Tuple[Handle, ...] = ()
    argues_against: Tuple[Handle, ...] = ()
    known_already: str = ""
    leader: str = ""
    """Whatever still stands best on this front's primary objective.

    Named with its measured value, and named whether it is yours or someone
    else's. Empty only when the front put no mechanism of its own up against a
    standing result — a measurement, a refutation or a bound has no contest to
    report, and demanding one would teach the agent to invent a rival.

    Free text, not a choice from a list, for the reason in this module's
    header: the primary objective differs per front and an enum of outcomes
    collects the nearest available option rather than the result.
    """
    surpassed_by: str = ""
    """The margin by which your own mechanism beat that leader, or the bound
    that makes beating it impossible.

    Empty means the leader still leads. That is a legitimate thing to report
    and an illegitimate thing to close a round on, so the ledger treats an
    empty value here as outstanding work rather than as a result: either the
    front gets another design cycle, or a `blockers` entry says what stopped
    one. A tie is an empty value — matching to within noise is not surpassing,
    and the margin stated here must clear the uncertainty quoted beside it.
    """
    front: Optional[Handle] = Field(
        default=None,
        description="The sealed Issue handle this finding advances or integrates.")

    @model_validator(mode="after")
    def _a_margin_is_over_somebody(self) -> "Finding":
        if self.surpassed_by.strip() and not self.leader.strip():
            raise ValueError(
                f"{self.claim[:60]!r} claims a margin in `surpassed_by` but "
                f"names nothing in `leader` that it surpassed. a margin over "
                f"an unnamed incumbent is the shape every consolation result "
                f"takes, so name what still stood best and what it measured")
        return self

    @model_validator(mode="after")
    def _a_check_had_an_alternative_outcome(self) -> "Finding":
        if self.checked and not self.could_have_failed.strip():
            raise ValueError(
                f"{self.claim[:60]!r} is marked checked but names no outcome "
                f"that would have refuted it. a check that could not have "
                f"come out the other way is not a check, and this is the "
                f"specific blur every inflated round here depends on")
        if not self.checked and self.could_have_failed.strip():
            raise ValueError(
                f"{self.claim[:60]!r} names a refuting outcome but is not "
                f"marked checked — if the check was run, say so; if it was "
                f"designed and not run, that belongs in `claim`")
        return self


class Panel(BaseModel):
    """One block of prose for the operator's live results panel."""

    label: str = Field(
        description="Short heading naming what this is, e.g. 'root cause' or 'falsification plan'.")
    body: str = Field(
        description="2-4 sentences of plain prose. No markdown, no bullet lists.")


class Display(BaseModel):
    """What to show the operator when a table of numbers would say nothing.

    The live results panel defaults to inferring its own shape from whatever
    telemetry arrived: several candidates on one metric rank into a table, a
    single quantity over steps draws a trajectory, a value swept over two axes
    draws a grid. Those are all readable off the data and none of them need an
    agent's opinion.

    What the data cannot reveal is a turn whose result is an argument rather
    than a measurement — a root cause, a refutation, a plan, an open question.
    Writing `panels` is how a turn says so: the panel shows your prose for as
    long as it is the most informative thing available. Write them only when
    that is true. A turn that produced numbers should let the numbers show.

    Deliberately not a choice of view. An agent offered a menu of layouts picks
    the nearest one; an agent asked to write what it found either has something
    to say or does not.
    """

    panels: Tuple[Panel, ...] = Field(
        description="Prose blocks, most important first. At least one.")
    why: str = Field(
        description="One clause on why numbers would not carry this result.")

    @model_validator(mode="after")
    def _has_something_to_say(self) -> "Display":
        if not self.panels:
            raise ValueError(
                "a display with no panels would blank the results pane; omit "
                "the field entirely to leave the panel on the data")
        if not self.why.strip():
            raise ValueError(
                "displacing the metrics without saying why is a guess")
        return self


class Report(BaseModel):
    """What one agent hands on when its turn ends.

    `thought` is a concise decision-and-evidence rationale, not a transcript of
    private chain-of-thought. It makes the conclusion auditable without asking
    the model to expose its internal reasoning.

    `abandoned` exists because the one output that actively corrupts the
    record is silence about a candidate that was picked up and dropped. A
    round reporting three findings out of three candidates and a round
    reporting three out of forty are different rounds, and nothing else in the
    envelope distinguishes them.
    """

    role: str = Field(description="The role returning this report.")
    thought: str = Field(
        description=("Concise decision and evidence rationale: what you "
                     "concluded, the decisive evidence, and the main "
                     "uncertainty. Do not reproduce private chain-of-thought."))
    findings: Tuple[Finding, ...] = Field(
        default=(), description="Claims, candidates and verdicts, with graph handles.")
    abandoned: Tuple[str, ...] = Field(
        default=(), description="Candidates taken up and dropped, and why.")
    searched: Tuple[str, ...] = Field(
        default=(), description="Searches performed and what returned, including empty results.")
    asks: Tuple[Ask, ...] = Field(
        default=(), description="Concurrent requests for another role's turn.")
    done: bool = Field(
        default=False, description="Ends this turn only; it does not complete the round.")
    could_not_settle: str = Field(
        default="", description="What remains unresolved and why.")
    fronts: Tuple[Handle, ...] = Field(
        default=(), description="The Scientist's ordered research fronts; position is rank.")
    blockers: Tuple[Blocker, ...] = Field(
        default=(), description="Observed obstacles, each tied to a front and graph evidence.")
    display: Optional[Display] = Field(
        default=None,
        description=("Prose for the operator's live results panel, when this "
                     "turn's result is an argument rather than a measurement. "
                     "Omit it and the panel shows the data."))

    @field_validator("thought")
    @classmethod
    def _reasoned_in_the_open(cls, v: str) -> str:
        if not v.strip():
            raise ValueError(
                "a report with no reasoning is a conclusion nobody can check")
        return v.strip()

    @model_validator(mode="after")
    def _ends_or_continues_but_not_both(self) -> "Report":
        if self.done and self.asks:
            raise ValueError(
                f"this report is marked done and also asks for "
                f"{[a.role for a in self.asks]}. one of those is wrong, and "
                f"a router reading both has to pick, which makes the "
                f"agent's own judgement about whether it finished depend on "
                f"an arbitrary tie-break")
        if not self.done and not self.asks:
            raise ValueError(
                "this report neither finishes its turn nor asks for anyone. "
                "if you need no more work set done; if you are stuck say so "
                "in could_not_settle and ask for whoever could unstick it")
        if len(set(self.fronts)) != len(self.fronts):
            raise ValueError("research fronts must be distinct graph handles")
        return self

    def handles(self) -> Tuple[str, ...]:
        """Every graph reference this report makes, deduplicated.

        What a caller needs to resolve against the store before trusting any
        of it: `Handle` checks shape and cannot check existence.
        """
        seen: Dict[str, None] = {}
        for h in self.fronts:
            seen[h] = None
        for f in self.findings:
            if f.front:
                seen[f.front] = None
            for group in (f.filed, f.stands_on, f.argues_against):
                for h in group:
                    seen[h] = None
        for ask in self.asks:
            if ask.front:
                seen[ask.front] = None
        for blocker in self.blockers:
            seen[blocker.front] = None
            for h in blocker.evidence:
                seen[h] = None
        return tuple(seen)

    def objections(self) -> Tuple[Finding, ...]:
        """Findings that argue against something already in the graph.

        Derived rather than flagged, so there is no severity field to drift
        from the handles. A verdict pointing at what it disputes IS an
        objection; one pointing at nothing is a clearance.
        """
        return tuple(f for f in self.findings if f.argues_against)

    def clearances(self) -> Tuple[Finding, ...]:
        """Findings that dispute nothing — what survived.

        Worth having as its own view because a reviewer that never clears
        anything returns the same verdict regardless of input, and that is
        then a measurable property of the reviewer rather than an impression
        someone forms over several rounds.
        """
        return tuple(f for f in self.findings if not f.argues_against)

    def unchecked(self) -> int:
        """Findings no check closed on, plus candidates abandoned.

        The denominator a round cannot raise by looking away. Reported
        alongside the findings so a climb produced by not checking is visible
        as a ratio rather than inferable only by reading everything.
        """
        return sum(1 for f in self.findings if not f.checked) + len(
            self.abandoned)


class Call(BaseModel):
    """One per-claim judgement a referee made, in its own words.

    Why the evaluation side is built out of many of these rather than one
    holistic placement: a single 5-way judgement about a whole corpus is the
    noisiest shape available — it drifts between identical re-runs by more than
    a round of real research moves anything, so it cannot see the climb it
    exists to measure. Many small calls over named records are each easy,
    individually auditable, and they aggregate into a rate that moves every
    round.

    `unclear` is not a middle verdict and not a zero. A call the referee could
    not make is excluded from BOTH sides of the rate, because the alternative —
    scoring it against the corpus — means a referee having a bad day grades the
    corpus down, and a model outage grades everything to the floor. That exact
    bug shipped in a system this design is borrowed from, where an unparseable
    judge call returned a zero and silently graded every finding against the
    work.
    """

    about: Handle
    asked: str
    verdict: str
    held: bool = False
    """Whether the call went the corpus's way, said by the referee.

    A separate field rather than something read out of `verdict`, and the
    first version got this wrong in the way that matters: it inferred the
    answer by checking whether the prose began with "no". That is code
    interpreting a model's sentence — it guesses, it is invisible when it
    guesses wrong, and it was in fact backwards, since "no prior statement
    found" is a call that went the corpus's WAY. The referee knows what it
    meant; it is cheaper and honest to have it say so.
    """
    unclear: bool = False
    because: str = ""

    @model_validator(mode="after")
    def _an_unclear_call_still_says_why(self) -> "Call":
        if self.unclear and not self.because.strip():
            raise ValueError(
                f"the call on {self.about} is unclear and gives no reason. an "
                f"abstention is excluded from the rate, so an unexplained one "
                f"is indistinguishable from a referee skipping work")
        return self


class Verdict(BaseModel):
    """What one referee hands back after reading both graphs.

    A separate type from `Report`, and the separation is load-bearing rather
    than tidy: a `Report` carries handles to file INTO the graph, and a verdict
    must never be filed anywhere. The referees compare the corpus before
    against the corpus after, so a verdict written into the corpus means the
    next round grades a corpus containing the last round's grades, and the
    climb measures itself. Giving evaluation its own type with no fileable
    field is how that is prevented structurally instead of by remembering.

    Two outputs, deliberately not derived from each other. `calls` give the
    rate — sensitive, moves every round, auditable one claim at a time. The
    states give the state in the standard's own words — coarse, recognisable,
    something a lab can act on. Nothing maps between them, because any mapping
    would be a threshold somebody chose. When they disagree that is a finding
    about the reading, and whoever reconciles the referees should see it.
    """

    metric: str
    standard: str
    thought: str
    calls: Tuple[Call, ...] = ()
    left_state: str = ""
    right_state: str = ""
    direction: str = ""
    searched: Tuple[str, ...] = ()
    could_not_establish: str = ""

    @field_validator("thought")
    @classmethod
    def _reasoned_in_the_open(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("a verdict with no reasoning cannot be checked")
        return v.strip()

    @model_validator(mode="after")
    def _names_a_state_for_each_side(self) -> "Verdict":
        """Both sides must name SOMETHING. Whether it is on the standard is
        deliberately not checked here.

        The temptation is to enforce the closed vocabulary on the type, and it
        is wrong. An off-standard reading is a real phenomenon this system
        MEASURES: `auditor.Reliability.off_standard` counts it, and it exists
        because of a bug found by running the thing — off-standard verdicts
        were swelling the denominator and making a referee that used the wrong
        vocabulary look more reliable than one that answered the question.
        Refusing to construct such a verdict would make that measurement
        unreachable and delete a protection that was earned.

        So the type stays able to hold a bad reading, and the vocabulary is
        enforced where a referee's fresh answer ENTERS the system, in
        `graders.read`, which can re-ask. See `_on_standard` there.
        """
        for side in ("left_state", "right_state"):
            if not getattr(self, side).strip():
                raise ValueError(
                    f"{side} is empty. the standard is the vocabulary a verdict "
                    f"is expressed in, and a verdict naming no state cannot be "
                    f"argued with or compared to the next one")
        return self

    def rate(self) -> Tuple[int, int]:
        """Calls that went the corpus's way, over calls that were made.

        Addition over the referee's OWN answers and nothing else. It reads one
        boolean the referee set and counts it; it does not parse the referee's
        prose, because code that interprets a sentence is code making a
        judgement it cannot explain.

        The denominator excludes abstentions, so a rate cannot be moved either
        way by a referee declining to call something.
        """
        made = [c for c in self.calls if not c.unclear]
        return sum(1 for c in made if c.held), len(made)

    def unclear(self) -> int:
        """Calls the referee could not make. Reported beside the rate, because
        a rate of 3/4 over twenty claims is a different reading from 3/4 over
        four."""
        return sum(1 for c in self.calls if c.unclear)

    def moved(self) -> str:
        """The direction in the referee's own words, or that it saw none."""
        return self.direction.strip() or "no direction stated"


class Movement(BaseModel):
    """What one standard did between the two graphs, as the Chief reads it.

    `regressed` is a boolean the Chief sets, not something read out of the
    referee's prose. Same lesson as `Call.held`: the first version of the rate
    decided what a call meant by inspecting its wording, which guesses, is
    silent when it guesses wrong, and was in fact backwards. A reader of prose
    has to guess; the Chief knows what it concluded and can say so.
    """

    metric: str
    moved: str
    regressed: bool
    because: str = ""

    @model_validator(mode="after")
    def _a_regression_is_explained(self) -> "Movement":
        if self.regressed and not self.because.strip():
            raise ValueError(
                f"{self.metric} is marked regressed with no reason. a "
                f"regression refuses the round's method, which is the most "
                f"consequential thing anyone here does, and it cannot be "
                f"reviewed if nobody said why")
        return self


class Reckoning(BaseModel):
    """What the Chief made of four independent readings, and what it learned.

    The only object in the system that sees all four standards at once. Every
    referee is told explicitly that trading one against another is not its job
    and belongs to someone else, afterwards, in the open — this is that
    someone, and this is the open.

    Evaluation-side, so there is nothing fileable on it. A reckoning written
    into the corpus would mean the next round grades a corpus containing the
    last round's grades, and the climb would measure itself.
    """

    standard: str
    thought: str
    movements: Tuple[Movement, ...] = ()
    earned: str = ""
    """The method lesson for the next round, in full.

    Not a note about the round — the amended method itself, written so the next
    round can be handed it verbatim. This is the only thing in the system that
    makes it self-improving rather than merely repeating: a round that produced
    a finding and no lesson leaves the next round to rediscover its own
    approach, so the same work gets done again and nothing climbs.
    """

    aimed_at: Tuple[str, ...] = ()
    """Which standards the lesson is meant to move.

    A lesson aimed at nothing is decoration. Naming the target is what makes it
    possible to ask afterwards whether it worked.
    """

    shows_it_worked: str = ""
    """The measurement that would show the lesson helped — stated NOW.

    The same standard the system applies to the graph, applied to itself. A
    method change announced without a way to tell whether it helped is a
    preference, and a loop that accumulates preferences drifts instead of
    improving. Written before the next round runs, so it cannot be chosen to
    fit the outcome.
    """

    @field_validator("thought")
    @classmethod
    def _reasoned_in_the_open(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("a reckoning with no reasoning cannot be checked")
        return v.strip()

    @model_validator(mode="after")
    def _a_lesson_names_its_target_and_its_test(self) -> "Reckoning":
        if self.earned.strip():
            if not self.aimed_at:
                raise ValueError(
                    "this lesson names no standard it is meant to move. a "
                    "lesson aimed at nothing cannot be assessed afterwards, "
                    "so it accumulates whether or not it helped")
            if not self.shows_it_worked.strip():
                raise ValueError(
                    "this lesson states no measurement that would show it "
                    "worked. the system holds every claim in the graph to "
                    "that standard and cannot exempt its own method")
        return self

    def holds(self) -> bool:
        """Whether every standard came through this round without regressing.

        A QUERY, and nothing in the loop branches on it. It used to: the
        campaign refused the round's lesson unless this returned true, which
        threw away the most useful lesson available — the one from the round
        that knows what the method cost. The gate is gone and the fact
        remains, because a reader of the campaign report wants to know.

        Never a sum. An unweighted total is a weight claim, somebody having
        decided the standards trade off one for one, and a weighted total is a
        claim about value that nobody wrote down. So this asks each standard
        for its own answer and combines nothing.
        """
        return not any(m.regressed for m in self.movements)

    def regressions(self) -> Tuple[Movement, ...]:
        return tuple(m for m in self.movements if m.regressed)


def navigation() -> str:
    """How to read the corpus, rendered for a prompt.

    SEPARATE FROM `routing` ON PURPOSE, AND IT USED TO BE INSIDE IT.

    `routing` answers who you may ask for and what an ask must carry — the
    output contract. This answers how to read the graph you were just handed,
    which is an input concern, and it was living in the wrong half: nested
    inside `routing`, inside `handoff`, after WHO YOU CAN ASK FOR. So reading
    guidance arrived in the section about the answer's shape, hundreds of lines
    after the corpus it describes, and every charter had to point FORWARD at it
    from the system prompt — an indirection into the tail of the user turn that
    the agent had to resolve before it meant anything.

    It now sits immediately after the corpus render, where the thing it
    describes is. Still exactly one block per prompt, which `system_test`
    pins: two pointers would be two sets of instructions to reconcile.
    """
    return "\n".join([
        "GRAPH NAVIGATION — the inline render is an ORIENTATION, not a "
        "traversal. A pre-pass built it so you do not have to rebuild the "
        "index; it is trimmed prose over a structure you have not walked, and "
        "reading it is not the same as understanding how knowledge moves "
        "through this corpus. Walk the graph yourself with the authoritative "
        "local `graph.py` named in THE COMPLETE CORPUS:",
        "",
        "  `clusters`  every island and structural cluster with size and boundary counts, largest first (`clusters --brief --order dfs`).",
        "  `cluster PARTITION:KEY`  one complete scoped view (`cluster PARTITION:KEY --brief --order dfs`; add `--offset` / `--limit` to page huge clusters): records, directed "
        "edges, boundary connections and reconstructed knowledge flow.",
        "  `islands` / `families`  secondary structural views (`--brief`) when the schema "
        "supports them; shared records and boundaries remain visible.",
        "  `chain RECORD`  root-first descent; each step names `reached_by`. "
        "Descent is origin, not evidence.",
        "  `walk RECORD --direction in --order bfs|dfs`  targeted traversal (`--brief`) "
        "from a record, including across cluster boundaries.",
        "  `path` / `paths`  actual connections between records, including "
        "bounded backtracking when the route is not obvious.",
        "",
        "Use the runtime views to map the knowledge flow end-to-end wherever it "
        "leads—across internal cluster structures and external boundary connections—"
        "to understand the relationships encoded across multiple nodes. "
        "Formulate and rank candidate fronts from this continuous topological map "
        "rather than isolated surface pairs, reading every record title, body, signed "
        "edge, and note as live evidence (never dismissing records or clusters whose "
        "prose body is empty). Co-location is never evidence, "
        "mechanical coverage is not understanding, and no cluster count or "
        "scientific pattern is fixed.",
        "",
    ])


def routing() -> str:
    """Who can be asked for, rendered for a prompt.

    This exists because of a live failure that was entirely our fault. The
    boundary validates `Ask.role` against the roles that exist, and the prompt
    never said what they were — so a Critic finishing a real review asked for a
    `FILER`, which is a perfectly sensible thing to want and not a role anybody
    built. The report was rejected after the work was done and paid for.

    A constraint the generating agent cannot see is not a constraint, it is a
    trap. Rendered from the same `roles()` the validator uses, so the two
    cannot disagree.
    """
    have = roles()
    lines = ["WHO YOU CAN ASK FOR",
             "",
             "These are the only roles that exist. An `asks` naming anything "
             "else is refused at the boundary and your round is wasted, so if "
             "what you need is not here, say that in `could_not_settle` and "
             "finish — do not invent a role to carry it.",
             ""]
    for name, owns in sorted(have.items()):
        lines.append(f"  {name:<12} {owns}")
    lines += [
        "",
        "Every ask you make is followed, and asks made in the same report run "
        "AT THE SAME TIME. So several independent fronts cost one front's "
        "wall-clock, and the shape of the round is the fan you describe.",
        "",
        "Each ask carries four things that decide whether the agent you "
        "summoned can do anything useful:",
        "",
        "  because   why you need them. An ask with no reason cannot be "
        "weighed against any other.",
        "  question  what THIS agent is to settle. Without it the agent "
        "inherits your task verbatim, so two",
        "            siblings on different fronts both receive the same "
        "instruction and do the same work.",
        "  front     the sealed `Issue#number` this turn advances. Literature, "
        "execution, review and",
        "            integration are accounted against this handle, not "
        "against the agent's prose.",
        "  within    the family to load whole, as its root record's handle. "
        "A scoping key and",
        "            nothing else: it loads that family COMPLETELY — every "
        "description, every",
        "            edge note — rather than the whole corpus trimmed. It "
        "names no subject and",
        "            makes no claim, so cite the records carrying the "
        "concrete observation or",
        "            measurement in `findings` and `stands_on`, never this "
        "root handle. Leave it",
        "            empty when the question spans families, which is the "
        "right answer for a",
        "            contradiction BETWEEN two lines of inquiry: that cannot "
        "be investigated",
        "            from inside either one.",
        "",
        "The Scientist opens one or more distinct sealed Issues in "
        "`fronts`, ranked by position. Every front needs external evidence "
        "(Researcher), independent Critic review — plus observed Coder "
        "execution whenever empirical, numerical, simulation, or code "
        "verification is warranted — and Scientist integration with a "
        "`Finding.front` and filed/revised handles, or an evidenced "
        "`blockers` entry plus Scientist integration. Run Coder experiments "
        "on all fronts, some fronts, or none when a front is genuinely "
        "settled by formal theory or non-computational primary evidence; "
        "match the instrument to the question rather than substituting "
        "prose where computation can test the claim. `done` ends your turn; "
        "only this whole ledger can complete the round.",
        "",
        "A front that put a mechanism of its own against a standing result "
        "names that result and its measured value in `Finding.leader`, and "
        "states in `surpassed_by` the margin by which yours beat it or the "
        "bound that makes beating it impossible. Leaving `surpassed_by` empty "
        "reports honestly that the incumbent still leads, and the ledger then "
        "holds the front open for another design cycle or for a `blockers` "
        "entry saying why one could not run. Matching to within the quoted "
        "uncertainty is empty, not a margin.",
    ]
    return "\n".join(lines)


def handoff(note: str = "") -> str:
    """The shared JSON handoff, with only role-specific semantics left out."""
    lines = [
        "WHAT YOU HAND BACK",
        "",
        "One Report, as JSON. The scientific content belongs in the graph in "
        "its own kinds; this envelope carries handles, state and routing "
        "rather than a second copy of the work.",
        "",
    ]
    if note:
        lines += [note, ""]
    lines += [
        "`thought` is a concise decision-and-evidence rationale: the decision, "
        "the decisive evidence and the main uncertainty. Do not reproduce "
        "private chain-of-thought.",
        "",
        "`checked` marks a check that actually closed. A checked finding must "
        "name in `could_have_failed` the outcome that would have refuted it; "
        "an unrun check is not a null result.",
        "",
        "`asks` names who you need and why — there is no fixed pipeline here "
        "and a stage nobody asks for does not happen. `done` ends your turn, "
        "not the round. One or the other, never both.",
        "",
        "Use `blockers` only for an observed obstacle, with its front and graph "
        "evidence. Report candidates you took up and dropped in `abandoned`, "
        "and what remains open in `could_not_settle`.",
        "",
        routing(), "",
        "THE SHAPE:", schema(), "",
        "A WORKED ONE — not a template to fill but an exemplar to match for "
        "honesty: a check that could have failed, a verbatim quote, a "
        "candidate left unchecked, a search that found nothing, a candidate "
        "abandoned and reported, and an ask that names its reason.", example(),
    ]
    return "\n".join(lines)


def example() -> str:
    """One worked Report, for the prompt.

    The schema says what the SHAPE is; it cannot show what a good answer looks
    like. Every battle-tested prompt of this kind pairs the two, and the 2026
    guidance is explicit that a rule plus a worked example beats the rule
    alone — an agent shown only field names fills them plausibly and an agent
    shown an exemplar fills them usefully.

    Constructed through Pydantic (Report) so the exemplar is validated at
    runtime against our own contract boundaries rather than drifting as an
    untested string.

    Written to demonstrate the distinctions the validators enforce rather than
    a tidy best case: one finding with a check that could have failed and a
    verbatim quote, one candidate honestly left unchecked, a search that
    returned nothing, a candidate picked up and abandoned, and an ask that
    names its reason. A clean example teaches the shape; this one teaches the
    honesty.
    """
    exemplar = Report(
        role="SCIENTIST",
        thought=(
            "Belief#12 and Belief#40 both rest on Paper#7 and nothing connects "
            "them. If Paper#7's method is the shared assumption rather than the "
            "shared subject, both are one piece of testimony and the corpus is "
            "treating them as two. I expected the method sections to differ; "
            "they do not. Searched for the composed claim before filing and "
            "found no prior statement of it, though the search on the second "
            "formulation returned nothing at all, which I report rather than "
            "treat as confirmation."
        ),
        fronts=("Issue#81", "Issue#82", "Issue#83"),
        findings=(
            Finding(
                claim=(
                    "Belief#12 and Belief#40 are not independent: both "
                    "derive from Paper#7's single calibration run"
                ),
                checked=True,
                could_have_failed=(
                    "Paper#7 reporting two separate calibration runs, which would "
                    "have made the two beliefs independent after all"
                ),
                quote=(
                    "All measurements in this work derive from the single "
                    "calibration described in Section 2."
                ),
                filed=("Belief#61",),
                stands_on=("Paper#7",),
                argues_against=("Belief#12", "Belief#40"),
                known_already="",
                front="Issue#81",
            ),
            Finding(
                claim=(
                    "Worth asking whether Experiment#3's null is the result "
                    "Belief#40 should have been attached to"
                ),
                checked=False,
                stands_on=("Experiment#3",),
                front="Issue#82",
            ),
        ),
        abandoned=(
            "Paper#9 looked like a second source for Belief#12 but is a "
            "reprint of Paper#7 under a different venue",
        ),
        searched=(
            "non-independence of beliefs sharing one calibration run — 4 hits, none about this",
            "shared-calibration dependence in reported measurements — nothing",
        ),
        asks=(
            Ask(
                role="CRITIC",
                because=(
                    "I am objecting to two beliefs the corpus rests on "
                    "and I wrote the objection, so it needs a reader who "
                    "did not"
                ),
                question=(
                    "Does Paper#7 actually support the claim I filed as "
                    "Belief#61, or have I over-read one sentence?"
                ),
                front="Issue#81",
            ),
            Ask(
                role="RESEARCHER",
                because="Issue#82 needs the external frontier before a test is sealed",
                question="What is known, contradicted, and still open about this null?",
                front="Issue#82",
            ),
            Ask(
                role="CODER",
                because="Issue#83 already has a sealed discriminating computation",
                question="Run the sealed check and preserve its observed output.",
                front="Issue#83",
            ),
        ),
        done=False,
        could_not_settle=(
            "Whether the shared calibration biases both beliefs in the same "
            "direction. That needs the raw calibration data, which Paper#7 "
            "does not publish."
        ),
    )
    return exemplar.model_dump_json(indent=2)


def schema(model: type[BaseModel] = Report) -> str:
    """The output contract, rendered for a prompt.

    Handed to an agent so the shape it must return is stated rather than
    guessed at. Generated from the model so the prompt cannot describe a field
    that no longer exists — the failure mode of every hand-written schema
    block in a prompt.
    """
    import json
    return json.dumps(model.model_json_schema(), indent=2)
