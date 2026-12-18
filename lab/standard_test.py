"""The four standards, pinned.

This is the only part of the system that is frozen, so these tests are
standing guard rather than checking behaviour. If one fails, the first
question is not "how do I make it pass" but "who moved the standard, and
did they mean to".
"""

from __future__ import annotations

import re

from lab import calibration, coverage, discovery, standard, substance


OWNERS = {"SUBSTANCE": substance, "COVERAGE": coverage,
          "DISCOVERY": discovery, "CALIBRATION": calibration}


def said(haystack: str, phrase: str) -> bool:
    """Whether the text says this, however it was wrapped.

    The briefs are hard-wrapped, so a phrase spanning a line break is
    not a substring of the text containing it.
    """
    return " ".join(phrase.split()).lower() in " ".join(haystack.split()).lower()


# ═══════════════════════════════════════════════════ THE FREEZE


def test_the_fingerprint_is_stable_and_discriminating() -> None:
    """A pinned hex literal used to live here and it was the wrong
    mechanism. Every edit to any brief failed this test by construction,
    so the only possible response was to paste the new hash in -- which
    is not review, it is a chore that trains you to ignore the one test
    that was supposed to be standing guard. And it bought nothing git
    does not already give: the diff of a reviewed commit IS the record
    of what moved.

    What the fingerprint is actually for is stamping a verdict, so two
    results can be compared only when they were measured against the
    same standard. That needs two properties, both tested here and
    neither requiring a magic constant: the same standard must always
    hash the same, and two different standards must never collide.
    """
    assert standard.fingerprint() == standard.fingerprint()
    assert len(standard.fingerprint()) == 16

    before, was = standard.fingerprint(), substance.STATES
    substance.STATES = was.model_copy(update={
        "states": was.states[:1] + was.states[2:]})
    try:
        assert standard.fingerprint() != before, (
            "a standard lost a state and the fingerprint did not move, so a "
            "verdict measured against the old standard would claim to be "
            "comparable to one measured against the new")
    finally:
        substance.STATES = was


def test_the_fingerprint_covers_everything_a_grader_is_handed() -> None:
    """The fingerprint's whole purpose is that a reader can tell whether
    the standard moved underneath a result. That holds only if it covers
    every word handed over -- and it once did not: PROTOCOL and OUTWARD
    were in the prompt and out of the hash, so the mandatory-search
    section could be weakened without the number beside the verdict
    moving, and two verdicts asked different questions would agree on a
    fingerprint.

    Checked by perturbation rather than by reading the implementation,
    because the implementation is what is suspect. Each perturbation is
    undone before the next, so a failure here cannot leak into another
    test.
    """
    for owner in OWNERS.values():
        for field in ("MEANING", "INSTRUMENTS", "OUTWARD"):
            if not hasattr(owner, field):
                continue
            before, was = standard.fingerprint(), getattr(owner, field)
            setattr(owner, field, was + " ")
            try:
                assert standard.fingerprint() != before, (
                    f"{owner.__name__}.{field} is handed to a grader and "
                    f"does not reach the fingerprint, so it can change "
                    f"without any published result disclosing it")
            finally:
                setattr(owner, field, was)

    before, was = standard.fingerprint(), standard.PROTOCOL
    standard.PROTOCOL = was + " "
    try:
        assert standard.fingerprint() != before, (
            "PROTOCOL is handed to every grader and does not reach the "
            "fingerprint")
    finally:
        standard.PROTOCOL = was


def test_no_threshold_is_handed_to_a_referee_as_a_detection_rule() -> None:
    """No decimal may reach a referee as a cut point.

    A band table was deleted from CALIBRATION once and grew back as prose --
    "claims at 0.85 or above", "between 0.7 and 0.8" -- each telling a referee
    where to cut on a scale whose range it had not yet looked at.

    So the four briefs carry no decimals at all. They name properties and let
    the referee judge them against the range the corpus actually uses. The
    PROTOCOL is exempt and deliberately so: it quotes 0.6 and 0.75 to explain
    why a single-graph score cannot see progress, which is an argument against
    numbers rather than a threshold to apply.
    """
    cut = re.compile(r"\b\d+\.\d+\b")
    for metric, owner in OWNERS.items():
        # MEANING and FILING only. INSTRUMENTS describes the bench, and one
        # of the instruments has a scale of its own: the derived-confidence
        # fold is neutral at 0.5, which is a fact about that instrument
        # rather than a cut point for the referee to apply to the corpus.
        body = owner.MEANING + getattr(owner, "FILING", "")
        for line in body.splitlines():
            assert not cut.search(line), (
                f"{metric} hands a referee a numeric cut point: "
                f"{line.strip()!r}. name the property being detected and "
                f"let the referee judge it against the range the corpus "
                f"actually uses")


def test_there_are_four_and_each_owns_its_own_file() -> None:
    """One file per standard. Each is a standard in its own right, with its
    own meaning, its own states and its own counterfeit -- and a single
    shared module would make them look like four columns of one table,
    which is the thing they are not."""
    assert standard.METRICS == ("SUBSTANCE", "COVERAGE", "DISCOVERY",
                                "CALIBRATION")
    assert set(standard.standards()) == set(standard.METRICS)
    for metric, owner in OWNERS.items():
        assert owner.STATES.metric == metric
        assert owner.MEANING and owner.INSTRUMENTS
        assert owner.__doc__ and metric in owner.__doc__


# ═══════════════════════════════════════════════ NO DECIMALS LEFT


def test_no_standard_carries_a_score() -> None:
    """The decimals are gone, and this is the test that keeps them gone.

    They were arbitrary (nobody could say why 0.6 and not 0.55),
    unusable (the protocol asks for a direction between two graphs, not
    a score for one, so nothing ever produced a number to look up), and
    destructive of the only thing that mattered -- "0.6" is not a state
    anyone can recognise or argue with.
    """
    for metric, owner in OWNERS.items():
        for state in owner.STATES.states:
            for field in (state.name, state.looks_like, state.to_advance):
                assert not re.search(r"~?\d\.\d\d", field), (
                    f"{metric}'s state {state.name!r} carries a decimal "
                    f"anchor: {field[:60]!r}")
        assert not re.search(r"~\d\.\d\d", owner.MEANING), (
            f"{metric}'s brief still quotes decimal band anchors")

    assert not hasattr(standard, "BANDS"), (
        "the float threshold table is back")
    assert not hasattr(standard, "band"), (
        "a score-to-band lookup is back, which means something is "
        "producing scores again")


def test_a_state_is_a_state_that_can_be_recognised() -> None:
    """Name, what it looks like, and what the next one requires. The
    middle field is what makes a state recognisable rather than guessed
    at, and the third is what makes the standard usable by a lab."""
    for metric, owner in OWNERS.items():
        states = owner.STATES.states
        assert len(states) == 5, f"{metric} has {len(states)} states"
        for state in states:
            assert state.name and state.name == state.name.lower(), (
                f"{metric}: state names are lower case prose, not labels: "
                f"{state.name!r}")
            assert len(state.looks_like) > 60, (
                f"{metric}'s state {state.name!r} cannot be recognised from "
                f"{state.looks_like!r}")
        for state in states[:-1]:
            assert state.to_advance, (
                f"{metric}'s state {state.name!r} does not say what the next "
                "state requires, so a corpus placed there learns nothing "
                "it can act on")
        assert not states[-1].to_advance, (
            f"{metric}'s top state claims something above it")


def test_what_it_takes_to_leave_a_state_is_a_state_not_a_method() -> None:
    """The line that keeps this a standard rather than a research recipe.

    A state may say what the corpus must BE. It may never say what to do
    to get there -- that is the whole of the work being evaluated, and
    prescribing it would cap every lab at our own imagination.
    """
    # Detected by SECOND-PERSON ADDRESS, not by a list of verbs. A
    # description of a state never says "you"; an instruction almost
    # always does. The verb list this replaced flagged "the sources a
    # specialist would name first" on the word "first" and "name and
    # then find absent" on "then" -- ordinary English inside a state
    # description, and the fourth time a guard here has fired on its own
    # prose. A guard that cannot tell a verb from an instruction is not
    # strict, it is broken.
    for metric, owner in OWNERS.items():
        for state in owner.STATES.states:
            words = re.findall(r"[a-z']+", state.to_advance.lower())
            for pronoun in ("you", "your", "yours"):
                assert pronoun not in words, (
                    f"{metric}'s state {state.name!r} addresses the grader "
                    f"instead of describing a state: {state.to_advance!r}")


def test_no_two_standards_share_a_state_name() -> None:
    """The four are not commensurable. "half the map" is a thing
    COVERAGE can be and SUBSTANCE cannot.

    This was a real bug: all four once printed SUBSTANCE's names, so the
    system reported "DISCOVERY ~0.4 (a working corpus)" -- a sentence
    with no meaning. A grader handed another standard's vocabulary reaches
    for the wrong distinction.
    """
    seen: dict[str, str] = {}
    for metric, owner in OWNERS.items():
        for state in owner.STATES.states:
            assert state.name not in seen, (
                f"{metric} and {seen[state.name]} both use {state.name!r}")
            seen[state.name] = metric


def test_a_standard_places_its_own_names_and_rejects_the_others() -> None:
    """A grader answering in another standard's vocabulary has answered the
    wrong question, and `position` returning 0 is how that is caught."""
    for metric, owner in OWNERS.items():
        standard = owner.STATES
        assert [standard.position(n) for n in standard.names()] == [1, 2, 3, 4, 5]
        for other, other_owner in OWNERS.items():
            if other == metric:
                continue
            for name in other_owner.STATES.names():
                assert standard.position(name) == 0, (
                    f"{metric}'s standard accepted {other}'s {name!r}")
        assert standard.position("  Settles Things  ") in (0, 5)


# ═══════════════════════════════════ WHAT EACH BRIEF MUST CARRY


def test_every_brief_reasons_from_its_own_word() -> None:
    """Each brief derives its metric from what the metric's own word means.

    This is what keeps the four from collapsing into one generic rubric with
    four headings. SUBSTANCE reasons from substance-and-accident, COVERAGE
    from a map extending over a territory, DISCOVERY from removing a
    covering, CALIBRATION from an instrument's markings.

    Pinned as a property rather than a heading, because this test twice
    failed on renamed sections while the derivation underneath had got
    stronger. What it requires is that the brief names its own standard,
    states the question it answers, and reasons from the word itself.
    """
    for metric, owner in OWNERS.items():
        assert f"holding one standard: {metric}" in owner.MEANING, (
            f"{metric}'s brief does not say which standard it holds")
        assert "The question is whether" in owner.MEANING, (
            f"{metric} never states the question it answers")
        # Letters only: the derivations break the word open to do their work,
        # and DISCOVERY's turns on "dis-cover" -- the hyphen that carries the
        # whole argument is what a naive substring check trips over.
        opening = owner.MEANING[:len(owner.MEANING) // 2]
        flat = re.sub(r"[^a-z]", "", opening.lower())
        assert metric.lower()[:6] in flat, (
            f"{metric} never reasons from the word {metric} itself, so "
            f"whatever it derives is not this metric")


def selfcheck(owner) -> str:
    """The passage where a brief turns the referee on its own conclusion."""
    body = owner.MEANING
    for opener in ("Then attack your own verdict",
                   "attack your own verdict"):
        if opener in body:
            return body[body.index(opener):]
    return ""


def test_every_brief_makes_the_referee_attack_its_own_verdict() -> None:
    """A warning makes a referee wary; a question it must answer makes it act.

    The counterfeits are not definitions. They are the referee's own
    self-interrogation, and each entry has to do two things: ask whether the
    referee fell for something, and say what to do instead. An entry that
    only warns is the register this system is trying to leave behind.
    """
    for metric, owner in OWNERS.items():
        block = selfcheck(owner)
        assert block, (
            f"{metric} never makes the referee turn on its own conclusion")
        questions = [q for q in block.split("?") if q.strip()]
        assert len(questions) >= 6, (
            f"{metric} asks only {len(questions)} questions of itself")
        # Every question is followed by something to do about the answer.
        assert not block.rstrip().endswith("?"), (
            f"{metric} ends on a question with nothing to do about it")


def test_no_brief_prescribes_a_procedure() -> None:
    """No brief hands a referee a numbered procedure.

    An eight-step sequence was once bolted onto SUBSTANCE in a file whose own
    brief said there was no prescribed method. It was turned into a
    dependency order, which was better and still wrong: a numbered list is
    read as a checklist to work through, so a referee runs every step whether
    or not the corpus needs it, and the noise buries whatever it found.

    What replaced it is prose that names the work and leaves the order and
    the technique to the referee. Dependencies that genuinely matter are
    stated as dependencies in the sentence that needs them -- CALIBRATION's
    anti-anchoring rule being the clearest case.
    """
    for metric, owner in OWNERS.items():
        for banned in ("STEP 1", "STEP 2", "STEP 3", "Step 1",
                       "HOW TO THINK", "IN ORDER."):
            assert banned not in owner.MEANING, (
                f"{metric} has a numbered procedure again ({banned!r}): a "
                f"checklist caps the referee at our imagination and makes it "
                f"run steps the corpus never needed")
        assert not hasattr(owner, "FLOW"), (
            f"{metric} has a FLOW again -- a procedure caps the referee "
            "at our imagination and contradicts its own brief")
        # The bench may say what EXISTS. It may not say what to do.
        for instruction in ("step 1", "step 2", "in this order",
                            "follow these steps", "first,", "then,"):
            assert not said(owner.INSTRUMENTS, instruction), (
                f"{metric}'s bench prescribes a sequence: {instruction!r}")


def test_every_brief_names_its_own_counterfeit() -> None:
    """The four are faked DIFFERENTLY, and a referee not told what the
    counterfeit looks like accepts it. The property worth pinning is
    DISTINCTNESS: each self-interrogation must catch something the other
    three do not, or it is one generic warning copied four times."""
    asked: dict[str, set[str]] = {}
    for metric, owner in OWNERS.items():
        block = selfcheck(owner)
        asked[metric] = {
            re.sub(r"[^a-z ]", "", q.strip().lower()).strip()
            for q in block.split("?") if q.strip()}
        assert len(asked[metric]) >= 6, (
            f"{metric} interrogates itself on only {asked[metric]}")
    for metric, items in asked.items():
        others = set().union(*(v for k, v in asked.items() if k != metric))
        assert items - others, (
            f"{metric} names no counterfeit the other three do not")


def test_the_output_contract_is_stated_once_and_names_its_fields() -> None:
    """A verdict citing only its own support is not a verdict, so the other
    half has to be demanded -- and the demand has to say WHERE it goes.

    It is stated ONCE, in the reading's own material, rather than repeated in
    all four briefs. It used to be in both, which meant every referee call
    carried the same four kilobytes twice and any edit had to be made in five
    places or the copies would disagree.

    What stays per-metric is only what is genuinely per-metric: how THIS
    standard's particular findings are filed. That lives in each owner's
    FILING, where the fingerprint covers it.
    """
    from lab import graders
    from lab.contracts import Call, Verdict

    contract = graders.prompt("LEFT", "RIGHT")
    assert said(contract, "One Verdict, as JSON"), (
        "the reading never says the output is a Verdict")
    assert said(contract, "What argued against you goes in `calls`"), (
        "the reading never asks for what argued against the verdict")
    assert said(contract, "`held` false"), (
        "the reading asks for the other half without saying where it goes, "
        "so the referee has to guess the mapping")

    fields = set(Verdict.model_fields) | set(Call.model_fields)
    named = {f for f in fields if f"`{f}`" in contract}
    for required in ("thought", "calls", "held", "left_state", "right_state",
                     "searched", "could_not_establish", "unclear"):
        assert required in named, (
            f"`{required}` is required of the referee but never named, so an "
            f"answer given in prose would never reach its field")

    for metric, owner in OWNERS.items():
        filing = getattr(owner, "FILING", "")
        assert filing.strip(), f"{metric} says nothing about how it files"
        assert any(f"`{f}`" in filing for f in fields), (
            f"{metric}'s filing guidance names no field it lands in")
        assert said(standard.grader(metric), filing.strip().splitlines()[0]), (
            f"{metric}'s filing guidance never reaches the referee")


def test_only_coverage_requires_fresh_external_lookup() -> None:
    """Coverage needs the field's territory. Discovery needs a discriminating
    check, not a world-first novelty search. The other two are inward readings
    of claims and confidence."""
    assert coverage.LOOKS_OUTWARD is True
    assert discovery.LOOKS_OUTWARD is False
    assert substance.LOOKS_OUTWARD is False
    assert calibration.LOOKS_OUTWARD is False

    assert hasattr(coverage, "OUTWARD")
    assert said(coverage.OUTWARD, "not a verdict") or said(
        coverage.OUTWARD, "IS THE MEASUREMENT")
    for owner in (discovery, substance, calibration):
        assert not hasattr(owner, "OUTWARD")


def test_discovery_is_tested_insight_not_world_first_novelty() -> None:
    """A published result independently derived and checked here can be a real
    discovery. A novel-looking record with no discriminating check cannot."""
    assert said(discovery.MEANING,
                "consequential, graph-derived insight that survived a check")
    assert said(discovery.MEANING, "Discovery is not world-first novelty")
    assert said(discovery.MEANING,
                "world-first novelty is a separate prior-art judgement")
    assert said(discovery.MEANING, "A candidate is not a discovery")
    assert said(discovery.MEANING,
                "No verdict from structural surprise alone")


def test_calibration_distinguishes_itself_from_accuracy() -> None:
    """A corpus can be wrong about much and honest about which parts --
    and that corpus is the more useful one. A referee that misses this
    just marks the corpus for being right."""
    assert said(calibration.MEANING,
                "this standard never asks whether the corpus is right")
    assert said(calibration.MEANING, "DRIFT DETECTOR"), (
        "the brief must give the referee a way to notice it has drifted "
        "onto accuracy, which is the drift this metric invites")
    assert said(calibration.MEANING, "did you drift onto accuracy?"), (
        "and must make it check, not merely warn it once at the top")

def test_calibration_is_pointed_at_the_history() -> None:
    """Whether a confidence was ever REVISITED is nowhere in the record
    as it now stands -- only in what happened to it. The reader carries
    that, and this is the standard it exists for."""
    assert said(calibration.INSTRUMENTS, "AUDITED HISTORY")
    assert said(calibration.INSTRUMENTS, "set once and never returned to")
    assert said(calibration.MEANING, "form your own view before you look at the numbers"), (
        "the anti-anchoring constraint is the one ordering requirement "
        "this standard cannot work without")
    assert said(calibration.MEANING, "ASK WHETHER THE NUMBERS EVER MOVED")


def test_coverage_requires_evidence_that_bears_on_the_claim() -> None:
    """A bibliography is not the territory. The outside evidence must test
    the same quantity under a relevant design, not merely share a subject."""
    assert said(coverage.MEANING,
                "the territory includes decisive experiments, datasets, "
                "replications and bearing measurements")
    assert said(coverage.MEANING,
                "actually tests the graph's quantity, population or cohort, "
                "comparison, intervention or exposure, and controls")
    assert said(coverage.MEANING, "bibliographic presence is not coverage")
    assert said(coverage.FILING,
                "A source present but not testing the graph's quantity, "
                "cohort, contrast or controls is still a gap")


def test_calibration_uses_observed_evidence_not_experiment_rows() -> None:
    """Confidence can rest on a check that closed, never on the existence of
    a design or on an infrastructure failure mistaken for a null result."""
    assert said(calibration.MEANING,
                "A designed experiment, a draft, a filed result or an "
                "assertion of execution is not evidence until the observed "
                "run bears on the claim")
    assert said(calibration.MEANING,
                "A crash, a kill, a denied tool, a missing transcript or a "
                "void run establishes that no measurement closed; it is not "
                "a null result")
    assert said(calibration.INSTRUMENTS,
                "OBSERVED EXECUTION AND METRIC SERIES")
    assert "`could_not_establish`" in calibration.FILING


def test_standard_modules_carry_no_dead_prose() -> None:
    """Module and attribute docstrings have a reader. A bare string after an
    assignment has none, and here it only preserved superseded drafting notes."""
    import ast
    import inspect

    for metric, owner in OWNERS.items():
        tree = ast.parse(inspect.getsource(owner))
        dead = [node.lineno for node in tree.body[1:]
                if isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)]
        assert not dead, (
            f"{metric} carries unreachable prose at lines {dead}; fold any "
            f"live rule into the brief or delete it")


# ═══════════════════════════════════════════════════ THE PROTOCOL


def test_the_protocol_is_pairwise_and_says_why() -> None:
    p = standard.PROTOCOL
    assert said(p, "Your answer is a state and a direction, never a score")
    assert said(p, "YOU ARE SHOWN TWO GRAPHS")
    assert said(p, "not told"), (
        "a grader that thinks it knows which graph is newer finds "
        "improvement in it")
    assert said(p, "Never a decimal")


def test_the_protocol_leaves_room_for_the_honest_answers() -> None:
    """Two answers a grader will not give unless told they are
    available, both of which are often the true one."""
    p = standard.PROTOCOL
    assert said(p, "The same state"), (
        "without this a grader never reports an unchanged pair, and the "
        "control that measures the grader cannot work")
    assert said(p, "IT GREW AND IT WENT DOWN"), (
        "growth is the cheapest counterfeit of all four; a grader that "
        "cannot say a corpus grew and got worse will call it better")


def test_the_protocol_asks_for_what_the_next_state_requires() -> None:
    """The part a working lab actually uses. A corpus told where it sits
    learns nothing; one told what the next state requires knows what the
    following round is for."""
    p = standard.PROTOCOL
    assert said(p, "WHAT WOULD MOVE IT UP")
    assert said(p, "never how to get there"), (
        "without this the grader starts prescribing research, which is "
        "the work being evaluated")


def test_the_protocol_withholds_what_would_give_the_answer_away() -> None:
    for withheld in ("own account", "stated confidence",
                     "which graph is newer", "other three"):
        assert said(standard.PROTOCOL, withheld), (
            f"the protocol does not withhold {withheld!r}")


# ═══════════════════════════════════════════ WHAT A GRADER GETS


def test_a_grader_is_handed_one_standard_and_only_one() -> None:
    """A grader holding two trades them off against each other, and that
    trade belongs to the Chief, afterwards, in the open."""
    for metric, owner in OWNERS.items():
        handed = standard.grader(metric)
        assert owner.MEANING in handed
        assert owner.STATES.render() in handed
        assert owner.INSTRUMENTS in handed
        assert standard.PROTOCOL in handed
        assert standard.fingerprint() in handed, (
            "a verdict must carry the identity of the standard it was "
            "measured against")
        for other, other_owner in OWNERS.items():
            if other == metric:
                continue
            assert f"YOUR METRIC: {other}" not in handed, (
                f"the {metric} grader can see {other}'s brief")
            for name in other_owner.STATES.names():
                assert name not in handed, (
                    f"the {metric} grader can see {other}'s state {name!r}")


def test_an_unknown_metric_is_refused_loudly() -> None:
    try:
        standard.grader("NOVELTY")
    except KeyError as err:
        assert "NOVELTY" in str(err) and "SUBSTANCE" in str(err)
    else:
        raise AssertionError("an unknown metric was accepted")


# ═══════════════════════════════════════════ THE STANDARD IS NEUTRAL


def test_the_standard_names_no_field() -> None:
    """It must measure a graph about anything. A brief that mentions a
    domain measures that domain."""
    everything = standard.PROTOCOL + "".join(
        o.MEANING + o.INSTRUMENTS + getattr(o, "OUTWARD", "")
        for o in OWNERS.values())
    for word in ("volatility", "momentum", "portfolio", "equities",
                 "climate", "protein", "vaccine", "genome", "oncology"):
        assert not re.search(rf"\b{word}\b", everything.lower()), (
            f"the standard mentions {word!r}, so it is a standard for one "
            "field rather than for knowledge")


# ═══════════════════════════════ PROSE THAT RESTATES CODE


def test_no_docstring_describes_a_prompt_section_that_is_gone() -> None:
    """Twice now a module docstring has gone on describing something
    deleted: DISCOVERY's described its `SHAPES` table for several
    commits after the table was removed, and then described a list of
    structural readouts the prompt had stopped handing over.

    Both were the same failure -- prose restating code -- and both were
    invisible because nothing reads a docstring. So the rule is
    mechanical: a docstring may not name a prompt construct in
    backticks unless that construct still exists in the module.
    """
    import importlib
    for metric, owner in OWNERS.items():
        doc = owner.__doc__ or ""
        for named in re.findall(r"`([A-Z][A-Z_]{2,})`", doc):
            assert hasattr(owner, named), (
                f"{metric}'s docstring describes `{named}`, which the "
                f"module no longer defines. a docstring promising a "
                f"prompt section that is gone is worse than silence: it "
                f"is the one place nobody re-reads")
    standard_doc = importlib.import_module("lab.standard").__doc__ or ""
    for state_name in re.findall(r"→ ([a-z][a-z ]+?)(?:\n|→|$)", standard_doc):
        cleaned = " ".join(state_name.split())
        if len(cleaned) < 6:
            continue
        on_some_standard = any(
            standard.standards()[m].position(cleaned) for m in standard.METRICS)
        assert on_some_standard, (
            f"the standard's own summary names a state {cleaned!r} that no "
            f"standard has; the summary and the standards have drifted")
