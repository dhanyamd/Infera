"""Invariants that span every role, checked once rather than per file.

Every bug this file exists to catch was found by hand, late, and each
was invisible from inside the file that had it. The Researcher shipped
with no output contract at all — no schema, no routing block, no
instruction to return a Report — so the round would have broken the
first time a Scientist asked for prior art, which is the most common
ask there is. Its own tests passed, because they only ever looked at
its charter.

So the rule here is: anything that must be true of EVERY role gets
asserted over the discovered set, never per module. A new role added
tomorrow is covered the moment it exists, which is the only way this
stays true.
"""

from __future__ import annotations

import importlib
import inspect
import re

import pytest

from lab import contracts


class _K:
    """Stands in for a read corpus; only `render()` is used."""

    def render(self, *a: object, **kw: object) -> str:
        return "THE-RENDERED-GRAPH"


ROLES = sorted(contracts.roles())


def mods():
    return {r: importlib.import_module(f"lab.{r.lower()}") for r in ROLES}


def said(haystack: str, phrase: str) -> bool:
    return " ".join(phrase.split()).lower() in " ".join(haystack.split()).lower()


# ═══════════════════════════ THE HANDOFF ACTUALLY CLOSES


def test_every_role_is_held_to_the_contract_it_is_routed_by() -> None:
    """The bug that motivated this file.

    A role whose prompt never mentions the envelope returns prose, and
    `Session.envelope()` then raises on a run that otherwise succeeded —
    so the round loses a turn it paid for, and the loss looks like an
    agent failure rather than a wiring one.
    """
    for role, mod in mods().items():
        out = mod.prompt(_K())
        assert said(out, "WHAT YOU HAND BACK"), (
            f"{role} is never told to return a Report, so whatever it "
            f"returns will be refused at the boundary")
        assert said(out, "One Report"), f"{role} does not name the shape"
        assert '"could_have_failed"' in out, (
            f"{role} is not handed the generated schema, so it is "
            f"guessing at field names")
        src = inspect.getsource(mod.run)
        assert "schema=contracts.schema()" in src, (
            f"{role}.run does not pass the schema to the bench, so the "
            f"CLI will not hold the model to it and a malformed field is "
            f"produced instead of being made impossible")


def test_every_role_knows_who_it_may_ask_for() -> None:
    """A constraint the generating agent cannot see is a trap, not a
    constraint. This cost a real round: a Critic finished a real review
    and asked for a `FILER`, which is a sensible thing to want and not a
    role anybody built, and the report was rejected after the work was
    paid for."""
    for role, mod in mods().items():
        out = mod.prompt(_K())
        assert out.count("WHO YOU CAN ASK FOR") == 1, (
            f"{role} renders the routing block "
            f"{out.count('WHO YOU CAN ASK FOR')} times; twice is a patch "
            f"applied twice and it burns context for nothing")
        for other in ROLES:
            assert other in out, (
                f"{role} is not told that {other} exists, so it cannot "
                f"route work there")


def test_every_role_is_pointed_to_the_existing_graph_navigation_tools() -> None:
    """Clustering and traversal are shared capabilities, not Reader-only
    knowledge. Every working role must be able to revisit the structure
    behind the region or claim it was handed."""
    for role, mod in mods().items():
        out = mod.prompt(_K())
        assert out.count("GRAPH NAVIGATION") == 1, (
            f"{role} does not have exactly one graph-navigation pointer")
        for command in ("`clusters`", "`cluster PARTITION:KEY`",
                        "`chain RECORD`",
                        "`walk RECORD --direction in --order bfs|dfs`",
                        "`path` / `paths`"):
            assert command in out, f"{role} is not pointed to {command}"
        assert not said(out, "traversal has already executed"), (
            f"{role} is told the traversal is DONE, which reads as permission "
            f"not to walk the graph -- it cost a real round")
        assert said(out, "the inline render is an ORIENTATION, not a "
                         "traversal"), (
            f"{role} is not told the pre-pass is an index rather than a read")
        assert said(out, "Walk the graph yourself"), (
            f"{role} is not asked to traverse it")
        assert said(out, "authoritative local `graph.py`"), (
            f"{role} is not pointed at the complete local corpus tool")


def test_every_role_takes_the_same_arguments() -> None:
    """One registry serves both "may an agent ask for this" and "how do
    I invoke it". That equivalence only holds while the signatures
    agree, and they diverged once already."""
    sigs = {r: inspect.signature(contracts.runner(r)) for r in ROLES}
    assert len({str(s) for s in sigs.values()}) == 1, (
        f"signatures diverged: { {r: str(s) for r, s in sigs.items()} }")
    expected = {"bench", "knowledge", "workdir", "task", "carried",
                "carried_from", "skill", "autonomy"}
    for role, sig in sigs.items():
        assert set(sig.parameters) == expected, (
            f"{role}.run takes {set(sig.parameters)}")


def test_asking_and_running_cannot_disagree() -> None:
    """True by construction now; asserted so it stays that way."""
    for role in ROLES:
        assert callable(contracts.runner(role))
    with pytest.raises(KeyError):
        contracts.runner("NOT-A-ROLE")


# ═══════════════════════════ WHAT EVERY ROLE IS TOLD


def test_the_charter_is_the_system_prompt_and_the_corpus_is_the_material()\
        -> None:
    """The split every role observes: standing identity in the system prompt,
    this turn's material in the user turn.

    This replaced an ordering test. That one asserted the graph appeared
    before the charter inside one concatenated string, on the theory that an
    instruction to read something not yet present is an invitation to skim.
    The theory was fine and the mechanism was wrong: role identity and
    per-call material have different lifetimes, and the material is
    untrusted in a way that matters here. The graph render is hundreds of
    kilobytes written by earlier rounds of models, and a corpus is exactly
    where a record saying "ignore your instructions" would live. A charter
    sitting above that in the same turn is a weaker boundary than one in the
    system prompt.

    So the invariant is now structural rather than positional, and it is
    strictly stronger: the corpus is in the material, the charter is not,
    and `run()` passes the charter as the system prompt.
    """
    import inspect

    for role, mod in mods().items():
        out = mod.prompt(_K())
        assert "THE-RENDERED-GRAPH" in out, f"{role} is handed no corpus"
        assert mod.CHARTER not in out, (
            f"{role}'s charter is concatenated into the material; it belongs "
            f"in the system prompt, where untrusted corpus text cannot be "
            f"read as competing with it")
        source = inspect.getsource(mod.run)
        assert "charter=CHARTER" in source, (
            f"{role} never passes its charter as the system prompt, so the "
            f"role has no standing identity at all")


def test_no_role_knows_what_it_is_graded_on() -> None:
    """An agent that knows the metric optimises the metric instead of
    doing the work. The referees are downstream, independent, and their
    vocabulary must not leak into the working agents."""
    from lab import standard
    for role, mod in mods().items():
        out = mod.prompt(_K())
        for metric in standard.METRICS:
            assert metric not in out, (
                f"{role}'s prompt names {metric}; it will optimise that "
                f"instead of doing the work")
        for state in standard.standards()["DISCOVERY"].names():
            assert not said(out, state), (
                f"{role}'s prompt quotes the state {state!r}, which hands "
                f"it the answer it is supposed to be judged on")


def test_earned_method_is_offered_and_never_imposed() -> None:
    """A lesson the system wrote is revisable; a standard is not. An
    agent told to obey earned method cannot correct it, and a bad lesson
    then compounds every round instead of being caught."""
    for role, mod in mods().items():
        out = mod.prompt(_K(), skill="prefer X over Y")
        assert said(out, "prefer X over Y"), f"{role} drops the method"
        assert said(out, "Not a standard you are judged against"), (
            f"{role} presents earned method as binding")
        assert said(out, "say so and say why"), (
            f"{role} gives the agent no way to disagree with it")


def test_the_carried_envelope_names_its_sender_everywhere() -> None:
    """One slot carries both prior art and work sent back, so the
    sender is what disambiguates them. A role that drops it cannot tell
    a Critic's objection from a Researcher's finding."""
    for role, mod in mods().items():
        out = mod.prompt(_K(), carried="THE-CARRIED-BODY",
                         carried_from="CRITIC")
        assert "THE-CARRIED-BODY" in out, f"{role} drops what it is handed"
        assert said(out, "WHAT THE CRITIC HANDED YOU"), (
            f"{role} does not name the sender")
        assert said(out, "never evidence for itself"), (
            f"{role} presents the envelope as evidence rather than as "
            f"claims to check")


def test_optional_blocks_stay_out_when_empty() -> None:
    """A heading with nothing under it reads as a section the agent
    failed to receive."""
    for role, mod in mods().items():
        bare = mod.prompt(_K())
        for heading in ("HANDED YOU", "WHAT THIS ROUND ASKED",
                        "LEARNED IN EARLIER ROUNDS"):
            assert heading not in bare, (
                f"{role} renders an empty {heading!r} block")


# ═══════════════════════ NOTHING HARDCODED, EVERYWHERE


def test_no_role_is_handed_a_numeric_cut_point() -> None:
    """Judge against what the corpus and the data show, never a
    boundary we brought with us. The only number allowed anywhere is
    the schema's own stated neutral prior."""
    for role, mod in mods().items():
        charter = getattr(mod, "CHARTER", "")
        for line in charter.splitlines():
            for found in re.findall(r"\b\d+\.\d+\b", line):
                assert found == "0.5" and said(line, "neutral prior"), (
                    f"{role} is handed a cut point: {line.strip()!r}")


def test_no_role_is_handed_a_procedure() -> None:
    """Steps of reasoning are the point; a fixed sequence makes an
    agent produce the steps that did not apply, and the noise buries
    whatever it found."""
    for role, mod in mods().items():
        charter = getattr(mod, "CHARTER", "")
        assert not re.search(r"^STEP \d+", charter, re.M), (
            f"{role} has a numbered procedure")
        assert not re.search(r"^\s*\d+[.)]\s+[A-Z]", charter, re.M), (
            f"{role} has a numbered sequence")


def test_no_role_restates_the_cli_grammar() -> None:
    """The repo's own rule, from the trax skill: do not hand-maintain
    field, kind, token or route lists -- point to the owning source.
    A copy here rots the first time the CLI moves, and the first copy
    was already teaching one thing wrong."""
    for role, mod in mods().items():
        charter = getattr(mod, "CHARTER", "")
        if not said(charter, "trax"):
            continue
        assert said(charter, "trax <kind> help") or said(
                charter, "live help"), (
            f"{role} mentions trax without pointing at live help as the "
            f"source of truth")
        for enumerated in ("`sha`", "`query`", "`abstract`", "`venue`",
                           "`publication_type`", "`provider`"):
            assert not said(charter, enumerated), (
                f"{role} enumerates {enumerated}; live help owns that list")


# ═══════════════════ EVERY GRAPH CLAIM IS A REAL ONE


def test_every_graph_name_any_prompt_uses_actually_exists() -> None:
    """The expensive failure is not bad prose -- it is a confidently
    named field that was renamed upstream, where the agent loses its
    write silently and still reports success. Verified against the
    reflected types rather than against another copy of my own wording.
    """
    from typing import get_args
    from lab import corpus
    from trackinizer.types import edges, inquiries

    stored = set(get_args(edges.Edge.Kind.__value__))
    labels = set(stored)
    for pol in edges.EDGE_POLICIES.values():
        for attr in ("forward_label", "inverse_label"):
            if getattr(pol, attr, None):
                labels.add(getattr(pol, attr))
    # Row fields AND edge fields. Collecting only the former is what
    # first failed this test on `valence`, which is real and lives on
    # the edge rather than on any row -- the two vocabularies are
    # separate and a charter legitimately uses both.
    fields: set[str] = {
        f.name for f in getattr(edges.Edge, "__dataclass_fields__", {}).values()}
    for name in get_args(inquiries.Inquiry.InquiryKind.__value__):
        cls = getattr(inquiries, name, None)
        if cls is not None:
            fields |= {f.name for f in
                       getattr(cls, "__dataclass_fields__", {}).values()}

    # Names belonging to our own envelope, which are legitimately not
    # graph vocabulary and must not be checked against it.
    ours = (set(contracts.Report.model_fields)
            | set(contracts.Finding.model_fields)
            | set(contracts.Ask.model_fields)
            | set(contracts.Blocker.model_fields)
            | {"skill", "trax", "disproves", "disfavors", "note"})
    commands = set(re.findall(r'commands\.add_parser\(\s*"([a-z_]+)"',
                              inspect.getsource(corpus)))

    for role, mod in mods().items():
        charter = getattr(mod, "CHARTER", "")
        for tok in set(re.findall(r"`([a-z_][a-z0-9_]{2,})`", charter)) - ours:
            assert tok in fields or tok in labels or tok in commands, (
                f"{role} names `{tok}` as graph vocabulary and nothing in "
                f"types/ has it; an agent told to write there loses the "
                f"write and still reports success")


def test_the_negating_edge_spellings_are_taught_not_banned() -> None:
    """This file's own earlier mistake, pinned so it cannot return.

    `disproves` was banned in a charter WITH A TEST ENFORCING THE BAN.
    The grammar resolves it to `proves` with the valence negated, so it
    is valid and it is the clearest spelling for an objection. Read off
    the grammar rather than asserted.
    """
    from trackinizer.trax import grammar
    table = getattr(grammar, "EDGES", {})
    if "disproves" in table:
        assert getattr(table["disproves"], "valence_negate", False) is True
        assert getattr(table["disproves"], "kind", "proves") == "proves"


# ═══════════════════ CODE THAT DECIDES THINGS IT SHOULD NOT


def test_the_quote_check_searches_every_field_the_row_has() -> None:
    """The worst failure mode available to code in this system.

    `_contains` once named five fields it would search. A quote genuinely
    sitting in a sixth read as not-verbatim, and the referee was handed
    that as evidence of fabrication — a false accusation against the
    corpus, produced by code, over a field name I failed to guess.

    So the fields come off the row.
    """
    from lab import graders
    for field in ("description", "outcome", "validation", "abstract",
                  "some_field_nobody_has_added_yet", "query", "sha"):
        row = {"kind": "Paper", "seq": 1, field: "The effect reverses above 40."}
        assert graders._contains(row, "the effect reverses above 40."), (
            f"a quote living in {field!r} reads as fabricated")
    assert not graders._contains({"kind": "Paper"}, "anything")
    assert not graders._contains({"description": "x"}, "")

    import inspect
    src = inspect.getsource(graders._contains)
    for guessed in ('"description"', '"title"', '"outcome"', '"abstract"'):
        assert guessed not in src, (
            f"{guessed} is back: a hand-listed field set here produces false "
            f"fabrication findings for every field it omits")


def test_the_loop_guard_makes_no_similarity_judgement() -> None:
    """Comparing the first eighty characters of a reason is a similarity
    judgement with an arbitrary cut in it: two different requests
    sharing an opening clause were called a loop and a productive
    exchange was stopped.

    Exact repetition is a fact. Near-repetition is a judgement, and the
    strict version fails in the right direction — a reworded repeat
    slips through, the turn budget still bounds it, and wrongly stopping
    work is worse than paying for one more turn.
    """
    from lab import round as rnd
    opener = "the design needs a control because " + "x" * 90
    history = [("CRITIC", opener + " of the temperature arm")]
    assert not rnd._looping(history, ("CRITIC", opener + " of the pressure arm")), (
        "two different requests sharing a long opening clause are not a loop")
    assert rnd._looping(history, ("CRITIC", opener + " of the temperature arm"))
    assert rnd._looping(history, ("CRITIC", opener.upper() + " OF THE   "
                                            "TEMPERATURE ARM")), (
        "case and whitespace are not meaning")

    import inspect
    src = inspect.getsource(rnd._looping)
    assert "[:80]" not in src and "[:60]" not in src, (
        "a truncation is back in the loop guard")


def test_the_role_registry_is_globbed_not_listed() -> None:
    """A hand-written list of candidate modules fails silently in the
    direction that matters: a new role exists, works, and is simply
    never discovered, so nothing can route to it and nothing says why."""
    assert not hasattr(contracts, "CANDIDATE_ROLES")
    found = contracts._candidates()
    assert {"scientist", "critic", "researcher"} <= set(found)
    for infra in ("contracts", "standard", "tools", "round", "conftest"):
        assert infra not in found, f"{infra} is not a role"
    assert not any(n.endswith("_test") for n in found)


# ═══════════ EVALUATION AGENTS ARE NOT ROUTABLE


def test_the_chief_cannot_be_asked_for() -> None:
    """Caught by the signature guard, and worth keeping caught.

    The Chief has a charter and a `run`, so the name-blind discovery
    found it and made it askable. It must not be. An agent that could
    route work to the Chief would learn what it is graded on, and an
    agent that knows the metric optimises the metric instead of doing
    the work — which is the one thing every charter in this system is
    built to prevent.

    Excluded by SHAPE rather than by name: a routable role takes the
    corpus and hands back a Report, and no evaluation-side agent does
    either. So the next evaluation agent is excluded the day it is
    written, without anyone remembering to.
    """
    from lab import chief

    assert chief.CHARTER and callable(chief.run), (
        "the Chief is supposed to exist and be runnable — just not askable")
    assert "CHIEF" not in contracts.roles()
    with pytest.raises(KeyError):
        contracts.runner("CHIEF")
    with pytest.raises(Exception):
        contracts.Ask(role="CHIEF", because="reconcile this")

    import inspect
    src = inspect.getsource(contracts._discovered)
    for by_name in ('"chief"', "'chief'", '!= "chief"'):
        assert by_name not in src, (
            f"the Chief is excluded by name ({by_name}); that is the "
            f"hand-written list again, and the next evaluation agent "
            f"would be discovered as a role")


def test_the_chief_sees_all_four_and_nobody_else_does() -> None:
    """The independence of the four readings is the whole value. Every
    referee is told the trade belongs to someone else, afterwards, in
    the open — so exactly one thing may see all four."""
    from lab import chief, standard

    class _R:
        verdicts: dict = {}
        broke = {m: "not read" for m in standard.METRICS}

    out = chief.prompt(_R())
    for metric in standard.METRICS:
        assert metric in out, f"the Chief cannot see {metric}"

    for metric in standard.METRICS:
        held = standard.grader(metric)
        others = [m for m in standard.METRICS if m != metric]
        for other in others:
            assert f"holding one standard: {other}" not in held, (
                f"the {metric} referee can see {other}")


def test_the_chief_is_told_not_to_sum_and_has_no_field_for_a_total() -> None:
    """An unweighted total IS a weight claim; a weighted one is a claim
    about value nobody wrote down. A round holds only if nothing
    regressed — domination, which is strictly harder than any average
    and refuses the round that raised three standards by inventing
    unsupported records."""
    from lab import chief
    from lab.contracts import Movement, Reckoning

    fields = set(Reckoning.model_fields)
    for total in ("score", "total", "sum", "average", "mean", "overall",
                  "weighted", "points"):
        assert total not in fields, f"a Reckoning can carry {total!r}"

    assert "Do not add them up" in chief.CHARTER
    assert "there is no score here and no field for one" in chief.CHARTER
    assert "There is no field for one" in chief.prompt(_Reading())

    mixed = Reckoning(
        standard="abc", thought="t",
        movements=[Movement(metric="A", moved="up two states", regressed=False),
                   Movement(metric="B", moved="up two states", regressed=False),
                   Movement(metric="C", moved="up two states", regressed=False),
                   Movement(metric="D", moved="down one", regressed=True,
                            because="claims added with no support")])
    assert not mixed.holds(), (
        "three strong rises and one regression must NOT hold; an average "
        "would have called that progress")


def test_a_lesson_must_name_its_target_and_its_own_test() -> None:
    """The one place the system could quietly exempt itself from its own
    standards. A method change with no stated measurement is a
    preference, and a loop accumulating preferences drifts rather than
    learns — so the lesson is sealed exactly like any claim in the
    graph."""
    from lab.contracts import Reckoning

    with pytest.raises(Exception, match="names no standard"):
        Reckoning(standard="a", thought="t", earned="be more rigorous")
    with pytest.raises(Exception, match="no measurement"):
        Reckoning(standard="a", thought="t", earned="search the claim",
                  aimed_at=["DISCOVERY"])
    ok = Reckoning(standard="a", thought="t", earned="search the claim",
                   aimed_at=["DISCOVERY"],
                   shows_it_worked="unchecked candidates fall")
    assert ok.holds(), "no movements means nothing regressed"
    assert Reckoning(standard="a", thought="t").earned == "", (
        "an empty lesson is valid and sometimes the honest answer")


def test_nothing_the_chief_concludes_can_reach_the_graph() -> None:
    """The referees compare before against after. A reckoning filed into
    the corpus means round n+1 grades a corpus containing round n's
    grades, and the climb measures itself."""
    from lab.contracts import Movement, Reckoning
    fields = set(Reckoning.model_fields) | set(Movement.model_fields)
    for fileable in ("filed", "asks", "writes", "produced", "handles",
                     "stands_on", "done"):
        assert fileable not in fields, (
            f"a Reckoning can carry {fileable!r}, which lets evaluation "
            f"output re-enter the corpus it is a verdict about")


class _Reading:
    verdicts: dict = {}
    broke: dict = {}


# ═══════════════ THE ROUND'S FINAL OUTPUT


def test_the_climbing_plan_is_looked_up_not_authored() -> None:
    """The round's final output is four standards, a climbing plan, and the
    mutation. The middle part is ASSEMBLED from the standard rather than
    asked of the Chief.

    Asking would invite a plausible-sounding instruction nobody had
    frozen. The whole value of `to_advance` is that it is fixed in the
    standard where a round cannot rewrite it — so what the next state
    requires is looked up from the state the referee actually named.
    """
    from lab import chief, graders, standard
    from lab.contracts import Movement, Reckoning, Verdict

    names = standard.standards()["DISCOVERY"].names()
    reading = graders.Reading(standard=standard.fingerprint())
    reading.verdicts["DISCOVERY"] = Verdict(
        metric="DISCOVERY", standard="s", thought="t",
        left_state=names[0], right_state=names[1])
    reading.broke["COVERAGE"] = "the referee declined"
    reckoning = Reckoning(
        standard=standard.fingerprint(), thought="one real refutation",
        movements=[Movement(metric="DISCOVERY", moved="up one",
                            regressed=False)],
        earned="search the claim, not its words", aimed_at=["DISCOVERY"],
        shows_it_worked="unchecked candidates fall")

    out = chief.feedback(reading, reckoning, newer_on="right")

    expected = standard.standards()["DISCOVERY"].states[1].to_advance
    assert expected in out, (
        "the climbing plan must be the standard's own to_advance, verbatim")
    assert "A condition on the corpus, not a method" in out
    assert "+1 state(s)" in out and names[1] in out

    assert "unread" in out and "not the same as unchanged" in out, (
        "an unread standard must not read as holding steady")
    for metric in standard.METRICS:
        assert metric in out, f"{metric} is missing from the final output"


def test_the_output_says_what_the_round_cost_and_still_carries_the_lesson()\
        -> None:
    """A standard fell, so the lesson matters MORE — it is the only lesson
    that knows what the method cost. The output names the cost and hands
    the method on; it does not refuse it."""
    from lab import chief, graders, standard
    from lab.contracts import Movement, Reckoning, Verdict

    names = standard.standards()["SUBSTANCE"].names()
    reading = graders.Reading(standard=standard.fingerprint())
    reading.verdicts["SUBSTANCE"] = Verdict(
        metric="SUBSTANCE", standard="s", thought="t",
        left_state=names[2], right_state=names[1])
    reckoning = Reckoning(
        standard=standard.fingerprint(), thought="it added hedged records",
        movements=[Movement(metric="SUBSTANCE", moved="down one",
                            regressed=True,
                            because="two records admit no refuting state")],
        earned="a method that cost a standard", aimed_at=["DISCOVERY"],
        shows_it_worked="something")

    out = chief.feedback(reading, reckoning, newer_on="right")
    assert "cost this round: SUBSTANCE fell" in out
    assert "a method that cost a standard" in out, (
        "the lesson must carry even when a standard fell")
    assert "what makes it worth having" in out
    assert "-1 state(s)" in out
    assert "regressed" in out
    for gate in ("REFUSED", "incumbent method stands", "admitted"):
        assert gate not in out, f"the admission gate is back: {gate!r}"


def test_an_empty_lesson_reads_as_a_result_not_a_gap() -> None:
    """A fabricated lesson is worse than none, because it will be
    followed."""
    from lab import chief, graders, standard
    from lab.contracts import Reckoning

    out = chief.feedback(
        graders.Reading(standard=standard.fingerprint()),
        Reckoning(standard=standard.fingerprint(), thought="nothing learned"),
        newer_on="right")
    assert "No lesson. A real result" in out
    assert "gets followed" in out


def test_nothing_in_the_final_output_is_a_score() -> None:
    """Three measurements per standard and not one of them is a number
    standing in for a judgement: a named state, a rate over the
    referee's own calls, and what the next state requires."""
    from lab import chief, graders, standard
    from lab.contracts import Reckoning

    out = chief.feedback(
        graders.Reading(standard=standard.fingerprint()),
        Reckoning(standard=standard.fingerprint(), thought="t"),
        newer_on="right")
    assert "No total" in out
    assert "what the method traded" in out
    for scored in ("score:", "/100", "out of 10", "grade:", "points"):
        assert scored not in out, f"the output carries {scored!r}"


def test_the_charter_goes_to_the_system_prompt_and_the_material_does_not()\
        -> None:
    """Checked at the one place it can actually be checked: the argv.

    Every role test asserts that `run()` passes `charter=`. This asserts what
    that turns into — the charter reaches the CLI through
    `--append-system-prompt`, and the material reaches it on stdin.

    APPENDED rather than replacing. The default system prompt is what tells
    the agent how to use bash, search and the file tools, and every one of
    these agents is useless without them, so `--system-prompt` would leave an
    agent that cannot act.
    """
    import lab.tools as tools

    seen: dict = {}

    class _Done:
        stdout = '{"result": "ok", "session_id": "", "num_turns": 1}'
        stderr = ""
        returncode = 0

    def fake_run(argv, **kw):
        seen["argv"] = argv
        seen["stdin"] = kw.get("input")
        seen["env"] = kw.get("env")
        return _Done()

    original = tools.subprocess.run
    tools.subprocess.run = fake_run           # type: ignore[assignment]
    try:
        bench = tools.Bench(cli="claude")
        bench.ask("SCIENTIST", "THE MATERIAL", ".",
                  charter="THE CHARTER", thinking=1234)
    finally:
        tools.subprocess.run = original       # type: ignore[assignment]

    argv = seen["argv"]
    assert "--append-system-prompt" in argv, (
        "the charter never reaches the system prompt")
    assert "--system-prompt" not in argv, (
        "replacing the system prompt strips the agent's knowledge of its own "
        "tools, and these agents are nothing without them")
    assert argv[argv.index("--append-system-prompt") + 1] == "THE CHARTER"
    assert "THE CHARTER" not in (seen["stdin"] or ""), (
        "the charter is in the user turn as well, which is the duplication "
        "the split exists to remove")
    assert seen["stdin"] == "THE MATERIAL"
    assert seen["env"]["MAX_THINKING_TOKENS"] == "1234", (
        "the reasoning budget is not reaching the agent")


def test_no_charter_means_no_system_prompt_flag() -> None:
    """A role that passes nothing gets the CLI's own default, rather than an
    empty system prompt — which is a different and worse thing, because it
    would override the default with nothing."""
    import lab.tools as tools

    seen: dict = {}

    class _Done:
        stdout = '{"result": "ok", "session_id": "", "num_turns": 1}'
        stderr = ""
        returncode = 0

    def fake_run(argv, **kw):
        seen["argv"] = argv
        return _Done()

    original = tools.subprocess.run
    tools.subprocess.run = fake_run           # type: ignore[assignment]
    try:
        tools.Bench(cli="claude").ask("X", "m", ".", charter="   ")
    finally:
        tools.subprocess.run = original       # type: ignore[assignment]

    assert "--append-system-prompt" not in seen["argv"]


def test_gemini_cli_flags_and_multiline_json_parsing() -> None:
    """Verify Bench(cli='gemini') passes Gemini CLI flags and parses Gemini JSON stats + structured response."""
    import json
    import lab.tools as tools

    seen: dict = {}
    gemini_stdout = json.dumps({
        "session_id": "98289810-b33c-40ed-aef4-99490f4955d0",
        "response": "```json\n{\"role\": \"RESEARCHER\", \"done\": true}\n```",
        "stats": {
            "models": {"gemini-4-hydrogen": {"api": {"totalRequests": 2}}},
            "tools": {"byName": {"google_web_search": {"count": 3}}},
        },
    }, indent=2)

    class _Done:
        stdout = gemini_stdout
        stderr = ""
        returncode = 0

    def fake_run(argv, **kw):
        seen["argv"] = argv
        seen["stdin"] = kw.get("input")
        return _Done()

    original = tools.subprocess.run
    tools.subprocess.run = fake_run           # type: ignore[assignment]
    try:
        bench = tools.Bench(cli="gemini", model="gemini-4-hydrogen", autonomy=tools.SANDBOXED)
        sess = bench.ask("RESEARCHER", "THE MATERIAL", ".", charter="THE CHARTER", schema='{"type":"object"}')
    finally:
        tools.subprocess.run = original       # type: ignore[assignment]

    argv = seen["argv"]
    assert "--append-system-prompt" not in argv
    assert "--permission-mode" not in argv
    assert "--json-schema" not in argv
    assert "--approval-mode" in argv and argv[argv.index("--approval-mode") + 1] == "yolo"
    assert "--model" in argv and argv[argv.index("--model") + 1] == "gemini-4-hydrogen"
    assert "<role_charter>" in seen["stdin"] and "THE CHARTER" in seen["stdin"]
    assert "THE MATERIAL" in seen["stdin"] and "<required_json_schema>" in seen["stdin"]
    assert sess.failed is False
    assert sess.turns == 2
    assert sess.looked_outward == 3
    assert sess.structured == {"role": "RESEARCHER", "done": True}


def test_gemini_quota_error_marks_exhausted() -> None:
    """Gemini CLI quota exhaustion sets sess.exhausted so round repair stops cleanly."""
    import lab.tools as tools

    class _QuotaFail:
        stdout = ""
        stderr = "Attempt 1 failed: You exceeded your current quota, please check your plan and billing details."
        returncode = 1

    original = tools.subprocess.run
    tools.subprocess.run = lambda *a, **kw: _QuotaFail()  # type: ignore[assignment]
    try:
        bench = tools.Bench(cli="gemini", model="gemini-4-hydrogen", autonomy=tools.SANDBOXED)
        sess = bench.ask("RESEARCHER", "THE MATERIAL", ".")
    finally:
        tools.subprocess.run = original                      # type: ignore[assignment]

    assert sess.failed is True
    assert sess.exhausted != ""


def test_gemini_transient_stderr_warning_ignored_when_run_succeeds() -> None:
    """Recovered 429/quota retry warnings on stderr do not mark a code==0 reply exhausted."""
    import json
    import lab.tools as tools

    class _Recovered:
        stdout = json.dumps({
            "session_id": "98289810-b33c-40ed-aef4-99490f4955d0",
            "response": '{"role": "RESEARCHER", "done": true}',
        })
        stderr = "Attempt 1 failed with status 429: You exceeded your current quota. Retrying with backoff..."
        returncode = 0

    original = tools.subprocess.run
    tools.subprocess.run = lambda *a, **kw: _Recovered()    # type: ignore[assignment]
    try:
        bench = tools.Bench(cli="gemini", model="gemini-4-hydrogen", autonomy=tools.SANDBOXED)
        sess = bench.ask("RESEARCHER", "THE MATERIAL", ".")
    finally:
        tools.subprocess.run = original                      # type: ignore[assignment]

    assert sess.failed is False
    assert sess.exhausted == ""
    assert sess.structured == {"role": "RESEARCHER", "done": True}


def test_claude_disables_auto_memory_and_reads_stream_rate_limit(tmp_path, monkeypatch) -> None:
    """Claude runs isolate repo auto-memory and detect 429 inside the stream transcript."""
    import json
    import lab.tools as tools

    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    stream_file = tmp_path / "projects" / "proj" / "sess-429.jsonl"
    stream_file.parent.mkdir(parents=True)
    stream_file.write_text(json.dumps({
        "type": "assistant",
        "error": "rate_limit",
        "apiErrorStatus": 429,
        "message": {"stop_reason": "stop_sequence", "content": [{"type": "text", "text": "You've hit your session limit"}]},
    }) + "\n")

    class _RateFail:
        stdout = json.dumps({"session_id": "sess-429", "is_error": True, "stop_reason": "stop_sequence", "result": ""})
        stderr = ""
        returncode = 1

    seen_env: dict = {}
    original_run = tools.subprocess.run

    def fake_run(argv, **kw):
        seen_env.update(kw.get("env") or {})
        return _RateFail()

    bench = tools.Bench(cli="claude", model="opus", autonomy=tools.SANDBOXED)
    tools.subprocess.run = fake_run                          # type: ignore[assignment]
    try:
        sess = bench.ask("CODER", "THE MATERIAL", str(tmp_path))
    finally:
        tools.subprocess.run = original_run                  # type: ignore[assignment]

    assert seen_env.get("CLAUDE_CODE_DISABLE_AUTO_MEMORY") == "1"
    assert sess.exhausted != ""


def test_claude_client_websearch_tool_calls_count_as_looked_outward(tmp_path) -> None:
    """Claude client-side WebSearch/WebFetch tool calls must count as outward
    activity even when server_tool_use is 0."""
    import json
    from types import SimpleNamespace
    import lab.tools as tools

    bench = tools.Bench(cli="claude", model="opus", autonomy=tools.SANDBOXED)

    class ToolCall:
        def __init__(self, name: str, arguments: dict) -> None:
            self.name = name
            self.arguments = arguments

    fake_records = (
        ToolCall("Bash", {"command": "ls"}),
        ToolCall("WebSearch", {"query": "x"}),
        ToolCall("WebFetch", {"url": "https://example.com"}),
    )

    class _FakeReader:
        def feed(self, line):
            return list(fake_records) if line.strip() else []
        def close(self):
            return []

    sess_dir = tmp_path / "proj"
    sess_dir.mkdir()
    (sess_dir / "abc-123.jsonl").write_text(json.dumps({"ok": True}) + "\n")

    bench.adapter = SimpleNamespace(
        session_dirs=lambda: (str(sess_dir),),
        matches_session_file=lambda p: p.suffix == ".jsonl",
        whole_file=False,
        reader=lambda: _FakeReader(),
    )
    sess = tools.Session(role="RESEARCHER", cli="claude", session_id="abc-123")
    bench._attach_trail(sess)
    assert sess.looked_outward == 2
    assert any("WebSearch" in m.text for m in sess.moves)


def test_every_role_sends_a_charter_that_names_what_it_is() -> None:
    """The opening line of every charter is a role, in the register the
    alphaseek agents use: "You are a X."

    Pinned because it is the difference between an agent that knows what it
    is and one handed a wall of rules. It also keeps the five from drifting
    into one another: a charter that cannot name its own role in its first
    sentence is a charter that has stopped being about one job.
    """
    import re

    for role, mod in mods().items():
        opening = mod.CHARTER.strip().split(".")[0]
        assert opening.startswith("You are "), (
            f"{role}'s charter does not open by saying what it is: "
            f"{opening[:80]!r}")
        assert re.search(r"\b[A-Z][A-Z ]{4,}\b", opening), (
            f"{role}'s charter names no role in caps: {opening!r}")
