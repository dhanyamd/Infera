"""The envelope, pinned.

These tests are about a boundary, so most of them assert that something
is REFUSED. The value of a contract is entirely in what it will not
carry: a model that accepts everything is a dataclass with extra steps,
and the failures below are each a thing that would otherwise be caught
several agents downstream, or never.
"""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from lab import contracts
from lab.contracts import Ask, Blocker, Finding, Report, roles


def _ok_finding(**over: object) -> Finding:
    base = dict(claim="X raises Y under Z", checked=True,
                could_have_failed="no difference between arms at n=400")
    base.update(over)
    return Finding(**base)  # type: ignore[arg-type]


def _ok_report(**over: object) -> Report:
    base = dict(role="SCIENTIST", thought="reasoned about it", done=True)
    base.update(over)
    return Report(**base)  # type: ignore[arg-type]


# ═══════════════════════════════════ HANDLES, NOT STRINGS


def test_a_handle_must_look_like_a_reference_off_the_graph() -> None:
    """A hallucinated citation is the cheapest way for a round to look
    well-evidenced, and it costs nothing to refuse here versus a lot to
    notice later. Every record in a rendered graph is Kind#number, and
    the reading brief tells every agent to cite in that form -- so a
    string in any other shape was not read off the graph.

    Exercised through a `Finding`, because `Handle` is an annotated
    `str` rather than a model: it is validated where it is USED, which
    is the whole point of the change.
    """
    assert _ok_finding(filed=["Belief#12"]).filed == ("Belief#12",)
    assert _ok_finding(filed=["  Experiment#4 "]).filed == ("Experiment#4",)
    for bad in ("Belief 12", "belief#12", "#12", "Belief#", "Belief#1a",
                "the belief about X", ""):
        with pytest.raises(ValidationError):
            _ok_finding(filed=[bad])


def test_the_handle_constraint_reaches_the_schema() -> None:
    """The bug this type was rewritten for, and the reason a round of
    manual CLI testing was worth doing.

    As a `BaseModel`, `Handle` rendered as an OBJECT -- so an agent had
    to emit `{"ref": "Belief#9"}` for every citation -- and its pattern
    lived in a Python validator, which meant it never reached the schema
    at all. The CLI enforcing structured output could not see the
    constraint, so a malformed handle was generated happily and refused
    only afterwards on our side. Both halves are pinned: the shape is a
    string, and the pattern travels with it.
    """
    blob = json.loads(contracts.schema())
    filed = blob["$defs"]["Finding"]["properties"]["filed"]
    assert filed["type"] == "array"
    assert filed["items"]["type"] == "string", (
        "a handle must render as a string; an object makes every citation "
        "a wrapper the agent has to get right for no benefit")
    assert filed["items"]["pattern"] == contracts.HANDLE_PATTERN, (
        "the pattern must be IN the schema, or the model generating "
        "structured output is not held to it and we are back to "
        "validating after the fact")
    assert "Handle" not in blob.get("$defs", {}), (
        "a handle should inline, not become a named object type")


def test_shape_is_checked_and_existence_is_not_claimed() -> None:
    """`Handle` cannot know whether a row exists, and pretending
    otherwise would be worse than not checking: a caller would stop
    resolving. `Report.handles()` exists so the resolving is easy to do
    and obvious to have skipped."""
    r = _ok_report(findings=[_ok_finding(
        filed=["Belief#9"],
        stands_on=["Experiment#2", "Belief#9"],
        argues_against=["Paper#77"])])
    assert set(r.handles()) == {"Belief#9", "Experiment#2", "Paper#77"}, (
        "handles() must deduplicate: the same row cited twice is one row "
        "to resolve")


# ═══════════════════════════════ SEALED RESEARCH FRONTS


def test_fronts_are_distinct_ranked_graph_handles() -> None:
    fronts = ("Issue#81", "Issue#82", "Issue#83")
    assert _ok_report(fronts=fronts).fronts == fronts
    with pytest.raises(ValidationError, match="must be distinct"):
        _ok_report(fronts=(fronts[0], fronts[0]))
    with pytest.raises(ValidationError):
        _ok_report(fronts=("Issue 81",))


def test_asks_and_findings_name_the_front_they_advance() -> None:
    report = _ok_report(
        done=False,
        fronts=("Issue#81",),
        findings=[_ok_finding(front="Issue#81", filed=("Belief#9",))],
        asks=[Ask(role="RESEARCHER", because="prior art", front="Issue#81")])
    assert set(report.handles()) == {"Issue#81", "Belief#9"}
    with pytest.raises(ValidationError):
        Ask(role="RESEARCHER", because="prior art", front="Issue 81")


def test_a_blocker_must_explain_the_obstacle_and_cite_graph_evidence() -> None:
    with pytest.raises(ValidationError, match="must cite the graph record"):
        Blocker(front="Issue#81", because="the data are unavailable")
    with pytest.raises(ValidationError, match="must say what prevented"):
        Blocker(front="Issue#81", because="  ", evidence=("Experiment#9",))

    blocker = Blocker(front="Issue#81", because="the raw data are unpublished",
                      evidence=("Experiment#9", "Paper#12"))
    report = _ok_report(fronts=("Issue#81",), blockers=(blocker,))
    assert set(report.handles()) == {"Issue#81", "Experiment#9", "Paper#12"}


# ═══════════════════════════ THE CANDIDATE / RESULT LINE


def test_a_check_must_have_been_able_to_fail() -> None:
    """The one blur every inflatable metric in this system depends on. A
    gap noticed is a question; a result is a question a check closed on.
    An agent asked for both in one sentence writes something that sounds
    like a check, so the envelope makes it state them separately and
    refuses the pair that cannot both be true."""
    with pytest.raises(ValidationError, match="not a check"):
        Finding(claim="X relates to Y", checked=True)
    with pytest.raises(ValidationError, match="not marked checked"):
        Finding(claim="X relates to Y", checked=False,
                could_have_failed="a null result")
    assert _ok_finding().checked
    assert Finding(claim="worth asking whether X relates to Y",
                   checked=False).checked is False


def test_unchecked_work_is_counted_and_not_merely_available() -> None:
    """A round reporting three findings from three candidates and one
    reporting three from forty are different rounds. Nothing else in the
    envelope separates them, and a discovery rate that climbs by looking
    away is the artefact this whole system is built against."""
    r = _ok_report(
        findings=[_ok_finding(),
                  Finding(claim="maybe X and W", checked=False)],
        abandoned=["W turned out to be two different quantities",
                   "no data for the Z arm"])
    assert r.unchecked() == 3, (
        "one unchecked finding plus two abandoned candidates is three "
        "things no check closed on")
    assert _ok_report(findings=[_ok_finding()]).unchecked() == 0


# ═══════════════════════════════════ ROUTING, NOT A PIPELINE


def test_the_role_registry_is_derived_from_what_imports() -> None:
    """A hand-listed registry goes stale in the one direction that
    matters: it keeps naming a role after the module stops working, and
    then an Ask validates against something the router cannot run.

    The unbuilt roles raise on import by design, so they are simply
    absent -- which is why an Ask to CRITIC fails today and will start
    passing the moment that file is implemented, with nothing here to
    update.
    """
    have = roles()
    assert "SCIENTIST" in have and "RESEARCHER" in have
    assert all(v.strip() for v in have.values()), (
        "each role must describe what it owns, or a routing agent "
        "choosing between them is choosing between names")
    for mandate in ("CRITIC", "CODER", "PLANNER", "CHIEF"):
        if mandate in have:
            continue
        with pytest.raises(ValidationError, match="no role named"):
            Ask(role=mandate, because="needed")


def test_an_ask_must_carry_its_reason() -> None:
    """Without a reason the router has two options, both bad: honour
    every request, and the round fans out until the budget is gone; or
    apply a threshold of its own, which is a policy nobody wrote down
    and nobody can review."""
    with pytest.raises(ValidationError, match="no reason"):
        Ask(role="RESEARCHER", because="   ")
    a = Ask(role="researcher", because="  need the prior art on Z  ",
            question="has anyone measured Z above 40?")
    assert a.role == "RESEARCHER", "the role name must normalise"
    assert a.because == "need the prior art on Z"


def test_a_report_either_ends_its_turn_or_names_who_is_next() -> None:
    """The routing invariant. Both set makes the agent's own judgement
    about whether its turn finished depend on an arbitrary tie-break in the
    router; neither set stops the turn without saying it stopped, which
    reads downstream as a crash rather than a conclusion. Round-level
    closure is a separate ledger, not the meaning of `done`."""
    with pytest.raises(ValidationError, match="done and also asks"):
        _ok_report(asks=[Ask(role="RESEARCHER", because="prior art")])
    with pytest.raises(ValidationError, match="neither finishes"):
        Report(role="SCIENTIST", thought="t")
    assert _ok_report().done
    assert Report(role="SCIENTIST", thought="t",
                  asks=[Ask(role="RESEARCHER", because="prior art")]).asks


def test_nothing_in_the_envelope_encodes_a_stage_order() -> None:
    """There must be no field saying where in a pipeline this sits --
    no `stage`, no `step`, no `next_role` with a default. A default
    successor IS a pipeline, written once and then invisible, and it
    would silently override the only routing signal the agent has.
    """
    fields = set(Report.model_fields) | set(Ask.model_fields)
    for banned in ("stage", "step", "phase", "order", "sequence",
                   "next_role", "then", "pipeline"):
        assert banned not in fields, (
            f"{banned!r} is a pipeline hiding in the envelope")
    assert Ask.model_fields["role"].is_required(), (
        "a default role is a default successor, which is a pipeline")


# ═══════════════════════════ RATIONALE AND HONESTY


def test_a_report_requires_a_concise_rationale() -> None:
    """The conclusion carries an inspectable decision-and-evidence rationale,
    not a demanded transcript of private chain-of-thought."""
    with pytest.raises(ValidationError, match="no reasoning"):
        Report(role="SCIENTIST", thought="  ", done=True)
    description = Report.model_fields["thought"].description or ""
    assert "Concise decision and evidence rationale" in description
    assert "Do not reproduce private chain-of-thought" in description


def test_the_shared_handoff_carries_the_contract_once() -> None:
    """Role prompts add only their own semantics; routing, field meanings,
    schema and exemplar have one source."""
    out = contracts.handoff("ROLE-SPECIFIC NOTE")
    assert out.count("WHAT YOU HAND BACK") == 1
    assert "ROLE-SPECIFIC NOTE" in out
    assert "there is no fixed pipeline here" in out
    assert "One or the other, never both" in out
    assert contracts.routing() in out
    assert contracts.schema() in out
    assert contracts.example() in out


def test_the_envelope_records_the_searches_including_empty_ones() -> None:
    """For a prior-art claim, a null search result is not missing evidence --
    it is bounded evidence about that search, not proof of world-first novelty.
    It has to survive the handoff or the next agent
    cannot tell which happened."""
    assert "searched" in Report.model_fields
    r = _ok_report(searched=["X above 40 degrees — nothing",
                             "X AND Z interaction — 3 hits, none measure it"])
    assert len(r.searched) == 2


def test_a_finding_can_say_it_was_already_known() -> None:
    """New to this corpus and old to the field is a real and useful
    outcome, and it is not a discovery. Without somewhere to put that,
    an agent either discards it or files it as a finding -- and the
    second is the failure the whole system is built against."""
    assert "known_already" in Finding.model_fields
    f = _ok_finding(known_already="Reported in 2019; this corpus had no record")
    assert f.known_already


# ═══════════════════════ NOTHING PRE-CHEWED, AGAIN


def test_no_content_field_is_an_enum_or_a_score() -> None:
    """An enum is a list of answers: an agent handed one files the
    nearest available option instead of what it found. A score invites
    the same optimisation the four referee briefs exist to prevent.

    Read off the generated schema rather than the source, because the
    schema is what an agent is actually shown.
    """
    blob = json.loads(contracts.schema())
    stack = [blob]
    seen_enums = []
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            if "enum" in node:
                seen_enums.append(node["enum"])
            for key, val in node.items():
                if key in ("type", "format"):
                    continue
                stack.append(val)
        elif isinstance(node, list):
            stack.extend(node)
    assert not seen_enums, f"the envelope offers a menu of answers: {seen_enums}"

    numeric = {name for name, f in Finding.model_fields.items()
               if f.annotation in (int, float)}
    assert not numeric, (
        f"{numeric} scores a finding; the four standards deliberately have "
        f"no numbers and neither should this")


def test_the_schema_is_generated_so_a_prompt_cannot_describe_a_dead_field()\
        -> None:
    """Every hand-written schema block in a prompt eventually describes
    a field that was renamed, and the agent then returns something the
    boundary refuses for a reason the prompt told it to do."""
    blob = json.loads(contracts.schema())
    assert set(blob["properties"]) == set(Report.model_fields), (
        "the rendered contract has drifted from the model")
    assert "$defs" in blob and {"Ask", "Blocker", "Finding"} <= set(blob["$defs"]), (
        "the nested shapes must render too, or the agent is told to "
        "return findings without being told what one is")


def test_the_scientist_is_handed_the_contract_and_told_what_routes() -> None:
    """The envelope only routes if the agent knows those two fields are
    the routing signal. Checked through the real prompt, since a
    contract the prompt never mentions is a contract the agent fails at
    the boundary for no stated reason."""
    from lab import scientist

    class _k:
        def render(self, *a: object, **kw: object) -> str:
            return "GRAPH"

    out = scientist.prompt(_k())
    flat = " ".join(out.split())
    assert "WHAT YOU HAND BACK" in flat
    assert "there is no fixed pipeline here" in flat
    assert "a stage nobody asks for does not happen" in flat
    assert "One or the other, never both" in flat
    assert '"could_have_failed"' in out, (
        "the generated schema is not reaching the prompt")
    assert out.index("GRAPH") < out.index("WHAT YOU HAND BACK"), (
        "the output contract must not precede the material")
