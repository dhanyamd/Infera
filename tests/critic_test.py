"""The Critic, pinned.

The property this agent lives or dies by is DISCRIMINATION: a reviewer
that always objects and one that always clears are the same instrument,
and neither carries information. So several tests below check that the
charter makes clearing a real outcome — which is the opposite of what
you would guard in a reviewer if you had not thought about it.

The rest check the two failures specific to this role: reviewing the
author's account instead of the work, and reviewing against the
reviewer's own preferences instead of what the work took on.
"""

from __future__ import annotations

import re

from lab import contracts, critic
from lab.contracts import Finding, Report


def said(haystack: str, phrase: str) -> bool:
    """Whether the text says this, however it was wrapped."""
    return " ".join(phrase.split()).lower() in " ".join(haystack.split()).lower()


class _k:
    def render(self, *a: object, **kw: object) -> str:
        return "THE GRAPH"


# ═══════════════════════════════════ IT MUST BE ABLE TO CLEAR


def test_clearing_is_a_real_outcome_not_a_failure_to_object() -> None:
    """The whole value of a judgement is that it could have gone the
    other way. A critic that cannot clear returns one verdict whatever
    it is shown, which is no verdict — and an agent will drift toward
    always-object unless told plainly that clearing is output."""
    c = critic.CHARTER
    assert said(c, "To criticize is to judge")
    assert said(c, "Not to disapprove")
    assert said(c, "If you cannot clear things, your objections are worth nothing")
    assert said(c, "both return a single verdict whatever you show them")
    assert said(c, "Clearing work you examined properly and found sound is your output")
    assert said(c, "Name what survived as explicitly as what did not"), (
        "a verdict listing only faults does not tell the author what to "
        "keep, so the next round rebuilds what was already sound")


def test_objection_and_clearance_are_derived_not_declared() -> None:
    """No severity field, deliberately: the envelope already carries the
    decision. An objection is a verdict pointing at what it disputes; a
    clearance points at nothing. Derived, so there is nothing to drift
    out of step with the handles."""
    assert "severity" not in Report.model_fields
    assert "severity" not in Finding.model_fields

    objection = Finding(claim="Experiment#4 measures the wrong quantity",
                        checked=True,
                        could_have_failed="the config naming the stated arm",
                        argues_against=["Experiment#4"])
    clearance = Finding(claim="Belief#9's support traces to two separate roots",
                        checked=True,
                        could_have_failed="both citations tracing to one paper")
    r = Report(role="CRITIC", thought="read it", done=True,
               findings=[objection, clearance])
    assert r.objections() == (objection,)
    assert r.clearances() == (clearance,)


def test_a_reviewer_that_never_clears_is_measurable() -> None:
    """Stated as a test because it is the reason `clearances()` exists:
    the degenerate reviewer must be visible as a number rather than as
    an impression someone forms over several rounds."""
    allobject = Report(
        role="CRITIC", thought="t", done=True,
        findings=[Finding(claim=f"objection {i}", checked=False,
                          argues_against=[f"Belief#{i}"])
                  for i in range(3)])
    assert allobject.clearances() == ()
    assert len(allobject.objections()) == 3


# ═══════════════════════ REVIEW THE WORK, NOT THE ACCOUNT


def test_the_charter_sends_it_to_the_work_not_the_description() -> None:
    """This agent's characteristic failure. A review assembled from
    reading write-ups is an opinion about a write-up, and the only
    reason the role exists is to be the thing that went and looked."""
    c = critic.CHARTER
    assert said(c, "Go and check. Do not review the description")
    assert said(c, "You are the independent reading")
    assert said(c, "an opinion about a write-up")
    for checkable in ("A number: run the code and compare", "A quotation: open the source and read the sentence",
                      "A seal: `trax <kind> N --changes`", "A novelty claim: search for the claim",
                      "An edge: read its `note` against its `valence`"):
        assert said(c, checkable), f"the charter omits {checkable!r}"
    assert said(c, "a prediction that appeared alongside its own answer is "
                   "not a prediction"), (
        "seal-precedence is the one check only history can do")


def test_the_envelope_under_review_is_not_privileged_over_the_graph() -> None:
    """The previous agent's report is a map of where to look rather than
    evidence for itself, and the material has to say so where the account
    itself arrives.

    The standing rule — go and check, do not review the description — is in
    the system prompt, so it is already in force by the time any account is
    handed over. What the material adds is the specific precedence: where the
    account disagrees with the graph or with what the code printed, the graph
    and the code win.
    """
    out = critic.prompt(_k(), carried="I found a great thing",
                        carried_from="SCIENTIST")
    assert "I found a great thing" in out
    assert said(critic.CHARTER,
                "Go and check. Do not review the description"), (
        "the warning must be standing instruction, not something the "
        "material has to carry every time an account arrives")
    assert "WHAT THE SCIENTIST HANDED YOU" in out, (
        "the sender must be named: work sent back reads differently from "
        "prior art, and the heading is what tells the agent which")
    flat = " ".join(out.split())
    assert "never evidence for itself" in flat
    assert "the graph and the code win" in flat
    assert "the disagreement is itself a finding" in flat


def test_the_corpus_is_the_material_and_the_charter_is_not() -> None:
    """Read the corpus whole first: the question a piece of work was meant to
    settle is reconstructed from the graph rather than from the author's
    framing of it.

    The instruction to do that lives in the system prompt, which is the one
    ordering that matters for this role. Its characteristic failure is
    reviewing an account of the work instead of the work, so the rule against
    it should not be competing for attention with the account itself.
    """
    out = critic.prompt(_k(), carried="account", carried_from="SCIENTIST",
                        task="look at X")
    assert "THE GRAPH" in out, "the Critic is handed no corpus"
    assert critic.CHARTER not in out, (
        "the charter is in the material; it belongs in the system prompt")
    assert said(critic.CHARTER, "Read the graph whole")
    assert said(critic.CHARTER, "Go and check. Do not review the description")


def test_the_easier_question_failure_is_named_explicitly() -> None:
    """The one defect no downstream referee can catch, because each of
    them is grading a property the work genuinely has. If this charter
    does not name it, nothing in the system looks for it."""
    c = critic.CHARTER
    assert said(c, "answers an easier question than the one that was asked")
    assert said(c, "the result is about something nobody wanted to know")
    assert said(c, "Not whether it is good work — whether it is this work")


def test_it_judges_what_was_claimed_not_what_it_would_have_done() -> None:
    """The discipline separating a review from a rewrite. An objection
    amounting to a preference spends the author's next round on the
    reviewer's taste.

    With the necessary exception, or the rule becomes a shield: an
    unstated assumption is still load-bearing.
    """
    c = critic.CHARTER
    assert said(c, "Hold the work to the standard it set itself")
    assert said(c, "invent no requirement it never took on")
    assert said(c, "is not a finding")
    assert said(c, "an unstated assumption is still load-bearing"), (
        "without the exception, 'it never claimed that' excuses every "
        "quiet dependency in the work")


def test_what_fools_a_reviewer_includes_both_directions() -> None:
    """Over-objecting and under-objecting are both failures here, and a
    charter warning only about leniency produces a reviewer that
    manufactures findings to look useful."""
    c = critic.CHARTER
    attack = c[c.index("Five things will fool you"):c.index("A verdict must say")]
    assert said(attack, "Fluency")
    assert said(attack, "Your own appetite for finding something")
    assert said(attack, "a manufactured objection costs the author a round")
    assert said(attack, "accepting something because it agrees with the corpus"), (
        "a corpus that only accepts what it already believes stops "
        "learning, and that is the lenient half of the failure")
    assert said(attack, "Stopping at the first defect")


# ═══════════════════════════ NO PROCEDURE, SAME AS THE REST


def test_the_charter_prescribes_no_procedure() -> None:
    """Same rule as the Scientist and for the same reason: what deserves
    attention depends entirely on what is in front of the reviewer. A
    seal written after its own result needs one glance; a well-built
    measurement of the wrong quantity needs the original question
    reconstructed from the graph."""
    c = critic.CHARTER
    assert not re.search(r"^STEP \d+", c, re.M)
    assert not re.search(r"^\s*\d+[.)]\s+[A-Z]", c, re.M), (
        "a numbered sequence is in the charter")
    assert said(c, "There is no checklist")
    assert said(c, "no fixed set of things to verify")
    assert said(c, "attack what is worth attacking")
    assert said(c, "hardest where the consequences are largest")


def test_no_threshold_is_handed_to_the_critic() -> None:
    """No cut points, same as everywhere else: judge against what the
    work and the graph actually show."""
    for line in critic.CHARTER.splitlines():
        found = re.findall(r"\b\d+\.\d+\b", line)
        assert not found, f"a numeric cut point: {line.strip()!r}"


def test_a_verdict_must_state_what_would_have_reversed_it() -> None:
    """A verdict no evidence could overturn is a position. And it must
    say what it actually DID to check, or the review cannot itself be
    reviewed."""
    c = critic.CHARTER
    assert said(c, "what would have changed your mind")
    assert said(c, "a verdict no evidence could reverse is a position rather than a judgement")
    assert said(c, "which code you ran, which source you opened")


def test_it_decides_when_to_stop_and_must_route_its_blocks() -> None:
    """Stopping is the agent's call, on belief rather than on effort.
    And a block has to name an owner: an objection nobody acts on stops
    the round without repairing anything, which is strictly worse than
    clearing it."""
    c = critic.CHARTER
    assert said(c, "You decide")
    assert said(c, "would not change your verdict")
    assert said(c, "not when you have found enough to look thorough")
    assert said(c, "asking for whoever should change it and saying what would make it right")
    assert said(c, "a blocking objection nobody owns")


def test_the_contract_reaches_the_prompt_with_its_routing_explained() -> None:
    """The envelope routes objections to an owner and clearances to Scientist
    integration. `done` ends the review turn, not the round."""
    out = critic.prompt(_k())
    flat = " ".join(out.split())
    assert "WHAT YOU HAND BACK" in flat
    assert "`asks` is the block" in flat
    assert "`done` ends only your review turn" in flat
    assert "ask the Scientist to integrate this `front`" in flat
    assert "There is no severity field, deliberately" in flat
    assert '"could_have_failed"' in out, "the schema is not reaching the prompt"
    assert out.index("THE GRAPH") < out.index("WHAT YOU HAND BACK")


def test_it_reviews_executed_work_once_not_every_stage() -> None:
    """One post-run review reads plan, code and result together. A separate
    plan checkpoint would add cost without adding the missing evidence."""
    c = critic.CHARTER
    assert said(c, "final independent check on a front's executed work")
    assert said(c, "not a checkpoint after every stage")
    assert said(c, "sealed plan, implementation and observed result together")
    assert said(c, "the Scientist integrates only what you clear")


def test_the_critic_is_now_a_routable_role() -> None:
    """The point of deriving the registry by import: this role became
    askable the moment the module stopped raising, with nothing to
    update anywhere."""
    have = contracts.roles()
    assert "CRITIC" in have
    assert said(have["CRITIC"], "Independently attempts to refute the work")
    asked = contracts.Ask(role="CRITIC", because="the seal looks retrofitted")
    assert asked.role == "CRITIC"


def test_the_critic_does_not_know_the_metrics() -> None:
    """An agent that knows what it is graded on optimises that instead
    of doing the work. The referees are downstream and separate."""
    for metric in ("SUBSTANCE", "COVERAGE", "DISCOVERY", "CALIBRATION"):
        assert metric not in critic.CHARTER, (
            f"the charter names {metric}")
