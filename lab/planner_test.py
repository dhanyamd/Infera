"""The Planner's charter and contract, held to what the role is for.

This role had no tests at all, which is how its charter drifted to a third
the length of every other role's while the system relied on it to fix the
goalposts before anyone writes code. The guards below are the properties that
make a design worth having; each one corresponds to a way a round fails
expensively when the design is weak.
"""

from __future__ import annotations

from lab import contracts, planner
from lab.reader import LEGEND, Knowledge


def said(text: str, phrase: str) -> bool:
    return phrase.lower() in text.lower()


def _graph() -> Knowledge:
    return Knowledge(records=[], edges=[], source="fixture",
                     at="2026-11-28T00:00:00Z", per_kind={}, legend=LEGEND)


# ═════════════════════ THE SEAL COMES BEFORE THE CODE


def test_the_design_is_sealed_before_anything_is_built() -> None:
    """The whole reason this role is separate from the one that implements.

    An agent that plans and then builds re-plans when the implementation
    turns out hard: the threshold drifts, the arm that will not converge gets
    dropped, the metric becomes the one the code happens to produce. Every
    step is locally reasonable and the round ends unable to be wrong.
    """
    c = planner.CHARTER
    assert said(c, "before anyone writes")
    assert said(c, "validation"), (
        "the refuting condition has to land in the field the schema keeps "
        "for it, or the seal is prose nobody can check a timestamp against")
    assert said(c, "cannot move the goalposts") or said(c, "re-plans")


def test_a_design_must_be_able_to_disappoint() -> None:
    c = planner.CHARTER
    assert said(c, "specific enough to be disappointed") or said(
        c, "nobody can be disappointed by has not planned anything")
    assert said(c, "refute")


# ═════════════════════ IT HAS TO REMOVE POSSIBILITIES


def test_the_design_discriminates_between_named_rivals() -> None:
    """A design that cannot remove a possibility is not an instrument.

    The most expensive design available is the one every rival explanation
    predicts identically: it runs, the numbers are real, the statistics hold,
    and nothing is ruled out. Only an explicit outcome-to-rival mapping
    catches that before it is paid for.
    """
    c = planner.CHARTER
    assert said(c, "rival")
    assert said(c, "every rival predicts identically") or said(
        c, "consistent with all of them")
    assert said(c, "confound"), (
        "a confound not mentioned is still load-bearing in the result")


def test_it_designs_a_frontier_extending_research_program() -> None:
    """The Planner's product is not a task list or one convenient test. It is
    a detailed problem and a decisive program whose runs remove possibilities."""
    c = planner.CHARTER
    assert said(c, "Your product is a decisive research program, not a task list")
    assert said(c, "detailed problem statement")
    assert said(c, 'Reason in "what if?" terms')
    assert said(c, "rank experiments by the possibilities they remove")
    assert said(c, "decisive, high-impact experiment—or coherent program of experiments") or said(
        c, "decisive experiment—or coherent program of experiments")
    assert said(c, "staged or parallel program")
    assert said(c, "what each run decides")
    assert said(c, "which later runs depend on earlier outcomes")
    assert said(c, "independent runs may be requested concurrently")


def test_the_controls_and_the_validation_are_part_of_the_design() -> None:
    """Whether the instrument works is the designer's question, not the
    builder's afterthought."""
    c = planner.CHARTER
    assert said(c, "must come out positive") or said(c, "known answer")
    assert said(c, "control that could have moved") or said(
        c, "could have moved and must not")
    assert said(c, "signal in noise") or said(c, "shuffled")


def test_resolving_power_is_established_before_precision_is_claimed() -> None:
    """An effect below the instrument's resolution is not a small effect."""
    c = planner.CHARTER
    assert said(c, "resolv")
    assert said(c, "borrowed") or said(c, "convention")
    assert said(c, "inconclusive"), (
        "a design with no inconclusive outcome will never return one")


def test_the_analysis_is_fixed_before_the_numbers_exist() -> None:
    """The measurement and the reading of it are separate decisions, and
    leaving the second open is how a round finds what it hoped for without
    doing anything wrong at any single step."""
    c = planner.CHARTER
    assert said(c, "before they exist") or said(c, "before you")
    assert said(c, "unit of analysis")
    assert said(c, "chosen after seeing the data") or said(
        c, "a choice the data made")


# ═════════════════════ IT HAS TO BE RUNNABLE, AND READABLE LATER


def test_the_plan_is_grounded_in_what_the_corpus_actually_holds() -> None:
    """A plan naming data nobody has is worse than no plan: the builder
    either invents the data or spends the round discovering it is absent, and
    both read afterwards as a coding failure rather than a planning one."""
    c = planner.CHARTER
    assert said(c, "by handle")
    assert said(c, "worse than no plan")
    assert said(c, "if an input is absent") or said(c, "where it would come from")


def test_the_design_is_auditable_by_someone_who_was_not_here() -> None:
    """The Critic's sharpest check — work that answers an easier question —
    is impossible against a design that only recorded what would be run."""
    c = planner.CHARTER
    assert said(c, "critic") or said(c, "none of your context")
    assert said(c, "answers THIS question or an easier one")


def test_no_procedure_is_prescribed() -> None:
    """Some questions need one measurement and a paragraph; some need a
    staged design whose second stage should not be specified yet."""
    c = planner.CHARTER
    assert said(c, "no template") or said(c, "there is no procedure")
    assert said(c, "staged")


# ═════════════════════ THE CONTRACT IT HANDS BACK


def test_the_planner_takes_the_loops_handoff_and_is_routable() -> None:
    """A role the loop cannot invoke has its work silently dropped."""
    assert "PLANNER" in contracts.roles()
    assert contracts.runner("PLANNER") is planner.run


def test_the_prompt_carries_the_routing_the_boundary_enforces() -> None:
    """A constraint the generating agent cannot see is a trap, not a
    constraint: a real Critic once asked for a role nobody had built and had
    a finished review refused at the boundary."""
    text = planner.prompt(_graph(), task="settle it",
                          skill="what an earlier round earned")

    assert "PLANNER" not in text.split("WHO YOU CAN ASK FOR")[0], (
        "role identity belongs in the charter, above the untrusted material")
    assert said(text, "who you can ask for")
    assert said(text, "within"), (
        "the scope field decides whether a sibling reads its own region or "
        "the whole corpus, and an agent cannot set a field it was never told "
        "about")
    assert said(text, "a design is not a finding")
    assert said(text, "not a standard you are judged against")
