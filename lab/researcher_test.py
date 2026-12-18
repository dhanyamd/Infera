"""The Researcher's charter, pinned on the properties that make it work.

Not on its wording. A charter is prose and prose gets edited; what must
survive editing is the set of things it refuses to leave out.
"""

from __future__ import annotations

import re

import pytest
import pytest_asyncio

from trackinizer.server.store.core import Store
from trackinizer.wire.bodies import SubmitBelief, SubmitPaper

from lab import standard as st
from lab import reader as rd
from lab import researcher as rs


ACCOUNT = "lab-test@example.com"


def said(haystack: str, phrase: str) -> bool:
    """Whether the text says this, however it was wrapped."""
    return " ".join(phrase.split()).lower() in " ".join(haystack.split()).lower()


# ═════════════════════════════════════════════ WHAT IT MUST CARRY


def test_it_reasons_from_its_own_word() -> None:
    """Every charter here opens from what its role's NAME means, for the
    same reason the metric briefs do: a job description written against
    one project measures that project, while a role reasoned from its
    word survives a change of field."""
    assert said(rs.CHARTER, "To re-search is to search again")
    assert said(rs.CHARTER, "to RE-search is to search AGAIN")


def test_it_owns_the_outside_and_says_so() -> None:
    """The division of labour this role exists for. The Researcher owns
    fresh external evidence; the referees decide what that evidence means."""
    assert said(rs.CHARTER, "outside")
    assert said(rs.CHARTER, "Nobody else in this system looks outward")


def test_it_carries_the_distinction_the_whole_role_rests_on() -> None:
    """"Known to whom?" is the question that separates a discovery from
    a lookup.

    Without it the loop has a free and unlimited way to look like it is
    improving: paraphrase the field's textbook into records nobody here
    had typed. Every record new to the graph, every one old to the
    world. This is the failure that would make the system worthless
    rather than merely weak.
    """
    assert said(rs.CHARTER, "KNOWN TO WHOM")
    assert said(rs.CHARTER, "published years ago was never unknown")
    assert said(rs.CHARTER, "not a finding"), (
        "the charter must say what to file an existing-but-missing result "
        "AS, or it gets filed as a discovery")


def test_it_returns_frontier_extending_problems_not_just_papers() -> None:
    """External search must sharpen the research agenda, not merely attach
    citations to it. Apparent novelty remains a claim to verify."""
    c = rs.CHARTER
    assert said(c, "ranked research map")
    assert said(c, "consequential problem statements and apparently untested angles")
    assert said(c, 'Reason in "what if?" terms')
    assert said(c, "verify apparent novelty against prior art")
    assert said(c, "rank angles by what a discriminating check could change")


def test_it_reads_before_it_searches() -> None:
    """An agent that searches first spends its searches on things the
    corpus already has, then reports them as gaps."""
    assert said(rs.CHARTER, "Read the corpus whole before you search")
    assert said(rs.CHARTER, "meaningless question until you know what is "
                            "present")


def test_it_names_the_failure_that_passes_every_other_check() -> None:
    """A real source bent to fit: the identifier resolves, the paper
    exists, and the claim is what the agent needed rather than what the
    source says. Every check short of opening the source passes."""
    assert said(rs.CHARTER, "a real source bent to fit")
    assert said(rs.CHARTER, "open the source"), (
        "naming the failure without giving the test for it is decoration")


def test_it_requires_the_sign_of_a_disagreeing_source_to_be_recorded() -> None:
    """In this graph for-versus-against is the SIGN of a number, not a
    relation. A researcher that files a contradicting source as support
    has made the corpus confidently wrong, which is worse than leaving
    it ignorant."""
    assert said(rs.CHARTER, "the sign of its `valence`")
    assert said(rs.CHARTER, "argues against")
    assert said(rs.CHARTER, "as valuable as one that supports")


def test_it_must_report_the_searches_that_found_nothing() -> None:
    """A search that returned nothing is evidence about the field, and
    the next agent needs it. Reporting only the hits turns an absence of
    looking into an absence of findings."""
    assert said(rs.CHARTER, "including the ones that found nothing")


def test_it_must_say_what_it_could_not_establish() -> None:
    assert said(rs.CHARTER, "could not establish")
    assert said(rs.CHARTER, "concealed behind a confident summary")


# ══════════════════════════════════════ WHAT IT MUST NOT CARRY


def test_it_prescribes_no_method() -> None:
    """The agent brings its own rigour. Which databases, which queries,
    how deep, when to stop -- all of that is the skill we are paying
    for, and prescribing it caps the agent at our own imagination."""
    assert said(rs.CHARTER, "How you search is yours")
    assert said(rs.CHARTER, "How you search is yours")
    for recipe in ("step 1", "first run", "you must query",
                   "follow these steps", "in this order"):
        assert not said(rs.CHARTER, recipe), (
            f"the charter prescribes a method: {recipe!r}")


def test_it_names_no_metric() -> None:
    """The agents are not told what they are scored on.

    An agent that knows the mark optimizes the mark -- and the four
    graders are downstream, blind, and reading the same graph. The
    charter may describe good research; it may not name the yardstick.
    """
    # Checked in the CAPS form, which is how this system always writes a
    # metric, because the lowercase words are ordinary English that good
    # research prose uses unavoidably -- this charter says "not a lesser
    # activity than discovery", meaning the act, not the yardstick. An
    # earlier version uppercased the whole charter and so could not tell
    # those apart: the same false positive as a domain guard firing on
    # "a judge returns".
    for metric in st.METRICS:
        assert metric not in rs.CHARTER, (
            f"the charter names the metric {metric}, which invites "
            "optimizing it instead of doing the work")

    # And the phrasings that reveal a yardstick without naming one.
    for giveaway in ("you are scored on", "your score", "you are graded",
                     "to maximize", "will be measured on"):
        assert not said(rs.CHARTER, giveaway), (
            f"the charter tells the agent how it is judged: {giveaway!r}")


def test_it_names_no_field() -> None:
    """This agent must research any corpus in any domain."""
    text = rs.CHARTER.lower()
    for word in ("volatility", "momentum", "portfolio", "equities",
                 "climate", "protein", "vaccine", "genome", "oncology"):
        assert not re.search(rf"\b{word}\b", text), (
            f"the charter mentions {word!r}")


def test_it_asks_no_question_of_this_corpus() -> None:
    """The charter says what the job IS. The questions worth asking of a
    particular corpus are the agent's to find -- handing it ours makes
    it our research, done by a proxy."""
    assert not said(rs.CHARTER, "find out whether"), (
        "the charter is setting the agenda")
    # It may teach a habit of question ("if this is wrong, what goes with
    # it") but must not contain a filled-in research question, which
    # would necessarily carry a subject.
    assert not re.search(r"\bwhether the (effect|treatment|model)\b",
                         rs.CHARTER.lower())


# ═══════════════════════════════════════════ THE ASSEMBLED PROMPT


@pytest_asyncio.fixture(loop_scope="session")
async def seeded(store: Store) -> Store:
    claim = await store.submit_belief(SubmitBelief(
        title="a claim this corpus has not checked",
        description="asserted once and never revisited",
        owner="t", account=ACCOUNT, confidence=0.6,
        judgement="unproven"), actor="system")
    paper = await store.submit_paper(SubmitPaper(
        title="the one source behind it", description="",
        abstract="reports the result the claim leans on",
        owner="t", account=ACCOUNT, source="doi:10.0000/only",
        publication_type="article"), actor="system")
    await store.add_edge(from_id=paper, to_id=claim, edge_kind="proves",
                         valence=0.7, note="its only support",
                         actor="system")
    return store


@pytest.mark.asyncio(loop_scope="session")
async def test_the_prompt_puts_the_corpus_in_front_of_the_role(
        seeded: Store) -> None:
    """The corpus is the material and the charter is not.

    The ordering inside the material still matters and is still checked: how
    to read a graph of this kind, then what its parts mean, then the records
    themselves. What is no longer concatenated here is the role, which is the
    system prompt — so "read the corpus before you search" is already in
    force rather than arriving somewhere in the middle of the corpus.
    """
    k = await rd.read_store(seeded)
    text = rs.prompt(k)

    how = text.index("HOW TO READ THIS GRAPH")
    legend = text.index("THE LEGEND —")
    records = text.index("THE RECORDS —")
    assert how < legend < records, (
        "the material is assembled out of order: the reading brief, the "
        "legend and the records each depend on the one before")
    assert rs.CHARTER not in text, (
        "the charter is in the material; it belongs in the system prompt, "
        "above untrusted corpus text rather than buried inside it")
    assert said(rs.CHARTER, "Read the corpus whole before you search")

    # And the corpus really is in there, whole.
    for record in k.records:
        assert str(record["id"]) in text
        if record.get("description"):
            assert " ".join(str(record["description"]).split()[:5]) in text


@pytest.mark.asyncio(loop_scope="session")
async def test_earned_method_arrives_as_revisable_and_last(
        seeded: Store) -> None:
    """What the Chief learned in earlier rounds is METHOD, not STANDARD.

    It has to be marked as such, or a rule that happened to work once
    hardens into a constraint the agent will not argue with -- and the
    whole point of the mutation is that it is revisable.
    """
    k = await rd.read_store(seeded)
    earned = "prefer sources whose later citations you have also read"
    text = rs.prompt(k, task="establish what is settled here",
                     skill=earned)

    assert earned in text
    assert text.index(earned) > text.index("THE RECORDS —"), (
        "earned method should arrive after the corpus, being the more "
        "specific and more revisable of the two")
    assert earned not in rs.CHARTER, (
        "a lesson from an earlier round must never harden into the role's "
        "standing identity; it is offered per round and it is revisable")
    assert said(text, "not a standard you are judged against")
    assert said(text, "say so and say why"), (
        "an agent that cannot contradict an inherited rule cannot "
        "correct one"

    )


@pytest.mark.asyncio(loop_scope="session")
async def test_the_prompt_is_whole_and_sane_in_size(seeded: Store) -> None:
    """The material carries the brief, the legend, the structure and every
    record, and nothing is truncated at this size.

    The charter is counted separately because it is sent separately. Both
    halves are checked, since a role whose charter went missing would run
    with the CLI's default identity and produce plausible work against no
    standard at all.
    """
    k = await rd.read_store(seeded)
    text = rs.prompt(k)
    assert "characters cut" not in text
    assert len(text) > 25_000, (
        f"the material is only {len(text)} chars; something is missing")
    assert len(rs.CHARTER) > 2_000, (
        f"the charter is only {len(rs.CHARTER)} chars; a role this broad "
        f"cannot be specified that briefly")
