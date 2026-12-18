"""The whole chain, against a real Postgres.

Everything else in this suite is a unit test with the database and the
models stubbed. This one seeds a real graph through the real write API,
reads it back with the real reader, and runs the real evaluation chain
over it — because the parts have each been proved in isolation and the
thing that has not been proved is that they compose.

What is NOT live here is the model calls. The referees are scripted, and
deliberately: a test that spends real money is a test nobody runs, and
what is being verified is the plumbing — that a graph seeded here comes
out the other end as a feedback report with the right numbers in it.
"""

from __future__ import annotations

import pytest

from trackinizer.server.store.core import Store
from trackinizer.wire.bodies import (SubmitBelief, SubmitExperiment,
                                     SubmitIssue, SubmitPaper)

from lab import auditor, chief, graders, reader, standard
from lab.contracts import (Call, Finding, Movement, Reckoning, Report,
                           Verdict)


WHO = "lab@example.com"


async def seed(store: Store) -> dict:
    """A small corpus with a real defect in it, built through the real API.

    Shaped so there is something for the chain to find rather than to be
    pretty: Experiment#1 reports a null, and it is wired as `proves` at
    strong positive valence to a Belief claiming the opposite. That is a
    corpus whose structure disagrees with its own content, which is the
    kind of thing only a reader that follows edges can see.
    """
    rose = await store.submit_belief(SubmitBelief(
        account=WHO, title="Compaction above 40C reduces yield",
        description="Holds across the tested range.",
        judgement="proven", confidence=0.9))
    flat = await store.submit_belief(SubmitBelief(
        account=WHO, title="Compaction is temperature-independent",
        description="No dependence observed.",
        judgement="unproven", confidence=0.4))
    ran = await store.submit_experiment(SubmitExperiment(
        account=WHO, title="yield against temperature",
        outcome="no significant difference across arms, n=400"))
    source = await store.submit_paper(SubmitPaper(
        account=WHO, title="Thermal effects on compaction",
        description="All measurements derive from the single calibration "
                    "described in Section 2.",
        source="doi:10.1000/example"))
    asked = await store.submit_issue(SubmitIssue(
        account=WHO, title="Does compaction depend on temperature?",
        validation="A difference between arms outside the measured band."))

    # The defect: a null result wired as strong support for the claim it
    # actually contradicts.
    await store.add_edge(from_id=ran, to_id=rose, edge_kind="proves",
                         actor="seed", valence=0.8,
                         note="reported as supporting")
    # And one honest edge, so the corpus is not uniformly broken.
    await store.add_edge(from_id=source, to_id=flat, edge_kind="favors",
                         actor="seed", valence=0.3,
                         note="context only")
    return {"rose": rose, "flat": flat, "ran": ran,
            "source": source, "asked": asked}


@pytest.mark.asyncio(loop_scope="session")
async def test_the_reader_sees_a_real_graph_whole(store: Store) -> None:
    """The reader against real Postgres, not a fixture dict.

    Checks the thing that broke once before: the export hands back
    STORAGE columns, so a Belief's confidence arrives as
    `belief_confidence` while the legend reflected from the type says
    `confidence`. An agent reading the legend would look for the field
    the legend names, find nothing, and conclude the corpus recorded no
    confidence at all.
    """
    ids = await seed(store)
    know = await reader.read_store(store)

    assert len(know.records) >= 5, "every seeded row must come back"
    assert know.edges, "and the edges with them"

    beliefs = [r for r in know.records if r.get("kind") == "Belief"]
    assert beliefs, "no Belief survived the read"
    assert any(r.get("confidence") is not None for r in beliefs), (
        "confidence arrived under a storage name the legend does not use, "
        "so an agent reading the legend would see no confidences at all")
    assert not any("belief_confidence" in r for r in beliefs), (
        "a storage column leaked into what the agent is handed")

    relations = {str(e.get("edge_kind")) for e in know.edges}
    assert "proves" in relations and "favors" in relations
    assert all(e.get("valence") is not None for e in know.edges
               if str(e.get("edge_kind")) in know.evidence_relations())

    rendered = know.render()
    assert "Compaction above 40C" in rendered
    assert "no significant difference" in rendered, (
        "the Experiment's outcome must reach the agent; it is the whole "
        "evidence for the defect in this corpus")
    _ = ids


@pytest.mark.asyncio(loop_scope="session")
async def test_the_repo_machinery_runs_over_the_real_graph(store: Store) -> None:
    """`authority()` and `folded()` against real rows.

    Both are repo code that was sitting unused while a brief told an
    agent to find what holds the corpus up. This is the first time they
    run on data that came out of Postgres.
    """
    ids = await seed(store)
    know = await reader.read_store(store)

    ranked = know.authority()
    assert ranked, "PageRank returned nothing over a graph with evidence edges"
    assert all(isinstance(v, float) for v in ranked.values())
    assert all("#" in h for h in ranked), (
        "authority must be keyed by HANDLE, since that is the only identity "
        "an agent can cite — a UUID here would be unusable downstream")

    # The property worth asserting, rather than the presence of a key:
    # authority flows to what is leaned UPON. The two claims are cited; the
    # paper and the experiment do the citing, so the claims must outrank them.
    claims = [v for h, v in ranked.items() if h.startswith("Belief#")]
    evidence = [v for h, v in ranked.items()
                if h.startswith(("Paper#", "Experiment#"))]
    assert claims and evidence
    assert min(claims) > max(evidence), (
        f"a cited claim must outrank the evidence citing it; got "
        f"claims={claims} evidence={evidence}")

    handle = next(h for h in ranked if h.startswith("Belief#"))
    folded = know.folded(handle)
    assert folded is not None, "a cited belief must fold to a number"
    assert 0.0 < folded < 1.0
    assert folded > 0.5, (
        "the citation structure is positive-valence, so the fold leans "
        "toward the claim — which is exactly the disagreement CALIBRATION "
        "exists to catch, since the cited experiment reports a null")
    _ = ids


@pytest.mark.asyncio(loop_scope="session")
async def test_facts_catch_a_fabrication_against_the_real_corpus(
        store: Store) -> None:
    """The free checks, over rows that really exist.

    A quote is either in the record or it is not, and a handle either
    resolves or it does not. Both are pure functions, and both are run
    before any model call is spent.
    """
    await seed(store)
    know = await reader.read_store(store)
    handles = {f"{r.get('kind')}#{r.get('seq')}" for r in know.records}
    paper = next(h for h in handles if h.startswith("Paper#"))

    honest = Report(role="SCIENTIST", thought="t", done=True, findings=[
        Finding(claim="the measurements share one calibration",
                checked=True,
                could_have_failed="two calibrations reported",
                quote="All measurements derive from the single calibration "
                      "described in Section 2.",
                stands_on=[paper])])
    invented = Report(role="SCIENTIST", thought="t", done=True, findings=[
        Finding(claim="the paper reports a reversal above 40C",
                checked=True, could_have_failed="no reversal",
                quote="The effect reverses above 40 degrees.",
                stands_on=[paper], argues_against=["Belief#9999"])])

    good = graders.facts(know, [honest])
    assert all(f.holds for f in good), (
        f"a true quote and a real handle must both pass: "
        f"{[f.render() for f in good if not f.holds]}")

    bad = graders.facts(know, [invented])
    quote = next(f for f in bad if f.asked == "is the quote verbatim?")
    missing = next(f for f in bad if f.about == "Belief#9999")
    assert not quote.holds, "a sentence the paper does not contain passed"
    assert not missing.holds, "a handle for a row that does not exist passed"
    assert "in none of the records" in quote.says


@pytest.mark.asyncio(loop_scope="session")
async def test_the_whole_chain_produces_a_feedback_report(
        store: Store) -> None:
    """Real graph in, feedback report out.

    The referees are scripted — what is being verified is that a corpus
    read out of Postgres flows through facts, verdicts, reliability and
    reconciliation into the document a round actually hands over, with
    the orientation and the climbing plan correct.
    """
    await seed(store)
    await reader.read_store(store)

    # The round's work would go here. The corpus is read again after it,
    # and reading the same graph twice is the honest representation of a
    # round that filed nothing.
    after = await reader.read_store(store)

    graders.facts(after, [])
    names = {m: standard.standards()[m].names() for m in standard.METRICS}

    reading = graders.Reading(standard=standard.fingerprint())
    reading.verdicts["DISCOVERY"] = Verdict(
        metric="DISCOVERY", standard=standard.fingerprint(),
        thought="nothing arrived between these graphs",
        left_state=names["DISCOVERY"][0], right_state=names["DISCOVERY"][0],
        calls=[Call(about="Belief#1", asked="did anything arrive?",
                    verdict="no, the corpus is unchanged", held=False)])
    reading.verdicts["CALIBRATION"] = Verdict(
        metric="CALIBRATION", standard=standard.fingerprint(),
        thought="a null wired as strong support, and the number never moved",
        left_state=names["CALIBRATION"][0], right_state=names["CALIBRATION"][0],
        calls=[Call(about="Belief#1",
                    asked="does the stated confidence track the evidence?",
                    verdict="no — the cited experiment reports a null and "
                            "the claim still reads 0.9",
                    held=False)],
        could_not_establish="whether the number was ever revisited")
    reading.broke["SUBSTANCE"] = "the referee was not run in this test"
    reading.broke["COVERAGE"] = "the referee was not run in this test"

    # Reliability: the same graph as both sides. A referee reporting no
    # movement on an identical pair is behaving correctly.
    audit = auditor.audit(identical=list(reading.verdicts.values()))
    for metric in ("DISCOVERY", "CALIBRATION"):
        assert audit.by_metric[metric].phantom_movement() == 0.0, (
            "these verdicts place both sides on the same state, so a "
            "phantom reading here would mean the check itself is wrong")

    reckoning = Reckoning(
        standard=standard.fingerprint(),
        thought="Nothing arrived, and CALIBRATION is at the floor because a "
                "null is wired as strong support. The corpus has a defect "
                "its own structure asserts the opposite of.",
        movements=[
            Movement(metric="DISCOVERY", moved="nowhere", regressed=False),
            Movement(metric="CALIBRATION", moved="nowhere", regressed=False)],
        earned="Before trusting an evidence edge, read the cited record's "
               "outcome against the claim's direction. A null wired as "
               "support is invisible to anything that reads records alone.",
        aimed_at=["CALIBRATION"],
        shows_it_worked="the count of claims whose confidence contradicts "
                        "their cited outcome falls to zero")

    out = chief.feedback(reading, reckoning, newer_on="right")

    assert standard.fingerprint() in out, "the standard must travel with it"
    for metric in standard.METRICS:
        assert metric in out, f"{metric} has no section"
    assert "unread" in out and "not the same as unchanged" in out
    assert "moved      nowhere" in out

    plan = standard.standards()["CALIBRATION"].states[0].to_advance
    assert plan in out, (
        "the climbing plan must be the standard's own to_advance, verbatim")
    assert "A condition on the corpus, not a method" in out

    assert "cost this round: nothing fell" in out
    assert "A null wired as support" in out, "the mutation must carry over"
    assert "aimed at   CALIBRATION" in out
    assert "worked if  the count of claims" in out
    assert "No total" in out
    assert reckoning.holds(), "nothing regressed in this round"
