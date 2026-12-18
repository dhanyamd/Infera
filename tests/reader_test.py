"""The reader, tested against a real Postgres running the real schema.

No mocks anywhere. What is under test is AGREEMENT WITH THE SCHEMA, and a
mock agrees with itself by construction.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio

from trackinizer.server.store.core import Store
from trackinizer.types.edges import EDGE_POLICIES, edge_annotations
from trackinizer.types.inquiries import KIND_TO_CLASS
from trackinizer.wire.bodies import SubmitBelief, SubmitIssue, SubmitPaper

from lab import reader as rd
from lab.reader import LEGEND, Knowledge


ACCOUNT = "lab-test@example.com"


# ═══════════════════════════════════════════════════ THE LEGEND
#
# Nothing here needs a database: the legend is read off the schema.


def test_every_relation_the_schema_has_reaches_the_reader() -> None:
    """A relation the store can hold and the legend omits is one an agent
    will meet in the graph with no idea what it means."""
    assert len(LEGEND.relations) == len(EDGE_POLICIES)
    for kind, policy in EDGE_POLICIES.items():
        r = LEGEND.relation(kind)
        assert r is not None, f"{kind} missing from the legend"
        assert r.description == policy.description, (
            f"{kind}: its description was rewritten, not carried")
        assert (r.forward, r.inverse) == (policy.forward_label,
                                          policy.inverse_label)


def test_the_legend_quotes_the_schema_rather_than_paraphrasing_it() -> None:
    """Every semantic sentence must be findable in the repo.

    If the legend says something the schema does not, we wrote it, and it
    is wrong the first time anyone edits the schema. Compared after the
    same de-markup the render applies, so this asks the real question --
    are these the schema's sentences -- and not the weaker one about
    whether the backticks survived.
    """
    import inspect
    import trackinizer.types.edges as _edges_mod
    import trackinizer.types.inquiries as _inq_mod
    sources = inspect.getsource(_edges_mod) + inspect.getsource(_inq_mod)
    assert sources, "the source files the legend quotes were not found"
    corpus = rd.plain(" ".join(sources.split()))

    for r in LEGEND.relations:
        assert rd.plain(" ".join(r.description.split()))[:60] in corpus, (
            f"{r.kind}: its description is not in the source")
    for name, prose, _scope in LEGEND.annotations:
        if prose:
            assert rd.opening(prose)[:60] in corpus, (
                f"{name}: its prose is not in the source")
    for kind in LEGEND.kinds:
        for fname, prose in kind.adds:
            assert rd.opening(prose)[:50] in corpus, (
                f"{kind.name}.{fname}: its prose is not in the source")

    rendered = LEGEND.render(full=True)
    assert "valence" in rendered and "polarity" in rendered, (
        "the legend never explains the sign of a valence, which is the one "
        "thing a reader cannot work out for itself")
    assert ":attr:" not in rendered and "``" not in rendered, (
        "documentation markup reached the reader")


def test_what_an_edge_carries_comes_from_the_schema() -> None:
    """Which relations take a valence is a schema constraint, not
    something to remember. Checked against the repo's own derivation."""
    published = edge_annotations()
    for r in LEGEND.relations:
        assert set(r.carries) == set(published[r.kind]), (
            f"{r.kind} carries {r.carries}, schema says {published[r.kind]}")

    valence = next(a for a in LEGEND.annotations if a[0] == "valence")
    assert set(valence[2]) == {"proves", "favors"}
    note = next(a for a in LEGEND.annotations if a[0] == "note")
    assert note[2] == (), "a note is valid on every relation"


def test_a_kind_explains_only_what_it_adds() -> None:
    """Belief's section should say what a judgement is. It should not
    re-explain `status`, which every kind has, nor list `proved_by`,
    which is a view of the edges rather than a column."""
    belief = next(k for k in LEGEND.kinds if k.name == "Belief")
    adds = dict(belief.adds)
    assert "judgement" in adds and "confidence" in adds, sorted(adds)
    assert "status" not in adds, "status is shared, not Belief's to explain"
    assert "proved_by" not in adds, "proved_by is a relation view"
    assert "status" in dict(LEGEND.shared)


def test_a_kind_that_is_not_knowledge_excludes_itself() -> None:
    """AccessGroup is an Artifact subclass whose own docstring says it
    "takes the edges every Inquiry takes, but cites no claim".

    It must not be read as part of the corpus -- counting access-control
    rows as evidence would be absurd. And it must exclude ITSELF, from
    the schema, rather than being named in our code, or the next
    non-knowledge kind upstream adds walks straight in.
    """
    assert "AccessGroup" in KIND_TO_CLASS, (
        "upstream removed the kind this test is about; re-point it at "
        "whatever kind is now outside the epistemology, or delete it")
    assert "AccessGroup" not in LEGEND.epistemic_kinds
    assert "AccessGroup" not in rd.knowledge_kinds()
    assert "AccessGroup" not in LEGEND.evidence_kinds

    # ...and it is still DESCRIBED, flagged, so an agent meeting one
    # knows what it is rather than wondering.
    note = next(k for k in LEGEND.kinds if k.name == "AccessGroup")
    assert note.epistemic is False
    assert "not knowledge" in LEGEND.render()

    # The rule is derived, not a name list: every other kind is in.
    assert set(LEGEND.epistemic_kinds) == set(KIND_TO_CLASS) - {"AccessGroup"}


def test_an_unknown_relation_needs_no_edit_here(monkeypatch: Any) -> None:
    """The real test of whether the vocabulary is read or remembered:
    invent a relation at runtime and check it comes through the legend
    AND the edge recovery with no edit to the reader."""
    from trackinizer.types.edges import EdgeKindPolicy

    invented = EdgeKindPolicy(
        description="a relation this file has never heard of",
        forward_label="zorches", inverse_label="zorched_by",
        from_kinds="inquiry", to_kinds="inquiry")
    patched = {**EDGE_POLICIES, "zorches": invented}
    monkeypatch.setattr(rd, "EDGE_POLICIES", patched)
    monkeypatch.setattr(rd, "edge_annotations",
                        lambda: {**edge_annotations(), "zorches": ["note"]})

    legend = rd.read_legend()
    r = legend.relation("zorches")
    assert r is not None, "the invented relation never reached the legend"
    assert r.description == invented.description
    assert "zorches" in legend.render()

    rows = [
        {"id": "a", "kind": "Belief", "seq": 1, "title": "A",
         "zorches": [{"id": "b", "kind": "Belief", "note": "because"}]},
        {"id": "b", "kind": "Belief", "seq": 2, "title": "B",
         "zorched_by": [{"id": "a", "kind": "Belief", "note": "because"}]},
    ]
    edges = rd.edges_of(rows, legend)
    assert len(edges) == 1, f"seen from both ends gave {len(edges)} edges"
    assert (edges[0]["from_id"], edges[0]["to_id"]) == ("Belief#1", "Belief#2")
    assert edges[0]["note"] == "because"


def test_the_legend_names_no_corpus() -> None:
    """The legend describes a schema. It must say nothing about any one
    graph's subject matter."""
    text = LEGEND.render(full=True).lower()
    for word in ("volatility", "momentum", "portfolio", "climate", "protein",
                 "vaccine", "returns"):
        assert word not in text, f"the legend mentions {word!r}"


def test_this_module_names_no_relation_and_no_kind() -> None:
    """The guard that keeps the vocabulary read rather than remembered.

    Scanned as identifiers and string constants in the module's own
    executable body, never as raw text -- a text scan finds the
    module's own prose, which is a mistake made four separate times
    before it stopped being made.
    """
    tree = ast.parse(Path(rd.__file__).read_text())
    vocabulary = (set(EDGE_POLICIES)
                  | {p.forward_label for p in EDGE_POLICIES.values()}
                  | {p.inverse_label for p in EDGE_POLICIES.values()}
                  | set(KIND_TO_CLASS))
    # The five slots are structure, not vocabulary: they are the names of
    # the columns every edge has, which is what makes an edge an edge.
    allowed = {"note", "valence", "labels", "priority", "Artifact"}
    offenders = []
    for top in tree.body:
        for node in ast.walk(top):
            found = None
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                found = node.value
            elif isinstance(node, ast.Attribute):
                found = node.attr
            elif isinstance(node, ast.Name):
                found = node.id
            if found in vocabulary and found not in allowed:
                offenders.append(f"{getattr(top, 'name', '<module>')}: {found}")
    assert not offenders, (
        "the reader names part of the graph's vocabulary instead of reading "
        f"it: {sorted(set(offenders))[:6]}")


# ═════════════════════════════════════ ROWS BACK INTO A GRAPH


def test_one_stored_edge_seen_twice_is_one_edge() -> None:
    rows = [
        {"id": "p", "kind": "Paper", "seq": 1, "title": "paper",
         "proves": [{"id": "b", "kind": "Belief", "valence": 0.8,
                     "note": "table 2"}]},
        {"id": "b", "kind": "Belief", "seq": 1, "title": "claim",
         "proved_by": [{"id": "p", "kind": "Paper", "valence": 0.8,
                        "note": "table 2"}]},
    ]
    edges = rd.edges_of(rows)
    assert len(edges) == 1
    e = edges[0]
    assert (e["from_id"], e["to_id"]) == ("Paper#1", "Belief#1"), (
        "a citation stores evidence -> claim")
    assert e["valence"] == 0.8
    assert e["note"] == "table 2"
    assert (e["child_reads"], e["parent_reads"]) == ("proves", "proved_by"), (
        "an edge must name itself from both ends")


def test_an_edge_off_the_end_of_the_read_is_kept_and_flagged() -> None:
    """Reading two kinds cuts every edge to a third. Dropping those
    silently gives a graph that looks whole and is not."""
    rows = [{"id": "b", "kind": "Belief", "seq": 1, "title": "claim",
             "proved_by": [{"id": "gone", "kind": "Paper"}]}]
    edges = rd.edges_of(rows)
    assert len(edges) == 1, "the edge to an unread record was dropped"
    assert edges[0]["peer_outside_read"] is True, "kept but not flagged"


def test_a_projection_never_lands_on_a_record() -> None:
    rows = [{"id": "b", "kind": "Belief", "seq": 1, "title": "t",
             "description": "d", "confidence": 0.7,
             "proved_by": [{"id": "p", "kind": "Paper"}]}]
    rec = rd.records_of(rows)[0]
    for field in LEGEND.projection_fields:
        assert field not in rec, f"{field} is still on the record"
    assert rec["confidence"] == 0.7 and rec["description"] == "d", (
        "a real column was dropped along with the projections")


def test_direction_survives_both_spellings() -> None:
    """`produced_by` and `produces` are one stored edge read from
    opposite ends. Both must land on the same arrow."""
    a = [{"id": "x", "kind": "Belief", "seq": 1,
          "produced_by": [{"id": "y", "kind": "Issue"}]}]
    b = [{"id": "y", "kind": "Issue", "seq": 1,
          "produces": [{"id": "x", "kind": "Belief"}]}]
    ea, eb = rd.edges_of(a)[0], rd.edges_of(b)[0]
    assert (ea["from_id"], ea["to_id"]) == ("Belief#1", "y")
    assert (eb["from_id"], eb["to_id"]) == ("x", "Issue#1")
    # Same shape: the child is the from-side under either spelling.
    assert ea["edge_kind"] == eb["edge_kind"]
    assert ea["from_kind"] == eb["from_kind"] == "Belief"


def test_a_row_with_no_seq_keeps_its_uuid() -> None:
    """An unreferenceable record beats a wrong reference."""
    rows = [{"id": "11111111-1111-1111-1111-111111111111", "kind": "Belief",
             "title": "no seq on this one"}]
    assert rd.records_of(rows)[0]["id"] == rows[0]["id"]


# ═══════════════════════════════ AGAINST A REAL POSTGRES


@pytest_asyncio.fixture(loop_scope="session")
async def seeded(store: Store) -> Store:
    """A small real graph, shaped so the facts only a graph can show are
    all present.

    Two READINGS OF ONE SOURCE both cite the main claim on their own, so
    a per-row listing shows four supporters while the structure shows
    three foundations -- lose that one source and two supporters go with
    it. Plus one citation that argues AGAINST its claim, which in this
    store is not a relation but the sign of a number.
    """
    issue = await store.submit_issue(SubmitIssue(
        title="does the effect survive out of sample",
        description="the question the beliefs below answer",
        owner="t", account=ACCOUNT, issue_kind=["question"]), actor="system")
    claim = await store.submit_belief(SubmitBelief(
        title="the effect survives out of sample",
        description="holds on held-out years at the same sign",
        owner="t", account=ACCOUNT, confidence=0.72,
        judgement="unproven"), actor="system")
    narrow = await store.submit_belief(SubmitBelief(
        title="the effect is concentrated in one regime",
        description="most of the measured effect comes from one period",
        owner="t", account=ACCOUNT, confidence=0.4,
        judgement="unproven"), actor="system")
    one = await store.submit_paper(SubmitPaper(
        title="first independent source", description="",
        abstract="reports the effect on an independent sample",
        owner="t", account=ACCOUNT, source="doi:10.0000/one",
        publication_type="article"), actor="system")
    two = await store.submit_paper(SubmitPaper(
        title="second source, read two ways", description="",
        abstract="one dataset that two separate readings both lean on",
        owner="t", account=ACCOUNT, source="doi:10.0000/two",
        publication_type="article"), actor="system")
    against = await store.submit_paper(SubmitPaper(
        title="a source that argues the other way", description="",
        abstract="finds no effect out of sample",
        owner="t", account=ACCOUNT, source="doi:10.0000/three",
        publication_type="article"), actor="system")
    reading_a = await store.submit_belief(SubmitBelief(
        title="the second source's sample is independent",
        description="reads the second source as a clean replication",
        owner="t", account=ACCOUNT, confidence=0.6,
        judgement="unproven"), actor="system")
    reading_b = await store.submit_belief(SubmitBelief(
        title="the second source's estimate is the larger one",
        description="reads the same source for magnitude, not sign",
        owner="t", account=ACCOUNT, confidence=0.5,
        judgement="unproven"), actor="system")

    await store.add_edge(from_id=one, to_id=claim, edge_kind="proves",
                         valence=0.8, note="table 2, held-out years",
                         actor="system")
    await store.add_edge(from_id=against, to_id=claim, edge_kind="proves",
                         valence=-0.7, note="finds the opposite",
                         actor="system")
    for reading, why in ((reading_a, "independence of the sample"),
                         (reading_b, "magnitude of the estimate")):
        await store.add_edge(from_id=two, to_id=reading, edge_kind="proves",
                             valence=0.6, note=why, actor="system")
        await store.add_edge(from_id=reading, to_id=claim, edge_kind="proves",
                             valence=0.5, note="carries the source up",
                             actor="system")
    await store.add_edge(from_id=one, to_id=narrow, edge_kind="favors",
                         valence=0.5, note="the one regime it holds in",
                         actor="system")
    await store.add_edge(from_id=claim, to_id=issue, edge_kind="produced_by",
                         note="answers the question", actor="system")
    return store


@pytest.mark.asyncio(loop_scope="session")
async def test_the_read_recovers_exactly_the_stored_edges(
        seeded: Store) -> None:
    """The recovery's correctness, settled against the edges table rather
    than against our reading of it."""
    k = await rd.read_store(seeded)
    async with seeded.engine.acquire() as conn:
        rows = await conn.fetch(
            "SELECT from_id, to_id, edge_kind, note, valence FROM edges")
        # Handles re-derived straight from SQL, so this compares the read
        # against the DATABASE and not against another of our functions.
        ref = {str(r["id"]): f"{r['kind']}#{r['seq']}"
               for r in await conn.fetch("SELECT id, kind, seq FROM inquiries")}

    def key(r: Any) -> tuple:
        return (ref[str(r["from_id"])], r["edge_kind"], ref[str(r["to_id"])])

    want = {key(r) for r in rows}
    got = {(e["from_id"], e["edge_kind"], e["to_id"]) for e in k.edges}
    assert want == got, (
        f"recovered {len(got)}, table holds {len(want)}; "
        f"missing {sorted(want - got)[:3]}, invented {sorted(got - want)[:3]}")

    for r in rows:
        e = next(x for x in k.edges
                 if (x["from_id"], x["edge_kind"], x["to_id"]) == key(r))
        if r["valence"] is not None:
            assert e.get("valence") == r["valence"]
        if r["note"]:
            assert e.get("note") == r["note"], "the edge note was lost"


@pytest.mark.asyncio(loop_scope="session")
async def test_the_read_carries_what_the_light_projection_drops(
        seeded: Store) -> None:
    """The bug this module exists to stop: an agent reading titles and
    calling it a corpus."""
    k = await rd.read_store(seeded)

    # The claim worth pinning, and the one a real bug was hiding behind:
    # a record arrives in the vocabulary of its TYPE, which is the same
    # vocabulary the legend is reflected from.
    #
    # Not "no column is dropped" -- some columns SHOULD be. The snapshot
    # hands back storage: `changed_xid`, `locked`, flattened cost
    # columns, and a Belief whose confidence is spelled
    # `belief_confidence`. The legend calls that field `confidence`,
    # because it reads the dataclass. Feeding storage columns alongside
    # a type-derived legend means an agent reads the legend, looks for
    # `confidence`, finds nothing, and concludes the corpus recorded
    # none. So the test is agreement between the two, derived from the
    # dataclass and naming no field.
    import dataclasses
    from trackinizer.types.inquiries import KIND_TO_CLASS as KINDS

    projections = set(k.legend.projection_fields)
    assert k.records, "nothing was seeded"

    for rec in k.records:
        declared = {f.name for f in dataclasses.fields(KINDS[rec["kind"]])}
        # Everything the record carries is either a field of its type, or
        # one of the two handles the reader adds.
        unexplained = set(rec) - declared - {"id", "uuid", "kind"}
        assert not unexplained, (
            f"{rec['id']} ({rec['kind']}) carries {sorted(unexplained)}, "
            "which its type does not declare -- so the legend cannot "
            "explain it and the agent cannot interpret it")

    # And every kind's own declared, populated fields really did arrive:
    # a Belief with its confidence and judgement, a Paper with its
    # abstract and source. Checked through the legend's own account of
    # what each kind adds, so this names nothing.
    seen: set[str] = set()
    for rec in k.records:
        note = next(n for n in k.legend.kinds if n.name == rec["kind"])
        for field, _prose in note.adds:
            if field not in projections and rec.get(field) not in (None, ""):
                seen.add(f"{rec['kind']}.{field}")
    assert len(seen) >= 6, (
        f"only {sorted(seen)} of the kinds' own fields arrived with values; "
        "the read is carrying structure but not substance")


@pytest.mark.asyncio(loop_scope="session")
async def test_a_record_is_keyed_by_the_reference_the_cli_takes(
        seeded: Store) -> None:
    """A handle must be the real one, or an agent cannot act on what it
    read. Checked by parsing every id back with the CLI's own parser."""
    from trackinizer.trax.grammar import parse_ref

    k = await rd.read_store(seeded)
    for rec in k.records:
        ref = parse_ref(str(rec["id"]))          # raises if unparseable
        assert getattr(ref, "kind", None) == rec["kind"]
        assert rec.get("uuid"), "the row's uuid was dropped"
    ids = {r["id"] for r in k.records}
    for e in k.edges:
        if e.get("peer_outside_read"):
            continue
        assert e["from_id"] in ids and e["to_id"] in ids


@pytest.mark.asyncio(loop_scope="session")
async def test_the_graph_shows_what_a_list_of_rows_cannot(
        seeded: Store) -> None:
    """Why a graph at all, on real rows.

    Three facts about the seeded corpus, none of them in any row:
    the main claim lists four citations but rests on three places; one
    source carries two claims, so if it is wrong both move; and one of
    the four citations argues AGAINST the claim, which in this store is
    the sign of a number rather than a relation a reader could spot by
    its name.
    """
    k = await rd.read_store(seeded)
    main = next(r["id"] for r in k.claims() if "survives" in r["title"])

    conv = k.convergence(main)
    assert conv["direct_supporters"] == 4, conv
    assert conv["distinct_foundations"] < conv["direct_supporters"], (
        "two supporters share one source, so foundations must be fewer "
        f"than supporters: {conv}")

    bearing = k.load_bearing()
    assert bearing and bearing[0]["claims_resting_on_it"] >= 2, bearing[:2]

    dis = k.disagreement()
    assert len(dis) == 1, f"negative valence not read as disagreement: {dis}"
    assert dis[0]["valence"] < 0

    assert "AGAINST" in k.render(legend=False), (
        "opposition is in the data but not in the rendering")


@pytest.mark.asyncio(loop_scope="session")
async def test_the_render_is_the_whole_graph_and_the_whole_legend(
        seeded: Store) -> None:
    k = await rd.read_store(seeded)
    text = k.render()
    for rec in k.records:
        assert str(rec["id"]) in text, f"record {rec['id']} missing"
        if rec.get("description"):
            opening = " ".join(str(rec["description"]).split()[:5])
            assert opening in text, f"record {rec['id']} lost its content"
    for e in k.edges:
        assert e["from_id"] in text and e["to_id"] in text
    for r in LEGEND.relations:
        assert r.kind in text, f"relation {r.kind} is not in the render"
    assert str(len(k.records)) in text, "the render never says how much"


@pytest.mark.asyncio(loop_scope="session")
async def test_a_narrowed_read_says_that_it_is_narrowed(
        seeded: Store) -> None:
    """Asking for two kinds must produce a graph that admits it cut
    edges, not one that looks complete."""
    k = await rd.read_store(seeded, kinds=("Belief", "Paper"))
    assert set(k.per_kind) == {"Belief", "Paper"}
    assert [e for e in k.edges if e.get("peer_outside_read")], (
        "the produced_by edge to the Issue vanished without a word")
    assert k.narrowed == ("Belief", "Paper")
    report = k.report()
    assert "did not include" in report, "the cut edges go unmentioned"
    assert "NARROWED" in report, (
        "a reader cannot tell an excluded record from an absent one")


@pytest.mark.asyncio(loop_scope="session")
async def test_the_store_and_file_paths_agree(
        seeded: Store, tmp_path: Path) -> None:
    """Both read paths share the server's own serializer, so they cannot
    drift. Pinned, because two readers of one graph disagreeing is a
    whole day to find."""
    from trackinizer.server.api._deps import tag_row

    live = await rd.read_store(seeded)
    rows = []
    for kind in rd.knowledge_kinds():
        rows.extend(tag_row(r) for r in await seeded.list_kind(kind, limit=1000))
    saved = tmp_path / "rows.json"
    saved.write_text(json.dumps(rows, default=str))
    offline = rd.read_file(saved)

    assert {r["id"] for r in live.records} == {r["id"] for r in offline.records}
    assert ({(e["from_id"], e["edge_kind"], e["to_id"]) for e in live.edges}
            == {(e["from_id"], e["edge_kind"], e["to_id"])
                for e in offline.edges})


# ═══════════════════════════════════════════ THE READING BRIEF


def test_the_brief_defuses_every_misread_the_conventions_invite() -> None:
    """Four conventions in this graph each invert a conclusion if read
    naively. The brief exists to defuse exactly those, so each one being
    covered is the thing worth pinning -- not the wording."""
    brief = rd.READING.lower()

    # 1. edges store child -> parent, so evidence points UP at a claim.
    assert "child" in brief and "older" in brief
    assert "both ends" in brief, (
        "an agent standing at either end needs the word for what it sees")

    # 2. for-vs-against is the SIGN of a valence, not a relation. A
    #    reader that counts citations calls a contested claim supported.
    assert "sign" in brief and "objection" in brief
    assert "contested" in brief

    # 3. a confidence is authored, not derived from the evidence.
    assert "testimony" in brief or "not a computation" in brief

    # 4. the structure states facts; what they MEAN is the agent's.
    assert "verdict" in brief
    assert "count as a grade" in brief


def test_the_brief_teaches_reading_and_prescribes_no_conclusion() -> None:
    """The line this brief must not cross.

    It may say how to read a corpus. It may not hand over the questions
    to ask of THIS corpus, or name a metric to go and improve -- an
    agent told which number it is scored on optimizes the number.
    """
    brief = rd.READING

    # The four metrics are the evaluation: downstream, blind, and not the
    # agent's business. Naming one here tells the agent what it is marked
    # on, and an agent that knows the mark optimizes the mark.
    #
    # (An earlier version of this test also banned question marks, on the
    # theory that any question in the brief becomes the agent's agenda.
    # That was wrong: a rhetorical question like "if this one is wrong,
    # what else goes with it" teaches a reading habit rather than setting
    # an agenda, and banning the punctuation only forced worse prose. The
    # real line is subject matter, which is what is checked below.)
    for metric in ("SUBSTANCE", "COVERAGE", "DISCOVERY", "CALIBRATION"):
        assert metric not in brief.upper(), (
            f"the brief names {metric}, which invites optimizing it")

    # And no domain: this brief reads any corpus in any field.
    for word in ("volatility", "momentum", "portfolio", "climate", "protein",
                 "vaccine", "returns", "market"):
        assert word not in brief.lower(), f"the brief mentions {word!r}"


def test_the_brief_demands_handles_rather_than_adjectives() -> None:
    """A reading that produces adjectives cannot be checked. One that
    produces handles can be wrong, which is what makes it worth having
    -- and the handles are the same references the CLI takes, so a
    reading is directly actionable."""
    assert "by handle" in rd.READING
    assert "Kind#number" in rd.READING


def test_the_brief_points_to_executed_runtime_reading() -> None:
    brief = rd.READING
    assert "RUNTIME GRAPH READING HAS ALREADY RUN" in brief
    assert "partitioned the supplied graph from its own structure" in brief
    assert "traversed every cluster to full depth" in brief
    assert "Independent cluster traversals ran concurrently" in brief
    assert "python graph.py clusters" in brief
    assert "python graph.py cluster PARTITION:KEY" in brief
    assert "every record body" in brief
    assert "every directed edge inside the cluster" in brief
    assert "every connection crossing its boundary" in brief
    assert "reconstructed knowledge flow" in brief
    assert "connected components" in brief
    assert "fixed cluster count or domain rule" in brief
    assert "No reading report, notebook, memory file or graph write" in brief
    assert "python graph.py chain RECORD" in brief
    assert "reached_by" in brief
    assert "Descent is not evidence" in brief
    assert "not a relationship, evidence, or rule for finding new knowledge" in brief


def test_runtime_navigation_reaches_every_scientific_role(tmp_path) -> None:
    from lab import critic, planner, researcher, scientist

    knowledge = Knowledge(
        records=[], edges=[], source="fixture", at="2026-11-27T00:00:00Z",
        per_kind={}, legend=LEGEND, corpus_path=str(tmp_path))
    instructions = "\n".join(knowledge.corpus_instructions())
    assert "graph.py" in instructions and " islands" in instructions
    assert "graph.py" in instructions and " families" in instructions
    assert "membership is navigation, never evidence" in instructions.lower()
    for role in (scientist, researcher, planner, critic):
        out = role.prompt(knowledge).lower()
        assert out.count("graph navigation") == 1
        assert "enumerates all islands and clusters" in out
        assert "runtime cluster traversal has already executed" not in out
        assert "graph.py islands" in out
        assert "graph.py families" in out
        assert "`clusters`" in out
        assert "`cluster partition:key`" in out
        assert "`chain record`" in out
        assert "`walk record --direction in --order bfs|dfs`" in out
        assert "unrooted" not in out
        assert any(phrase in out for phrase in (
            "neither a relationship nor evidence", "never evidence",
            "not evidence", "never accept co-location as evidence"))


@pytest.mark.asyncio(loop_scope="session")
async def test_the_render_leads_with_how_to_read_then_what_it_means(
        seeded: Store) -> None:
    """Order matters: conventions before data, or the data is misread
    before the conventions arrive."""
    k = await rd.read_store(seeded)
    text = k.render()
    how = text.index("HOW TO READ THIS GRAPH")
    legend = text.index("THE LEGEND —")
    structure = text.index("THE STRUCTURE —")
    records = text.index("THE RECORDS —")
    assert how < legend < structure < records, (
        "the render presents its parts out of reading order")

    # And each part is droppable, because an agent re-reading the graph
    # mid-round should not pay for the brief a second time.
    assert "HOW TO READ" not in k.render(reading=False)
    assert "THE LEGEND —" not in k.render(legend=False)


@pytest.mark.asyncio(loop_scope="session")
async def test_both_read_paths_speak_one_vocabulary(seeded: Store) -> None:
    """The guard for the bug the end-to-end audit found.

    `read_store` goes through the snapshot; `read_api`/`read_file` go
    through the HTTP rows. If those two disagree on what a field is
    CALLED, half the system reads `confidence` and half reads
    `belief_confidence`, and whichever agent is on the wrong side
    concludes the corpus recorded nothing.

    The earlier version of this test compared ids and edge triples only.
    Both paths passed it while disagreeing on six field names, which is
    why this one compares the field sets themselves.
    """
    from trackinizer.server.api._deps import tag_row

    snapshot = await rd.read_store(seeded)
    wire = rd.records_of([tag_row(r) for kind in rd.knowledge_kinds()
                          for r in await seeded.list_kind(kind, limit=1000)])

    by_kind_snapshot: dict[str, set[str]] = {}
    by_kind_wire: dict[str, set[str]] = {}
    for rec in snapshot.records:
        by_kind_snapshot.setdefault(rec["kind"], set()).update(rec)
    for rec in wire:
        by_kind_wire.setdefault(rec["kind"], set()).update(rec)

    assert by_kind_snapshot, "the snapshot read nothing"
    for kind, fields in by_kind_snapshot.items():
        assert fields == by_kind_wire.get(kind), (
            f"{kind}: the two read paths disagree. only via snapshot "
            f"{sorted(fields - by_kind_wire.get(kind, set()))}, only via "
            f"wire {sorted(by_kind_wire.get(kind, set()) - fields)}")


@pytest.mark.asyncio(loop_scope="session")
async def test_a_record_carries_nothing_the_legend_cannot_explain(
        seeded: Store) -> None:
    """Every field on every record must appear somewhere in the legend,
    or an agent meets a value with no way to interpret it."""
    k = await rd.read_store(seeded)
    legend = k.legend.render(full=True)
    explained = ({f for _n, f in [(n, f) for n in k.legend.kinds
                                  for f, _p in n.adds]}
                 | {f for f, _p in k.legend.shared}
                 | {"id", "uuid", "kind"})
    for rec in k.records:
        for field in rec:
            assert field in explained or field in legend, (
                f"{rec['id']} carries {field!r}, which the legend never "
                "mentions")


@pytest.mark.asyncio(loop_scope="session")
async def test_an_experiment_arrives_with_its_metric_curve(
        store: Store) -> None:
    """An Experiment's series is the measurement itself, and no agent can
    ask for it later. Untested until now, because the first seed had no
    Experiment at all -- which is how untested code stays broken."""
    from trackinizer.wire.wire_metrics import MetricPoint
    from trackinizer.wire.bodies import SubmitExperiment

    run = await store.submit_experiment(SubmitExperiment(
        title="a run that logged a curve",
        description="forty steps of a loss that actually moves",
        owner="t", account=ACCOUNT, outcome="converged"), actor="system")
    points = [MetricPoint(key="loss", step=i, value=1.0 / (i + 1))
              for i in range(40)]
    logged, _skipped = await store.log_metrics(run, points)
    assert logged == 40, f"the seed only logged {logged} points"

    k = await rd.read_store(store)
    handle = next(r["id"] for r in k.records if r["kind"] == "Experiment")
    series = k.series.get(handle)
    assert series, (
        f"the Experiment arrived with no series; read {sorted(k.series)}")
    assert len(series) == 40, f"got {len(series)} of 40 points"

    # The curve, not a summary: the actual values, in step order.
    values = [pt["value"] for pt in sorted(series, key=lambda x: x["step"])]
    assert values[0] > values[-1], "the series is not in step order"
    assert values[0] == 1.0 and abs(values[-1] - 1 / 40) < 1e-9

    assert "metric points" in k.report(), (
        "the read never mentions that it carries a curve")


@pytest.mark.asyncio(loop_scope="session")
async def test_a_record_arrives_with_its_own_history(store: Store) -> None:
    """Whether a confidence was ever REVISITED is not in the record as it
    now stands -- only in the audit log. For a corpus that is supposed to
    improve, that is the difference between a number someone stands
    behind and a number nobody went back to."""
    claim = await store.submit_belief(SubmitBelief(
        title="a claim whose author changed their mind",
        description="set low, then raised once the evidence landed",
        owner="t", account=ACCOUNT, confidence=0.3,
        judgement="unproven"), actor="system")
    await store.set_confidence(claim, 0.85, actor="system",
                               reason="two independent replications landed")

    k = await rd.read_store(store)
    handle = next(r["id"] for r in k.records if r["kind"] == "Belief")
    events = k.history.get(handle)
    assert events, f"no history; read {sorted(k.history)}"

    revision = next((e for e in events if e["what"] != "created"), None)
    assert revision is not None, (
        f"the revision never arrived; only {[e['what'] for e in events]}")
    assert revision["why"] == "two independent replications landed", (
        "the reason the author gave was dropped, which is the only place "
        "the thinking behind a revision is written down")

    # The delta, old -> new, and ONLY what actually moved.
    moved = revision["moved"]
    assert any(before == 0.3 and after == 0.85
               for before, after in moved.values()), (
        f"the revision does not record 0.3 -> 0.85: {moved}")

    # The trap this filtering exists for: the cost columns are written on
    # every audit row with the SAME value on both sides, so reporting
    # populated columns instead of CHANGED ones puts noise on every
    # single event in the graph.
    for field, (before, after) in moved.items():
        assert before != after, (
            f"{field} is reported as moved but did not move: "
            f"{before!r} -> {after!r}")

    assert "touched after being created" in k.report()


@pytest.mark.asyncio(loop_scope="session")
async def test_coverage_audit(seeded: Store) -> None:
    """What of the snapshot actually reaches an agent, measured rather
    than assumed. Printed so a change in coverage is visible, and
    asserted where the answer is a deliberate choice."""
    export = await seeded.export_graph()
    k = await rd.read_store(seeded)
    reaches = {
        "inquiries": len(k.records),
        "edges": len(k.edges),
        "experiment_metrics": sum(len(v) for v in k.series.values()),
        "change_log": sum(len(v) for v in k.history.values()),
    }
    print("\n  TABLE                  in snapshot   reaches the agent")
    for name, rows in export.tables:
        got = reaches.get(name)
        print(f"  {name:<22} {len(rows):>11}   "
              f"{'—  not read' if got is None else got}")

    # Records and edges are read WHOLE: every row of every knowledge
    # kind, every edge touching one.
    inquiries = dict(export.tables)["inquiries"]
    knowledge = [r for r in inquiries
                 if str(r.get("kind")) in set(rd.knowledge_kinds())]
    assert len(k.records) == len(knowledge)
    assert len(k.edges) == len(dict(export.tables)["edges"])

    # The audit log is read whole too, as per-record history.
    assert (sum(len(v) for v in k.history.values())
            == len(dict(export.tables)["change_log"]))

    # The session tables are deliberately NOT read, and this is the
    # choice worth stating rather than discovering. A transcript is the
    # PROCESS behind a finding, not the finding: it is enormous (every
    # tool call, every command, every page fetched), it is access-gated
    # so a read may not be entitled to it at all, and nothing in the
    # four metrics is answered by it. An agent that needs to audit how
    # one specific claim was reached should go and ask for that session,
    # not carry every session ever run.
    session_tables = [n for n, _ in export.tables if n.startswith("session")]
    assert session_tables, "upstream renamed the session tables"
    for name in session_tables:
        assert name not in reaches


@pytest.mark.asyncio(loop_scope="session")
async def test_it_finds_records_that_share_a_source_and_are_not_linked(
        seeded: Store) -> None:
    """The hidden relationship, and the reason to read this as a graph.

    Two claims with no edge between them, each citing the same source,
    are not independent: if that source is wrong they fall together.
    Nothing in either record says so, nothing in a flat listing could,
    and an agent reading them one at a time counts two confirmations.
    """
    k = await rd.read_store(seeded)
    pairs = k.shared_sources()
    assert pairs, "the two readings of one source were not found"

    readings = {r["id"] for r in k.records
                if r["kind"] == "Belief" and "second source" in r["title"]}
    assert len(readings) == 2, f"the seed changed: {readings}"
    found = next((p for p in pairs if set(p["records"]) == readings), None)
    assert found is not None, (
        f"the two readings of one source are not reported as sharing it: "
        f"{pairs}")
    assert len(found["both_cite"]) == 1
    assert found["titles"] and all(found["titles"]), (
        "a pair is reported by handle alone, so nobody can see what it is")

    # Only HIDDEN links: a pair already joined by an edge is not news.
    linked = {(e["from_id"], e["to_id"]) for e in k.edges}
    for pair in pairs:
        a, b = pair["records"]
        assert (a, b) not in linked and (b, a) not in linked

    assert "share_a_source_but_are_not_connected" in json.dumps(
        k.structure(), default=str)


@pytest.mark.asyncio(loop_scope="session")
async def test_nothing_is_cut_when_the_corpus_fits(store: Store) -> None:
    """A corpus that fits in the budget is rendered WHOLE.

    This was a real defect, and the worst kind: a claim's reasoning, a
    paper's abstract and an edge's note were all being sliced at a few
    hundred characters while most of a half-megabyte budget went unused
    -- and an agent has no way to tell that a sentence it was handed had
    been cut before the part that mattered.
    """
    long_body = ("This description is deliberately far longer than any of "
                 "the caps the renderer used to apply unconditionally. " * 14)
    long_note = ("The reasoning for why this evidence bears on that claim, "
                 "written out at the length a real justification runs. " * 12)
    assert len(long_body) > 900 and len(long_note) > 900

    claim = await store.submit_belief(SubmitBelief(
        title="a claim with a long description",
        description=long_body, owner="t", account=ACCOUNT,
        confidence=0.5, judgement="unproven"), actor="system")
    paper = await store.submit_paper(SubmitPaper(
        title="a source with a long abstract", description="",
        abstract=long_body, owner="t", account=ACCOUNT,
        source="doi:10.0000/long", publication_type="article"),
        actor="system")
    await store.add_edge(from_id=paper, to_id=claim, edge_kind="proves",
                         valence=0.6, note=long_note, actor="system")

    k = await rd.read_store(store)
    text = k.render(reading=False, legend=False)

    assert long_body.strip() in text, (
        "the record's own description was cut even though the corpus fits")
    assert long_note.strip() in text, (
        "the edge's note -- often the only place the reasoning is written "
        "down -- was cut even though the corpus fits")
    assert "characters cut" not in text, (
        "something was cut in a corpus that fits in the budget")

    # The neighbour's content is whole too, which is the part that lets a
    # record's context be read in one place.
    neighbourhood = [b for b in text.split("┌─")
                     if "a claim with a long description" in b][0]
    assert long_body.strip() in neighbourhood.split("it says:")[1], (
        "the NEIGHBOUR's content was cut, so the relationship cannot be "
        "read without going to look the neighbour up")

    # And over budget it still cuts -- and says so.
    tight = k.render(reading=False, legend=False, budget=4_000)
    assert "characters cut" in tight or "trimmed" in tight


@pytest.mark.asyncio(loop_scope="session")
async def test_show_one_neighbourhood(seeded: Store) -> None:
    k = await rd.read_store(seeded)
    text = k.render(reading=False, legend=False)
    block = [b for b in text.split("┌─") if "survives out of sample" in b][0]
    print("\n┌─" + block.split("└─")[0] + "└─")


def test_read_file_graph_structure() -> None:
    path = Path(rd.__file__).resolve().parent / "_support" / "graph_structure.json"
    if not path.exists():
        pytest.skip("graph_structure.json not found")
    know = rd.read_file(path)
    assert len(know.records) == 5151
    assert len(know.edges) == 7722
    assert "Issue" in know.per_kind
    assert "Belief" in know.per_kind


def _runtime_knowledge() -> Knowledge:
    return Knowledge(
        records=[{"id": "a", "kind": "Alpha", "body": "first body"},
                 {"id": "b", "kind": "Beta", "body": "second body"}],
        edges=[{"from_id": "a", "to_id": "b", "edge_kind": "depends",
                "note": "a directed connection"}],
        source="fixture", at="2026-11-27T00:00:00Z", per_kind={},
        legend=LEGEND)


def test_runtime_reading_is_cached_in_memory_and_invalidated_by_content(
        monkeypatch) -> None:
    from lab import corpus

    original = corpus.read_clusters
    calls = []

    def counted(*args, **kwargs):
        calls.append(kwargs.get("order", "dfs"))
        return original(*args, **kwargs)

    monkeypatch.setattr(corpus, "read_clusters", counted)
    knowledge = _runtime_knowledge()
    first = knowledge.runtime_graph_reading()
    first["clusters"][0]["preview_records"][0]["body"] = "mutated copy"
    assert knowledge.runtime_graph_reading()["clusters"][0][
        "preview_records"][0]["body"] == "first body"
    assert calls == ["dfs"]

    knowledge.records[0]["body"] = "changed content"
    assert knowledge.runtime_graph_reading()["clusters"][0][
        "preview_records"][0]["body"] == "changed content"
    knowledge.runtime_graph_reading("bfs")
    assert calls == ["dfs", "dfs", "bfs"]


def test_runtime_reading_and_detail_queries_persist_nothing(tmp_path) -> None:
    knowledge = _runtime_knowledge()
    reading = knowledge.runtime_graph_reading()
    detail = knowledge.runtime_cluster("component:a")
    text = knowledge.runtime_graph_reading_text(budget=4_000)

    assert reading["complete"]
    assert detail["complete"]
    assert [row["body"] for row in detail["records"]] == [
        "first body", "second body"]
    assert detail["edges"] == knowledge.edges
    assert "first body" in text and "a directed connection" in text
    assert list(tmp_path.rglob("*")) == []


def test_scoped_runtime_reading_marks_boundaries_without_mutating_source() -> None:
    knowledge = _runtime_knowledge()
    scoped = knowledge.within(["a"], "one record")

    assert scoped.edges[0]["peer_outside_read"] is True
    assert "peer_outside_read" not in knowledge.edges[0]
    reading = scoped.runtime_graph_reading()
    assert reading["complete"]
    assert reading["coverage"]["boundary_edges"] == 1
    assert reading["coverage"]["unresolved_edges"] == 0


@pytest.mark.asyncio(loop_scope="session")
async def test_runtime_reader_covers_the_small_real_seeded_graph(seeded: Store) -> None:
    knowledge = await rd.read_store(seeded)
    reading = knowledge.runtime_graph_reading()

    assert len(knowledge.records) <= 10 and len(knowledge.edges) <= 10
    assert reading["complete"]
    assert reading["coverage"]["records"] == len(knowledge.records)
    assert reading["coverage"]["edges"] == len(knowledge.edges)
    assert reading["coverage"]["unique_records"] == len(knowledge.records)
    assert reading["coverage"]["unresolved_edges"] == 0
    assert all(view["complete"] and view["flow_complete"]
               for view in reading["clusters"] + reading["islands"])
    print(f"SEEDED RUNTIME GRAPH: {len(knowledge.records)} records, "
          f"{len(knowledge.edges)} edges, {reading['coverage']['clusters']} "
          f"clusters, {reading['coverage']['islands']} islands, complete="
          f"{reading['complete']}")

