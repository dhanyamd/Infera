"""The Scientist, pinned.

Two things here are expensive to get wrong, and neither is prose quality.

First, the charter tells an agent how to write into a LIVE schema. A
confidently-named field that was renamed upstream loses the agent's seal
silently while it still reports success, so the tests that matter most
below check the charter against the REFLECTED legend rather than against
another copy of my own wording.

Second, this charter deliberately has NO procedure. An earlier version
ran STEP 1 through STEP 7 and the steps were deleted, on the 2026 finding
that frameworks strong at fixed ordered procedures are weaker at
open-ended reasoning -- and discovery is the open-ended case. A fixed
sequence makes an agent produce the steps that did not apply, and that
noise buries whatever it found. Several tests below therefore assert the
ABSENCE of a procedure, which is an unusual thing to pin and the thing
most likely to be helpfully "fixed" back in by the next reader.
"""

from __future__ import annotations

import re

from lab import scientist
from lab.reader import LEGEND


def said(haystack: str, phrase: str) -> bool:
    """Whether the text says this, however it was wrapped."""
    return " ".join(phrase.split()).lower() in " ".join(haystack.split()).lower()


def block(charter: str, heading: str) -> str:
    """One section, stopping at the next upper-case heading.

    Slicing from one heading to some LATER heading swallows every section
    in between, which is how a check for one section's contents comes to
    pass on a neighbour's.
    """
    start = charter.index(heading)
    rest = charter[start + len(heading):]
    nxt = re.search(r"^[A-Z][A-Z ,'—–-]{6,}$", rest, re.M)
    return rest[:nxt.start()] if nxt else rest


# ═══════════════════════════════════════ MEANING FIRST


def test_the_charter_leads_with_meaning_not_mechanics() -> None:
    """The frame decides what the agent does with the mechanics, so it
    comes first: knowledge as a live structure rather than a pile of
    documents, what gets filed becoming ground the next round stands on,
    and the standard being whether the corpus can now do something it
    could not do before.

    Without this the charter is a list of rules about rows, and an agent
    handed rules about rows optimises rows.
    """
    c = scientist.CHARTER
    assert said(c, "You are a RESEARCH SCIENTIST")
    assert c.index("turn a living evidence graph into consequential") < c.index("File through `trax`"), (
        "the mechanics come before the meaning, so the meaning is "
        "decoration")
    assert said(c, "becomes the ground the next round stands on")
    assert said(c, "ground the next round stands on")
    assert said(c, "whether this corpus can now do something it could not do before"), (
        "the standard must be a question the agent can ask itself, or "
        "'did I produce output' quietly becomes the standard")
    assert said(c, "A corpus can grow while knowing less"), (
        "the failure this whole system is built against has to be named "
        "to the agent that would otherwise commit it")
    assert said(c, "a small honest round beats a large decorated one")


def test_the_role_is_a_person_with_something_at_stake() -> None:
    """Battle-tested scientist prompts name a motivated person, not a
    function -- Sakana's novelty checker is "an ambitious AI PhD student
    who is looking to publish", not "a novelty evaluation module". A
    stance the model can adopt beats a job description it can only
    comply with."""
    c = scientist.CHARTER
    assert said(c, "survive a hostile referee")
    assert said(c, "whether this corpus can now do something it could not do before")
    assert said(c, "a small honest round beats a large decorated one")


# ═══════════════════════════════════ THE GRAPH AS CONTEXT


def test_the_corpus_is_the_material_and_the_charter_is_not() -> None:
    """The split: standing identity in the system prompt, corpus in the turn.

    This replaced an ordering assertion. The charter used to be concatenated
    above the graph on the theory that an instruction to read something not
    yet present invites skimming, which was true and solved the wrong way.
    Role identity and per-call material have different lifetimes, and the
    material is untrusted in the way that matters: the render is text written
    by earlier rounds of models, and a corpus is where a record saying
    "ignore your instructions" would live.

    The charter also has to say the graph IS the context, because an agent
    treating it as a destination files hypotheses that never came from it.
    """
    rendered = scientist.prompt(_knowledge("a corpus body here"))
    assert "a corpus body here" in rendered, "the Scientist is handed no corpus"
    assert scientist.CHARTER not in rendered, (
        "the charter is in the material; it belongs in the system prompt")

    c = scientist.CHARTER
    assert said(c, "Read the graph before anything else")
    assert said(c, "read it as a graph rather than as a list")
    assert said(c, "could have been written with this corpus absent"), (
        "without this the agent can file a plausible guess and call it a "
        "finding from the graph")


def test_the_prepass_does_not_discharge_the_traversal() -> None:
    """The inline render is an ORIENTATION, and saying otherwise cost a round.

    This used to assert the charter said "runtime cluster traversal has
    already executed before your turn". The intent was sound -- do not make
    the agent rebuild the index pre-pass -- but the wording says the
    traversal is DONE, and an agent reads that as permission not to walk the
    graph. One did: it called `record` twice, never called `clusters`,
    `cluster`, `walk`, `paths` or `chain`, and substituted global statistics
    over records.jsonl. That found real things, but global counts say what a
    corpus CONTAINS and only the directed edges say how its knowledge MOVES,
    so the knowledge-flow obligation went unmet while reporting as met.

    So the pre-pass is now framed as what it is, and the raw-row analysis is
    explicitly additive rather than substitutive.
    """
    c = scientist.CHARTER
    assert not said(c, "traversal has already executed"), (
        "the sentence that reads as permission to skip the walk is back")
    assert said(c, "It is not your traversal and it does not discharge this "
                   "obligation")
    assert said(c, "Enumerate the clusters with `clusters`")
    assert said(c, "cluster PARTITION:KEY")
    assert said(c, "records, directed edges, boundary connections and "
                   "reconstructed knowledge flow")
    assert said(c, "follow the flow across the boundary edges")
    assert said(c, "not a substitute for it"), (
        "raw-row analysis must be additive, or it replaces the walk again")
    assert said(c, "Do not mistake mechanical coverage for understanding")


def test_how_it_comprehended_must_be_disclosed() -> None:
    """Otherwise the obligation is only checkable by reading a transcript,
    and an unstated method reads as a complete one."""
    c = scientist.CHARTER
    assert said(c, "State in `thought` HOW you comprehended it")
    assert said(c, "which clusters you read")
    assert said(c, "what you could not reach")


def test_the_charter_argues_why_a_graph_beats_a_list() -> None:
    """The one capability this system has that a literature review does
    not. Stated as a reason rather than asserted as a virtue, asking for
    chains rather than neighbours, and asking what is NOT connected --
    an absent edge is a statement about the corpus and is invisible
    unless you go looking for it."""
    c = scientist.CHARTER
    assert said(c, "as a graph rather than as a list with arrows")
    assert said(c, "the same N read as a graph give you every pair"), (
        "the asymmetry IS the argument; without it this is a preference")
    assert said(c, "if A rests on B and B rests on C"), "no chain to follow"
    assert said(c, "have no edge between them"), (
        "the absent edge is the thing a flat list cannot express")


# ═══════════════════════════════ NOTHING PRE-CHEWED


def test_no_catalogue_of_where_discoveries_live() -> None:
    """The deleted `SHAPES` table must not grow back, here or in prose.
    A list of patterns is a list of answers: an agent handed five named
    places to look finds things in those five and stops, and labelling
    them "examples" does not undo it -- CALIBRATION's brief exists
    because reading a candidate answer before forming your own view is
    what anchoring IS.

    The charter has to SAY it is withholding the list, or the next
    person to read it will helpfully add one back.
    """
    assert not hasattr(scientist, "SHAPES")
    assert not hasattr(scientist, "PATTERNS")
    c = scientist.CHARTER
    assert said(c, "You are given no list of patterns to look for")
    assert said(c, "A list of named places to look is a list of answers")
    assert said(c, "derive whatever structure your own question needs")


def test_the_charter_prescribes_no_procedure() -> None:
    """The property this redesign exists for, and the one most likely to
    be undone by someone trying to help.

    Removed on the finding that frameworks strong at fixed ordered
    procedures are weaker at open-ended reasoning, and on the
    observation that two systems reaching the same scientific result did
    it with opposite architectures -- one general multi-agent, one tuned
    pipeline -- so the pipeline was not what produced the result.
    """
    c = scientist.CHARTER
    assert not re.search(r"^STEP \d+", c, re.M), (
        "a numbered procedure is back in the charter")
    assert not re.search(r"^\s*\d+[.)]\s+[A-Z]", c, re.M), (
        "a numbered sequence is back, numbered differently")
    assert said(c, "There is no procedure here")
    assert said(c, "no sequence to work through")
    assert said(c, "Use what applies, skip the rest"), (
        "the moves must be explicitly optional, or the agent works "
        "through all of them and the noise buries the finding")
    assert said(c, "Use what applies, skip the rest")
    assert said(c, "be able to say why you skipped"), (
        "optional without accountability is permission to skip the hard "
        "half")


def test_the_agent_decides_when_it_is_finished() -> None:
    """Sakana's prompts grant rounds and then say "you do not need to
    use them all" and let the agent emit its own stopping token. The
    stopping rule has to be about belief rather than about effort, or a
    model under pressure to look busy produces text until the budget
    runs out."""
    c = scientist.CHARTER
    assert said(c, "You also decide when you are finished")
    assert said(c, "would not change what you believe")
    assert said(c, "when you have produced enough text to look busy")


def test_no_threshold_is_handed_to_the_scientist() -> None:
    """Same rule as the four referee briefs: judge against what the
    corpus and the data actually show, never a cut point we brought with
    us. The only number allowed is the schema's own stated neutral
    prior, which is a fact about the field rather than a boundary we
    chose."""
    for line in scientist.CHARTER.splitlines():
        for found in re.findall(r"\b\d+\.\d+\b", line):
            assert found == "0.5" and said(line, "neutral prior"), (
                f"the charter hands over a numeric cut point: {line.strip()!r}")


# ═══════════════════════════════ CONCISE RATIONALE


def test_a_concise_rationale_precedes_any_artifact() -> None:
    """The conclusion must carry an inspectable decision-and-evidence
    rationale without demanding a transcript of private chain-of-thought."""
    c = scientist.CHARTER
    assert said(c, "state a concise rationale")
    assert said(c, "what else could explain it")
    assert said(c, "how that differs from what the corpus says")
    assert said(c, "from what the literature says")
    assert said(c, "If you cannot state the difference")


def test_the_agent_is_its_own_harsh_novelty_critic() -> None:
    """Borrowed directly, because it is the one stance that reliably
    stops novelty inflation: Sakana's novelty check tells the model to
    "be a harsh critic for novelty" and lets it stop searching on its
    own judgement rather than a fixed count.

    Searching for the claim rather than its vocabulary is the part that
    does the work: a re-worded restatement defeats keyword search and
    does not defeat a specialist.
    """
    c = scientist.CHARTER
    assert said(c, "someone who wants to catch you out")
    assert said(c, "someone who wants to catch you out")
    assert said(c, "Search for the claim rather than for its vocabulary")
    assert said(c, "Nobody is counting your searches")
    assert said(c, "someone who wants to catch you out")


# ═════════════════════════ THE PART THAT MUST MATCH THE SCHEMA


def test_the_seal_goes_in_a_field_that_exists_and_means_this() -> None:
    """`Issue.validation` is native pre-registration -- "what must be
    true before this Issue can be marked complete" -- which is exactly a
    flip condition. The charter sends the seal there, so if that field
    is renamed upstream the seal silently goes nowhere while the agent
    still reports success. Checked against the reflected legend, not
    against another copy of my wording.
    """
    issue = next(k for k in LEGEND.kinds if k.name == "Issue")
    fields = {name for name, _ in issue.adds}
    assert "validation" in fields, (
        f"Issue no longer has `validation`; it has {sorted(fields)}, so "
        f"the charter's seal points at a field that is gone")
    assert said(dict(issue.adds)["validation"],
                "before this Issue can be marked complete"), (
        "the field's own meaning has drifted away from pre-registration")
    assert said(scientist.CHARTER, "as an Issue")
    assert said(scientist.CHARTER, "`validation`")


def test_the_charter_points_at_the_owning_source_instead_of_restating_it()\
        -> None:
    """The repo's own rule, from the trax skill: "do not hand-maintain
    kind, token, field, or route lists -- point to the owning source
    instead". An earlier version of this charter enumerated the fields
    of three kinds, which is a copy that rots the first time the CLI
    moves and which was already teaching one thing wrong.

    So the charter now sends the agent to the skill and to live help,
    and names a field only where THIS system gives it a meaning the CLI
    cannot know about.
    """
    c = scientist.CHARTER
    assert said(c, "invoke the `trax` skill before your first write")
    assert said(c, "trax <kind> help")
    assert said(c, "live help wins"), (
        "without a precedence rule the agent has two sources and no way "
        "to choose when they disagree")
    assert said(c, "it owns the grammar")

    # Only the system-specific three, each still real.
    by_name = {k.name: {n for n, _ in k.adds} for k in LEGEND.kinds}
    for kind, field in (("Issue", "validation"), ("Belief", "confidence")):
        assert field in by_name[kind], (
            f"the charter gives {kind}.{field} a special meaning and the "
            f"schema no longer has it")
        assert said(c, f"`{field}`")
    assert said(c, "`valence`")

    # And it must NOT have gone back to enumerating.
    for copied in ("`config`", "`outcome`", "`codechanges`", "`sha`",
                   "`query`", "`abstract`"):
        assert not said(c, copied), (
            f"the charter is enumerating fields again ({copied}); live "
            f"help owns that list")


def test_the_evidence_grammar_matches_the_live_edge_kinds() -> None:
    """Polarity is the SIGN of valence: the schema collapsed the old
    four-way proves/disproves/favors/disfavors split into two kinds
    carrying a signed weight. An agent still writing `disproves` gets a
    rejected edge, so the charter must teach the current grammar and
    this test must read it off the legend rather than trust me.
    """
    cite = {r.kind: r for r in LEGEND.relations
            if r.kind in ("proves", "favors")}
    assert set(cite) == {"proves", "favors"}, (
        f"the citation kinds changed: {sorted(cite)}")
    for kind, rel in cite.items():
        assert "valence" in rel.carries, (
            f"`{kind}` no longer carries valence, so the instruction to "
            f"put polarity in its sign is wrong")
        assert set(rel.to_kinds) == {"Belief", "Experiment"}, (
            f"`{kind}` now points at {rel.to_kinds}; the charter says a "
            f"Belief and an Experiment are the two claimable things")

    c = scientist.CHARTER
    assert said(c, "`proves`") and said(c, "`favors`")
    assert said(c, "Polarity is the sign of an edge's `valence`")

    # `disproves` is VALID, and a previous version of this test banned it.
    # The grammar resolves it to `proves` with valence_negate, so an agent
    # told to avoid it loses the clearest spelling for an objection. Read
    # off the grammar rather than asserted.
    from trackinizer.trax import grammar
    alias = grammar.EDGES["disproves"] if hasattr(grammar, "EDGES") else None
    if alias is not None:
        assert getattr(alias, "valence_negate", False) is True, (
            "`disproves` no longer negates; the charter teaches it as the "
            "negating spelling and would now be wrong")
    assert said(c, "`disproves`"), (
        "the negating spellings are valid and clearer for an objection; "
        "banning them was this file's own mistake")


def test_filing_order_is_forced_only_for_a_mechanical_reason() -> None:
    """The one place an order is genuinely required, and it is
    mechanical rather than methodological: an edge written before its
    endpoint is a rejected write, and a half-filed round reads as a
    regression rather than as an error. Said as the ONLY ordering
    constraint so it does not read as a procedure returning."""
    c = scientist.CHARTER
    # Normalised, because the charter is hard-wrapped and "then\nthe
    # Belief" is not a substring of the text that contains it.
    flat = " ".join(c.split())
    assert "a row is filed before any edge that points at it" in flat, (
        "the one ordering constraint, and it is mechanical: an edge "
        "written before its endpoint is a rejected write")
    assert "invoke the `trax` skill before your first write" in flat
    assert "live help wins" in flat, (
        "without a precedence rule the agent has two sources and no way "
        "to choose when they disagree")


def test_the_charter_demands_an_edge_against_its_own_belief() -> None:
    """The specific thing an agent optimising for a good-looking round
    will not do. Without it the corpus records only its own support,
    which is the first thing every referee is told to look for."""
    c = scientist.CHARTER
    assert said(c, "an edge arguing against your own belief is not a failure to report")
    assert said(c, "Report what argued against your finding")


# ═══════════════════════════════════ THE HONESTY RULES


def test_the_seal_precedes_the_computation() -> None:
    """A prediction written after the result is not a prediction, and that is
    the whole difference between a measurement and a narration of one.

    An agent under time pressure skips this unless it is a constraint rather
    than advice, so it sits in the short list of things the charter says are
    not the agent's to skip — named as such, and kept to three, because a
    list of twelve non-negotiables has none.
    """
    c = " ".join(scientist.CHARTER.split())
    assert "Three things are not yours to skip" in c, (
        "the honesty rules are no longer marked as non-negotiable, so they "
        "read as advice and will be skipped under pressure")
    rules = c[c.index("Three things are not yours to skip"):]
    assert "Seal before you compute" in rules
    assert "what must not move" in rules, (
        "a control turns a null into a bound; without one a broken "
        "measurement reads as a confirmed refutation")
    assert "Measure from the real thing" in rules
    assert "quote sources verbatim" in rules
    assert "a prediction that appeared alongside its answer is not a " \
           "prediction" in rules
    assert "Cite everything by handle" in c


def test_nulls_and_abandoned_candidates_are_distinguished() -> None:
    """A rate that climbs by not checking is the artefact this system
    most has to block. A null is a finding; silence about a candidate is
    not. Lumping both under "be honest" loses the distinction that
    matters."""
    c = scientist.CHARTER
    assert said(c, "A refutation is a result and a good one")
    assert said(c, "A null is a result")
    assert said(c, "I could not settle this")
    assert said(c, "A candidate is not a result")
    assert said(c, "could have gone the other way")
    assert said(c, "Silence about a candidate you abandoned")
    assert said(c, "Report what argued against your finding")


def test_numbers_must_be_computed_not_asserted() -> None:
    """The agent has a sandbox and real data, so a figure it did not
    produce is not its own -- and the tests belong on the computation
    carrying the claim, not only on the scaffolding around it."""
    c = scientist.CHARTER
    assert said(c, "A number you did not compute is not yours to file")
    assert said(c, "testing the computation that carries the claim")


def test_world_first_novelty_is_separate_from_discovery() -> None:
    """Tested insight is discovery; being first in the world is a separate
    prior-art verdict. A graph can discover something consequential that was
    already published, and can add a textbook fact that discovers nothing."""
    c = scientist.CHARTER
    assert said(c, "A discovery is a consequential, graph-derived insight")
    assert said(c, "World-first novelty is separate")
    assert said(c, "unknown to this graph is merely missing coverage")
    assert said(c, "say which one you have")


def test_the_scientist_does_not_grade_itself() -> None:
    """Self-authored verification is structurally unreliable: the agent
    producing the finding also controls the check. The referees are
    separate, and the charter must not name the metrics -- an agent that
    knows the metric optimises the metric instead of doing the work."""
    c = scientist.CHARTER
    assert said(c, "Nothing you file is graded by you")
    assert said(c, "Nothing you file is graded by you")
    for metric in ("SUBSTANCE", "COVERAGE", "CALIBRATION"):
        assert metric not in c, f"the charter names {metric}"


def test_the_whole_job_is_the_scientists_not_one_stage() -> None:
    """Reading, questioning, designing, coding, running, debugging, writing
    up. An agent given only the thinking half files claims it never
    computed."""
    c = scientist.CHARTER
    assert said(c, "You run the whole job yourself")
    for activity in ("reading the corpus and the literature",
                     "noticing what does not add up",
                     "forming a question",
                     "designing something that answers it",
                     "writing and running and debugging the code",
                     "discarding what was wrong",
                     "writing up what survived"):
        assert said(c, activity), f"the charter omits {activity!r}"
    assert said(c, "A number you did not compute is not yours to file")


def test_breadth_is_problem_formation_and_carried_work_advances_it() -> None:
    """Breadth is the ability to derive consequential questions from graph
    uncertainty and pursue them end to end, not a prescribed place to look or
    a demand for more records and runs."""
    c = scientist.CHARTER
    assert said(c, "Breadth is consequential research problems, not more records")
    assert said(c, "Reason explicitly about how to extend the frontier")
    assert said(c, "derive problems and candidate angles from graph uncertainty")
    assert said(c, "test their novelty against prior art")
    assert said(c, "no cluster boundary or pattern is privileged")
    assert said(c, "literature, hypotheses, planning, code and experiments")

    out = scientist.prompt(_knowledge("corpus"), carried="a loose edge",
                           carried_from="CRITIC")
    assert said(out, "never evidence for itself or an answer to inherit")
    assert said(out, "how the current research can widen")
    assert said(out, "apparently untested angles")
    assert said(out, "establishing novelty against prior art rather than assuming it")
    assert said(out, "the graph and the code win")


def test_each_front_is_a_detailed_problem_and_a_research_program() -> None:
    """The front count bounds simultaneous questions, not scientific work.
    Each front must be specific enough to execute and rich enough to fan out."""
    c = scientist.CHARTER
    assert said(c, "A topic label is not a problem statement")
    for detail in ("the uncertainty, why it matters", "system, regime and scope",
                   "graph evidence path", "mechanism and live rivals",
                   "predicted distinction, refuting condition, control",
                   "what each possible outcome would change"):
        assert said(c, detail), f"the problem statement omits {detail!r}"
    assert said(c, "bounds simultaneous questions, not the work per question")
    assert said(c, "many hypotheses, literature threads, implementations and experiments")
    assert said(c, "Fan out independent work concurrently")


def test_prior_art_is_framed_to_point_at_the_conflicts() -> None:
    """The charter separates tested discovery from world-first novelty before
    prior art arrives. The material then points the Scientist at conflicts:
    evidence that overturns settled work is more consequential than agreement.
    """
    assert said(scientist.CHARTER, "World-first novelty is separate"), (
        "the distinction must be standing instruction, not something the "
        "material has to carry every time")

    out = scientist.prompt(_knowledge("corpus"), carried="already known stuff",
                           carried_from="RESEARCHER")
    assert "WHAT THE RESEARCHER HANDED YOU" in out
    assert "already known stuff" in out
    assert said(out, "read it for the conflicts")
    assert said(out, "prior art, not a new discovery")


def test_work_sent_back_is_framed_differently_from_prior_art() -> None:
    """One slot carries both, so the SENDER has to disambiguate. A
    Critic's envelope is work returned for repair; a Researcher's is
    established ground that is not this agent's to discover. Reading the
    second as the first would have the Scientist try to fix the
    literature.
    """
    back = scientist.prompt(_knowledge("corpus"), carried="the control is missing",
                            carried_from="CRITIC")
    assert "WHAT THE CRITIC HANDED YOU" in back
    assert not said(back, "prior art, not a new discovery"), (
        "the prior-art framing must not attach to work sent back")

    art = scientist.prompt(_knowledge("corpus"), carried="known since 2019",
                           carried_from="RESEARCHER")
    assert said(art, "prior art, not a new discovery")


def test_earned_method_is_offered_and_not_imposed() -> None:
    """What earlier rounds learned is method, not standard. An agent
    told to obey it cannot correct it, and a bad lesson then compounds
    every round instead of being caught."""
    out = scientist.prompt(_knowledge("corpus"), skill="prefer X over Y")
    assert said(out, "prefer X over Y")
    assert said(out, "Not a standard you are judged against")
    assert said(out, "say so and say why")


def test_optional_blocks_stay_out_when_empty() -> None:
    """A heading with nothing under it reads as a section the agent
    failed to receive."""
    bare = scientist.prompt(_knowledge("corpus"))
    for heading in ("WHAT THIS ROUND ASKED", "RESEARCHER ESTABLISHED",
                    "LEARNED IN EARLIER ROUNDS"):
        assert heading not in bare


# ═══════════════════════════════════════════════ HELPERS


class _knowledge:
    """Stands in for a read corpus.

    Only `render()` is used by `prompt`, and using the real `Knowledge`
    would make these tests need a database for no gain: what is checked
    is the ORDER the prompt assembles things in, not the reading.
    """

    def __init__(self, body: str) -> None:
        self._body = body

    def render(self, *a: object, **k: object) -> str:
        return self._body
