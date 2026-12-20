"""Reads a whole graph into something an agent can reason over.
everything needed to understand what it means.

This is the prerequisite for every other agent in the system. A
researcher cannot discover anything in a corpus it has only skimmed,
and it cannot find a relationship between two records if it was handed
one of them as an identifier and a truncated title. So this module's
whole job is to put the complete corpus in front of an agent, in a form
where the connections between records are as legible as the records
themselves.

WHAT AN AGENT RECEIVES

A complete local corpus and an inline orientation view.

The local corpus is authoritative: every retained record, edge, audit event and
experiment metric point is written whole, with a manifest and checksums. It can
be read in batches and traversed without a live database or a model context
limit. The inline view teaches the graph's conventions, shows its macro-topology
and gives records in their neighbourhoods; on a large corpus it is explicitly a
preview, because a preview that silently omits records is not a reading.

First, HOW TO READ IT: a brief that teaches reading a knowledge graph
and defuses the four conventions in this one that invert a conclusion if
read naively.

Second, THE LEGEND: what every kind, relation, field and annotation
means — in the words of the schema that stores them, not ours.

Third, THE SHAPE: the facts that live in the wiring rather than in any
row. What rests on what. Which records are load-bearing, so that if one
is wrong a dozen claims move with it. Where support runs in a circle.
Where the corpus contradicts itself. And which records share a source
without any edge between them, which is a real relationship that no
record states and no list could show.

Fourth, THE RECORDS: the inline orientation shows each record in its
neighbourhood. The complete local corpus retains every field, including
fields nobody anticipated, and every connection without a render budget.

WHY IT READS POSTGRES AND NOT THE GRAPH ENDPOINT

The obvious way to get a graph is `/api/web/graph`. That is the wrong
source, and its own comment says why: it returns "the light projection
(id, kind, seq, title, status, created, …)". It is built for drawing
circles on a canvas, so it carries no `description` at all. An agent
handed that projection is reading titles and calling it a corpus.

The graph really lives in Postgres, and a record is its row plus the
edges touching it. This reads it through the store's own
`export_graph`, which takes ONE repeatable-read snapshot across every
table — so no two parts of the graph are ever read from different
moments — and then through the store's own `materialize` and `tag_row`,
so a record reaches an agent in the vocabulary its TYPE declares rather
than the vocabulary its STORAGE uses.

Those two vocabularies differ, and the difference was a real bug. A
Belief's confidence is stored in a column called `belief_confidence`,
while the legend, reflected from the type, calls that field
`confidence`. Feed the storage columns alongside a type-derived legend
and an agent reads the legend, looks for `confidence`, finds nothing,
and concludes the corpus recorded none.

The snapshot also carries what the two main tables do not. An Experiment
arrives with its real metric SERIES rather than a summary, because the
curve is the measurement and no agent can ask for it later. Every record
arrives with its audited HISTORY, because whether a confidence was ever
revisited after the evidence landed is nowhere in the record as it now
stands. And if the read was not entitled to some agent transcripts, it
says how many rather than leaving a gap for someone to notice.

═══════════════════════════════════════════════════════════════════════
AND THE VOCABULARY IS NOT OURS TO INVENT
═══════════════════════════════════════════════════════════════════════

A graph beats a flat list only if the reader knows what the structure
MEANS: which way an edge points, which end is older, whether a negative
number on an edge is a weak endorsement or an objection. We could write
that down. We would get it subtly wrong, and our version would drift
from the schema the moment anyone changed the schema.

So no line of this module says what anything means. Every semantic
sentence an agent reads here is lifted, mechanically, from the thing
that stores the graph:

    relations        types/edges.py       EDGE_POLICIES[k].description
                                          .forward_label/.inverse_label
                                          .from_kinds/.to_kinds
    direction        types/edges.py       Edge.__doc__ (the epistemology)
    annotations      types/edges.py       edge_annotations() + field prose
    kinds            types/inquiries.py   each class's docstring
    field meanings   types/inquiries.py   each field's own prose
    closed sets      server/api/          meta_routes.enum_values()
    who may cite     types/inquiries.py   Artifact.EvidenceKind
    what may be      types/edges.py       kind_group_members("claimable")
      cited

Add an eighth relation to EDGE_POLICIES and it arrives here with its own
description, labels and endpoints, and is recovered correctly out of the
row projections, with no edit to this file.
`test_an_unknown_relation_needs_no_edit_here` invents one at runtime and
proves it. The same rule is what keeps a kind that is NOT knowledge —
access-control rows, say — out of the corpus without this file ever
naming it: see `_epistemic_kinds`.

═══════════════════════════════════════════════════════════════════════
WHAT A GRAPH SHOWS THAT A LIST CANNOT
═══════════════════════════════════════════════════════════════════════

Read as rows, two claims with four supporters each look equally held. In
the structure one of them may rest entirely on a single source, so one
retraction takes it. That fact is in no row. `structure()` reports it,
along with what is load-bearing, what is circular, and where the corpus
contradicts itself — and reports it as facts, with no verdict attached,
because what those facts MEAN is an agent's judgement and not a
reader's.
"""

from __future__ import annotations

import ast
import collections
import copy
import dataclasses
import datetime
import functools
import hashlib
import inspect
import json
import os
import re
import shlex
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from pydantic import BaseModel, Field, PrivateAttr

# ══════════════════════════════════════════ WHERE THE WORDS COME FROM
#
# These imports ARE the contract. Each is a place the repo already says
# something about its own graph. They are not guarded: a missing name
# means upstream moved the thing that defines a meaning, and the only
# correct behaviour is to stop loudly. A legend that quietly falls back
# to our own words is worse than no legend, because nobody can see it
# happen.

from trackinizer.types.edges import (
    EDGE_POLICIES,
    Edge,
    edge_annotations,
    kind_group_members,
)
from trackinizer.types.inquiries import (
    CITATION_VALENCE_DEFAULT,
    KIND_TO_CLASS,
    Artifact,
    Inquiry,
)
from trackinizer.server.api._deps import tag_row
from trackinizer.server.projection import materialize
from trackinizer.server.api.meta_routes import enum_values
from trackinizer.wire.routes import MAX_LIST_LIMIT


BUDGET = 120_000
"""How many chars a read may render to by default.

Set for a WORKING AGENT, which sees one graph. At this value it gets about
98% of the corpus's own text — on a corpus whose records carry titles and
almost nothing else, that text is the entire content, and an agent cannot
find a question in a region whose words it was never shown.

A referee sees TWO graphs and is doing a different job: comparing structure
and movement, with the complete corpus one command away for anything it needs
to read in full. `campaign` renders its pair at a lower value for that reason;
see `_render` there.

Chosen from the measurement that matters, which is not this render but the
REFEREE's prompt — because a referee is shown two of them at once and is
therefore the binding constraint in the whole system. At 500,000 that prompt
came to roughly 224,000 tokens, over a 200,000-token context, and the failure
mode is not a degraded reading: the call is refused and the round has already
paid for every agent turn before it gets there.

At this value the referee's whole prompt measures about 149,000 tokens, which
leaves room for its 32,000 thinking tokens and the output of the traversal
commands it is told to run. The working agents see one graph rather than two
and are not close to the limit either way.

Raising it buys more families drawn as trees and nothing else; the index,
the bridges and the contested claims are complete at any value.
"""


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(
        timespec="seconds")


def _squash(text: Optional[str]) -> str:
    return " ".join(str(text or "").split())


# The prose is written for Sphinx, so it carries cross-reference roles
# (:attr:`valence`) and literal quoting (``to_id``). Stripping the markup
# is de-formatting, not rewriting — every word survives, and the test
# that checks the legend quotes the schema compares against the stripped
# source so it still has to match word for word.
_ROLE = re.compile(r":[a-zA-Z]+:`([^`]+)`")
_LITERAL = re.compile(r"``([^`]+)``")


def plain(text: Optional[str]) -> str:
    """The same sentences, without the documentation-system markup."""
    def role(match: "re.Match[str]") -> str:
        target = match.group(1)
        if target.startswith("~"):
            # The tilde means "render short" — honour that: keep the
            # qualified name, drop the module path.
            parts = target.lstrip("~.").split(".")
            return ".".join(parts[-2:]) if len(parts) > 2 else parts[-1]
        return target
    return _LITERAL.sub(r"\1", _ROLE.sub(role, str(text or "")))


def opening(text: Optional[str]) -> str:
    """The first paragraph, squashed and de-marked.

    Field prose here opens with what the field MEANS and then continues
    into how it is stored — NULL coercion on the audit mirror, which
    index covers it. A reader of the graph needs the first part. The
    whole thing stays available through `Legend.render(full=True)`.
    """
    body = str(text or "").strip()
    return plain(_squash(body.split("\n\n")[0])) if body else ""


# ══════════════════════════════════════════════ READING THE PROSE
#
# Python keeps a class's docstring and throws away the docstrings
# written under its fields — they are bare string expressions, dropped
# after compilation. That prose is exactly what is worth carrying:
# `Edge.valence`'s own paragraph is the only authoritative statement
# anywhere of what the SIGN of a valence means. So it is read back out
# of the source.


@functools.lru_cache(maxsize=None)
def _tree(path: str) -> ast.Module:
    return ast.parse(Path(path).read_text())


def _class_node(cls: type) -> Optional[ast.ClassDef]:
    path = inspect.getsourcefile(cls)
    if not path or not Path(path).exists():
        return None
    for node in ast.walk(_tree(path)):
        if isinstance(node, ast.ClassDef) and node.name == cls.__name__:
            return node
    return None


def _declared(stmt: ast.stmt) -> Optional[str]:
    """The name a class-level statement declares, if it declares one."""
    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
        return stmt.target.id
    if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)):
        return stmt.targets[0].id
    # `type Status = Literal[...]` — a 3.12 type alias, which in this
    # repo carries the prose explaining a closed vocabulary.
    alias = getattr(ast, "TypeAlias", None)
    if alias is not None and isinstance(stmt, alias):
        target = getattr(stmt, "name", None)
        if isinstance(target, ast.Name):
            return target.id
    return None


def field_prose(cls: type) -> Dict[str, str]:
    """Each name this class declares ITSELF, with the prose under it.

    Only its own. Inherited fields are the base class's to explain and
    are read from there, so a kind's section says what that kind ADDS.
    """
    node = _class_node(cls)
    if node is None:
        return {}
    out: Dict[str, str] = {}
    body = list(node.body)
    for i, stmt in enumerate(body):
        name = _declared(stmt)
        if name is None or name.startswith("_"):
            continue
        nxt = body[i + 1] if i + 1 < len(body) else None
        if (isinstance(nxt, ast.Expr) and isinstance(nxt.value, ast.Constant)
                and isinstance(nxt.value.value, str)):
            out[name] = nxt.value.value.strip()
    return out


def own_fields(cls: type) -> List[str]:
    """Dataclass fields this class declares itself, in declared order."""
    node = _class_node(cls)
    if node is None:
        return []
    declared = {_declared(s) for s in node.body}
    return [f.name for f in dataclasses.fields(cls)  # type: ignore[arg-type]
            if f.name in declared]


# ═══════════════════════════════════════════════════ THE LEGEND


class Relation(BaseModel):
    """One relation, entirely in the schema's own words."""
    kind: str
    forward: str                    # read from the child (stored from-side)
    inverse: str                    # read from the parent (stored to-side)
    from_kinds: Tuple[str, ...]
    to_kinds: Tuple[str, ...]
    description: str
    carries: Tuple[str, ...]        # annotations valid on this relation

    @property
    def projections(self) -> Tuple[str, str]:
        """The two row fields this relation appears as."""
        return (self.forward, self.inverse)


class KindNote(BaseModel):
    name: str
    about: str                             # the class docstring
    adds: Tuple[Tuple[str, str], ...]      # (field, its prose)
    epistemic: bool                        # see Legend.epistemic_kinds


class Legend(BaseModel):
    """What the schema that stores this graph says the graph means.

    Nothing in it is authored here, which is the point: it cannot drift
    from the store, and it carries no opinion about any one corpus.
    """
    direction: str                         # Edge.__doc__, verbatim
    relations: Tuple[Relation, ...]
    annotations: Tuple[Tuple[str, str, Tuple[str, ...]], ...]
    shared: Tuple[Tuple[str, str], ...]    # fields every kind has
    kinds: Tuple[KindNote, ...]
    enums: Dict[str, Tuple[str, ...]]
    claim_kinds: Tuple[str, ...]           # what a citation may point AT
    evidence_kinds: Tuple[str, ...]        # what may cite
    epistemic_kinds: Tuple[str, ...]       # see below
    valence_relations: Tuple[str, ...]
    valence_default: float

    # -- what the rest of the system needs, as data --------------------

    @property
    def projection_fields(self) -> Tuple[str, ...]:
        """Row fields that are relationship views rather than columns.

        Stripped from the records and turned into edges, where each one
        can name its peer. Left on the record they are lists of bare
        ids: the same relationship, told worse, twice.
        """
        names: List[str] = []
        for r in self.relations:
            names.extend(r.projections)
        return tuple(dict.fromkeys(names))

    @property
    def inversion(self) -> Dict[str, Tuple[Relation, bool]]:
        """field name -> (relation, peer_is_at_the_to_end).

        The whole projection-recovery rule, read off the policy table.
        """
        out: Dict[str, Tuple[Relation, bool]] = {}
        for r in self.relations:
            out[r.forward] = (r, True)
            out[r.inverse] = (r, False)
        return out

    def relation(self, kind: str) -> Optional[Relation]:
        for r in self.relations:
            if r.kind == kind:
                return r
        return None

    # -- rendering -----------------------------------------------------

    def render(self, full: bool = False) -> str:
        """The legend as an agent reads it."""
        pick = ((lambda s: plain(_squash(s))) if full else opening)
        every = {k.name for k in self.kinds}

        def ends(kinds: Tuple[str, ...]) -> str:
            # Ten names twice reads as a constraint; it is the absence of
            # one. Collapsed by comparing to the kind set, not by
            # remembering which relations are unrestricted.
            return "any kind" if set(kinds) == every else "|".join(kinds)

        out: List[str] = ["THE LEGEND — what the schema storing this graph "
                          "says it means.",
                          "Not commentary: every sentence below is read out of "
                          "the schema itself,",
                          "and it changes when the schema does.", ""]

        out += ["WHICH WAY AN EDGE POINTS", "",
                plain(inspect.cleandoc(self.direction)), ""]

        out.append(f"THE RELATIONS — {len(self.relations)}")
        for r in self.relations:
            out += ["",
                    f"  {r.kind}",
                    f"     from the child:  {r.forward}",
                    f"     from the parent: {r.inverse}",
                    f"     endpoints:       {ends(r.from_kinds)}"
                    f"  ──▶  {ends(r.to_kinds)}"]
            if r.carries:
                out.append(f"     carries:         {', '.join(r.carries)}")
            out.append(f"     {plain(_squash(r.description))}")

        # Never trimmed, unlike the record fields. An annotation's prose
        # is short and all of it is meaning — `valence` opens with its
        # range and only says in its SECOND paragraph that the sign is
        # the polarity, which is the single worst sentence here to lose.
        out += ["", "WHAT AN EDGE CARRIES BESIDES ITS NAME"]
        for name, prose, only_on in self.annotations:
            scope = ("every relation" if not only_on
                     else "only " + ", ".join(only_on))
            out += ["", f"  {name}  ({scope})",
                    f"     {plain(_squash(prose))}"]

        out += ["", f"THE KINDS — {len(self.kinds)}"]
        for k in self.kinds:
            out += ["", f"  {k.name}"
                        + ("" if k.epistemic else "   (not knowledge — see "
                                                  "below)")]
            body = inspect.cleandoc(k.about or "")
            for line in (pick(body) if not full else plain(body)).splitlines():
                out.append(f"     {line}")
            for fname, prose in k.adds:
                out.append(f"     · {fname}: {pick(prose)}")

        out += ["", "FIELDS EVERY KIND HAS"]
        for fname, prose in self.shared:
            out.append(f"  · {fname}: {pick(prose)}")

        out += ["", "CLOSED VOCABULARIES"]
        for name, values in sorted(self.enums.items()):
            out.append(f"  {name}: {' | '.join(values)}")

        out += ["", "WHO MAY CITE WHAT",
                "  a citation may point AT:  " + ", ".join(self.claim_kinds),
                "  and may come FROM:        " + ", ".join(self.evidence_kinds),
                "  valence rides only on:    "
                + ", ".join(self.valence_relations)
                + f"; omitted it is {self.valence_default}",
                "",
                "  kinds that are part of the epistemology: "
                + ", ".join(self.epistemic_kinds),
                "  every other kind exists for some other reason and is not",
                "  read as knowledge here."]
        return "\n".join(out)


# ══════════════════════════════════════════════ HOW TO READ IT
#
# The render hands an agent everything. This is the only part of the
# reader that is addressed TO the agent, and it teaches reading rather
# than prescribing conclusions: there is not one question in it that the
# agent is asked to answer, because which questions are worth asking of
# a particular corpus is the thing we are paying it to work out.
#
# What it DOES do is defuse the four misreads that are specific to this
# graph's conventions and that a careful reader would otherwise make.

READING = """\
HOW TO READ THIS GRAPH

You have been handed another lab's notebook and a complete local copy of the graph it came from. The inline graph is an orientation view and may be trimmed; `graph.py` queries the full graph cleanly without a context budget.

Do not summarize it before you have read it. A summary is what you produce when you have understood nothing in particular. Read it the way you would read an unfamiliar group's files before joining them — find out what they are confident about and why, what everything else rests on, where they argue with each other, and where they stopped.

The legend says what the schema storing this graph says its own parts mean; it is read out of the schema itself rather than being our commentary, and it is the authority on what a relation means and which way it points. The inline structure states facts about how the graph is wired that no single record states: what rests on what, what carries the most weight, what is circular, where the corpus contradicts itself. The complete local corpus holds the records whole, and its traversal commands put any record back into its full neighbourhood without a context budget.

FOUR THINGS THAT WILL MISLEAD YOU IF YOU READ NAIVELY

These are not subtleties. Each one inverts a conclusion.

The arrows do not point the way you expect. Every edge is stored child to parent, younger to older, so evidence points up at the claim it bears on. An arrow is not "leads to" or "therefore": following arrows forward walks you from a thing to what it depends on, not to what depends on it. So read the arrow's label rather than its direction — each connection is shown with the word for it from both ends, and whichever end you are standing at, one of those two words is the true description of what you are looking at.

A negative number on a citation is an objection. This graph has no separate relation for disagreement; for and against are the sign of one number. A claim with four citations where one is negative is a contested claim rather than a well-supported one, and if you count citations you will call it well-supported. The magnitude is how much weight the author thought it carried, which is a second and separate fact, and both are worth reading.

A confidence is testimony rather than a computation. Nothing derives it. A number on a claim is a person or an agent saying what they believed when they wrote it, so it can be out of date, it can be wrong, and it can sit on a claim nothing supports. Read every confidence against its evidence rather than as a reading of the evidence, and note that the interesting cases run both directions: the claim marked near-certain resting on one unexamined source, and the claim marked doubtful that three independent sources agree on and nobody went back to update.

The structure block states facts and renders no verdicts. It will tell you that a claim has four supporters and three foundations, that one record carries nine claims, that a support chain closes on itself. It will never tell you whether any of that is good. Whether three foundations is strength or thinness depends entirely on what is being claimed and on what the field considers settled, and that judgement is yours. Do not read a count as a grade, and do not report one back as though it were a finding.

RUNTIME GRAPH READING HAS ALREADY RUN

Before this turn, the runner partitioned the supplied graph from its own structure and traversed every cluster to full depth, using depth-first search by default. Independent cluster traversals ran concurrently. The RUNTIME GRAPH READING block reports the actual order and traversal completeness; the round does not start an agent when that completeness check fails.

Run `python graph.py clusters` to inspect the executed traversal report and cluster index. Run `python graph.py cluster PARTITION:KEY` for a complete scoped graph view: every record body, every directed edge inside the cluster, every connection crossing its boundary, and the reconstructed knowledge flow. The inline runtime excerpts carry real record and edge content, but they are orientation rather than a substitute for querying the clusters your question needs.

The runtime uses rooted families and visual islands when the schema exposes those structures. Otherwise it partitions the supplied records into connected components. It chooses no scientific categories, favoured patterns, fixed cluster count or domain rule. No reading report, notebook, memory file or graph write is produced; the reading exists in memory, and the complete local corpus remains authoritative.

Traversal completeness proves mechanical visitation, not understanding. A traversed record can still be unread, and a complete cluster can still contain a trivial question. Return to the content, follow the connections that could change an explanation, and disclose anything you could not read.

FOLLOW HOW KNOWLEDGE GOT HERE

Run `python graph.py chain RECORD` to read one record's origin root first. Each step names the relation in `reached_by` that put the child under its parent. Use this knowledge flow to understand what a record inherited and how the lab's work developed; use `path` and `paths` when the question is whether records are connected by evidence or another relation. Descent is not evidence.

Cluster co-location is not a relationship, evidence, or rule for finding new knowledge. No partition says whether two claims agree, share independent support, or form a consequential connection; the records, signed edge meanings, histories, metric series and outside evidence decide that.

WHAT TO GET OUT OF IT

This is a body of knowledge about something. The read has one object: what this lab thinks is true about its subject, how well each of those things is established, and which of them cannot all be true at once. Everything else here is apparatus for reaching that.

So read the claims as claims about their subject. What is asserted, about what system, under what conditions, at what magnitude? Where conditions and magnitudes are stated, use them to tell genuine disagreement from a difference in regime; where claims state directional or qualitative positions without full conditions or raw curves, ask what unstated regime boundary, hidden variable or governing mechanism would make them hold or collide — and treat that missing condition as part of the scientific question to test.

Then do the work no record did: ask what these claims commit this lab to that none of them states. Any two claims the corpus accepts constrain the world jointly, and that joint constraint is either asserted somewhere here or it is a position this corpus holds and has never written down. Derive it. Where the joint constraint cannot hold — where the claims cannot all be true as stated — you have found a question this corpus has open without knowing it, and that is worth more than any claim it has settled.

There is no catalogue of shapes to match here, and if you find yourself matching one you have stopped deriving and started recognising. Recognition only ever surfaces what somebody already thought to name; the constraint you work out from the claims themselves is the one nobody has looked at. The test is whether you can state what the corpus is committed to and show the records it follows from.

The structural facts — what carries weight, what rests on a single source, what nothing examines, what was tried and abandoned, what is absent — are how you navigate to the claims that matter and how you price them once you are there. They are instruments and never the subject. A finding about this corpus's plumbing is a finding about this corpus; a finding about what it studies is a finding about the world. Know which one you are holding, and go after the second.

WHEN YOU HAVE FINISHED READING

You should be able to name, by handle, the specific records involved in everything you noticed. Every record here is identified as Kind#number, and that is not a display convenience — it is the reference this system takes, so anything you noticed you can also act on, and anything you claim can be checked by someone reading the same graph.

A reading that produces adjectives is worth nothing. A reading that produces handles is worth something, because it can be wrong.
"""


def _epistemic_kinds() -> Tuple[str, ...]:
    """Which kinds are part of this graph's epistemology, derived.

    Two relations — provenance and supersession — admit the whole
    `inquiry` group, i.e. every kind there is. They are bookkeeping: any
    row can have been produced by any other. Every OTHER relation admits
    a SPECIFIC group, and that group is the schema saying what the kind
    IS epistemically: an Issue is what narrows an Issue, evidence is what
    proves a claim, a Paper is what cites a Paper.

    So: a kind belongs to the epistemology when at least one relation
    admits it specifically, rather than only ever admitting it wholesale.

    This is not a filter we chose. It is read, and it is why `AccessGroup`
    — whose own docstring says it "takes the edges every Inquiry takes,
    but cites no claim" — excludes itself without being named here, and
    why the next non-knowledge kind upstream adds will too.
    """
    everything = set(KIND_TO_CLASS)
    specific: Set[str] = set()
    for policy in EDGE_POLICIES.values():
        for group in (policy.from_kinds, policy.to_kinds):
            members = set(kind_group_members(group))
            if members != everything:
                specific |= members
    return tuple(k for k in KIND_TO_CLASS if k in specific)


def read_legend() -> Legend:
    """Read the legend off the repo.

    The only authoring here is deciding WHICH statements to carry. Never
    what they say.
    """
    edge_prose = field_prose(Edge)

    # Which annotations exist is a schema fact: an annotation field
    # carries a ColumnSpec, and the identity columns (from_id, to_id,
    # the kinds, edge_kind) do not — which is how the two are told apart
    # without naming either. Which relations each is valid on comes from
    # `edge_annotations()`, the repo's own published derivation over the
    # same specs, so this cannot disagree with the schema's CHECK.
    carried = edge_annotations()
    scope_of: Dict[str, Tuple[str, ...]] = {}
    for relation, names in carried.items():
        for name in names:
            scope_of.setdefault(name, ())
    for name in scope_of:
        on = tuple(sorted(r for r, names in carried.items() if name in names))
        scope_of[name] = () if len(on) == len(carried) else on

    annotations = tuple(
        (f.name, edge_prose.get(f.name, ""), scope_of.get(f.name, ()))
        for f in dataclasses.fields(Edge)
        if f.metadata.get("colspec") is not None)

    relations = tuple(
        Relation(
            kind=kind,
            forward=policy.forward_label,
            inverse=policy.inverse_label,
            from_kinds=tuple(kind_group_members(policy.from_kinds)),
            to_kinds=tuple(kind_group_members(policy.to_kinds)),
            description=policy.description,
            carries=tuple(carried.get(kind, ())),
        )
        for kind, policy in EDGE_POLICIES.items())

    base = field_prose(Inquiry)
    shared = tuple((n, base[n]) for n in own_fields(Inquiry) if base.get(n))

    # A kind's section says only what it ADDS. A projection field is a
    # view of the edges table, not a column, so it is explained once as
    # a relation rather than again on every kind that projects it.
    projections = {p.forward_label for p in EDGE_POLICIES.values()}
    projections |= {p.inverse_label for p in EDGE_POLICIES.values()}
    epistemic = _epistemic_kinds()
    kinds = tuple(
        KindNote(
            name=name,
            about=cls.__doc__ or "",
            adds=tuple((f, field_prose(cls)[f]) for f in own_fields(cls)
                       if f in field_prose(cls) and f not in projections),
            epistemic=name in epistemic,
        )
        for name, cls in KIND_TO_CLASS.items())

    valence_on = tuple(sorted(r for r, names in carried.items()
                              if "valence" in names))
    return Legend(
        direction=Edge.__doc__ or "",
        relations=relations,
        annotations=annotations,
        shared=shared,
        kinds=kinds,
        enums={k: tuple(v) for k, v in enum_values().items()},
        claim_kinds=tuple(kind_group_members("claimable")),
        evidence_kinds=tuple(__import__("typing").get_args(
            Artifact.EvidenceKind.__value__)),
        epistemic_kinds=epistemic,
        valence_relations=valence_on,
        valence_default=float(CITATION_VALENCE_DEFAULT),
    )


LEGEND = read_legend()


# ═════════════════════════════════════ ROWS BACK INTO A GRAPH
#
# A row arrives with its relationships as projections: one list per
# relation per direction, each entry naming a peer by id and kind plus
# that edge's annotations. So each stored edge is present TWICE, once
# from each endpoint. Recovering one directed edge per stored row is
# bookkeeping against the policy table — which is why it needs to know
# no relation's name.


def handles(rows: Sequence[dict]) -> Dict[str, str]:
    """uuid -> the short reference this system already uses: `Kind#seq`.

    Not a readability flourish and not a name of ours: it is what
    `grammar.parse_ref` parses and what the CLI takes, so a graph read
    under these handles is one an agent can WRITE BACK to by quoting
    what it just read. Under raw uuids every structural fact comes out
    as a line of hex and every proposed change needs translating first.

    A row with no `seq` keeps its uuid — an unreferenceable record beats
    a wrong reference.
    """
    out: Dict[str, str] = {}
    for row in rows:
        rid, kind, seq = str(row.get("id") or ""), row.get("kind"), row.get("seq")
        if rid and kind and seq is not None:
            out[rid] = f"{kind}#{seq}"
    return out


def records_of(rows: Sequence[dict], legend: Legend = LEGEND,
               ref: Optional[Dict[str, str]] = None) -> List[dict]:
    """The rows as records: every column, no projections."""
    drop = set(legend.projection_fields)
    by_uuid = dict(handles(rows) if ref is None else ref)
    out: List[dict] = []
    for row in rows:
        rec = {k: v for k, v in row.items()
               if k not in drop and v not in (None, "", [], {}, ())}
        raw = str(row.get("id"))
        rec["uuid"] = raw
        rec["id"] = by_uuid.get(raw, raw)
        out.append(rec)
    return out


def edges_of(rows: Sequence[dict], legend: Legend = LEGEND,
             ref: Optional[Dict[str, str]] = None) -> List[dict]:
    """One edge per stored row, recovered from the row projections.

    An edge whose peer is not among `rows` is KEPT, flagged
    `peer_outside_read`. Dropping it would give a graph that looks whole
    and is not — and any read narrowed to some kinds necessarily cuts
    edges, which the reader has to be able to see.
    """
    present = {str(r.get("id")) for r in rows}
    by_uuid = dict(handles(rows) if ref is None else ref)
    inversion = legend.inversion
    out: Dict[Tuple[str, str, str], dict] = {}

    for row in rows:
        rid = by_uuid.get(str(row.get("id")), str(row.get("id")))
        rkind = str(row.get("kind"))
        for field, (relation, forward) in inversion.items():
            peers = row.get(field)
            if not isinstance(peers, list):
                continue
            for peer in peers:
                if not isinstance(peer, dict) or peer.get("id") is None:
                    continue
                raw = str(peer["id"])
                pid = by_uuid.get(raw, raw)
                pkind = str(peer.get("kind") or "")
                src, src_kind = (rid, rkind) if forward else (pid, pkind)
                dst, dst_kind = (pid, pkind) if forward else (rid, rkind)
                key = (src, relation.kind, dst)
                edge = out.get(key)
                if edge is None:
                    edge = {
                        "from_id": src, "from_kind": src_kind,
                        "to_id": dst, "to_kind": dst_kind,
                        "edge_kind": relation.kind,
                        # Both directional names, so a reader standing at
                        # either end has the word for what it sees.
                        "child_reads": relation.forward,
                        "parent_reads": relation.inverse,
                    }
                    out[key] = edge
                for name, _prose, _scope in legend.annotations:
                    value = peer.get(name)
                    if value not in (None, "", [], ()):
                        edge[name] = value
                if raw not in present:
                    edge["peer_outside_read"] = True
    return list(out.values())


# ═══════════════════════════════════════════════ WHAT WAS READ


class Knowledge(BaseModel):
    """One read of the graph: the records, the edges, and how complete.

    This is what every agent receives. It is deliberately a data object
    and not a summary — an agent asked to discover something from
    content that was already thrown away cannot.
    """
    model_config = {"arbitrary_types_allowed": True}

    records: List[dict]
    edges: List[dict]
    source: str
    at: str
    per_kind: Dict[str, int]
    legend: Legend
    # Which kinds this read was narrowed to, empty for the whole graph.
    # Carried because the rows alone cannot tell a reader whether a
    # record is absent or merely excluded — upstream's own reason for
    # putting a `selector` on GraphExport.
    narrowed: Tuple[str, ...] = ()
    budget: int = BUDGET
    """How many chars this read may render to, when `render()` is not told.

    Carried on the read rather than left to each call site, because the callers
    that matter do not pass it: the round hands `knowledge` to five roles and
    the referees call `left.render()` with no arguments. A caller that has
    narrowed a large corpus and worked out what it can afford has no way to
    make that stick otherwise, and the default would quietly win in every one
    of those places.
    """
    as_graph: bool = False
    """Render as a graph even though this read is small enough to write out flat.

    Set on a scoped read, and the reason is that the flat view's advantage
    disappears exactly when a read is scoped. Flat is a list of records with
    each one's neighbours spelled out beside it in prose, which is legible for
    a dozen records and is still a LIST: the reader has to rebuild the shape
    in its head, and the shape is the thing a region was carved out to let it
    study. Graph-shaped, the same records cost less and arrive with the
    hierarchy already drawn, the evidence signed, and the edges leaving the
    region visible as the edges leaving the region.

    A flag rather than a size rule, because this is a statement about what the
    caller is doing — working one region of a graph — and no character count
    can infer that.
    """

    scoped: str = ""
    """How this read was narrowed beyond kinds, in words. Empty when it was not.

    `narrowed` answers "which kinds", which is the only narrowing the API
    itself can do. A caller can narrow further — to the connected subgraph, to
    one project, to a date range — and that narrowing is invisible in the rows
    for exactly the reason `narrowed` exists: a record that was excluded and a
    record that does not exist read identically, and an agent asked what is
    missing from a corpus will report the exclusions as gaps.

    So it is free text rather than a flag. The honest statement of a scope is a
    sentence about what was left out and why, and no enum of ours would cover
    the narrowings a caller might reasonably apply.
    """
    # An Experiment's actual metric series, by record handle. The curve,
    # not the summary.
    series: Dict[str, Tuple[dict, ...]] = Field(default_factory=dict)
    # Each record's audited history, by handle. Knowledge about the
    # knowledge: whether a confidence was ever revisited, whether anyone
    # gave a reason. Not reconstructible from the current rows.
    history: Dict[str, Tuple[dict, ...]] = Field(default_factory=dict)
    # Agent transcripts this read was not entitled to. See read_store.
    withheld_sessions: int = 0
    truncated: Tuple[str, ...] = ()
    corpus_path: str = Field(default="", exclude=True, repr=False)
    local_tool: bool = Field(default=False, exclude=True, repr=False)
    cluster_map: str = Field(default="", exclude=True, repr=False)
    _runtime_cache: Tuple[str, str, dict] = PrivateAttr(default=("", "", {}))
    _runtime_lock: Any = PrivateAttr(default_factory=threading.Lock)

    def materialize(self, workdir: Any) -> Path:
        """Write the complete snapshot beside the agent and return its path."""
        from lab import corpus
        path = corpus.materialize(self, workdir)
        self.corpus_path = str(path)
        return path

    def runtime_graph_reading(self, order: str = "dfs") -> dict:
        """Execute or reuse the in-memory cluster traversal for this read."""
        from lab import corpus
        if order not in ("bfs", "dfs"):
            raise ValueError("order must be 'bfs' or 'dfs'")
        payload = json.dumps({
            "source": self.source, "at": self.at, "scoped": self.scoped,
            "truncated": self.truncated, "records": self.records,
            "edges": self.edges, "order": order,
        }, sort_keys=True, default=str, separators=(",", ":"))
        key = hashlib.sha256(payload.encode()).hexdigest()
        with self._runtime_lock:
            cached_order, cached_key, cached = self._runtime_cache
            if cached_order != order or cached_key != key:
                cached = corpus.read_clusters(self, order=order)
                self._runtime_cache = (order, key, cached)
            return copy.deepcopy(cached)

    def runtime_cluster(self, selector: str, order: str = "dfs") -> dict:
        """Return one complete scoped graph view without persisting it."""
        from lab import corpus
        return corpus.read_cluster(self, selector, order)

    def _tool_command(self) -> str:
        if self.local_tool:
            return "graph.py"
        return shlex.quote(str(Path(self.corpus_path) / "graph.py"))

    def runtime_graph_reading_text(self, budget: Optional[int] = None) -> str:
        """Render content-bearing orientation from the executed traversal."""
        limit = max(0, int(self.budget if budget is None else budget))
        if not limit:
            return ""
        reading = self.runtime_graph_reading()
        coverage = reading["coverage"]
        views = sorted(
            reading["clusters"] + reading["islands"],
            key=lambda v: (
                -int(v.get("size", 0)),
                -int(v.get("boundary_edges", 0)),
                -int(v.get("edges", 0)),
                str(v.get("key", "")),
            ),
        )
        command = ""
        if self.corpus_path:
            tool = self._tool_command()
            # `--brief` rather than the bare form, and the reason is a real
            # round: the bare `clusters` writes every cluster as one JSON
            # document on a single line, so an agent that pipes it through a
            # line filter trims nothing and spends its whole context on the
            # first screenful of a megabyte. This block sits beside the
            # coverage numbers and is the most-read instruction in the
            # prompt, so it has to name the form that fits in one read —
            # `corpus_instructions` already does, and the two disagreeing is
            # worse than either, since the agent follows whichever it saw.
            command = (f"\nfull scoped view: python {tool} cluster "
                       f"PARTITION:KEY --brief --order {reading['order']}"
                       f"\ncoverage index:  python {tool} clusters "
                       f"--brief --order {reading['order']}"
                       f"   (every cluster and island, largest first)")
        lines = [
            "RUNTIME GRAPH READING — executed before this turn",
            f"order: {reading['order']}; concurrent cluster traversals: "
            f"{reading['workers']} worker(s)",
            "coverage: " + json.dumps(coverage, sort_keys=True, default=str),
            "Mechanical coverage is not scientific understanding. Inline "
            "excerpts are orientation; query the full clusters your question "
            "needs." + command,
        ]
        if not views:
            lines.append("No records were supplied to traverse.")
            return "\n".join(lines)

        index_lines: List[str] = []
        indexed: List[dict] = []
        index_limit = max(0, limit // 2)
        used = sum(len(line) + 1 for line in lines)
        omitted = 0
        for view in views:
            title = " ".join(str(view.get("title") or "").split())
            line = (f"  {view['partition']}:{view['key']} — "
                    f"{view['size']} record(s), {view['covered']} traversed, "
                    f"{view['edges']} internal edge(s), "
                    f"{view['boundary_edges']} boundary edge(s)"
                    + (f"; {title}" if title else ""))
            if used + len(line) + 1 > index_limit:
                omitted += 1
                continue
            index_lines.append(line)
            indexed.append(view)
            used += len(line) + 1
        lines.extend(index_lines)
        if omitted:
            lines.append(f"  … {omitted} cluster index entries omitted by "
                         "the inline budget; `clusters` lists every one.")
            used += len(lines[-1]) + 1

        remaining = max(0, limit - used)
        share = max(0, remaining // max(1, len(indexed)))
        for view in indexed:
            selector = f"{view['partition']}:{view['key']}"
            block = []
            for record in view.get("preview_records", ()):
                ordered_rec = {}
                for k in ("id", "kind", "title", "status", "confidence",
                          "body", "description"):
                    if k in record:
                        ordered_rec[k] = record[k]
                for k in sorted(record):
                    if k not in ordered_rec:
                        ordered_rec[k] = record[k]
                block.append("    record " + json.dumps(
                    ordered_rec, default=str))
            for edge in view.get("preview_edges", ()):
                block.append("    edge   " + json.dumps(
                    edge, sort_keys=True, default=str))
            for edge in view.get("boundary_preview", ()):
                block.append("    boundary " + json.dumps(
                    edge, sort_keys=True, default=str))
            if not block:
                continue
            text = "\n".join(block)
            marker = (f"\n    … [excerpt trimmed; query {selector} for the full "
                      "records, edges, boundary and flow]")
            if len(text) + 1 > share:
                room = max(0, share - len(marker) - 1)
                text = text[:room] + marker
            lines.append(text)
        rendered = "\n".join(lines)
        if len(rendered) > limit:
            marker = ("\n… [runtime preview trimmed by its inline budget; "
                      "`clusters` and `cluster PARTITION:KEY` remain complete]")
            rendered = rendered[:max(0, limit - len(marker))] + marker
        return rendered

    def corpus_instructions(self) -> List[str]:
        if not self.corpus_path:
            return []
        tool = self._tool_command()
        return [
            "THE COMPLETE CORPUS — authoritative, local, and independent of the render budget.",
            f"  verify:    python {tool} check",
            f"  clusters:  python {tool} clusters --brief --order dfs   (largest first; JSON: python {tool} clusters --summary --order dfs)",
            f"  one cluster: python {tool} cluster PARTITION:KEY --brief --order dfs",
            f"  islands:   python {tool} islands --brief",
            f"  families:  python {tool} families --brief",
            f"  how it got here: python {tool} chain RECORD",
            f"  traverse:  python {tool} walk RECORD --depth 2 --order bfs --brief",
            f"  depth-first: python {tool} walk RECORD --depth 2 --order dfs --brief",
            f"  adjacent:  python {tool} neighbours RECORD --direction both",
            f"  path:      python {tool} path RECORD OTHER --direction both",
            f"  paths:     python {tool} paths RECORD OTHER --max-depth 6 "
            "--limit 20",
            f"  inspect:   python {tool} record RECORD",
            f"  search:    python {tool} search \"term\" --all",
            "",
            "Every record and directed relationship is queried through `graph.py`.",
            "`clusters` enumerates all islands and clusters with boundary counts; "
            "`cluster PARTITION:KEY` returns the complete records,",
            "directed edges, boundary connections and knowledge flow for one",
            "cluster. The inline runtime excerpts are orientation, not a substitute",
            "for reading the clusters yourself.",
            "`islands` and `families` remain secondary structural views when the",
            "schema supports them. Membership is navigation, never evidence.",
            "`chain` answers how one record got where it is: its line of descent",
            "from its root down to it, each step naming the relation that carried",
            "it. Descent is not evidence — `path` and `paths` follow actual graph",
            "connections; `chain` follows only origin.",
            "",
        ]

    def fingerprint(self) -> str:
        """A stable identity for this read, from its CONTENT.

        Exists because callers need to key a cache on "which graph is this",
        and the obvious answer — `id(self)` — is wrong in a way that does not
        announce itself. CPython reuses an address as soon as the object at it
        is collected, and a round now builds a scoped read per front per wave:
        exactly the short-lived allocation pattern that makes reuse ordinary
        rather than theoretical. A collision then serves one front's cached
        work to another front as though it were its own.

        Content, not identity, so two reads of the same graph key the same
        (which is the point of a cache) and two different reads never can.
        The scope is in the hash because a narrowed read and the whole corpus
        are genuinely different inputs to anything that consumes them.
        """
        h = hashlib.sha256()
        h.update(f"{self.source}|{self.at}|{self.scoped}".encode())
        h.update(f"{len(self.records)}|{len(self.edges)}".encode())
        for row in self.records:
            h.update(str(row.get("id")).encode())
        return h.hexdigest()[:16]

    def within(self, handles: Any, why: str) -> "Knowledge":
        """This read narrowed to one region, with everything touching it.

        What makes per-cluster research possible, and therefore what makes a
        round parallel. A family of 109 records renders to a few thousand
        tokens where the whole corpus renders to seventy-five thousand, so
        several agents can each work a different region at once instead of
        every one of them paying for the whole graph to look at a tenth of it.

        Carries the edges that LEAVE the region as well as the ones inside it,
        because an agent handed a region with its external edges cut cannot
        see what the rest of the corpus says about its own claims — and the
        cross-region edge is exactly where the contradictions live.

        `why` is required and goes into `scoped`, which is not paperwork: a
        record that was excluded and a record that does not exist read
        identically, so an agent asked what is missing from a corpus reports
        the exclusions as gaps unless something tells it what was left out.
        That failure is silent, it looks like discovery, and it is the one
        this argument exists to prevent.
        """
        keep = {str(h) for h in handles}
        rows = [r for r in self.records if str(r["id"]) in keep]
        edges = []
        for edge in self.edges:
            source, target = str(edge["from_id"]), str(edge["to_id"])
            if source not in keep and target not in keep:
                continue
            carried = dict(edge)
            if (source in keep) != (target in keep):
                carried["peer_outside_read"] = True
            edges.append(carried)
        reached = {str(r["id"]) for r in rows}
        outside = {h for e in edges
                   for h in (str(e["from_id"]), str(e["to_id"]))
                   if h not in reached}
        per_kind: Dict[str, int] = {}
        for r in rows:
            kind = str(r.get("kind"))
            per_kind[kind] = per_kind.get(kind, 0) + 1
        narrowed_read = Knowledge(
            records=rows, edges=edges, source=self.source, at=self.at,
            per_kind=per_kind, legend=self.legend, narrowed=self.narrowed,
            budget=self.budget, as_graph=True,
            scoped=(f"{why} This read holds {len(rows):,} of the corpus's "
                    f"{len(self.records):,} records and every edge touching "
                    f"them, including {len(outside):,} edge(s) to records "
                    f"OUTSIDE it — those appear as handles you can resolve "
                    f"against the complete local corpus, which is whole. "
                    f"Anything absent here was excluded by this scope and is "
                    f"not missing from the graph, so do not report it as a "
                    f"gap."),
            series={h: v for h, v in self.series.items() if h in keep},
            history={h: v for h, v in self.history.items() if h in keep},
            withheld_sessions=self.withheld_sessions,
            truncated=self.truncated,
        )
        # THE COMPLETE CORPUS TRAVELS WITH THE SCOPE, and forgetting it was
        # the worst defect scoping introduced.
        #
        # `corpus_instructions()` returns NOTHING when `corpus_path` is empty,
        # so a scoped read that did not carry it handed its agent a region
        # with no `graph.py` at all — no families, no walk, no path, no
        # history, no search. The agents that most need to traverse deeply are
        # exactly the per-front ones, and they were the only ones silently
        # denied the tool for it. Nothing failed; the commands were simply
        # absent, and an agent cannot ask for a tool it was never told about.
        #
        # The path is correct to share. Scoping narrows what is RENDERED, and
        # the materialised corpus on disk is the whole graph and stays
        # authoritative — which is precisely what makes a narrow render safe,
        # because every handle in it resolves to something the agent can go
        # and read in full.
        narrowed_read.corpus_path = self.corpus_path
        narrowed_read.local_tool = self.local_tool
        narrowed_read.cluster_map = self.cluster_map
        return narrowed_read

    # -- indices -------------------------------------------------------

    def _index(self) -> None:
        """Build the adjacency indices once, and publish them atomically.

        THE ORDER OF THE LAST THREE LINES IS THE WHOLE CORRECTNESS ARGUMENT,
        and it used to be wrong in a way that only a concurrent round reaches.

        The guard tests `_by_id`, and `_by_id` was assigned FIRST — before
        `_out` and `_inn` existed. A round runs its independent agents in
        parallel over one shared `Knowledge`, and all of them call `record()`,
        `out_of()` and `into()`. So: thread A assigns `_by_id` and begins
        walking the edges; thread B enters, sees `_by_id` is populated,
        concludes the index is ready and returns; thread B calls `out_of()`
        and dies on an attribute that has not been created yet. An
        `AttributeError` from the middle of a paid agent turn, on a schedule
        nobody can reproduce.

        Now every structure is built into locals and the ATTRIBUTE THE GUARD
        READS is published last. A racing thread therefore sees either no
        index at all — in which case it builds its own, duplicating a little
        work and assigning equivalent values, which is harmless — or an index
        that is complete. There is no window in which it sees a half-built
        one, which is the only state that could hurt it.

        No lock, deliberately. A lock here would serialise the one thing the
        parallel wave exists to overlap, to protect against a cost of
        occasionally indexing the same graph twice.
        """
        if getattr(self, "_by_id", None) is not None:
            return
        by_id = {str(r["id"]): r for r in self.records}
        out: Dict[str, List[dict]] = collections.defaultdict(list)
        inn: Dict[str, List[dict]] = collections.defaultdict(list)
        for e in self.edges:
            out[str(e["from_id"])].append(e)
            inn[str(e["to_id"])].append(e)
        object.__setattr__(self, "_out", out)
        object.__setattr__(self, "_inn", inn)
        object.__setattr__(self, "_by_id", by_id)

    def record(self, rid: str) -> Optional[dict]:
        self._index()
        return self._by_id.get(str(rid))        # type: ignore[attr-defined]

    def out_of(self, rid: str) -> List[dict]:
        self._index()
        return self._out.get(str(rid), [])      # type: ignore[attr-defined]

    def into(self, rid: str) -> List[dict]:
        self._index()
        return self._inn.get(str(rid), [])      # type: ignore[attr-defined]

    def claims(self) -> List[dict]:
        """The records a citation is allowed to point at — so by
        construction, the records that can have evidence."""
        want = set(self.legend.claim_kinds)
        return [r for r in self.records if str(r.get("kind")) in want]

    # -- the facts no row states ---------------------------------------

    def supporters(self, rid: str) -> List[str]:
        """Who cites this record directly."""
        return [str(e["from_id"]) for e in self.into(rid)]

    def foundations(self, rid: str, depth: int = 6) -> List[str]:
        """What this record TRANSITIVELY rests on: the records with
        nothing behind them at the end of each support chain."""
        seen: Set[str] = set()
        roots: Set[str] = set()

        def walk(node: str, left: int) -> None:
            if node in seen or left <= 0:
                return
            seen.add(node)
            inbound = self.into(node)
            if not inbound:
                if node != str(rid):
                    roots.add(node)
                return
            for e in inbound:
                walk(str(e["from_id"]), left - 1)

        walk(str(rid), depth)
        return sorted(roots)

    def convergence(self, rid: str) -> dict:
        """How many genuinely separate foundations hold a claim up.

        The number no supporter count reveals: four supporters all
        descending from one source is one foundation, and one retraction
        takes the claim. Two supporters from two sources is two.
        """
        direct = self.supporters(rid)
        roots = self.foundations(rid)
        return {"direct_supporters": len(direct),
                "distinct_foundations": len(roots),
                "foundations": roots[:12],
                "supporter_kinds": sorted(
                    {str((self.record(d) or {}).get("kind")) for d in direct})}

    def evidence_relations(self) -> Tuple[str, ...]:
        """Which relations carry evidential weight, read off the legend.

        Derived, because naming them here was caught by this module's own
        guard — and the guard is right: a reader that names part of the
        vocabulary stops reading it, and the next relation the schema adds is
        invisible to every brief that depends on this.

        The definition comes from the schema rather than from me: an evidence
        relation is one that CARRIES VALENCE. Valence is the signed evidential
        weight, so a relation that carries it is a citation and one that does
        not is structure. Nothing else in the legend needs consulting.
        """
        return tuple(r.kind for r in self.legend.relations
                     if "valence" in tuple(r.carries))

    def authority(self, relation: str = "") -> Dict[str, float]:
        """Load-bearing authority, by the repo's own PageRank.

        A node is load-bearing to the degree that IMPORTANT nodes depend on it,
        which is a global mutual fixed point rather than a count — and that
        distinction is the whole reason this method exists beside
        `load_bearing()` rather than replacing it from the start.

        `load_bearing()` counts how many claims reach a record transitively. It
        is honest and it is naive: a record carrying twenty claims that nothing
        else depends on ranks above one carrying three that the entire corpus
        rests through. `trackinizer.types.authority` settles that properly by
        iterating to convergence, and it is already in the repo, already run
        off the request path by a sweep, and was sitting unused while a brief
        told an agent to find what holds the corpus up and handed it the count.

        Ranked PER RELATION when one is named, because the repo does:
        "load-bearing as proof" and "load-bearing as bibliography" are
        different questions and mixing them answers neither. Naming none ranks
        over every evidence relation together, which is the right default for
        a reader that does not know which question is being asked. Magnitude-only on valence, also because the repo
        is right about it — a disproof is exactly as load-bearing as a proof,
        since retracting either one moves everything above it.
        """
        import uuid as _uuid

        from trackinizer.types import authority as pr

        wanted = (relation,) if relation else self.evidence_relations()
        pairs = [(str(e.get("from_id")), str(e.get("to_id")),
                  e.get("valence"))
                 for e in self.edges
                 if str(e.get("edge_kind") or "") in wanted
                 and e.get("from_id") and e.get("to_id")]
        if not pairs:
            return {}

        # The repo's PageRank narrows node ids to UUID, and by the time an
        # edge reaches here its endpoints are HANDLES — the reader replaces
        # every id with `Kind#number` on purpose, because a handle is what an
        # agent cites and the whole citation contract rests on that form.
        #
        # Found by running this against real rows: the unit tests used an
        # empty graph, so the call never reached the type narrowing. A
        # deterministic handle->UUID mapping satisfies it without touching
        # repo code and without inventing a second identity: PageRank needs
        # node identities that compare equal, not database keys, and uuid5 is
        # injective over the handle strings.
        space = _uuid.UUID("00000000-0000-0000-0000-000000000000")
        ident = {h: _uuid.uuid5(space, h)
                 for h in {p[0] for p in pairs} | {p[1] for p in pairs}}
        back = {v: k for k, v in ident.items()}

        rows = [{"from_id": ident[a], "to_id": ident[b], "valence": v}
                for a, b, v in pairs]
        edges = pr.relation_edges(rows, weighted=True)
        ranked = pr.pagerank(sorted(ident.values(), key=str), edges)
        return {back[node]: score for node, score in ranked.items()}

    def folded(self, rid: str) -> Optional[float]:
        """What the citation structure alone says this claim's confidence is.

        The repo computes this and its docstring says exactly why it matters:
        it never writes back, "so it can disagree with a human's prior, which
        is the intended use". That disagreement is the gap CALIBRATION exists
        to measure, available as a MEASUREMENT rather than as a judgement.

        Each citation contributes a signed nudge weighted by the citing node's
        own confidence, the nudges sum because independent evidence compounds
        in log-odds space, and a logistic maps the total back. Neutral is 0.5,
        and a proof against an equal-magnitude disproof cancels exactly.

        What it does NOT know: whether any source was read correctly. A corpus
        with excellent citation structure over misread sources folds to a
        confident number it has not earned, which is why this is one input to
        that standard and not the answer to it.
        """
        from trackinizer.types.belief_confidence import fold_confidence

        total = 0.0
        seen = False
        evidence = self.evidence_relations()
        for edge in self.into(rid):
            if str(edge.get("edge_kind") or "") not in evidence:
                continue
            citer = self.record(str(edge.get("from_id")))
            valence = edge.get("valence")
            if valence is None:
                continue
            weight = 0.5
            if citer is not None and citer.get("confidence") is not None:
                weight = float(citer["confidence"])
            total += weight * float(valence)
            seen = True
        return fold_confidence(total) if seen else None

    def load_bearing(self, limit: int = 12) -> List[dict]:
        """Which records the most claims rest on, transitively.

        Kept beside `authority()` rather than replaced by it, because the two
        answer different questions: this one is "how much would break", which a
        reader can check by hand, and that one is "how important is what would
        break", which it cannot. A brief that wants fragility wants both.

        A cascade map: if the top record here is wrong, everything
        counted beside it is in question. No per-record reading surfaces
        this, and it is the most consequential fact about a corpus's
        fragility.
        """
        carries: Dict[str, Set[str]] = collections.defaultdict(set)
        for claim in self.claims():
            cid = str(claim["id"])
            for root in self.foundations(cid):
                carries[root].add(cid)
            for e in self.into(cid):
                carries[str(e["from_id"])].add(cid)
        rows = [{"id": rid,
                 "kind": str((self.record(rid) or {}).get("kind")),
                 "claims_resting_on_it": len(cids),
                 "claims": sorted(cids)[:10]}
                for rid, cids in carries.items() if len(cids) > 1]
        return sorted(rows, key=lambda r: -r["claims_resting_on_it"])[:limit]

    def cycles(self, limit: int = 8) -> List[List[str]]:
        """Support that returns to its own origin. Invisible in any
        per-record view, fatal to the chain it sits in."""
        found: List[List[str]] = []
        colour: Dict[str, int] = {}
        stack: List[str] = []

        def walk(node: str) -> None:
            if len(found) >= limit:
                return
            colour[node] = 1
            stack.append(node)
            for e in self.out_of(node):
                nxt = str(e["to_id"])
                if colour.get(nxt) == 1 and nxt in stack:
                    found.append(stack[stack.index(nxt):] + [nxt])
                    if len(found) >= limit:
                        break
                elif colour.get(nxt, 0) == 0:
                    walk(nxt)
            stack.pop()
            colour[node] = 2

        for r in self.records:
            if colour.get(str(r["id"]), 0) == 0:
                walk(str(r["id"]))
        return found

    def disagreement(self) -> List[dict]:
        """Where the corpus records disagreement with itself.

        Reported, never adjudicated — which side is right is not a
        structural fact. Found by the SIGN of a valence, because
        `types/edges.py` is explicit that for-vs-against is not a
        separate relation but the sign of that number. There is no word
        list here and there cannot be one.
        """
        out = []
        for e in self.edges:
            v = e.get("valence")
            if isinstance(v, (int, float)) and not isinstance(v, bool) \
                    and float(v) < 0:
                out.append({"from": str(e["from_id"]),
                            "to": str(e["to_id"]),
                            "relation": str(e.get("edge_kind")),
                            "valence": float(v),
                            "note": e.get("note")})
        return out

    def degree(self, rid: str) -> dict:
        """How connected one record is, and to what.

        An agent asked to find a pattern needs to know whether it is
        looking at a hub or a leaf before it reads a word of the
        content. Edges and neighbours are counted separately because
        they differ: two records joined by three different relations are
        three edges and one neighbour, and which of those numbers is
        large tells you different things.
        """
        inbound, outbound = self.into(rid), self.out_of(rid)
        peers = ({str(e["from_id"]) for e in inbound}
                 | {str(e["to_id"]) for e in outbound})
        return {"edges": len(inbound) + len(outbound),
                "pointing_at_it": len(inbound),
                "it_points_at": len(outbound),
                "neighbours": len(peers)}

    def shared_sources(self, limit: int = 20) -> List[dict]:
        """Records that lean on the same thing without being connected.

        The hidden relationship, and the one worth the whole cost of
        reading this as a graph. Two claims with no edge between them,
        each citing the same source, are not independent — if that
        source is wrong they are both wrong together. Nothing in either
        record says so, nothing in a flat listing could, and an agent
        reading them one at a time will treat them as two confirmations.

        Reported as pairs with what they share. Whether sharing a source
        matters is the agent's judgement: two readings of one dataset is
        a fragility, while two claims citing one textbook may be nothing
        at all.
        """
        joint: Dict[Tuple[str, str], Set[str]] = collections.defaultdict(set)
        for record in self.records:
            rid = str(record["id"])
            dependents = sorted({str(e["from_id"]) for e in self.into(rid)})
            if len(dependents) < 2:
                continue
            for i, a in enumerate(dependents):
                for b in dependents[i + 1:]:
                    joint[(a, b)].add(rid)
        linked = {(str(e["from_id"]), str(e["to_id"])) for e in self.edges}
        rows = []
        for (a, b), shared in joint.items():
            if (a, b) in linked or (b, a) in linked:
                continue        # already connected; not a hidden link
            rows.append({"records": [a, b],
                         "both_cite": sorted(shared),
                         "titles": [str((self.record(a) or {}).get("title")),
                                    str((self.record(b) or {}).get("title"))]})
        return sorted(rows, key=lambda r: -len(r["both_cite"]))[:limit]

    def components(self) -> List[List[str]]:
        adj: Dict[str, Set[str]] = collections.defaultdict(set)
        for e in self.edges:
            a, b = str(e["from_id"]), str(e["to_id"])
            adj[a].add(b)
            adj[b].add(a)
        seen: Set[str] = set()
        groups: List[List[str]] = []
        for r in self.records:
            rid = str(r["id"])
            if rid in seen:
                continue
            frontier, group = [rid], []
            seen.add(rid)
            while frontier:
                cur = frontier.pop()
                group.append(cur)
                for nxt in adj[cur]:
                    if nxt not in seen:
                        seen.add(nxt)
                        frontier.append(nxt)
            groups.append(sorted(group))
        return sorted(groups, key=len, reverse=True)

    def structure(self) -> dict:
        """Every structural fact, with no verdict on any of them."""
        groups = self.components()
        claims = self.claims()
        claims_with_nothing = [
            str(c["id"]) for c in claims if not self.into(c["id"])]
        disagreements = self.disagreement()
        alone_nodes = [g[0] for g in groups if len(g) == 1]

        # When graph is large, keep lists to top representatives to stay valid and concise
        if len(claims) > 30:
            convergence_map = {str(c["id"]): self.convergence(str(c["id"]))
                               for c in claims[:20]}
            convergence_data: Any = {
                "total_claims": len(claims),
                "claims_with_direct_support": sum(
                    1 for c in claims if self.convergence(str(c["id"]))["direct_supporters"] > 0),
                "sample": convergence_map,
            }
        else:
            convergence_data = {str(c["id"]): self.convergence(str(c["id"]))
                                for c in claims}

        return {
            "records": len(self.records),
            "edges": len(self.edges),
            "kinds": dict(collections.Counter(
                str(r.get("kind")) for r in self.records)),
            "relations": dict(collections.Counter(
                str(e.get("edge_kind")) for e in self.edges)),
            "components": [{"size": len(g), "members": g[:20]}
                           for g in groups[:6]],
            "alone": alone_nodes if len(alone_nodes) <= 30 else {
                "total": len(alone_nodes),
                "sample": alone_nodes[:20],
            },
            "claims": len(claims),
            "claims_with_nothing_cited": claims_with_nothing if len(claims_with_nothing) <= 30 else {
                "total": len(claims_with_nothing),
                "sample": claims_with_nothing[:20],
            },
            "convergence": convergence_data,
            "load_bearing": self.load_bearing(),
            "circular": self.cycles(),
            "disagreement": disagreements if len(disagreements) <= 30 else {
                "total": len(disagreements),
                "sample": disagreements[:20],
            },
            "most_connected": sorted(
                ({"id": str(r["id"]), "kind": str(r.get("kind")),
                  **self.degree(str(r["id"]))} for r in self.records),
                key=lambda d: -int(d["edges"]))[:12],
            "share_a_source_but_are_not_connected": self.shared_sources(),
        }

    # -- the graph, as a graph -----------------------------------------

    def render(self, budget: Optional[int] = None, legend: bool = True,
               reading: bool = True) -> str:
        """The graph's conventions, macro-topology and neighbourhood view.

        This is the inline orientation. `materialize()` writes the authoritative
        complete corpus, which has no render budget; a large inline view says
        plainly when its descriptions or record list are trimmed.
        """
        budget = self.budget if budget is None else budget
        cost = sum(len(json.dumps(r, default=str)) for r in self.records)
        whole = cost <= budget * 0.70

        # A CORPUS TOO BIG TO WRITE OUT IS RENDERED AS A GRAPH, NOT AS A
        # TRIMMED LIST.
        #
        # The flat path below is right when everything fits: every record
        # whole, every neighbour with its own text beside it. When it does not
        # fit, that same path degrades in the worst available direction — it
        # spent 480,321 characters on this corpus to deliver 58 characters per
        # record and still dropped 2,176 of them, which is the maximum price
        # for the minimum value, twice over in every referee.
        #
        # `atlas` renders the same corpus as what it actually is: the
        # hierarchy as nesting, everything else as compact adjacency, the
        # regions ranked by what is contested in them, and the edges crossing
        # between regions as their own structure. 138,854 characters for the
        # same graph with no family unindexed, no bridge unlisted and no
        # contested claim unshown — what gets deferred to the complete local
        # corpus is prose, never structure, because a missing description is
        # one command away and a missing edge is invisible forever.
        if not whole or self.as_graph:
            from lab import atlas
            head = self.corpus_instructions()
            if reading:
                head += [READING, ""]
                if self.records:
                    head += [self.runtime_graph_reading_text(
                        budget=max(1, min(24_000, budget // 5))), ""]
            if legend:
                head += [self.legend.render(), ""]
            if self.scoped:
                head += ["THE SCOPE OF THIS READ", self.scoped, ""]
            head += ["THIS READ", self.report(), "",
                     atlas.render(self, budget=budget, whole=self.as_graph)]
            return "\n".join(head)

        # THE BUDGET IS HONOURED, OR THE RENDER SAYS IT WAS NOT.
        #
        # `per` used to be `max(600, budget * 0.60 / len(records))`, and that
        # floor silently defeated the budget on any large corpus: 1,209
        # records times a 600-char floor is 725k of text before neighbour
        # blocks, so a caller asking for 480k got 1.7M back. On a real run
        # that is not a degraded read, it is a hard context failure, and
        # nothing in the output said the budget had been ignored.
        #
        # So the floor is gone and the arithmetic is allowed to reach a small
        # number. Below `LEGIBLE` a description is not trimmed prose, it is a
        # fragment, and trimming every record to a fragment to keep a promise
        # about totals would be the worse trade — so that case is reported in
        # the header instead of hidden, and the caller can raise the budget or
        # narrow the read.
        room = int(budget * 0.60)
        per = max(1, room // max(1, len(self.records)))
        LEGIBLE = 240
        thin = (not whole) and per < LEGIBLE

        L: List[str] = self.corpus_instructions()

        if reading:
            L += [READING, ""]
            if self.records:
                L += [self.runtime_graph_reading_text(
                    budget=max(1, min(24_000, budget // 5))), ""]
        if legend:
            L += [self.legend.render(), ""]

        if whole:
            fit = ("Record bodies fit this render budget. The complete local "
                   "corpus remains authoritative for edges, histories and series.")
        elif thin:
            fit = (f"Text trimmed hard: {per:,} chars per record, which is "
                   f"below what a description needs to stay readable. "
                   f"{len(self.records):,} records do not fit a {budget:,} "
                   f"budget. Read the complete local corpus; treat the "
                   f"structure above as sampled orientation and every "
                   f"description here as a fragment that may have been cut "
                   f"before the clause that mattered.")
        else:
            fit = (f"Text trimmed to ~{per:,} chars to fit {budget:,}. The "
                   f"structure above is orientation and may sample large "
                   f"lists; the complete local corpus is authoritative.")

        L += ["THIS READ", self.report(), "",
              "THE STRUCTURE — facts about how it is wired. No record states "
              "any of this,",
              "and nothing here is a verdict.",
              json.dumps(self.structure(), indent=1, default=str),
              "",
              f"THE RECORDS — orientation view of {len(self.records)} record(s), "
              f"each with its visible connections.",
              fit]

        # NOTHING IS CUT WHEN THE CORPUS FITS.
        #
        # Every cap below is `None` whenever the whole graph fits in the
        # budget, which for a real research corpus it almost always
        # does. Truncating anyway was a real defect and the worst kind:
        # a claim's reasoning, a paper's abstract, an edge's note — all
        # of them were being sliced at a few hundred characters while
        # half a megabyte of budget went unused. An agent cannot find a
        # relationship in a sentence that was cut before the part that
        # stated it, and it has no way to tell that the sentence was
        # cut.
        #
        # Caps apply only when the corpus genuinely exceeds the budget,
        # and then the render says so in its header.
        def cut(text: str, cap: Optional[int]) -> str:
            if cap is None or len(text) <= cap:
                return text
            return f"{text[:cap]} …[+{len(text) - cap} characters cut]"

        title_cap = None if whole else 90
        neighbour_cap = None if whole else 160
        note_cap = None if whole else 350
        value_cap = None if whole else 400

        def name(rid: str) -> str:
            r = self.record(rid) or {}
            title = str(r.get("title") or "")
            return (f"{rid} [{r.get('kind')}]"
                    + (f" {cut(title, title_cap)}" if title else ""))

        # A neighbour is shown with its OWN CONTENT, not only its name.
        # Without this a record's neighbourhood is a list of identifiers
        # and an agent has to go and find each one before it can see
        # what the relationship actually joins — which is the work this
        # module exists to do for it, and the reason a connection
        # between two records goes unnoticed.
        def neighbour_lines(rid: str) -> List[str]:
            r = self.record(rid) or {}
            body = _squash(r.get("description") or r.get("abstract"))
            if not body:
                return []
            d = self.degree(rid)
            return [f"│         it says: {cut(body, neighbour_cap)}",
                    f"│         (it touches {d['neighbours']} record(s) of "
                    f"its own)"]

        def edge_lines(e: dict, left: str, right: str) -> List[str]:
            # The relation named in the voice of the end being read
            # from, not just its stored name.
            verb = str(e.get("child_reads") or e.get("edge_kind"))
            v = e.get("valence")
            against = (isinstance(v, (int, float))
                       and not isinstance(v, bool) and float(v) < 0)
            note = _squash(e.get("note"))
            if thin:
                v_tag = f" {v}" if v not in (None, "", 0, 0.0) else ""
                note_tag = f" — {cut(note, 100)}" if note else ""
                return [f"│     {left}  --[{verb}{v_tag}]-->  {right}"
                        + (" ⟂AGAINST" if against else "") + note_tag]
            lines = [f"│     {left}  --[{verb}]-->  {right}"
                     + ("   ⟂ AGAINST" if against else "")]
            if note:
                lines.append(f"│       means: {cut(note, note_cap)}")
            for k, val in sorted(e.items()):
                # `from_kind`/`to_kind` are denormalized copies of the
                # endpoints' discriminators, kept so a schema CHECK can
                # validate an edge without a join. The handles beside
                # them already name both kinds, so printing them again
                # is noise on every edge in the graph.
                if k in ("from_id", "to_id", "edge_kind", "note",
                         "child_reads", "parent_reads",
                         "from_kind", "to_kind"):
                    continue
                if val not in (None, "", [], {}):
                    lines.append(f"│       {k}: "
                                 f"{cut(json.dumps(val, default=str), value_cap)}")
            return lines

        claims_set = set(self.legend.claim_kinds)
        ordered_records = sorted(
            self.records,
            key=lambda x: (
                0 if str(x.get("kind")) in claims_set else 1,
                -int(self.degree(str(x["id"]))["edges"]),
                str(x.get("kind")),
                str(x["id"])
            )
        ) if thin else sorted(
            self.records,
            key=lambda x: (str(x.get("kind")), str(x["id"]))
        )

        current_cost = sum(len(line) + 1 for line in L)
        detail_limit = int(budget * 0.55) if thin else int(budget * 0.90)
        catalog_idx = len(ordered_records)

        for idx, r in enumerate(ordered_records):
            if not whole and current_cost > detail_limit:
                catalog_idx = idx
                break

            rid = str(r["id"])
            body = cut(_squash(r.get("description")),
                       None if whole else (160 if thin else per))
            rec_lines = ["",
                         f"┌─ [{rid}]   kind: {r.get('kind')}",
                         f"│  name:    {r.get('title') or '(unnamed)'}",
                         f"│  content: {body or '(no content)'}"]
            for k, v in sorted(r.items()):
                if k in ("id", "kind", "title", "description") or \
                        v in (None, "", [], {}):
                    continue
                if thin and k in ("uuid", "seq", "account"):
                    continue
                rec_lines.append(f"│  {k}: "
                                 f"{cut(json.dumps(v, default=str), value_cap)}")
            # How connected it is, before any of the content: an agent
            # needs to know whether this is a hub or a leaf to know what
            # it is reading.
            d = self.degree(rid)
            inn, outn = self.into(rid), self.out_of(rid)
            if d["edges"]:
                rec_lines.append(f"│  ── CONNECTED TO {d['neighbours']} record(s) by "
                                 f"{d['edges']} edge(s): {d['pointing_at_it']} "
                                 f"pointing at it, {d['it_points_at']} it points at")
            else:
                rec_lines.append("│  ── CONNECTS TO NOTHING: nothing here points at "
                                 "it and it points at nothing. Either an opening or "
                                 "an orphan, and the graph does not say which.")
            if str(r.get("kind")) in claims_set:
                c = self.convergence(rid)
                rec_lines.append(f"│  ── rests on: {c['direct_supporters']} direct "
                                 f"citation(s), transitively on "
                                 f"{c['distinct_foundations']} distinct "
                                 f"foundation(s){': ' + str(c['foundations'][:8]) if c['foundations'] else ''}")
            past = self.history.get(rid, ())
            if len(past) > 1:
                moves = "; ".join(
                    f"{e.get('what')}" + (f" ({e['why'][:60]})"
                                          if e.get("why") else "")
                    for e in past[1:][:4])
                rec_lines.append(f"│  ── touched {len(past) - 1} time(s) since it was "
                                 f"created: {moves}")

            edge_cap = 8 if thin else None
            if inn:
                rec_lines.append(f"│  ◀── {len(inn)} record(s) point AT this one:")
            for e in inn[:edge_cap]:
                rec_lines += edge_lines(e, name(str(e["from_id"])), "→ this record")
                if not thin:
                    rec_lines += neighbour_lines(str(e["from_id"]))
            if edge_cap and len(inn) > edge_cap:
                rec_lines.append(f"│     … +{len(inn) - edge_cap} more incoming edge(s)")
            if outn:
                rec_lines.append(f"│  ──▶ {len(outn)} record(s) this one points at:")
            for e in outn[:edge_cap]:
                rec_lines += edge_lines(e, "this record", name(str(e["to_id"])))
                if not thin:
                    rec_lines += neighbour_lines(str(e["to_id"]))
            if edge_cap and len(outn) > edge_cap:
                rec_lines.append(f"│     … +{len(outn) - edge_cap} more outgoing edge(s)")
            rec_lines.append("└─")

            added_len = sum(len(line) + 1 for line in rec_lines)
            if not whole and (current_cost + added_len) > budget:
                catalog_idx = idx
                break

            L.extend(rec_lines)
            current_cost += added_len

        remaining_records = 0
        if not whole and catalog_idx < len(ordered_records):
            # Spread remaining budget across a compact catalog prioritized by newest seq & claims
            rest = sorted(
                ordered_records[catalog_idx:],
                key=lambda x: (
                    0 if str(x.get("kind")) in claims_set else 1,
                    -int(x.get("seq") or 0),
                ),
            )
            cat_head = [
                "",
                f"COMPACT INDEX OF REMAINING {len(rest):,} RECORDS (claims & newest first; query details with `trax <kind> <seq> --format json`):",
            ]
            L.extend(cat_head)
            current_cost += sum(len(line) + 1 for line in cat_head)
            for idx2, r in enumerate(rest):
                rid = str(r["id"])
                title = cut(str(r.get("title") or "(unnamed)"), 80)
                st = r.get("status") or ""
                j = r.get("judgement") or ""
                cf = r.get("confidence")
                d = self.degree(rid)
                meta = [p for p in (st, j, f"c={cf}" if cf is not None else "",
                                    f"deg={d['edges']}" if d["edges"] else "") if p]
                line = f"  [{rid}] {title}" + (f" ({', '.join(meta)})" if meta else "")
                if current_cost + len(line) + 1 > int(budget * 0.96):
                    remaining_records = len(rest) - idx2
                    break
                L.append(line)
                current_cost += len(line) + 1

        if remaining_records > 0:
            L += [
                "",
                f"┌─ [... and {remaining_records:,} additional records omitted due to budget]",
                "│  Macro-topology, hubs, and disagreements are listed in THE STRUCTURE above.",
                "│  Query any record, neighborhood, or filter dynamically via trax CLI:",
                "│    • trax title re <term>",
                "│    • trax <kind> <seq> --format json",
                "│    • trax <kind> status is active",
                "│    • trax recent --limit 20",
                "└─"
            ]
        return "\n".join(L)

    def report(self) -> str:
        lines = [f"{len(self.records)} records and {len(self.edges)} edges "
                 f"from {self.source} at {self.at}"]
        for kind, n in sorted(self.per_kind.items(), key=lambda kv: -kv[1]):
            if n:
                lines.append(f"  {kind}: {n}")
        if self.series:
            points = sum(len(v) for v in self.series.values())
            lines.append(f"  {points} metric points across "
                         f"{len(self.series)} experiment(s)")
        if self.history:
            events = sum(len(v) for v in self.history.values())
            revised = sum(1 for v in self.history.values() if len(v) > 1)
            lines.append(f"  {events} audited change(s); {revised} record(s) "
                         f"touched after being created")
        if self.withheld_sessions:
            lines.append(f"  {self.withheld_sessions} agent transcript(s) "
                         f"withheld — this read was not entitled to them, "
                         f"so the trail behind those sessions is not here")
        outside = sum(1 for e in self.edges if e.get("peer_outside_read"))
        if outside:
            lines.append(f"  {outside} edge(s) reach a record this read did "
                         f"not include")
        if self.narrowed:
            lines.append("  NARROWED to " + ", ".join(self.narrowed)
                         + " — a record not here may be excluded rather "
                           "than absent")
        if self.scoped.strip():
            lines.append(f"  SCOPED — {self.scoped.strip()} A record not here "
                          f"may be excluded rather than absent, so do not "
                          f"report an exclusion as a gap in the corpus.")
        if self.truncated:
            lines.append("  INCOMPLETE — paging stopped on: "
                         + ", ".join(self.truncated))
        return "\n".join(lines)


# ═══════════════════════════════════════════════════ THE READ


def _assemble(rows: Sequence[dict], source: str, per_kind: Dict[str, int],
              truncated: Sequence[str] = (),
              legend: Legend = LEGEND,
              edges: Optional[Sequence[dict]] = None) -> Knowledge:
    # One handle map for both halves, so a record and the edges touching
    # it can never be keyed differently.
    ref = handles(rows)
    resolved_edges = list(edges) if edges is not None else edges_of(rows, legend, ref)
    return Knowledge(records=records_of(rows, legend, ref),
                     edges=resolved_edges,
                     source=source, at=_now(), per_kind=per_kind,
                     truncated=tuple(truncated), legend=legend)


def knowledge_kinds(legend: Legend = LEGEND) -> Tuple[str, ...]:
    """What to read by default: the kinds that ARE the knowledge."""
    return legend.epistemic_kinds


def _history(changes: Sequence[dict],
             ref: Dict[str, str]) -> Dict[str, List[dict]]:
    """Each record's own history: when, who, what moved, and why.

    The graph is append-only audited, so the `change_log` holds what has
    happened to every record. That is knowledge ABOUT the knowledge and
    an agent cannot reconstruct it from the current rows: whether a
    confidence was ever revisited after the evidence arrived, whether a
    claim was quietly re-scoped, whether anyone gave a reason — none of
    that is in the record as it now stands.

    The delta is derived by pairing each `old_X` column with its `new_X`
    and keeping only the pairs that actually DIFFER. That matters more
    than it sounds: the cost columns are written on every audit row with
    the same value on both sides, so reporting "populated" columns
    instead of "changed" ones emits noise on every single change. No
    column is named here either way.
    """
    out: Dict[str, List[dict]] = collections.defaultdict(list)
    for row in changes:
        handle = ref.get(str(row.get("subject_id")))
        if handle is None:
            continue
        moved: Dict[str, List[Any]] = {}
        for column, before in row.items():
            if not column.startswith("old_"):
                continue
            field = column[4:]
            after = row.get(f"new_{field}")
            if before != after:
                moved[field] = [before, after]
        for column, after in row.items():
            # A field that came into being has no `old_` column at all.
            if column.startswith("new_") and f"old_{column[4:]}" not in row:
                if after not in (None, "", [], {}):
                    moved.setdefault(column[4:], [None, after])
        out[handle].append({
            "when": row.get("created"),
            "actor": row.get("actor"),
            "what": row.get("kind"),
            "why": row.get("reason") or "",
            "moved": moved,
        })
    for handle in out:
        out[handle].sort(key=lambda e: str(e["when"]))
    return out


async def read_store(store: Any, kinds: Optional[Sequence[str]] = None,
                     legend: Legend = LEGEND) -> Knowledge:
    """Read the graph off a `Store` — the whole thing, in one snapshot.

    Through the store's own `export_graph`, which upstream built for
    backups and which is the right instrument here for three reasons
    this module had to learn the hard way:

    * It is ONE `REPEATABLE READ, READ ONLY` snapshot with the statement
      timeout lifted. Reading kind by kind with LIMIT/OFFSET, which is
      what this did first, is not a snapshot at all — a concurrent write
      between two pages yields a graph that never existed.
    * It returns the `edges` TABLE. Recovering edges from the per-record
      projections works and is still how the HTTP path has to do it, but
      the table is the source of truth and needs no recovering.
    * It carries `experiment_metrics`, so an Experiment arrives with its
      actual metric series rather than just its summary — the curve is
      real data and no agent can ask for it later.

    `kinds` narrows to those kinds. Narrowing is recorded, because the
    rows alone cannot tell a reader whether something is absent or
    excluded.
    """
    # ONE snapshot, always, and `kinds` narrows the view of it rather
    # than the query. Two reasons, both learned here: `kind` is the row
    # discriminator and not a filterable column, so a kind selector
    # matches nothing and reports an empty graph without complaint; and
    # a narrowed read that ran one export per kind would be several
    # snapshots stitched together, which is the exact inconsistency the
    # snapshot was chosen for.
    export = await store.export_graph()
    tables: Dict[str, List[dict]] = {
        name: [dict(r) for r in rows] for name, rows in export.tables}

    want = set(kinds) if kinds else set(knowledge_kinds(legend))
    raw = [r for r in tables.get("inquiries", [])
           if str(r.get("kind")) in want]

    # Through the server's own projection and serializer, NOT straight
    # off the exported columns.
    #
    # This was a real bug, and the kind that is invisible until an agent
    # trips on it. The export hands back STORAGE columns: a Belief's
    # confidence arrives as `belief_confidence`, its verdict as
    # `belief_judgement`, cost as two flattened columns, plus
    # `changed_xid` and `locked`, which are transaction bookkeeping and
    # not knowledge at all. The legend, meanwhile, is reflected from the
    # TYPE, where those fields are `confidence` and `judgement`. So the
    # legend described one vocabulary while the records spoke another,
    # and an agent that read the legend and went looking for
    # `confidence` would have found nothing and concluded the corpus
    # recorded none.
    #
    # `materialize` + `tag_row` is the same path every API response
    # takes, and it reads the same dataclass the legend reads. Routing
    # through it makes legend and records agree by construction rather
    # than by our vigilance. Edges come from the edges table below, so
    # the projection buckets are deliberately empty here.
    rows = [tag_row(materialize(r, {}, {})) for r in raw]
    ref = handles(rows)
    per_kind = dict(collections.Counter(str(r.get("kind")) for r in rows))

    kept = {str(r.get("id")) for r in raw}
    edges: List[dict] = []
    for raw in tables.get("edges", []):
        src, dst = str(raw.get("from_id")), str(raw.get("to_id"))
        if src not in kept and dst not in kept:
            continue
        relation = legend.relation(str(raw.get("edge_kind")))
        edge = {k: v for k, v in raw.items() if v not in (None, "", [], {})}
        edge.update({
            "from_id": ref.get(src, src), "to_id": ref.get(dst, dst),
            "child_reads": relation.forward if relation else "",
            "parent_reads": relation.inverse if relation else "",
        })
        if src not in kept or dst not in kept:
            edge["peer_outside_read"] = True
        edges.append(edge)

    history = _history(tables.get("change_log", []), ref)

    series: Dict[str, List[dict]] = collections.defaultdict(list)
    for row in tables.get("experiment_metrics", []):
        owner = ref.get(str(row.get("experiment_id")))
        if owner:
            series[owner].append({k: v for k, v in row.items()
                                  if k != "experiment_id"})

    return Knowledge(
        records=records_of(rows, legend, ref), edges=edges,
        source="store snapshot", at=_now(), per_kind=per_kind,
        narrowed=tuple(sorted(want)) if kinds else (),
        series={k: tuple(v) for k, v in series.items()},
        history={k: tuple(v) for k, v in history.items()},
        # `export_graph`'s `reader` defaults to NOBODY, and its own docs
        # say a caller that leaves it out "reads nothing" of the session
        # transcripts. So this read omits every agent trail unless a
        # reader is passed, and the count is carried rather than left
        # for someone to notice: a read that is not whole has to say so.
        withheld_sessions=int(getattr(export, "withheld_sessions", 0) or 0),
        legend=legend)


def _get(url: str, token: str, timeout: int = 60) -> Any:
    req = urllib.request.Request(url)
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    req.add_header("Accept", "application/json")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def read_api(base: Optional[str] = None, token: Optional[str] = None,
             kinds: Optional[Sequence[str]] = None,
             page: int = MAX_LIST_LIMIT,
             legend: Legend = LEGEND) -> Knowledge:
    """Read the graph over HTTP from `/api/inquiries` — the full row.

    Where the server is and how to authenticate is resolved by the
    repo's own profile loader when not passed, so this agrees with
    whatever `trax` is pointed at instead of keeping a second opinion.
    """
    if base is None:
        base = os.environ.get("TRACKINIZER_URL", "")
        if base and token is None:
            token = os.environ.get("TRACKINIZER_TOKEN", "")
    if not base:
        try:
            from trackinizer.trax.profile import load_profile
            profile = load_profile()
            base = profile.url
            token = token if token is not None else profile.api_key
        except Exception:                               # noqa: BLE001
            base = os.environ.get("TRACKINIZER_URL", "")
            if token is None:
                token = os.environ.get("TRACKINIZER_TOKEN", "")
    elif token is None:
        token = os.environ.get("TRACKINIZER_TOKEN", "")
    if not base:
        raise ValueError("no server: pass base=, set a trax profile, or set "
                         "TRACKINIZER_URL")
    base = base.rstrip("/")
    want = tuple(kinds) if kinds else knowledge_kinds(legend)
    rows: List[dict] = []
    per_kind: Dict[str, int] = {}
    truncated: List[str] = []
    for kind in want:
        offset = got = 0
        while True:
            url = f"{base}/api/inquiries?kind={kind}&limit={page}&offset={offset}"
            try:
                batch = _get(url, token or "")
            except urllib.error.HTTPError as err:
                raise RuntimeError(f"{kind}: {base} answered {err.code} — "
                                   f"{err.read()[:200]!r}") from err
            if not isinstance(batch, list):
                raise RuntimeError(f"{kind}: expected a list of rows, got "
                                   f"{type(batch).__name__}")
            rows.extend(r for r in batch if isinstance(r, dict))
            got += len(batch)
            if len(batch) < page:
                break
            offset += page
            if offset >= page * 200:
                truncated.append(kind)
                break
        per_kind[kind] = got
    return _assemble(rows, f"{base}/api/inquiries", per_kind, truncated, legend)


def read_file(path: Any, legend: Legend = LEGEND) -> Knowledge:
    """Read a saved `/api/inquiries` response or graph structure — offline."""
    text = Path(path).read_text()
    data = json.loads(text)
    if isinstance(data, dict):
        if "kinds" in data and "nodes" in data and "edges" in data:
            import uuid
            from lab._support.graph_structure import load as load_structure
            from lab._support.seed_graph import _bodies, islands, showcase
            structure = load_structure(text)
            found = islands(structure)
            picked = showcase(structure, found)
            bodies = _bodies(structure, found, picked)
            raw_rows = []
            for n, node in enumerate(structure.nodes):
                b = dict(bodies[n])
                b["id"] = str(uuid.UUID(int=n + 1))
                b["seq"] = n + 1
                b["kind"] = node.kind
                b["status"] = node.status
                raw_rows.append(b)
            ref = handles(raw_rows)
            edges = []
            for e in structure.edges:
                from_raw = str(uuid.UUID(int=e.from_index + 1))
                to_raw = str(uuid.UUID(int=e.to_index + 1))
                edges.append({
                    "from_id": ref.get(from_raw, from_raw),
                    "to_id": ref.get(to_raw, to_raw),
                    "edge_kind": e.kind,
                    "valence": float(e.sign) if e.sign is not None else 1.0,
                })
            per_kind = dict(collections.Counter(str(r.get("kind") or "?") for r in raw_rows))
            return Knowledge(
                records=records_of(raw_rows, legend, ref),
                edges=edges,
                source=str(path),
                at=_now(),
                per_kind=per_kind,
                truncated=(),
                legend=legend,
            )
        for key in ("rows", "inquiries", "records", "body", "data", "result", "nodes"):
            inner = data.get(key)
            if isinstance(inner, list) and inner:
                data = inner
                break
    if not isinstance(data, list):
        raise ValueError(f"{path}: found no rows")
    rows = [r for r in data if isinstance(r, dict)]
    per_kind = dict(collections.Counter(str(r.get("kind") or "?")
                                        for r in rows))
    return _assemble(rows, str(path), per_kind, (), legend)
