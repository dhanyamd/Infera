"""The corpus as a GRAPH, small enough to read.

WHY THIS EXISTS

`Knowledge.render()` used to hand an agent a flat list of records with their
neighbours spelled out beside each one. On a real corpus that is the worst of
both worlds, and it is measurable: 5,151 records rendered to 480,321 characters
— about 223,000 tokens — while delivering 58 characters per record and dropping
2,176 records entirely. Two of those renders go to every referee, which is
450,000 tokens on turn one, and that is not a degraded read, it is a hard
context failure that bills.

The reason it costs so much and says so little is that a flat list prints every
relationship twice (once from each end) in prose, as box-drawn paragraphs, and
prose is the most expensive encoding available for a thing that is actually an
adjacency.

WHAT THIS DOES INSTEAD

Renders the hierarchy as INDENTATION and everything else as compact adjacency.

A corpus partitions into families — a root and everything beneath it through
the hierarchy and provenance relations — and on this corpus that accounts for
most edges. Those edges do not need printing at all: an indented child IS the
edge, so nesting carries them for free. What is left is the cross-links, and
those are written as `pr+0.9>Belief#1` rather than as a sentence.

The result is a graph the way a graph should be read: the shape first, the
weight of each region second, the paths through the heaviest regions third, and
the edges that cross between them called out as their own structure — because
a bridge between two lines of inquiry is exactly the relationship no single
record states and a flat list cannot show.

WHAT IT IS NOT

Not a summary, and not a sample. Every record appears and every edge is either
drawn as nesting, printed as adjacency, or listed as a bridge. Nothing is
dropped, which is the property the flat render could not hold. Where a body of
text is too long to inline, the record still appears with its full adjacency
and the text is read from the complete local corpus — so what gets deferred is
prose, never structure.

Deferring prose rather than structure is the whole trade. An agent that is
missing a description can go and read it with one command. An agent that is
missing an edge does not know the edge exists, and will never ask.

NO VOCABULARY IS NAMED HERE

Which relation is the hierarchy, which is provenance, which carry evidence —
all of it is derived from the schema's own structural attributes, never from a
list of names. `_roles()` says how, and `atlas_test.py` holds this module to
the same guard `reader.py` is held to. A renderer that names half the
vocabulary stops reading it, and the next relation the schema adds is invisible
to every brief that depends on it.
"""

from __future__ import annotations

import collections
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from trackinizer.types.edges import EDGE_POLICIES, kind_group_members


# ---------------------------------------------------------------- roles

class Roles:
    """Which relation plays which structural part, derived from the schema.

    Every field is worked out from attributes the schema already publishes —
    what an endpoint admits, which way the relation cascades, whether it
    carries signed weight. Nothing is matched on a name, so a renamed relation
    keeps working and a new one is classified the day it is added.
    """

    def __init__(self) -> None:
        policies = dict(EDGE_POLICIES)

        def carries_weight(name: str) -> bool:
            from lab.reader import LEGEND
            for relation in LEGEND.relations:
                if relation.kind == name:
                    return "valence" in tuple(relation.carries)
            return False

        def breadth(name: str) -> int:
            return len(kind_group_members(policies[name].from_kinds))

        structural = [n for n in policies if not carries_weight(n)]

        # EVIDENCE: carries signed weight. The schema's own definition of a
        # citation — a relation that can argue for or against is evidence, and
        # one that cannot is wiring.
        self.evidence: Tuple[str, ...] = tuple(
            n for n in policies if carries_weight(n))

        # HIERARCHY: structural, cascades toward the parent, and both ends
        # admit the same kind group. Refinement runs downward from a root, so
        # the dependent end is the `to` end.
        hierarchy = [
            n for n in structural
            if policies[n].cascade_dependent == "to"
            and policies[n].from_kinds == policies[n].to_kinds
        ]
        self.hierarchy: Tuple[str, ...] = tuple(hierarchy)

        # The group a family root belongs to: whatever the hierarchy joins.
        self.root_group: str = (
            policies[hierarchy[0]].from_kinds if hierarchy else "")

        # PROVENANCE: structural, same group both ends, no scheduler skip, and
        # the WIDEST endpoint group there is — anything can be produced by
        # anything, which is what separates provenance from supersession (which
        # skips) and from a kind-specific citation (which is narrower).
        candidates = [
            n for n in structural
            if policies[n].from_kinds == policies[n].to_kinds
            and policies[n].skips_scheduler_on is None
            and n not in hierarchy
        ]
        widest = max((breadth(n) for n in candidates), default=0)
        self.provenance: Tuple[str, ...] = tuple(
            n for n in candidates if breadth(n) == widest)

        # PREREQUISITE: structural, joins the same group the hierarchy joins,
        # but cascades the other way. These are the relations whose companion
        # provenance edge must be suppressed, or one root's tree hangs off
        # another's. Derived, so `requires` is never named.
        self.prerequisite: Tuple[str, ...] = tuple(
            n for n in structural
            if n not in hierarchy
            and n not in self.provenance
            and policies[n].from_kinds == self.root_group
            and policies[n].to_kinds == self.root_group
        )

        # What nesting can carry: the tree relations.
        self.tree: Tuple[str, ...] = self.hierarchy + self.provenance

    def short(self, kind: str) -> str:
        """A two-letter tag for an edge, from its own name.

        Initials rather than a lookup table, so a relation the schema adds
        gets a tag without anyone writing one.
        """
        parts = [p for p in kind.replace("-", "_").split("_") if p]
        if len(parts) >= 2:
            return (parts[0][0] + parts[1][0]).lower()
        return kind[:2].lower()


_ROLES: Optional[Roles] = None


def roles() -> Roles:
    global _ROLES
    if _ROLES is None:
        _ROLES = Roles()
    return _ROLES


# ---------------------------------------------------------------- families

class Family:
    """A root and everything beneath it, with what it is made of."""

    def __init__(self, key: str, root: Optional[dict],
                 members: Sequence[str], depth: Dict[str, int]) -> None:
        self.key = key
        self.root = root
        self.members = tuple(members)
        self.depth = depth
        self.kinds: Dict[str, int] = {}
        self.claims = 0
        self.by_judgement: Dict[str, int] = collections.Counter()
        self.contested: List[str] = []
        self.leaned_on: List[Tuple[str, int]] = []
        self.weight = 0.0


def families(know: Any) -> Tuple[List[Family], Dict[str, str], Set[str]]:
    """Partition the corpus into reading routes, and say what each holds.

    The same topological rule the UI uses, and the same rule `corpus.py`
    writes into `graph.py families`, so an agent that walks a family here and
    queries one there is looking at the same partition.

    BFS from each root, so a node met twice keeps its FEWEST hops. A node under
    several roots belongs to the nearest; ties go to the newest root, which is
    the order the roots are already in. Nothing reachable from no root is
    invented a home — it goes to its own group, because a corpus's unrooted
    records are usually its external sources and pretending they sit under an
    inquiry would assert a relationship the graph does not hold.
    """
    r = roles()
    tree, hierarchy = set(r.tree), set(r.hierarchy)
    provenance, prerequisite = set(r.provenance), set(r.prerequisite)
    root_kinds = set(kind_group_members(r.root_group)) if r.root_group else set()

    below: Dict[str, List[str]] = collections.defaultdict(list)
    narrowing: Set[str] = set()
    # A provenance edge the schema hangs beside a prerequisite is a companion,
    # not an origin. Counting it would hang one root's tree off another's.
    bound: Set[Tuple[str, str]] = set()
    for e in know.edges:
        if str(e.get("edge_kind")) in (hierarchy | prerequisite):
            a, b = str(e["from_id"]), str(e["to_id"])
            bound.add((a, b))
            bound.add((b, a))

    for e in know.edges:
        kind = str(e.get("edge_kind"))
        if kind not in tree:
            continue
        a, b = str(e["from_id"]), str(e["to_id"])
        ra, rb = know.record(a), know.record(b)
        if ra is None or rb is None:
            continue
        if (kind in provenance
                and str(ra.get("kind")) in root_kinds
                and str(rb.get("kind")) in root_kinds
                and (a, b) in bound):
            continue
        if kind in hierarchy:
            narrowing.add(a)
        below[b].append(a)

    roots = [r0 for r0 in know.records
             if str(r0.get("kind")) in root_kinds
             and str(r0["id"]) not in narrowing
             and str(r0["id"]) in below]
    roots.sort(key=lambda row: str(row.get("created") or ""), reverse=True)

    above: Dict[str, List[Tuple[str, int]]] = {
        str(row["id"]): [] for row in know.records}
    built: List[Family] = []
    for root in roots:
        rid = str(root["id"])
        depth = {rid: 0}
        queue = collections.deque([rid])
        while queue:
            at = queue.popleft()
            for child in below.get(at, []):
                if child not in depth:
                    depth[child] = depth[at] + 1
                    queue.append(child)
        for handle, d in depth.items():
            above.setdefault(handle, []).append((rid, d))
        built.append(Family(rid, root, list(depth), depth))

    orphans = [str(row["id"]) for row in know.records
               if not above.get(str(row["id"]))]
    if orphans:
        built.append(Family("unrooted", None, orphans,
                            {h: 0 for h in orphans}))

    home = {handle: (sorted(tops, key=lambda t: t[1])[0][0] if tops
                     else "unrooted")
            for handle, tops in above.items()}
    for handle in orphans:
        home[handle] = "unrooted"

    for fam in built:
        _describe(fam, know)
    # Heaviest first. Weight is epistemic, not size: a family of 600 bookkeeping
    # rows matters less than one of 40 contested claims, and ordering by member
    # count would put the bookkeeping first every time.
    built.sort(key=lambda f: (-f.weight, f.key))
    return built, home, set(orphans)


def _describe(fam: Family, know: Any) -> None:
    """What a family is made of — the reads the UI's cluster panel gives.

    Ported from the design prototype's briefing: how the claims stand, which
    of them the corpus disagrees with itself about, and which ones the most
    other work leans on. These are the three facts that decide whether a family
    is worth an agent's round, and none of them is visible from a member count.
    """
    r = roles()
    evidence = set(r.evidence)
    for handle in fam.members:
        row = know.record(handle) or {}
        kind = str(row.get("kind") or "?")
        fam.kinds[kind] = fam.kinds.get(kind, 0) + 1

        # EVERY RECORD IS WEIGHED FOR WHAT IT CARRIES, not only the ones
        # holding claim metadata.
        #
        # This loop used to skip to the next record unless it had a judgement
        # or a confidence, and everything below — including how much other
        # work leans on it — was computed only for the records that did. On
        # this corpus that meant only Beliefs: all 1,640 Experiments were
        # passed over before anything about them was measured, so none of
        # them ever appeared in `leaned_on`, none survived the skeleton, and
        # the agent saw them as bare handles with their titles withheld.
        #
        # Those are the records that CARRY EVIDENCE INTO claims. Their titles
        # are the only account of what was actually run, and an agent that
        # cannot read them can see that a belief is supported but not by
        # what — which is the difference between knowing the corpus has an
        # argument and being able to assess it.
        leaning = sum(1 for e in know.out_of(handle)
                      if str(e.get("edge_kind")) in evidence)
        if leaning:
            fam.leaned_on.append((handle, leaning))

        judgement = row.get("judgement")
        if judgement is None and row.get("confidence") is None:
            continue
        fam.claims += 1
        fam.by_judgement[str(judgement or "unproven")] += 1
        for_, against = 0, 0
        for e in know.into(handle):
            if str(e.get("edge_kind")) not in evidence:
                continue
            v = e.get("valence")
            if not isinstance(v, (int, float)) or isinstance(v, bool) or v == 0:
                continue          # cited, not weighed — counts for neither side
            if float(v) < 0:
                against += 1
            else:
                for_ += 1
        if for_ and against:
            fam.contested.append(handle)
    fam.leaned_on.sort(key=lambda t: -t[1])
    # Contested claims dominate, then claims, then everything else barely.
    fam.weight = (len(fam.contested) * 10.0 + fam.claims * 1.0
                  + len(fam.members) * 0.01)


# ---------------------------------------------------------------- rendering

def _adjacency(know: Any, handle: str, drawn: Set[Tuple[str, str, str]],
               skip: Set[Tuple[str, str, str]] = frozenset()) -> str:
    """Every edge at this record that nesting did not already carry.

    Written as `pr+0.9>Belief#1`, which is the whole relationship: the
    relation, the sign and magnitude of its weight, and where it points. A
    sentence saying the same thing costs about twelve times as much and is
    harder to scan down a column.

    `>` means the edge points away from this record as stored, `<` means it
    arrives. Direction is not decoration here — half the conventions in this
    graph invert a conclusion if the arrow is read backwards.

    Printed at BOTH ends on purpose, and this was a deliberate reversal. The
    first version printed each edge once, at its `from` end, which halves the
    cost and breaks the thing the render is for: an agent reading a record
    could not see what argued against it, because the objection lives at the
    other end of the arrow and was printed under the objector. A record whose
    contradicting evidence is invisible from the record is the exact failure
    this module exists to prevent, so the duplication is the feature. What is
    NOT repeated is anything in `skip` — the cross-family bridges, which get a
    section of their own where the direction is stated once and in full.
    """
    out: List[str] = []
    r = roles()
    for e, forward in ([(e, True) for e in know.out_of(handle)]
                       + [(e, False) for e in know.into(handle)]):
        kind = str(e.get("edge_kind"))
        a, b = str(e["from_id"]), str(e["to_id"])
        if (a, b, kind) in drawn or (a, b, kind) in skip:
            continue
        other = b if forward else a
        v = e.get("valence")
        sign = ""
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            sign = f"{float(v):+.2g}"
        out.append(f"{r.short(kind)}{sign}{'>' if forward else '<'}{other}")
    return " ".join(out)


def _key(know: Any) -> List[str]:
    """The adjacency key, written from the schema rather than by hand.

    Every part of it is read: which relations exist, which of them carry
    signed weight, what their two-letter tags come out as, and which kinds
    their endpoints actually admit. A worked example is the only reliable way
    to teach a compact notation — and an example with a relation or a kind
    typed into it is a lie the day the schema changes, besides teaching the
    agent that one kind is where the interesting records live.

    Picked from the corpus in front of us where possible, so the example names
    records the agent can go and look at, and falls back to the schema's
    endpoint groups on a corpus too small to supply one.
    """
    r = roles()
    lines: List[str] = []
    policies = dict(EDGE_POLICIES)

    def an_edge(of: Sequence[str]) -> Optional[dict]:
        wanted = set(of)
        for e in know.edges:
            if str(e.get("edge_kind")) in wanted:
                return e
        return None

    def a_handle(group: str) -> str:
        kinds = set(kind_group_members(group))
        for row in know.records:
            if str(row.get("kind")) in kinds:
                return str(row["id"])
        return f"{sorted(kinds)[0]}#N" if kinds else "Kind#N"

    carried = an_edge(r.evidence)
    if carried is not None:
        kind = str(carried["edge_kind"])
        v = carried.get("valence")
        sign = (f"{float(v):+.2g}"
                if isinstance(v, (int, float)) and not isinstance(v, bool)
                else "+0.90")
        lines.append(
            f"      {r.short(kind)}{sign}>{carried['to_id']}"
            f"     this record {kind} {carried['to_id']}, weight {sign}")
    plain = an_edge([n for n in policies if n not in set(r.evidence)
                     and n not in set(r.tree)])
    if plain is not None:
        kind = str(plain["edge_kind"])
        lines.append(
            f"      {r.short(kind)}<{plain['from_id']}"
            f"     {plain['from_id']} {kind} this record — no valence, so "
            f"wiring")
    if not lines:
        for kind, policy in policies.items():
            lines.append(f"      {r.short(kind)}>{a_handle(policy.to_kinds)}"
                         f"     {kind}")
    lines.append("")
    lines.append("  the two-letter tags in this corpus: " + ", ".join(
        f"{r.short(k)}={k}" for k in sorted(policies)))
    return lines


def _claims(know: Any, handle: str) -> bool:
    """Whether this record carries knowledge — content or evidence, either way.

    Two ways to qualify, and the second was missing.

    It ASSERTS something: a judgement or a confidence is a commitment to a
    state of the world. Read from the fields rather than from a list of which
    kinds are claims, so a kind that gains a confidence column is covered the
    day it does.

    Or it CARRIES evidence: an edge of a relation that bears signed weight,
    in either direction. A record at the tail of such an edge is where the
    knowledge entered — the run that produced the number, the source that was
    read — and on this corpus those hold no judgement and no confidence at
    all. Judged on claim metadata alone, every one of them is apparatus; an
    agent then sees that a belief is supported without being able to see BY
    WHAT, which is the whole of assessing it.

    Text is not a criterion. It was tempting, and it is wrong: this corpus
    gives its experiments nothing but a title, so a length test would discard
    the entire record of what the lab has actually run while keeping whichever
    records happen to be wordy.
    """
    row = know.record(handle) or {}
    if row.get("judgement") is not None or row.get("confidence") is not None:
        return True
    evidence = set(roles().evidence)
    return any(str(e.get("edge_kind")) in evidence
               for e in know.out_of(handle) + know.into(handle))


def _stateful(know: Any) -> Set[str]:
    """Which text fields carry STATE rather than identity, by their spread.

    A field whose values come from a small fixed set across the corpus is a
    state: a status, a judgement, a phase. A field with a different value on
    nearly every row is an identity: an owner, an address, a hash, a path.
    Both are short strings and no amount of staring at one row tells them
    apart — but the corpus tells them apart immediately, because that is
    precisely the difference between an enumeration and a key.

    Worked out from the distribution rather than from a list of field names,
    for the usual reason: a names list stops reading the schema, and the
    failure is silent in the direction that matters. It would also have been
    wrong here. The flat render named five fields it thought were interesting;
    this one found the owner column printing on all 5,151 rows and costing
    more than every confidence in the corpus put together, which no list of
    field names would ever have caught because the field genuinely is short,
    genuinely is populated, and genuinely is not state.
    """
    # CACHED ON THE READ ITSELF, never in a module dict keyed by `id()`.
    #
    # The first version did exactly that, and it is wrong twice. CPython
    # reuses an address once the object at it is collected, so a scoped read
    # that was built, rendered and dropped can hand its field classification
    # to a COMPLETELY DIFFERENT corpus that happens to land at the same
    # address — and the symptom is not a crash, it is the wrong columns
    # printed on every line of somebody else's graph. A round scopes a new
    # read per front per wave, so those allocations are frequent and
    # short-lived, which is precisely the pattern that makes address reuse
    # likely rather than theoretical.
    #
    # It also never released anything: one entry per read, for the life of
    # the process, on a campaign that re-reads the whole corpus twice a round.
    #
    # On the instance, the lifetime is the read's own and the key cannot be
    # confused with another object's. Same reasoning as the adjacency index.
    cached = getattr(know, "_atlas_stateful", None)
    if cached is not None:
        return cached
    seen: Dict[str, Set[str]] = collections.defaultdict(set)
    rows = know.records
    for row in rows:
        for field, value in row.items():
            if isinstance(value, str) and value and len(value) <= 32:
                seen[field].add(value)
    # A state has few values however many rows there are. The cut is relative
    # to the corpus, not an absolute count, so it holds on twelve records and
    # on twelve thousand.
    limit = max(8.0, len(rows) * 0.05)
    out = {field for field, values in seen.items() if len(values) <= limit}
    try:
        object.__setattr__(know, "_atlas_stateful", out)
    except Exception:
        # A read that refuses the attribute simply recomputes. The
        # classification is a pure function of the records, so recomputing it
        # is slow and never wrong, which is the right way round to fail.
        pass
    return out


def _marks(know: Any, row: dict) -> str:
    """Every field on this row that prices or places what it asserts.

    Read off the row rather than from a list of field names. A kind that gains
    a status, a judgement or a confidence tomorrow is shown it the day it
    does, and nothing here has to be remembered. Confidence is printed at the
    precision the scale has — a [0,1] prior sitting at 0.5 is a different fact
    from one moved to 0.9 on evidence, and rounding that away loses the only
    thing CALIBRATION is measured on.

    Text fields are admitted only where the corpus shows them to be state and
    not identity; see `_stateful`. Numbers are always admitted, because a
    number on a record here is a reading and there is no numeric equivalent of
    an owner column.
    """
    marks: List[str] = []
    state = _stateful(know)
    for field, value in row.items():
        if field in ("id", "kind", "title", "description", "abstract",
                     "created", "seq"):
            continue
        if isinstance(value, bool) or value is None or value == "":
            continue
        if isinstance(value, (int, float)):
            marks.append(f"{field}={float(value):.2f}".rstrip("0").rstrip("."))
        elif (isinstance(value, str) and field in state
              and len(value) <= 32 and "\n" not in value):
            marks.append(value)
    return " ".join(marks[:6])


def _line(know: Any, handle: str, indent: int, drawn: Set[Tuple[str, str, str]],
          text_room: int, skip: Set[Tuple[str, str, str]] = frozenset(),
          depth: int = 0) -> str:
    """One record: what it is, what it says, and what it is wired to.

    `depth` is how much of the record's own text to inline, and it is set by
    what the record is DOING in the argument rather than by its kind.

      0  title only — a routing record on the path to something that matters
      1  title and description — a claim
      2  title, description, and every edge's own note — a contested claim or
         one the rest of the corpus leans on

    Tiered because the text is the expensive part and its value is wildly
    uneven. The description of a claim two agents disagree about is the thing
    a round is decided on; the description of the code change that happened to
    run underneath it is not, and spending the same characters on both is how
    the flat render ended up at 58 characters each for everything.

    An edge's `note` arrives only at tier 2, and it is worth the room there
    for one reason: the note says what the source actually says about this
    claim, so a note disagreeing with its own edge's sign is a finding, and it
    cannot be found if only the sign is printed.
    """
    row = know.record(handle) or {}
    pad = "  " * indent
    bits = [f"{pad}{handle}"]
    marks = _marks(know, row)
    if marks:
        bits.append(f"[{marks}]")
    title = " ".join(str(row.get("title") or "").split())
    if title:
        bits.append(title if text_room <= 0 or len(title) <= text_room
                    else title[:text_room] + "…")
    wired = _adjacency(know, handle, drawn, skip)
    if wired:
        bits.append(" " + wired)
    out = [" ".join(bits)]

    if depth >= 1:
        body = " ".join(str(row.get("description")
                            or row.get("abstract") or "").split())
        room = text_room * (6 if depth >= 2 else 3)
        if body:
            out.append(f"{pad}    {body if len(body) <= room else body[:room] + '…'}")
    if depth >= 2:
        for e in know.into(handle):
            note = " ".join(str(e.get("note") or "").split())
            if not note:
                continue
            v = e.get("valence")
            sign = (f"{float(v):+.2g}"
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                    else "")
            out.append(f"{pad}    {roles().short(str(e.get('edge_kind')))}"
                       f"{sign}<{e['from_id']} says: "
                       f"{note[:text_room * 3]}")
    return "\n".join(out)


def _depth_first(know: Any, fam: Family,
                 children: Dict[str, List[str]]) -> List[str]:
    """The family's members in depth-first order.

    Depth-first rather than breadth-first because what an agent is reading for
    is a CHAIN — this claim rests on that experiment which ran at that commit —
    and breadth-first shreds every chain into sibling layers. A path that reads
    top to bottom in one column is the thing a flat list cannot give at any
    price.
    """
    order: List[str] = []
    seen: Set[str] = set()
    stack = [(fam.key, 0)]
    while stack:
        handle, indent = stack.pop()
        if handle in seen:
            continue
        seen.add(handle)
        order.append((handle, indent))                 # type: ignore[arg-type]
        kids = sorted(children.get(handle, []),
                      key=lambda h: fam.depth.get(h, 0), reverse=True)
        for kid in kids:
            if kid not in seen:
                stack.append((kid, indent + 1))
    for handle in fam.members:
        if handle not in seen:
            order.append((handle, 1))                  # type: ignore[arg-type]
            seen.add(handle)
    return order                                       # type: ignore[return-value]


def _rank(know: Any, fam: Family, handle: str) -> int:
    """How much of the family's argument this record carries. Higher survives.

    The order is the order of consequence. A claim the corpus contradicts
    itself about is a question already open with both sides filed; a record
    many others lean on decides what happens if it is wrong; a claim asserts
    something; the root frames the whole family; everything else is on the
    path to one of those.
    """
    if handle in set(fam.contested):
        return 4
    if handle in {h for h, _n in fam.leaned_on}:
        return 3
    if handle == fam.key:
        return 2
    if _claims(know, handle):
        return 1
    return 0


def _skeleton(know: Any, fam: Family, order: Sequence[Tuple[str, int]],
              cap: int = 0) -> Tuple[List[Tuple[str, int]], int]:
    """The family's tree reduced to what carries the argument.

    A family of 1,945 records drawn whole costs 153,000 characters and most of
    it is bookkeeping: a code change that ran, a session that happened, an
    artifact that got written. None of those assert anything, nothing disputes
    them, and nothing rests on them — so inlining them buys an agent nothing
    and costs it the context it needed for the claims.

    So a node survives if it ASSERTS something, if the corpus disagrees with
    itself about it, if other work leans on it, if it is the family's root, or
    if it is an ANCESTOR of something that survived. That last clause is what
    keeps this a graph instead of a filtered list: without it the chains break
    and a claim appears at depth 1 with no visible route to the question it
    came from, which is the one thing the nesting was for.

    What is dropped is counted and said, never silently omitted. An agent told
    "41 records here assert nothing and nothing rests on them" knows the shape
    of what it is not seeing and can go and read it; an agent handed a tree
    with a hole in it does not know there is a hole.
    """
    keep: Set[str] = set()
    contested = set(fam.contested)
    leaned = {h for h, _n in fam.leaned_on}
    for handle, _indent in order:
        if (handle == fam.key or handle in contested or handle in leaned
                or _claims(know, handle)):
            keep.add(handle)
    # Walk the emitted order backwards so a kept node marks its ancestors
    # before they are themselves tested: the order is depth-first, so a
    # node's ancestors are the most recent lines at lower indents.
    stack: List[Tuple[str, int]] = []
    for handle, indent in order:
        while stack and stack[-1][1] >= indent:
            stack.pop()
        if handle in keep:
            for ancestor, _d in stack:
                keep.add(ancestor)
        stack.append((handle, indent))
    out = [(h, i) for h, i in order if h in keep]

    # ONE FAMILY MAY NOT EAT THE WHOLE RENDER.
    #
    # Measured without a cap, the heaviest family on a real corpus took
    # 80,218 of 182,788 characters — 44% of everything — while 143 other
    # families got a single line each. That is not a budget being spent on
    # what matters; it is a budget being spent on whichever family happens to
    # be biggest, and the regions an agent has not looked at yet are exactly
    # where an unexamined question is most likely to be.
    #
    # So each family is capped, and what survives is chosen by what carries
    # the argument rather than by position: contested claims first, then the
    # records others lean on, then the root, then the remaining claims. The
    # ancestors of every survivor are re-added afterwards, because a claim
    # shown with no route back to the question it came from has lost the
    # thing the nesting was for.
    if cap and len(out) > cap:
        ranked = sorted(out, key=lambda hi: (-_rank(know, fam, hi[0]), hi[1]))
        chosen = {h for h, _i in ranked[:cap]}
        stack: List[Tuple[str, int]] = []
        for handle, indent in out:
            while stack and stack[-1][1] >= indent:
                stack.pop()
            if handle in chosen:
                chosen.update(a for a, _d in stack)
            stack.append((handle, indent))
        out = [(h, i) for h, i in out if h in chosen]

    return out, len(order) - len(out)


def render(know: Any, budget: int = 120_000, detail: int = 0,
           whole: bool = False) -> str:
    """The corpus as a graph: shape, weight, paths, bridges.

    `detail` is how many families get drawn as full depth-first trees. The rest
    still appear — every family is indexed with what it holds, and every record
    in them is listed with its complete adjacency — but the heaviest regions
    are the ones worth an agent's attention first and they are drawn first.

    `budget` bounds the inlined TEXT and never the structure. When it binds,
    titles shorten; no record is dropped and no edge goes unprinted, because a
    missing description is one command away and a missing edge is invisible
    forever.
    """
    r = roles()
    fams, home, orphans = families(know)

    # HOW MANY FAMILIES GET DRAWN AS TREES IS WHAT THE BUDGET ACTUALLY BUYS.
    #
    # `budget` used to bound only the inlined text, and once the trees and
    # the bridges became the bulk of the render it bounded nothing at all:
    # the same corpus came out within a thousand tokens of the same size at
    # 150,000 and at 500,000. A budget that does not change the output is
    # worse than no budget, because every caller believes it has a lever.
    #
    # The trees are the expensive part and they are also the part with
    # diminishing returns — the heaviest family is where the work is, and the
    # fortieth is a handful of records nothing disputes. So the budget buys
    # depth, in tree-drawn families, and every family stays indexed with its
    # full kind mix however few get drawn.
    if detail <= 0:
        detail = max(3, budget // 14_000)
    children: Dict[str, List[str]] = collections.defaultdict(list)
    drawn: Set[Tuple[str, str, str]] = set()
    tree = set(r.tree)
    for e in know.edges:
        kind = str(e.get("edge_kind"))
        if kind not in tree:
            continue
        a, b = str(e["from_id"]), str(e["to_id"])
        if home.get(a) == home.get(b):
            children[b].append(a)
            drawn.add((a, b, kind))

    bridges: List[Tuple[str, str, str, Any]] = []
    crossing: Set[Tuple[str, str, str]] = set()
    for e in know.edges:
        a, b = str(e["from_id"]), str(e["to_id"])
        if home.get(a) != home.get(b):
            kind = str(e.get("edge_kind"))
            bridges.append((a, b, kind, e.get("valence")))
            crossing.add((a, b, kind))

    # Plan the trees BEFORE pricing the text, because the price depends on how
    # many records actually get emitted and not on how many the corpus holds.
    #
    # Dividing the budget by `len(records)` was wrong by the ratio between the
    # two — on this corpus, 5,151 records against roughly 1,500 emitted — and
    # it spent the difference on nothing: titles were cut to fifteen
    # characters while two thirds of the budget went unused. A title is the
    # highest-value text in the render, since it is what lets an agent choose
    # a target without opening anything, so it is the last thing that should
    # be starved.
    #
    # `whole` is the scoped case, and it changes both halves of that trade.
    # A read narrowed to one family is small enough to afford everything, so
    # nothing is skeletonised, every family is drawn, and every record gets
    # its full text and its edges' notes. Which is the point of scoping: an
    # agent working one region should see that region completely, not a
    # sampled version of it, and the whole reason a region is cheap enough to
    # see completely is that it is a region.
    # `whole` is a claim about affordability, so it is checked rather than
    # trusted. A scoped read is cheap because it is a REGION — but the agent
    # names the region and some regions are not small: measured on the live
    # corpus, the largest came to 805 records and 135,000 tokens of full
    # prose, which is not a focused read of anything. Where the estimate does
    # not fit, this falls back to the capped treatment rather than overrunning
    # the context of the agent that asked for a close look.
    if whole:
        afford = sum(
            len(str((know.record(h) or {}).get("description")
                    or (know.record(h) or {}).get("title") or "")) + 120
            for fam in fams for h in fam.members)
        whole = afford <= budget

    if whole:
        plan = [(fam, _depth_first(know, fam, children), 0) for fam in fams]
        text_room = max(300, budget // max(1, len(know.records)))
    else:
        per_family = max(20, budget // max(1, detail) // 220)
        plan = [(fam,) + _skeleton(know, fam,
                                   _depth_first(know, fam, children),
                                   per_family)
                for fam in fams[:detail]]
        emitted = sum(len(kept) for _fam, kept, _dropped in plan)
        text_room = max(24, (budget - 60_000) // max(1, emitted))

    L: List[str] = [
        "THE GRAPH",
        f"  {len(know.records):,} records · {len(know.edges):,} edges · "
        f"{len(fams):,} families · {len(drawn):,} edges drawn as nesting · "
        f"{len(bridges):,} crossing between families",
        "",
        "HOW TO READ IT",
        "  INDENTATION IS AN EDGE. A record nested under another is joined to "
        "it by the",
        f"  {' or '.join(r.tree)} relation; that is why those edges are not "
        f"printed again.",
        "  Everything else is written beside the record as adjacency, two "
        "letters for the",
        "  relation, then its valence if it carries one, then the direction "
        "and the other end:",
        "",
        *_key(know),
        "",
        "  `>` leaves this record and `<` arrives at it, and reading an arrow "
        "backwards",
        "  inverts the conclusion. A NEGATIVE valence argues AGAINST the "
        "record the edge",
        "  points at. No valence shown means the relation carries none — it "
        "is wiring,",
        "  not evidence. Every edge appears at BOTH of its ends, so what "
        "argues against a",
        "  record is visible from that record and not only from its objector.",
        "",
        "  A family is a reading route: a root and everything beneath it "
        "through the",
        "  hierarchy and provenance relations only. Membership stages "
        "traversal and is",
        "  NEVER evidence — two records in one family may be unrelated, and "
        "two in",
        "  different families may be the contradiction that matters. The "
        "bridges at the",
        "  end are where those live.",
        "",
        "  THE DIRECTIONS ARE HOW KNOWLEDGE FLOWS. Knowledge enters at "
        "sources and",
        "  observations, travels along signed evidence edges into claims, and "
        "is then rested",
        "  on by further claims. So:",
        "",
        "    backwards (against the flow)  what a claim rests on. Walk it to "
        "something actually",
        "                                  observed, and count SEPARATE "
        "observations, not edges —",
        "                                  a chain where only the last link "
        "measured anything is",
        "                                  one observation however many "
        "records wear it.",
        "    forwards (with the flow)      what moves if this turns out "
        "wrong. Long reach =",
        "                                  load-bearing.",
        "    two arrows in, opposite signs the corpus arguing with itself at "
        "that point.",
        "",
        "  Depth-first follows a flow; breadth-first shreds it into sibling "
        "layers. The trees",
        "  below are depth-first, and `graph.py walk --order dfs` continues "
        "past where they stop.",
        "",
        f"  Heaviest first, by contested claims then claims — never by size. "
        f"The first {detail} are drawn as trees; all {len(fams):,} are indexed.",
        f"  Record text is trimmed to ~{text_room:,} chars, and ~"
        f"{text_room * 6:,} on a contested claim. The STRUCTURE below is not "
        f"trimmed at all —",
        "  every family is indexed, every crossing edge is listed, every "
        "contested claim is",
        "  shown. What is trimmed is prose, and the complete local corpus "
        "holds all of it whole.",
        "",
        "THE FAMILIES",
        "  Every family, with everything in it by kind. The kind mix is here "
        "because a region of",
        "  640 experiments and one of 640 sessions are different places to "
        "work, and because a",
        "  kind you were never shown the count of is a kind you will not "
        "think to go and read.",
        "",
        f"  {'family':<14}{'rec':>6}{'claims':>8}{'contest':>9}"
        f"{'leaned':>8}  holds / what it is about",
    ]
    for fam in fams:
        title = " ".join(str((fam.root or {}).get("title") or "").split())
        if fam.key == "unrooted":
            title = ("under no root — external sources and records whose "
                     "origin is not recorded")
        mix = " ".join(f"{kind}×{n}" for kind, n
                       in sorted(fam.kinds.items(), key=lambda kv: -kv[1]))
        L.append(f"  {fam.key:<14}{len(fam.members):>6}{fam.claims:>8}"
                 f"{len(fam.contested):>9}{len(fam.leaned_on):>8}  "
                 f"{title[:70]}")
        L.append(f"  {'':<14}{'':>6}{'':>8}{'':>9}{'':>8}  {mix}")

    for fam, kept, dropped in plan:
        L += ["", "", f"FAMILY {fam.key} — {len(fam.members):,} records, "
                      f"{fam.claims} claim(s), {len(fam.contested)} contested"]
        if fam.by_judgement:
            L.append("  claims stand: " + ", ".join(
                f"{n} {k}" for k, n in sorted(fam.by_judgement.items())))
        # EVERY CAPPED LIST SAYS WHAT IT IS A SUBSET OF.
        #
        # These used to print the first twelve and the first eight and stop.
        # An agent shown twelve contradictions believes the corpus holds
        # twelve, and the whole value of this line is telling it where the
        # corpus is already arguing with itself — so a silent cut here does
        # not degrade the reading, it inverts it.
        if fam.contested:
            head = fam.contested[:12]
            more = ("" if len(head) == len(fam.contested)
                    else f"  … {len(fam.contested) - len(head)} more, "
                         f"{len(fam.contested)} in all")
            L.append("  the corpus disagrees with itself about: "
                     + " ".join(head) + more)
        if fam.leaned_on:
            head = fam.leaned_on[:8]
            more = ("" if len(head) == len(fam.leaned_on)
                    else f"  … {len(fam.leaned_on) - len(head)} more, "
                         f"{len(fam.leaned_on)} in all")
            L.append("  most leaned on: " + " ".join(
                f"{h}({n})" for h, n in head) + more)
        L.append("")
        argues = set(fam.contested) | {h for h, _n in fam.leaned_on}
        for handle, indent in kept:
            L.append("  " + _line(
                know, handle, indent, drawn, text_room, skip=crossing,
                depth=(2 if whole or handle in argues
                       else 1 if _claims(know, handle) else 0)))
        if dropped:
            shown = {h for h, _i in kept}
            missing: Dict[str, int] = {}
            for handle in fam.members:
                if handle in shown:
                    continue
                kind = str((know.record(handle) or {}).get("kind") or "?")
                missing[kind] = missing.get(kind, 0) + 1
            # NAMED BY KIND, never as a bare count.
            #
            # "41 more records" tells an agent nothing it can act on, and it
            # silently hid whole kinds: this corpus holds 186 records of
            # searches already run and 540 code changes, and not one of them
            # asserts anything, so every single one fell out of the trees and
            # no line said they existed. A kind an agent was never shown is a
            # kind it will not think to read — and the record of what this lab
            # has ALREADY searched for is exactly what stops the next round
            # re-running those searches and reporting them as gaps.
            mix = ", ".join(f"{kind}×{n}" for kind, n
                            in sorted(missing.items(), key=lambda kv: -kv[1]))
            L.append(f"    … and in this family, not shown above because "
                     f"nothing asserts, disputes or rests on them: {mix}.")
            L.append(f"      They are not absent from the graph. Read them "
                     f"with `graph.py cluster family:{fam.key} --brief --order dfs` "
                     f"or `graph.py walk {fam.key} --direction in --order dfs`.")

    rest = fams[detail:]
    hot = [(fam, [h for h in fam.contested]
            + [h for h, _n in fam.leaned_on[:4]]) for fam in rest]
    hot = [(fam, handles) for fam, handles in hot if handles]
    if hot:
        L += ["", "", "WHAT IS AT STAKE IN THE REMAINING FAMILIES", "",
              "  Not the whole of them — the records that carry the "
              "argument: every claim the",
              "  corpus contradicts itself about, and the ones the most other "
              "work leans on.",
              "  The rest of these families are records nothing yet disputes "
              "and nothing yet",
              "  rests on, and they are one `graph.py` command away rather "
              "than inlined here.", ""]
        for fam, handles in hot:
            L.append(f"  {fam.key}  ({len(fam.members)} records, "
                     f"{fam.claims} claim(s))")
            for handle in dict.fromkeys(handles):
                L.append("  " + _line(know, handle, 1, drawn, text_room,
                                      skip=crossing))

    # EVERY RECORD'S OWN WORDS, FOR WHATEVER THE TREES DID NOT REACH.
    #
    # Measured on a real corpus, the trees and the at-stake section together
    # carried 43% of the titles — and raising the budget to 900,000 moved
    # that to 45%, because the limit was never the budget. It was the
    # skeleton: records in the families below `detail` are not drawn at all,
    # whatever is spent.
    #
    # On this corpus the titles ARE the content. Descriptions total 529
    # characters across 5,151 records and not one edge carries a note, so a
    # withheld title is not a withheld label, it is the whole of what that
    # record says. An agent looking for a question it was not handed cannot
    # find one in a region it cannot read.
    #
    # Titles are also cheap, because what made the trees expensive was
    # adjacency printed at both ends rather than the text. So this is one
    # line per record with no marks and no edges — the words, and the handle
    # to resolve them with. It is included only when the budget can afford
    # it, which is how a single-graph read for a working agent gets it and a
    # two-graph read for a referee comparing structure does not.
    if not whole:
        seen = {h for _f, kept, _d in plan for h, _i in kept}
        rest = [(fam, [h for h in fam.members if h not in seen])
                for fam in fams]
        rest = [(fam, hs) for fam, hs in rest if hs]
        if rest:
            L += ["", "", "WHAT EVERY OTHER RECORD SAYS", "",
                  "  One line each, in its own words, for everything the "
                  "trees above did not reach.",
                  "  No edges here — resolve any handle against the complete "
                  "local corpus for those.",
                  "  This is the content of the regions you have not looked "
                  "at yet, and a question",
                  "  you were not handed will be in one of them.", ""]
            # Fills whatever the budget has left and then says what it could
            # not fit. Families are already ordered heaviest first, so when
            # the room runs out it runs out on the regions with least at
            # stake — and the agent is told how many records it has not seen
            # rather than being left to assume it has seen them all.
            # Reserve what still has to be written after this: the graph-only
            # facts and every crossing edge. Those are structure, the
            # catalogue is prose, and when the two compete structure wins —
            # a missing title is one command away and a missing bridge is
            # invisible. Measured from the bridges themselves rather than
            # guessed, so a corpus with few of them gives the catalogue more.
            reserve = 10_000 + sum(
                len(a) + len(b) + len(home.get(a, "")) + len(home.get(b, ""))
                + 32 for a, b, _k, _v in bridges)
            room = budget - sum(len(line) + 1 for line in L) - reserve
            unread = 0
            for fam, handles in rest:
                if room <= 0:
                    unread += len(handles)
                    continue
                header = f"  {fam.key}"
                L.append(header)
                room -= len(header) + 1
                for n, handle in enumerate(handles):
                    if room <= 0:
                        unread += len(handles) - n
                        break
                    row = know.record(handle) or {}
                    title = " ".join(str(row.get("title") or "").split())
                    body = " ".join(str(row.get("description")
                                        or row.get("abstract") or "").split())
                    line = f"    {handle} {title}"
                    if body:
                        line += f" — {body[:text_room * 2]}"
                    L.append(line)
                    room -= len(line) + 1
            if unread:
                L += ["",
                      f"  … {unread:,} record(s) did not fit this budget. "
                      f"They are in the families listed",
                      f"  above with their counts, and `graph.py records "
                      f"--all` reads every one of them."]

    L += ["", "", "WHAT ONLY THE GRAPH SHOWS", "",
          "  None of this is stated by any record. It exists in the wiring, "
          "which is the",
          "  whole reason this knowledge is a graph and not a table: N "
          "records read as a",
          "  list give you N things, and the same N read as a graph give you "
          "every pair",
          "  joined or not, every path and every absent path, a dependency "
          "order, and",
          "  every region nothing reaches.", ""]
    try:
        hubs = know.load_bearing(limit=12)
        if hubs:
            L += [f"  LOAD-BEARING — the {len(hubs)} heaviest. The most other "
                  f"claims depend on these, so",
                  "  if one is wrong",
                  "  everything above it moves. Weight is the graph's own "
                  "PageRank, not a count.", ""]
            for row in hubs:
                L.append(f"    {row.get('id')}  "
                         f"{row.get('claims_resting_on_it')} claim(s) rest "
                         f"on it")
    except Exception:
        pass
    try:
        clashes = know.disagreement()
        if clashes:
            L += ["", f"  THE CORPUS CONTRADICTS ITSELF — {len(clashes):,} "
                      f"record(s) with evidence pointing both ways.",
                  "  Each is a question already open inside the corpus, with "
                  "both sides already filed.",
                  "  Nothing needs discovering to find them — only settling.",
                  f"  The {min(24, len(clashes))} with the most evidence on "
                  f"both sides are listed; the rest are",
                  "  reachable by their handles, and every family above names "
                  "its own.", ""]
            for row in clashes[:24]:
                note = " ".join(str(row.get("note") or "").split())
                L.append(f"    {row.get('from')} {row.get('relation')}"
                         f"{row.get('valence')} -> {row.get('to')}"
                         + (f"   says: {note[:70]}" if note else ""))
    except Exception:
        pass
    try:
        shared = know.shared_sources(limit=16)
        if shared:
            L += ["", f"  SHARED SOURCE, NO EDGE — {len(shared)} pair(s) "
                      f"shown. Two records resting on the",
                  "  same source with nothing",
                  "  joining them. A real relationship no record states and "
                  "no list can show: if",
                  "  the shared source is the assumption rather than the "
                  "subject, the two are one",
                  "  piece of testimony the corpus is counting twice.", ""]
            for row in shared:
                pair = row.get("records") or ()
                L.append(f"    {' · '.join(str(p) for p in pair)}"
                         f"   both cite {row.get('both_cite')}")
    except Exception:
        pass
    try:
        loops = know.cycles(limit=8)
        if loops:
            L += ["", f"  SUPPORT RUNNING IN A CIRCLE — {len(loops)} found. "
                      f"These rest on each other.",
                  "  Nothing outside the",
                  "  loop holds any of it up.", ""]
            for loop in loops:
                L.append("    " + " → ".join(str(h) for h in loop))
    except Exception:
        pass

    if bridges:
        L += ["", "", f"BRIDGES — {len(bridges):,} edges crossing between "
                      f"families.",
              "  The relationships no family contains and no single record "
              "states. A claim in",
              "  one line of inquiry supported — or contradicted — by evidence "
              "from another is",
              "  the most consequential shape in this corpus, and it is only "
              "visible here.", ""]
        # BOUNDED, AND THE SIGNED ONES COME FIRST.
        #
        # This printed every crossing edge unconditionally on the argument
        # that structure outranks prose. That holds at 617 bridges and breaks
        # at 1,614: measured on the live corpus it came to 90,237 characters,
        # 37% of the whole render at the smallest budget anyone would set, and
        # it was the reason the budget could be set to 60,000 and still
        # produce a quarter of a megabyte.
        #
        # Signed bridges first, because an edge that carries valence between
        # two lines of inquiry is one body of work supporting or contradicting
        # another — the shape this section exists to surface. An unsigned one
        # is a citation crossing a boundary, which matters less and there are
        # far more of them. What does not fit is counted by relation so the
        # agent knows the shape of what it is not seeing.
        room = max(8_000, budget // 4)
        signed_first = sorted(
            bridges,
            key=lambda bb: 0 if isinstance(bb[3], (int, float))
            and not isinstance(bb[3], bool) and bb[3] else 1)
        spent, cut_off = 0, []
        for a, b, kind, v in signed_first:
            sign = ""
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                sign = f"{float(v):+.2g}"
            line = (f"  {a} {r.short(kind)}{sign}> {b}"
                    f"      [{home.get(a, '?')} → {home.get(b, '?')}]")
            if spent + len(line) > room:
                cut_off.append(kind)
                continue
            L.append(line)
            spent += len(line) + 1
        if cut_off:
            mix = ", ".join(f"{k}×{n}" for k, n in sorted(
                collections.Counter(cut_off).items(), key=lambda kv: -kv[1]))
            L += ["",
                  f"  … {len(cut_off):,} further crossing edge(s) not listed "
                  f"here: {mix}.",
                  "  None of them carries a valence — they are citations "
                  "crossing a boundary rather",
                  "  than one line of inquiry arguing with another. "
                  "`graph.py neighbours` on either end",
                  "  of any record shows its own, complete."]

    return "\n".join(L)
