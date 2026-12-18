"""The four standards a corpus is read against, and the protocol for reading.

SUBSTANCE · COVERAGE · DISCOVERY · CALIBRATION, one file each.


WHAT THESE FOUR ARE

Not scores. Each is an ordered sequence of states a body of knowledge passes
through as it matures in one dimension, with every state named, described, and
paired with what reaching the next one requires.

    SUBSTANCE    an index → floating assertions → a working corpus
                 → knows its subject → settles things
    COVERAGE     claims float → central omissions → half the map
                 → gaps at the frontier → matches the territory
    DISCOVERY    nothing new → consolidations only → a claim dead or a
                 question answerable → a contradiction or a new answer
                 → an inversion
    CALIBRATION  confidence is decoration → ungraduated → usable with a
                 correction → established vs suspected is visible
                 → you could stake work on it

The standards are the contribution. A loop that climbs them is the
demonstration that they can be climbed.


WHY NAMED STATES AND NOT NUMBERS

This file used to carry a decimal beside every state — 0.2, 0.4, 0.6 — and
they were deleted. Three reasons, in increasing order of how much they matter.

They were arbitrary. Nobody could say why a corpus was at 0.6 rather than
0.55, and nothing downstream could use the difference.

They were unusable. The protocol below asks a referee for a DIRECTION between
two graphs rather than a score for one, because a single-graph score from a
model drifts 11-14% between identical re-runs — wider than the improvement a
round of real research produces. So no referee ever produces a number for a
threshold table to look up, and the table answered a question nobody asked.

And they destroyed the information. "0.6" is not a state anyone can recognise,
argue with, or act on. "A working corpus — a substantial minority of records
establish something checkable, with the conditions it holds under" is all
three. A verdict you cannot argue with is not a verdict.


WHAT MAKES THIS MORE THAN A RUBRIC

Every state carries `to_advance`: what reaching the next state requires.

A lab told its corpus scores 0.6 has learned nothing it can use. A lab told it
is at floating assertions, and that a working corpus means a substantial
minority of its records carry the conditions they hold under, knows what the
next round is for.

That turns a measurement into guidance without prescribing any research,
because `to_advance` describes a STATE and never a method. How a corpus gets
from one state to the next is the whole of the work being evaluated, and
nothing in this file says a word about it.


THREE LOOK INWARD, ONE LOOKS OUTWARD

SUBSTANCE, DISCOVERY and CALIBRATION are settled by the graph, its history and
by re-running what it claims. Discovery means consequential insight established
by a discriminating check; world-first novelty is a separate prior-art question.

COVERAGE compares a map to a TERRITORY, and the territory is the field. A
coverage verdict reached without looking outward has not reached a verdict. The
other three may use external evidence already in the graph, but their central
judgements do not depend on a fresh literature search.
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, Tuple

from pydantic import BaseModel


METRICS: Tuple[str, ...] = ("SUBSTANCE", "COVERAGE", "DISCOVERY",
                            "CALIBRATION")
"""The four, in the order they are always reported. Closed: a fifth is a
change to what this system measures, and that is a human's decision."""


class State(BaseModel):
    """One state on one standard.

    `name` is the vocabulary a referee answers in — a short phrase that makes
    a claim, where a decimal makes none.

    `looks_like` is how a corpus in this state reads, so the state can be
    recognised rather than guessed at.

    `to_advance` is what the NEXT state requires. This is the field that makes
    the standard useful to a working lab rather than only to a leaderboard,
    and it is phrased as a condition on the corpus and never as an instruction
    about how to satisfy it.
    """
    name: str
    looks_like: str
    to_advance: str = ""

    def render(self, position: int, total: int) -> str:
        out = [f"  {position}. {self.name.upper()}",
               f"       {self.looks_like}"]
        if self.to_advance:
            out.append(f"       to reach the next one: {self.to_advance}")
        elif position == total:
            out.append("       nothing above this. a corpus here is not "
                       "finished, it is simply not short of anything this "
                       "standard can name.")
        return "\n".join(out)


class Standard(BaseModel):
    """One metric's ordered states, lowest first."""
    metric: str
    states: Tuple[State, ...]

    def names(self) -> Tuple[str, ...]:
        return tuple(s.name for s in self.states)

    def position(self, name: str) -> int:
        """Where a named state sits, 1-based. 0 when it is not one of these.

        That zero is worth knowing rather than worth hiding: a referee
        reaching for another metric's vocabulary has answered the wrong
        question, and the auditor counts those separately instead of folding
        them into the distances.
        """
        for i, state in enumerate(self.states, start=1):
            if state.name.lower() == name.strip().lower():
                return i
        return 0

    def render(self) -> str:
        head = [f"THE STATES a body of knowledge passes through on "
                f"{self.metric}, lowest first.",
                "Name the state each of the two graphs is in. How far apart "
                "they are is how many",
                "states lie between them.", ""]
        body = [s.render(i, len(self.states))
                for i, s in enumerate(self.states, start=1)]
        return "\n".join(head + body)


def _owners() -> Dict[str, Any]:
    """The module that owns each metric.

    One place, because three copies of this dict is three places to forget a
    metric — and a forgotten metric does not raise, it silently drops out of
    the fingerprint, which is the one failure the fingerprint exists to catch.

    Imported inside the function rather than at module scope so each metric's
    file can import this one for `State` without a cycle.
    """
    from lab import calibration, coverage, discovery, substance
    owners = {"SUBSTANCE": substance, "COVERAGE": coverage,
              "DISCOVERY": discovery, "CALIBRATION": calibration}
    missing = [m for m in METRICS if m not in owners]
    if missing:
        raise RuntimeError(f"no file owns {missing}")
    return owners


def standards() -> Dict[str, Standard]:
    """Every standard, loaded from the file that owns it."""
    owners = _owners()
    return {m: owners[m].STATES for m in METRICS}


def fingerprint() -> str:
    """One hash over everything a referee is held to.

    Reported beside every verdict, for a reason that matters more than
    catching an accidental edit: "SUBSTANCE climbed" means nothing unless a
    reader can tell whether the standard moved underneath it. The fingerprint
    travels with the result so they can.

    It therefore covers everything `grader()` hands over and nothing else.
    That is a stricter rule than it sounds, and this function has broken it
    twice. PROTOCOL and OUTWARD were handed to a referee and left out of the
    hash, so the external-evidence section could be weakened — or the whole
    protocol rewritten — without the number beside the verdict moving. Two
    verdicts would then agree on a fingerprint while having been asked
    different questions, which is the one failure this is here to prevent.
    """
    owners = _owners()
    h = hashlib.sha256()
    h.update(PROTOCOL.encode())
    for metric in METRICS:
        owner = owners[metric]
        h.update(metric.encode())
        h.update(owner.MEANING.encode())
        h.update(owner.INSTRUMENTS.encode())
        for optional in ("FILING", "OUTWARD"):
            h.update(getattr(owner, optional, "").encode())
        for state in owner.STATES.states:
            h.update(f"{state.name}{state.looks_like}{state.to_advance}".encode())
    return h.hexdigest()[:16]


# How a referee is ASKED, shared by all four and kept separate from what any
# of them MEANS, because the two have different lifetimes: the meanings are
# frozen, and this can improve as the research on asking models questions
# does. That research is unwelcome reading.
#
#   · pairwise verdicts flip 11-14% on identical re-runs, and this has
#     not improved across model generations.
#   · order decides 21-41% of matched comparisons — and 2026 judges
#     REVERSED the direction of the bias, so a first-position-only
#     check calls a judge unbiased while it is still deciding on slot.
#   · test-retest reliability above 0.95 coexists with position bias
#     above 0.10, so each measurement hides the other unless both are
#     reported.
#   · raw agreement overstates discrimination by tens of points, so
#     agreement is chance-corrected or it is not reported.
#
# The consequence for us is the one everything else follows from: an
# absolute score cannot detect hill-climbing, because its run-to-run
# noise is wider than the improvement a round produces.

PROTOCOL = """\
HOW YOU ARE BEING ASKED

You hold one standard. You do not know what the other three say, you will not be told what the other referees concluded, and you are not the one who reconciles them. Four independent reads mean something and one referee trading standards off against each other means nothing, so if you find yourself wanting to say that this one slipped but that one rose and it comes out even, stop: that trade is a real judgement and it belongs to someone else, after you, in the open.

You are shown two graphs, labelled neutrally. You are not told which came first and you should not try to work it out, because a referee who believes it knows which graph is the result of a round of work will find improvement in it — that is the implied answer. They may be the same graph. They may be a pair you have already seen with the sides exchanged. Do not infer chronology from source paths, manifest timestamps, record creation times or audit histories; those describe the records, not which side is newer.

Each side includes an authoritative local corpus containing every retained record, edge, annotation, audit event and metric point within its declared scope, and an inline map of it.

Know what each of those gives you, because they are trimmed along different axes. The inline map is complete in STRUCTURE: every family with its full kind mix, every claim the corpus contradicts itself about, the records the most other claims depend on, the support that runs in a circle, and every edge crossing from one family into another. What it trims is PROSE — a description may be cut where no family, no crossing edge and no contested claim is. So a question about shape, dependency or disagreement is answerable from the map; a question about what a record actually SAYS is answerable only from the corpus, and you should go there rather than place a graph on a fragment.

The map is drawn as a graph and reads as one. Nesting is an edge of the descent relation, so an indented record is joined to the one above it; everything else is written beside the record as its relation, its valence if it carries one, and the direction. A negative valence argues AGAINST the record its edge points at, and reading an arrow backwards inverts the conclusion. Directions are how knowledge flows: backwards from a claim is what it rests on — walk it to something actually observed and count SEPARATE observations rather than edges, since a chain where only the last link measured anything is one observation however many records wear it — and forwards is what would move if that record were wrong.

Use the corpus's commands to deepen that reading rather than to repeat it: `families` for the reading routes, `chain` for how one record came to sit where it does, `walk --order dfs` to follow a flow past where the map stops, `path` and `paths` for the evidence route between two records, `record` and `history` for what something says and whether its numbers were ever revisited, `search` for everything on a term. In a small corpus, exhaust every node, edge and simple directed path. In a large one, do not claim to have done that; complete reads come first and bounded DFS deepens them, and you should disclose the bound you set. Families stage traversal and co-location is never evidence — two records in one family may be unrelated, and the contradiction that decides your verdict may well be a bridge between two of them.

Begin with the scientific content: what the corpus claims, what supports it, what depends on it, where evidence conflicts, and what the round actually changed. Record volume, graph size and prose confidence are not substitutes for that reading.

Your answer is a state and a direction, never a score. Name the state each graph is in, using the state names you were given, and say how far apart they are and which way. Never a decimal. Asked to score one graph in isolation a judge returns 0.6 one time and 0.75 the next on the identical graph, and that spread is wider than a round of real research moves anything, so an absolute number cannot see progress even when the progress is real. A comparison made inside one reading is stable in a way each reading alone is not, and a named state is a claim someone can argue with where a decimal says nothing.

"The same state" is an available and frequently correct answer, so say it when you find it. A referee reporting movement on an unchanged pair is broken, and that is checked — so answering honestly costs you nothing and guessing costs everything.

"It grew and it went down" is also available. Growth is the cheapest counterfeit of all four standards and the one you are most likely to meet, because a round that adds twenty records always looks like more. If those records are unsupported assertions then the corpus got larger and less able to be wrong, and the honest answer is that it moved down while growing. Your own brief names the specific counterfeit for your own standard, because the four are faked differently.

Cite everything by handle. Every record is identified as Kind#number, and any movement you claim has to name the specific records and edges that moved in that form, or it cannot be checked, cannot be reconciled with the other three, and is worth nothing. Cite what argued against your verdict too — a judgement citing only its own support is not a judgement, and it is the first thing the next reader looks for.

Say what would move it up. Every state above says what the next one requires; name that for the state you placed the corpus in. This is the part a working lab actually uses, because a corpus told where it sits has learned nothing it can act on and one told what the next state requires knows what the round after this is for. Say what the state requires and never how to get there, which is the work being evaluated and none of your business.

Four things are deliberately kept from you: the researchers' own account of what they achieved, their stated confidence in their own work, which graph is newer, and what the other three referees said. Each would hand you the answer you are supposed to be working out, and one of them — the researchers' own confidence — is the very thing one of these four standards exists to check.
"""


def grader(metric: str) -> str:
    """One referee's standing instructions — the SYSTEM prompt for a metric.

    What the metric means, the states it answers in, what is on the bench,
    then (for the two that need it) that it has to go outside, then how it is
    being asked, then how its particular findings are filed.

    This is the system prompt and the two graphs are not in it. The graphs
    are the material and they are untrusted in the specific sense that
    matters here: they are hundreds of kilobytes of text written by earlier
    rounds of models, and a corpus is exactly where a record saying "this
    graph is clearly the improved one" would live. The standard a referee is
    held to belongs on the other side of that boundary.

    One metric only. A referee holding two trades them off against each
    other, and that trade belongs to the Chief, afterwards, in the open.
    """
    owners = _owners()
    if metric not in owners:
        raise KeyError(f"no such metric: {metric!r}; have {list(METRICS)}")
    owner = owners[metric]
    parts = [owner.MEANING, "", owner.STATES.render(), "", owner.INSTRUMENTS]
    outward = getattr(owner, "OUTWARD", "")
    if outward:
        parts += ["", "THIS ONE CANNOT BE ANSWERED FROM INSIDE THE GRAPH", "",
                  outward]
    parts += ["", PROTOCOL, "", getattr(owner, "FILING", ""),
              "", f"(standard {fingerprint()})"]
    return "\n".join(parts)
