"""Runs the four referees over a pair of graphs, and the free checks first.

The last step, and outside the loop. Four referees each hold one standard, read
the same two graphs, and never see each other's verdicts. Four independent
reads mean something; one referee trading standards off against each other means
nothing, and that trade belongs to whoever reconciles them, afterwards, in the
open.

WHAT CODE DOES HERE, AND WHAT IT MUST NOT

Code establishes FACTS and performs ARITHMETIC. It makes no judgement.

A fact is something with an answer rather than an opinion: does `Belief#61`
exist in this graph, is this quoted sentence actually a substring of the record
it is attributed to, is there an edge between these two rows. `facts()` answers
those and hands the answers over. It does not decide what they are worth.

That is a deliberate departure from the design this borrows from, where a
Tier-1 floor REFUSES a candidate before any model call is spent. Refusing is
cost control and it is also code grading: something has decided that an
unresolvable citation disqualifies a finding. Here the referee is told the
citation does not resolve and decides for itself what that costs — so every
judgement in the system sits with a model that can explain it, and code is left
with substring tests and addition.

The arithmetic is the same discipline. `Verdict.rate()` counts what the referee
itself answered. No threshold, no weighting, no mapping from a rate to a state —
any of those would be a number somebody chose, and the states exist precisely so
that nobody has to choose one.

WHY THE SIDES ARE UNLABELLED

A referee that knows which graph came out of a round of work finds improvement
in it, because that is the implied answer. So the two sides are `left` and
`right` and the assignment is the caller's — which also means the caller can run
the same pair with the sides exchanged, or a graph against itself. A referee
reporting movement on an identical pair is broken, and leaving the assignment
outside is what makes that checkable rather than assumed.

WHY THE VERDICT CANNOT BE FILED

It has no fileable field, by construction. The referees compare before against
after, so a verdict written into the corpus means the next round grades a
corpus containing the last round's grades and the climb measures itself. The
separate type is how that is prevented structurally rather than by remembering.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pydantic import BaseModel, Field

from lab import contracts, standard
from lab.contracts import Verdict
from lab.tools import Bench, Session


class Fact(BaseModel):
    """One checkable thing about what an agent cited.

    Facts, never verdicts. `holds` is the answer to a question with an answer,
    and `says` is the evidence for it, so a referee can disagree with the
    reading rather than having to take it on trust.
    """

    about: str
    asked: str
    holds: bool
    says: str = ""

    def render(self) -> str:
        mark = "yes" if self.holds else "NO"
        tail = f" — {self.says}" if self.says else ""
        return f"  {self.about:<18}{self.asked:<34}{mark}{tail}"


def facts(knowledge: Any, reports: Sequence[Any]) -> Tuple[Fact, ...]:
    """What is checkable about the handles and quotes a round produced.

    Two questions, both free, both pure functions over text:

    DOES THE HANDLE RESOLVE. A citation to a row that is not there is the
    cheapest way for a round to look well-evidenced, and it costs one dict
    lookup to catch. `Handle` validates SHAPE at the contract boundary and
    cannot know about existence; this is where existence is established.

    IS THE QUOTE VERBATIM. Either the sentence occurs in the cited record's own
    text or it does not. Everything else about a citation needs a model to
    assess; this needs a substring test, which is why it is here and not in a
    brief. Compared on normalised whitespace only — a quote re-wrapped by an
    editor is still the same sentence, and failing it for a newline would teach
    the agent to distrust the check.

    A `Finding` with no quote produces no fact at all rather than a failing
    one. Quoting is optional on purpose: a finding resting on a computation has
    nothing to quote, and a required field would be filled with something
    irrelevant to satisfy it.
    """
    out: List[Fact] = []
    rows = {h: knowledge.record(rid) for h, rid in
            getattr(knowledge, "by_handle", lambda: {})().items()} \
        if hasattr(knowledge, "by_handle") else {}
    if not rows:
        rows = _index(knowledge)

    for report in reports:
        for finding in getattr(report, "findings", ()):
            cited = tuple(finding.stands_on) + tuple(finding.argues_against)
            for handle in cited:
                row = rows.get(handle)
                out.append(Fact(
                    about=handle,
                    asked="does this row exist?",
                    holds=row is not None,
                    says="" if row is not None else
                         "no row of that handle in this graph"))
            if not finding.quote.strip():
                continue
            sources = [rows.get(h) for h in finding.stands_on]
            found_in = [h for h, row in zip(finding.stands_on, sources)
                        if row is not None and _contains(row, finding.quote)]
            out.append(Fact(
                about=finding.stands_on[0] if finding.stands_on else "(no source)",
                asked="is the quote verbatim?",
                holds=bool(found_in),
                says=f"found in {found_in[0]}" if found_in else
                     "this sentence is in none of the records it is "
                     "attributed to"))
    return tuple(out)


def _index(knowledge: Any) -> Dict[str, Any]:
    """Handle to row, however the reader exposes it.

    Written defensively because the reader's surface is the one thing here
    likely to move, and a grader that silently indexed nothing would report
    every handle as unresolved — turning a reader change into a flood of false
    findings against the corpus.
    """
    for name in ("handles", "by_handle"):
        fn = getattr(knowledge, name, None)
        if callable(fn):
            try:
                mapping = fn()
            except TypeError:
                continue
            if isinstance(mapping, dict) and mapping:
                return {h: knowledge.record(rid)
                        for h, rid in mapping.items()}
    rows = getattr(knowledge, "records", ())
    return {f"{r.get('kind')}#{r.get('seq')}": r for r in rows
            if isinstance(r, dict)}


def _contains(row: Any, quote: str) -> bool:
    """Whether the row's own text holds this sentence, whitespace aside.

    Searches EVERY text field the row actually has, rather than a list of the
    ones I would have guessed. The first version named five — description,
    title, outcome, abstract, validation — and the failure mode of a guessed
    list here is the worst available: a quote that genuinely sits in a field I
    did not think of reads as not-verbatim, which the referee is handed as
    evidence of fabrication. A false accusation against the corpus, produced by
    code, over a field name.

    So the fields come off the row. Nothing to maintain, and a kind that gains
    a text field tomorrow is covered the day it does.
    """
    flat = " ".join(quote.split()).lower()
    if not flat or not isinstance(row, dict):
        return False
    for value in row.values():
        if isinstance(value, str) and flat in " ".join(value.split()).lower():
            return True
    return False


def prompt(left: str, right: str,
           established: Tuple[Fact, ...] = ()) -> str:
    """This reading's material: the two graphs and the shape of the answer.

    The standard is NOT here. It is the system prompt, built by
    `standard.grader()` and passed separately, which is the split every
    agent in alphaseek uses and the one the CLI exposes a flag for. What is
    left is per-reading, and it takes no `metric` argument any more because
    nothing in it varies by metric — the per-metric filing guidance lives in
    the standard where the fingerprint covers it.

    THE EARNED METHOD IS NOT HERE EITHER, AND IT USED TO BE.

    A referee was handed the lesson the Chief wrote, under a wrapper saying it
    was method rather than a standard it is judged against. That wrapper is
    addressed to a working agent and means nothing to a referee: a referee is
    not judged, it judges, and there is no method for it to work under.

    What it did do is leak. `PROTOCOL` withholds four things from a referee,
    first among them the researchers' own account of what they achieved — and
    `earned` is exactly that account, one remove downstream. The Chief writes
    it having seen all four verdicts, knowing which standard fell, under
    instructions to name the standard it is meant to move and the measurement
    that would show it worked. So a referee holding SUBSTANCE could be told
    that this round's method targeted SUBSTANCE and what would count as having
    moved it, which is the implied answer to its own question.

    The method still reaches the round. It reaches the agents who work under
    it, which is where a lesson belongs, and it stops before the people
    grading the result.
    """
    parts = [
        "TWO GRAPHS, LABELLED NEUTRALLY.",
        "",
        "You are not told which came first and you should not try to work it "
        "out. A referee who believes it knows which graph is the result of a "
        "round of work finds improvement in it, because that is the implied "
        "answer. They may also be the same graph, or a pair you have already "
        "seen with the sides exchanged. Do not infer chronology from source "
        "paths, manifest timestamps, record creation times or audit histories.",
        "",
        "Each side gives you an inline MAP of the graph and points at an "
        "authoritative local corpus holding it whole. The map is complete in "
        "structure — every family with its kind mix, every contested claim, "
        "every load-bearing record, every edge crossing between families — and "
        "trims only prose. So read shape, dependency and disagreement off the "
        "map, and go to the corpus for what a record actually says rather than "
        "placing a graph on a cut description.",
        "",
        "Then compare the two STRUCTURALLY, which is what you are actually "
        "being asked. Did a family's contested claims get settled or multiply? "
        "Did a load-bearing record gain independent support, or gain dependants "
        "while its own support stayed where it was? Did a bridge appear between "
        "two lines of inquiry that had not been connected? Did a circle of "
        "support get broken, or get longer? Those are differences the map makes "
        "visible on both sides at once, and they are harder to counterfeit than "
        "any count of records.",
        "",
        "Use the corpus's commands to deepen that: `families`, `chain` for how "
        "a record came to sit where it does, `walk --order dfs` to follow a "
        "flow, `path` and `paths` for the evidence route between two records, "
        "`record` and `history` for what something says and whether its numbers "
        "were ever revisited. Exhaust a small graph; in a large one disclose "
        "the traversal bound you set. Families stage navigation and never "
        "establish a relation.",
        "", "LEFT:", "", left,
        "", "RIGHT:", "", right]
    if established:
        parts += [
            "", "ALREADY ESTABLISHED ABOUT THE CITATIONS:", "",
            "Facts, not verdicts. Each line answers a question that has an "
            "answer — whether a cited row exists, whether a quoted sentence is "
            "actually in the record it is attributed to. What any of it is "
            "worth is yours to decide: a citation that does not resolve may "
            "sink a claim or may be a typo on something otherwise sound, and "
            "that judgement is not code's to make.",
            "",
            f"  {'handle':<18}{'question':<34}holds",
            *[f.render() for f in established]]
    parts += [
        "", "WHAT YOU HAND BACK:", "",
        "One Verdict, as JSON, and it is two measurements that are not derived "
        "from each other.",
        "",
        "`thought` is your reasoning, written before any verdict: what you "
        "read, what you think is going on, what else could explain it. A "
        "conclusion arriving without its reasoning cannot be checked by "
        "anyone, including you.",
        "",
        "`calls` are your per-claim judgements, one per record you actually "
        "examined, each naming in `about` the handle, in `asked` the question "
        "you put to yourself, in `verdict` your answer in your own words, and "
        "in `held` whether that answer went the corpus's way. Set `held` "
        "yourself; nothing infers it from your wording, because a reader of "
        "your prose would have to guess and would sometimes guess the "
        "opposite of what you meant. Make many small calls rather than one "
        "sweeping one: a single judgement about a whole corpus drifts between "
        "identical readings by more than a round of real work moves anything, "
        "so it cannot see what it exists to measure. Set `unclear` where you "
        "genuinely could not call it, with the reason in `because` — an "
        "abstention is excluded from the rate entirely and costs the corpus "
        "nothing, so answering honestly is free and guessing is not.",
        "",
        "`left_state` and `right_state` name the state each graph is in, "
        "using the state names you were given, and `direction` says which way "
        "and how far, along with what the next state requires. Nothing "
        "computes "
        "one of these from the other, so if your calls and your states point "
        "different ways, say so — that disagreement is a real finding about "
        "the reading and whoever reconciles the four will want it.",
        "",
        "`searched` is every search you ran and what came back, including the "
        "ones that found nothing. A null result is evidence, and it is what "
        "separates a finding from an unchecked assertion.",
        "",
        "`could_not_establish` is what you could not settle. A stated gap in "
        "your own reading is usable by the next reader; one concealed behind "
        "a confident summary corrupts every judgement downstream of it.",
        "",
        "What argued against you goes in `calls` as an entry with `held` "
        "false. A verdict citing only its own support is not a verdict, and "
        "it is the first thing the next reader looks for.",
        "",
        "Never a score. Never a decimal.",
        "",
        "THE SHAPE:", contracts.schema(Verdict),
    ]
    return "\n".join(parts)


def run(bench: Bench, metric: str, left: str, right: str, workdir: str,
        *, established: Tuple[Fact, ...] = (),
        autonomy: Optional[str] = None) -> Session:
    """Run one referee once and return everything it did."""
    if metric not in standard.METRICS:
        raise KeyError(f"no such metric: {metric!r}; have {standard.METRICS}")
    return bench.ask(f"REFEREE:{metric}",
                     prompt(left, right, established),
                     workdir, charter=standard.grader(metric),
                     autonomy=autonomy,
                     schema=contracts.schema(Verdict))


class Reading(BaseModel):
    """What all four referees made of one pair of graphs."""
    model_config = {"arbitrary_types_allowed": True}

    standard: str
    verdicts: Dict[str, Any] = Field(default_factory=dict)
    broke: Dict[str, str] = Field(default_factory=dict)
    off_standard: Dict[str, str] = Field(default_factory=dict)
    """Verdicts kept, but naming a state the standard does not have.

    A third outcome, and it needs its own field because the two that existed
    cannot express it. `broke` means UNREAD — no verdict at all — and an
    off-standard verdict is not that: it has reasoning, per-claim calls and a
    placement, and the reliability audit counts it. But it is not a reading
    either, because no distance can be derived from names the standard does
    not have, so filing it in `verdicts` alone would let it render as an
    em-dash beside three real readings and pass for a corpus that did not
    move. Recorded here so the round can see that the instrument stopped
    measuring rather than that the corpus stopped climbing.
    """

    def report(self) -> str:
        lines = [f"reading against standard {self.standard}"]
        for metric in standard.METRICS:
            v = self.verdicts.get(metric)
            if v is None:
                lines.append(f"  {metric:<12}— {self.broke.get(metric, 'not read')}")
                continue
            good, made = v.rate()
            lines.append(
                f"  {metric:<12}{v.left_state}  ->  {v.right_state}"
                f"   calls {good}/{made}"
                + (f", {v.unclear()} unclear" if v.unclear() else ""))
            lines.append(f"  {'':<12}{v.moved()}")
            if metric in self.off_standard:
                lines.append(f"  {'':<12}{self.off_standard[metric]}")
        return "\n".join(lines)


def read(bench: Bench, left: str, right: str, workdir: str,
         *, established: Tuple[Fact, ...] = (),
         autonomy: Optional[str] = None) -> Reading:
    """All four referees over one pair, independently.

    CONCURRENT, and the earlier reasoning for running them one at a time was
    wrong. It said that running them together would "risk the one thing that
    must not happen — a referee seeing another's verdict", and then said in
    the same breath that nothing here shares state between referees. Both
    cannot be true. Each referee is a separate process with its own prompt,
    its own workdir and its own result; there is no channel between them to
    leak through, so sequencing bought nothing and cost four times the
    wall-clock on the slowest step in the system.

    What actually keeps the reads independent is structural and unaffected by
    timing: one metric per referee, the other three verdicts never in its
    prompt, and reconciliation held back to the Chief. A referee cannot see
    what it was never handed, whenever it runs.

    Each gets its own workdir so two referees cannot collide over a scratch
    file. The graphs are read-only to them, and a verdict is not fileable
    anywhere by construction, so there is nothing for concurrency to corrupt.

    A referee that fails or returns something the contract refuses is recorded
    as unread rather than defaulted. A missing verdict is honest; a verdict
    invented from a failure would quietly become a regression nobody caused.
    """
    out = Reading(standard=standard.fingerprint())

    def one(metric: str) -> Tuple[str, Any, str]:
        room = Path(workdir) / "referees" / metric.lower()
        room.mkdir(parents=True, exist_ok=True)
        session = run(bench, metric, left, right, str(room),
                      established=established, autonomy=autonomy)
        try:
            verdict = Verdict.model_validate(_structured(session, metric))
        except Exception as exc:
            return metric, None, f"{type(exc).__name__}: {exc}"
        if _on_standard(verdict):
            return metric, verdict, ""
        restated = _restate(bench, metric, verdict, str(room),
                            autonomy=autonomy)
        if restated is not None and _on_standard(restated):
            return metric, restated, ""
        return metric, (restated or verdict), _off_standard_note(
            restated or verdict)

    if getattr(bench, "sequential", False):
        graded = [one(m) for m in standard.METRICS]
    else:
        with ThreadPoolExecutor(max_workers=len(standard.METRICS)) as pool:
            graded = list(pool.map(one, standard.METRICS))
    for metric, verdict, broke in graded:
        if verdict is None:
            out.broke[metric] = broke
        else:
            out.verdicts[metric] = verdict
            if broke:
                out.off_standard[metric] = broke
    return out


def _on_standard(verdict: Any) -> bool:
    """Whether both sides name a state this metric actually has.

    Checked through `Standard.position`, the same lookup `auditor.apart` uses,
    so enforcement and measurement cannot disagree about what counts.
    """
    held = standard.standards().get(verdict.metric)
    if held is None:
        return False
    return bool(held.position(verdict.left_state)
                and held.position(verdict.right_state))


def _off_standard_note(verdict: Any) -> str:
    held = standard.standards().get(verdict.metric)
    names = "; ".join(held.names()) if held else "(no standard)"
    return (f"accepted but OFF STANDARD: named "
            f"{verdict.left_state!r} and {verdict.right_state!r}, and "
            f"{verdict.metric} has only [{names}]. the distance between the "
            f"graphs cannot be read from names the standard does not have, so "
            f"this reading places nothing — it is retained for the reliability "
            f"audit, which counts it, and must not be read as no movement")


def _restate(bench: Bench, metric: str, verdict: Any, workdir: str,
             *, autonomy: Optional[str] = None) -> Optional[Any]:
    """One re-ask, for the vocabulary only.

    THIS IS THE ONE FAILURE WORTH RE-ASKING. A referee that invents its own
    state names has usually done the work — it read both graphs, made its
    per-claim calls and wrote its reasoning — and then expressed the placement
    in words the standard does not have. `auditor.apart` resolves those to
    position 0 and returns `None`, so the verdict carries no distance, the
    campaign trajectory renders an em-dash, and nothing raises: the only place
    it is counted is behind a flag that defaults to off. Discarding the whole
    reading over its wording throws away the most expensive call in the system
    for a fault that is purely one of expression.

    So the reading is handed back and the placement alone is asked for again.
    It is deliberately not a second chance to judge: the two graphs are not
    re-rendered, no new material arrives, and the closed vocabulary is already
    in this referee's own system prompt. A restatement cannot change what it
    concluded, which is why it cannot be used to shop for a better verdict.

    Returns `None` when the re-ask itself fails, leaving the caller to retain
    the original rather than invent anything.
    """
    held = standard.standards().get(metric)
    if held is None:
        return None
    asked = "\n".join([
        "YOUR PLACEMENT USED WORDS THAT ARE NOT ON THIS STANDARD.",
        "",
        f"You named {verdict.left_state!r} for the left graph and "
        f"{verdict.right_state!r} for the right. {metric} is a closed, ordered "
        f"vocabulary, and a closed vocabulary is what makes your verdict "
        f"comparable to the next one: a name off the standard cannot be "
        f"placed, so the distance you reported cannot be read and the reading "
        f"measures nothing.",
        "",
        "These are the only states that exist, lowest first:",
        "",
        *(f"  {i}. {n}" for i, n in enumerate(held.names(), start=1)),
        "",
        "There is no state above the last one. A corpus you judge to have "
        "outgrown the top state is AT the top state — reaching past it "
        "discards the measurement rather than recording a higher one.",
        "",
        "Hand back the same Verdict with `left_state` and `right_state` "
        "spelled exactly as above. This is your own judgement restated in the "
        "vocabulary you were given, not a reconsideration: your reasoning, "
        "your calls and what you could not establish stay as they are.",
        "",
        "THE SHAPE:", contracts.schema(Verdict),
    ])
    session = bench.ask(f"REFEREE:{metric}", asked, workdir,
                        charter=standard.grader(metric), autonomy=autonomy,
                        schema=contracts.schema(Verdict))
    try:
        return Verdict.model_validate(_structured(session, metric))
    except Exception:
        return None


def _structured(session: Session, metric: str) -> Dict[str, Any]:
    """The referee's structured answer, or a reason it is not usable."""
    if session.refused:
        raise ValueError(f"the {metric} referee declined rather than answering")
    if session.failed:
        raise ValueError(f"the {metric} referee failed: "
                         f"{session.stopped or 'no reason given'}")
    if session.structured is None:
        raise ValueError(f"the {metric} referee returned no structured output")
    return dict(session.structured)
