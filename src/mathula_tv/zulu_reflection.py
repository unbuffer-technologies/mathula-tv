"""The reflection phase, run by hand: audit what the agent wrote against real Zulu, and turn what that shows into lessons the agent reads next time.

The agent writes Zulu that fits and passes the gates, but nothing teaches it how Zulu writers (Isolezwe and the other news sites, the soap-opera and talk corpora, professional translators)
actually put the same thing.  This phase does that after a run, when someone is there to judge, and never inside a run (a QA loop in the run costs turns and rewrites what was fine).

Five steps, each its own command, with a human gate between the second and the third:

* ``audit``:   every sentence of a run's submission against the corpora we hold, deterministic, no model.  Per sentence: the words no corpus attests, the words real Zulu writes but the news
               sites never do, the adjacent word pairs that real text should have shown and never does (naturalness), the words ZulMorph cannot parse; per unit: how professional translators
               wrote the English phrases it carries (human_translations).  Written as ``audit.json`` and ``report.md``.  Evidence only: no score, no verdict, no percentile cut.
* ``read``:    the comprehension read (text only): a reader that sees just the Zulu says what a listener takes from each sentence and where it is hard to follow; a second call sets that
               against the English (meaning lost, changed, added).  Everything this phase looks at is a part of comprehension; the voice's part (a name mispronounced, two voices colliding,
               a delivery too slow or too fast) is measured in the run's own scoring and is not seen here.
* ``rework``:  sentence by sentence, the arrangement: a model proposes other word orders, splits and commas and what to look up; ``arrangement.compare_wordings`` and ``real_sentences`` read
               the corpora for each; a second call says which arrangement real Zulu supports (or to keep the wording).  The ones that change become proposals R1.. (the agent has the same two tools).
* ``propose``: a few bounded model calls read that evidence with the English and the sentences and propose lessons: what was written, what the corpus shows instead (quoted from the
               evidence, never invented), why it matters.  Written as ``lessons_proposed.json``; nothing reaches the agent.
* ``accept``:  the lessons the listener chooses go into ``ear_lessons`` as ``inferred`` (a hypothesis the agent can weigh and ``retire`` can take out), which is what ``recall_lessons`` shows.

Corpus evidence is the standard to match and the ear is the gate: a word the corpora never attest is a question for a Zulu reader, not an error, and a lesson is a hypothesis until someone who
reads Zulu has seen it.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

ENGLISH_STOP = frozenset("""a an the and or but of to in on at by for with from as is are was were be been being it its this that these those i you he she we they my your his her our their me him us them
not no so if then than there here what which who whom whose when where why how do does did done have has had will would can could should may might must just very also too about into over after
before up down out off again further once all any both each few more most other some such only own same s t""".split())
UNIT_PHRASES = 5               # English phrases looked up in the professional pairs for each unit
MIN_PAIRS = 3                  # a phrase needs this many pairs before they are shown
MODEL_BATCH_UNITS = 6          # units a model call reads
MAX_CALLS = 4                  # the most calls one proposal makes: a ceiling, not a target
LESSON_CLASS = "wording"


def zulu_sentences(text: str) -> list[str]:
    """The sentences of a unit's text as the voice is given them (pause markers dropped, abbreviations written out)."""
    clean = " ".join(re.sub(r"~pause\d+", " ", str(text or "")).split())
    try:                        # as the voice is given it: a title's stop (uDr. Moya) is written out, so it does not end a sentence
        from .abbreviations import expand

        clean = expand(clean)[0]
    except Exception:           # noqa: BLE001
        pass
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if s.strip()]


def plain_word(raw: str) -> str:
    return re.sub(r"^[^\w]+|[^\w]+$", "", str(raw))


def is_name_or_figure(word: str) -> bool:
    """A word the audit does not judge: a figure, a name (a capital at the start, or a prefix and then a capital: uNasiphi, eTshwane, waseTshwane, we-ActionSA), a lone letter."""
    return (not word) or any(ch.isdigit() for ch in word) or word[0].isupper() or bool(re.search(r"[A-Z]", word[1:])) or len(word) < 3


def english_phrases(text: str, limit: int = UNIT_PHRASES) -> list[str]:
    """The runs of two content words of the English (stop words cut a run), longest and first-met first: what a translator would have met as a phrase (short, so that the professional pairs hold it)."""
    runs: list[list[str]] = []
    current: list[str] = []
    for raw in re.findall(r"[A-Za-z']+|[.,;:!?]", str(text or "")):
        word = raw.lower()
        if raw in ".,;:!?" or word in ENGLISH_STOP:
            if len(current) >= 2:
                runs.append(current)
            current = []
        else:
            current.append(word)
            if len(current) == 2:
                runs.append(current)
                current = []
    if len(current) >= 2:
        runs.append(current)
    seen: list[str] = []
    for run in runs:
        phrase = " ".join(run)
        if phrase not in seen:
            seen.append(phrase)
    return seen[:limit]


class Evidence:
    """The corpora, behind four small questions, so that an audit can be run (and tested) with any of them missing."""

    def __init__(self, work_dir: Path | None = None, *, attestation: Any = None, index: Any = None, pairs: Any = None, morphology: Callable[[str], list[str]] | None = None) -> None:
        self.attestation, self.index, self.pairs, self.morphology = attestation, index, pairs, morphology
        if work_dir is not None:
            self._load(Path(work_dir))

    def _load(self, work_dir: Path) -> None:
        try:
            from . import attestation

            self.attestation = attestation.load(work_dir)
        except Exception:        # noqa: BLE001 - a missing resource is a missing section of the report
            self.attestation = None
        try:
            from . import naturalness

            self.index = naturalness.NgramIndex.load(naturalness.directory(work_dir))
        except Exception:        # noqa: BLE001
            self.index = None
        try:
            from . import human_translations

            db = human_translations.PairsDB()
            self.pairs = db if db.available else None
        except Exception:        # noqa: BLE001
            self.pairs = None
        try:
            from . import zulu_morphology

            if zulu_morphology.is_available():
                self.morphology = lambda text: list(zulu_morphology.unparsed_words(text))
        except Exception:        # noqa: BLE001
            self.morphology = None

    def word(self, word: str) -> dict[str, int] | None:
        """How the corpora hold one word: its count in the lexicon-and-text corpus (a lexicon entry counts as 1), in news web text, in other web text.  The part after a hyphenated particle
        (we-ActionSA, ku-sixty) is looked up too, and the better-attested of the two forms answers."""
        if self.attestation is None:
            return None
        best: dict[str, int] | None = None
        for form in {word.lower(), word.lower().split("-")[-1]}:
            st = self.attestation.status(form)
            counts = {"corpus_count": int(st.get("corpus_count") or 0) or (1 if st.get("in_lexicon") else 0),
                      "web_news": int(st.get("web_news") or 0), "web_other": int(st.get("web_other") or 0)}
            if best is None or sum(counts.values()) > sum(best.values()):
                best = counts
        return best

    def pairs_and_bookish(self, text: str) -> dict[str, list[str]]:
        if self.index is None:
            return {"unseen_pairs": [], "bookish_words": []}
        from . import naturalness

        found = naturalness.check(self.index, text)
        return {"unseen_pairs": list(found.get("unseen_pairs") or []), "bookish_words": list(found.get("bookish_words") or [])}

    def phrase(self, phrase: str) -> dict[str, Any] | None:
        return self.pairs.lookup(phrase, limit=2) if self.pairs is not None else None

    def unparsed(self, text: str) -> list[str]:
        return list(self.morphology(text)) if self.morphology is not None else []


def audit_sentence(sentence: str, evidence: Evidence) -> dict[str, Any]:
    """What the corpora say about one sentence: nothing is scored."""
    unattested: list[str] = []
    not_in_news: list[str] = []
    for raw in sentence.split():
        word = plain_word(raw)
        if is_name_or_figure(word):
            continue
        seen = evidence.word(word)
        if seen is None:
            continue
        if not (seen["corpus_count"] or seen["web_news"] or seen["web_other"]):
            unattested.append(word)
        elif seen["web_news"] == 0:
            not_in_news.append(word)
    natural = evidence.pairs_and_bookish(sentence)
    return {"text": sentence, "unattested_words": unattested, "not_in_news": not_in_news, "unseen_pairs": natural["unseen_pairs"], "bookish_words": natural["bookish_words"],
            "unparsed_words": [w for w in evidence.unparsed(sentence) if not is_name_or_figure(plain_word(w))]}


def audit_unit(item: Mapping[str, Any], english: str, evidence: Evidence) -> dict[str, Any]:
    models = []
    for phrase in english_phrases(english):
        found = evidence.phrase(phrase)
        if found and int(found.get("pairs_in_all") or 0) >= MIN_PAIRS and found.get("pairs"):
            models.append({"phrase": phrase, "pairs_in_all": found["pairs_in_all"], "usually_written": found.get("usually_written") or [],
                           "pairs": [{"english": p["english"], "isizulu": p["isizulu"], "source": p.get("source")} for p in found["pairs"][:2]]})
    return {"item_id": str(item.get("item_id")), "speaker_id": str(item.get("speaker_id") or ""), "english": english, "zulu": str(item.get("zulu_text") or ""),
            "sentences": [audit_sentence(s, evidence) for s in zulu_sentences(str(item.get("zulu_text") or ""))], "models": models}


def has_findings(sentence: Mapping[str, Any]) -> bool:
    return any(sentence.get(k) for k in ("unattested_words", "not_in_news", "unseen_pairs", "bookish_words", "unparsed_words", "hard_to_follow"))


def unit_has_findings(unit: Mapping[str, Any]) -> bool:
    return any(has_findings(s) for s in unit["sentences"]) or bool(unit.get("differences"))


def audit_items(items: Sequence[Mapping[str, Any]], english_of: Callable[[Mapping[str, Any]], str], evidence: Evidence, unit_ids: Iterable[str] | None = None) -> dict[str, Any]:
    wanted = {str(u) for u in unit_ids} if unit_ids else None
    units = [audit_unit(item, english_of(item), evidence) for item in items if wanted is None or str(item.get("item_id")) in wanted]
    return {"schema": "mathula-zulu-reflection-audit-v1",
            "resources": {"attestation": evidence.attestation is not None, "naturalness_index": evidence.index is not None, "professional_pairs": evidence.pairs is not None, "zulmorph": evidence.morphology is not None},
            "units": units}


def render_report(audit: Mapping[str, Any]) -> str:
    lines = ["# Zulu audit against the corpora", "", "Evidence only: nothing here is a score or a verdict.  A word no corpus attests, or a pair real text never shows, is a question for someone who reads Zulu.", ""]
    have = audit.get("resources") or {}
    lines.append("Resources: " + ", ".join(f"{k} {'yes' if v else 'MISSING'}" for k, v in have.items()) + "\n")
    for unit in audit.get("units", []):
        lines.append(f"## {unit['item_id']} ({unit['speaker_id']})")
        lines.append(f"English: {unit['english']}")
        for s in unit["sentences"]:
            lines.append(f"- {s['text']}")
            for key, label in (("unattested_words", "no corpus attests"), ("not_in_news", "attested, but never in the news"), ("unseen_pairs", "pairs real text never shows"), ("bookish_words", "written often, almost never said"),
                               ("unparsed_words", "ZulMorph cannot parse")):
                if s.get(key):
                    lines.append(f"    - {label}: {', '.join(s[key])}")
            if s.get("understood"):
                lines.append(f"    - a reader of the Zulu alone understood: {s['understood']}")
            if s.get("hard_to_follow"):
                lines.append(f"    - HARD TO FOLLOW: {s['hard_to_follow']}")
        if unit.get("reading"):
            lines.append(f"- the whole unit as that reader understood it: {unit['reading']}")
        for d in unit.get("differences", []):
            lines.append(f"- {d.get('kind', 'differs')}: English '{d.get('english', '')}' / understood '{d.get('understood', '')}'" + (f" ({d['note']})" if d.get("note") else ""))
        for m in unit.get("models", []):
            lines.append(f"- how translators wrote '{m['phrase']}' ({m['pairs_in_all']} pairs)" + (": " + "; ".join(f"{x.get('isizulu')} ({x.get('in_pairs')}/{x.get('of')})" if isinstance(x, dict) else str(x) for x in m["usually_written"][:3]) if m["usually_written"] else ""))
            for p in m["pairs"]:
                lines.append(f"    - {p['english']}  ->  {p['isizulu']}")
        lines.append("")
    return "\n".join(lines)


PROPOSER_SYSTEM = """\
You teach an AI agent that dubs English news into isiZulu how to write Zulu the way Zulu news writers (Isolezwe and the other news sites), speakers and professional translators do.
You are given, for each unit: the English, the agent's Zulu sentence by sentence, and corpus evidence about it (words no corpus attests, words never found in news text, adjacent word
pairs that real text should have shown and never does, words ZulMorph cannot parse) and how professional translators wrote the English phrases the unit contains.

Rules for what you write:
* The corpus is the standard.  A lesson names something the agent WROTE, says what the evidence shows about it, and gives the better form QUOTED from the evidence (a professional pair, a
  "usually written" form).  Never invent Zulu: if the evidence offers no better form, say what is wrong and leave "better" empty, or write no lesson.
* Evidence is not proof.  An unattested word may be a valid inflected form (Zulu builds words from prefixes).  Say so when it looks like one, and do not make a lesson of it.
* No numbers as cut-offs, no scores, no "too fast/too long" rules: how a sentence feels is for a Zulu reader.  A lesson is a way of writing, with an example, that the agent can weigh.
* Prefer a lesson that will recur (a pattern of wording, a construction, a word choice) to a one-off fix.  At most 2 lessons per unit; none is fine.
Reply with JSON only: {"lessons": [{"unit": "u-03", "written": "...", "problem": "what the evidence shows", "better": "quoted form or empty", "evidence": "where it comes from", "pattern": "the way of writing to take from it", "confidence": "low|medium|high"}]}
"""


READER_SYSTEM = """\
You are an isiZulu reader.  You are shown Zulu sentences from a spoken news item, WITHOUT the English they came from.  They will be heard once, at speaking pace, by an ordinary listener.
For each sentence say in plain English what a listener would take from it on one hearing, as faithfully as you can: no guessing at what it was probably meant to say.  If you cannot tell who
does what to whom, or what a name, number or word refers to, or you had to read a sentence twice to get it (a subject far from its verb, a clause wedged inside another, a long chain of
possessives, a word you do not know), say that plainly in "hard_to_follow" with the reason in a few words; leave it empty when the sentence is clear.
Reply with JSON only: {"units": [{"unit": "u-03", "sentences": [{"i": 1, "understood": "...", "hard_to_follow": ""}]}]}
"""

COMPARER_SYSTEM = """\
You compare what a listener understood from an isiZulu news dub with the English it came from.  For each unit you get the English and the reader's sentence-by-sentence understanding.
List the differences that matter to someone following the news: meaning "lost" (in the English, absent from the reading), "changed" (the reading says something different, a relation or actor
reversed, a figure or name altered), "added" (the reading holds something the English does not).  Ignore wording and style differences that leave the meaning intact.  None is a fine answer.
Reply with JSON only: {"units": [{"unit": "u-03", "differences": [{"kind": "lost|changed|added", "english": "the English part", "understood": "what the reader took", "note": "short"}]}]}
"""

READ_BATCH_UNITS = 6
READ_MAX_CALLS = 8             # two calls (blind read, comparison) for each batch of units


def _json_reply(client: Any, system: str, user: str, usage: dict[str, int]) -> dict[str, Any]:
    response = client.complete([{"role": "system", "content": system}, {"role": "user", "content": user}], json_mode=True, max_output_tokens=6000)
    usage["calls"] += 1
    used = response.get("usage") or {}
    usage["prompt_tokens"] += int(used.get("prompt_tokens") or 0)
    usage["completion_tokens"] += int(used.get("completion_tokens") or 0)
    text = ((response.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    try:
        data = json.loads(text[text.index("{"): text.rindex("}") + 1])
    except (ValueError, TypeError):
        return {}
    return data if isinstance(data, dict) else {}


def comprehend(audit: dict[str, Any], client: Any, *, batch_units: int = READ_BATCH_UNITS, max_calls: int = READ_MAX_CALLS) -> dict[str, Any]:
    """The comprehension read, written into ``audit`` (and returned): a reader that sees only the Zulu says what a listener takes from each sentence and where it is hard to follow, then a
    second call sets that reading against the English.  Text only: how the voice said it (a name mispronounced, two voices over each other, a slow or a rushed delivery) is measured
    elsewhere and is not seen here.  A reader's trouble is evidence for a person, not a verdict."""
    usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
    units = audit.get("units", [])
    for start in range(0, len(units), batch_units):
        if usage["calls"] + 2 > max_calls:
            break
        batch = units[start:start + batch_units]
        blind = _json_reply(client, READER_SYSTEM, "\n\n".join(f"UNIT {u['item_id']}\n" + "\n".join(f"{i}. {s['text']}" for i, s in enumerate(u["sentences"], 1)) for u in batch)
                            + "\n\nReply with the JSON only.", usage)
        read = {str(e.get("unit")): e.get("sentences") or [] for e in blind.get("units") or [] if isinstance(e, dict)}
        for unit in batch:
            by_number = {int(e.get("i") or 0): e for e in read.get(unit["item_id"], []) if isinstance(e, dict)}
            for i, sentence in enumerate(unit["sentences"], 1):
                entry = by_number.get(i) or {}
                sentence["understood"] = str(entry.get("understood") or "").strip()
                sentence["hard_to_follow"] = str(entry.get("hard_to_follow") or "").strip()
            unit["reading"] = " ".join(s["understood"] for s in unit["sentences"] if s["understood"])
        compared = _json_reply(client, COMPARER_SYSTEM, "\n\n".join(f"UNIT {u['item_id']}\nEnglish: {u['english']}\nReader: {u['reading']}" for u in batch if u.get("reading"))
                               + "\n\nReply with the JSON only.", usage)
        known = {u["item_id"]: u for u in batch}
        for e in compared.get("units") or []:
            unit = known.get(str(e.get("unit"))) if isinstance(e, dict) else None
            if unit is not None:
                unit["differences"] = [{k: str(d.get(k) or "").strip() for k in ("kind", "english", "understood", "note")} for d in e.get("differences") or [] if isinstance(d, dict) and d.get("english")]
    audit["comprehension_usage"] = usage
    return audit


def _digest(unit: Mapping[str, Any]) -> str:
    out = [f"UNIT {unit['item_id']}", f"English: {unit['english']}"]
    for s in unit["sentences"]:
        findings = {k: s[k] for k in ("unattested_words", "not_in_news", "unseen_pairs", "bookish_words", "unparsed_words", "understood", "hard_to_follow") if s.get(k)}
        out.append(f"Zulu: {s['text']}" + (f"\n  evidence: {json.dumps(findings, ensure_ascii=False)}" if findings else "\n  evidence: nothing found"))
    for d in unit.get("differences", []):
        out.append(f"Blind reader vs English ({d.get('kind')}): English '{d.get('english')}' / understood '{d.get('understood')}' {d.get('note') or ''}")
    for m in unit.get("models", []):
        out.append(f"Translators, '{m['phrase']}': " + " | ".join(f"{p['english']} -> {p['isizulu']}" for p in m["pairs"]))
    return "\n".join(out)


def propose_lessons(audit: Mapping[str, Any], client: Any, *, max_calls: int = MAX_CALLS, batch_units: int = MODEL_BATCH_UNITS) -> dict[str, Any]:
    """Bounded model calls over the units that have something to learn from (a finding, or professional pairs to compare with).  Returns the proposals with their ids and what the calls cost."""
    units = [u for u in audit.get("units", []) if unit_has_findings(u) or u.get("models")]
    proposals: list[dict[str, Any]] = []
    usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
    for start in range(0, len(units), batch_units):
        if usage["calls"] >= max_calls:
            break
        batch = units[start:start + batch_units]
        messages = [{"role": "system", "content": PROPOSER_SYSTEM}, {"role": "user", "content": "\n\n".join(_digest(u) for u in batch) + "\n\nReply with the JSON only."}]
        response = client.complete(messages, json_mode=True, max_output_tokens=4000)
        usage["calls"] += 1
        used = response.get("usage") or {}
        usage["prompt_tokens"] += int(used.get("prompt_tokens") or 0)
        usage["completion_tokens"] += int(used.get("completion_tokens") or 0)
        text = ((response.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        try:
            data = json.loads(text[text.index("{"): text.rindex("}") + 1])
        except (ValueError, TypeError):
            continue
        known = {u["item_id"] for u in batch}
        for entry in data.get("lessons") or []:
            if isinstance(entry, dict) and str(entry.get("unit")) in known and str(entry.get("written") or "").strip() and str(entry.get("problem") or "").strip():
                proposals.append({k: str(entry.get(k) or "").strip() for k in ("unit", "written", "problem", "better", "evidence", "pattern", "confidence")})
    for number, p in enumerate(proposals, 1):
        p["id"] = f"L{number}"
    return {"proposals": proposals, "units_read": len(units), "usage": usage}


def accept(work_dir: Path, proposals: Mapping[str, Any], ids: Iterable[str], job: str) -> list[dict[str, Any]]:
    """The chosen proposals as lessons the agent will read (``ear_lessons``, source ``inferred``)."""
    from . import ear_lessons

    wanted = {str(i) for i in ids}
    stored = []
    for p in proposals.get("proposals", []):
        if p["id"] in wanted:
            stored.append(ear_lessons.add(Path(work_dir), item_class=LESSON_CLASS, written=p["written"], heard=p["problem"],
                                          fix=(p["better"] + ((" | " + p["pattern"]) if p.get("pattern") else "")).strip(" |") or p.get("pattern", ""), job=job, source="inferred"))
    return stored


REWORK_PROPOSER_SYSTEM = """\
You help an AI agent write isiZulu that a listener can follow on ONE hearing, as real Zulu writers and speakers arrange it.  You are given, per unit, the English (for its facts) and the agent's
Zulu sentences.  For each Zulu sentence that has something to arrange (a long phrase, a clause set inside another, a chain of possessives, a figure with its noun, a comma that may be misplaced), write up to 3
alternative arrangements: a different word order, the sentence split into two, or its commas moved.  Keep every fact, name and figure exactly; do not shorten by dropping anything; use only Zulu you
are sure of.  Give 1 to 3 "look_for" parts (a stem or a whole form of the sentence's key words, 3 or more letters, e.g. "minyaka", "qembu") so the corpora can show how real Zulu puts that idea.
A short plain sentence needs nothing: give it no alternatives.
Reply with JSON only: {"sentences": [{"unit": "u-03", "i": 2, "alternatives": ["..."], "look_for": ["minyaka", "qembu"]}]}
"""

REWORK_DECIDER_SYSTEM = """\
You decide, sentence by sentence, how an isiZulu news sentence should be arranged so a listener follows it on ONE hearing.  For each sentence you get the agent's wording, some alternatives, and
evidence from real Zulu (news 2013-2024, speech transcripts, translated text): for each wording, how often each pair of neighbouring words is held ("a b=n"), the pairs no text holds, how real news
writes each of its commas (the same two words with and without), and real sentences that carry the key word parts, in their writers' order and punctuation.
Choose "keep" or one alternative ("alt1"...).  Rules: the evidence is a guide, not proof: Zulu words inflect, so a pair of rare forms missing from a corpus says little, while a pair of common words
that never meet, or real sentences that arrange the idea another way, say more.  Prefer the arrangement that real Zulu supports AND a listener can follow without holding a subject open through an
inserted clause.  Never choose an alternative merely because it is shorter, and never one that changes a fact.  "keep" is a good answer.  When you choose an alternative, say in "why" what the
evidence shows (quote it), and give in "pattern" the general way of writing it teaches (one sentence), so it can be applied to other sentences.
Reply with JSON only: {"decisions": [{"unit": "u-03", "i": 2, "choice": "keep|alt1|alt2|alt3", "why": "...", "pattern": "", "confidence": "low|medium|high"}]}
"""

FACT_CHECK_SYSTEM = """\
You check isiZulu rewrites of news sentences for fidelity.  For each item you get the English of the unit, the ORIGINAL Zulu sentence and a REWRITE.  The rewrite is acceptable only if it keeps every
fact of the original and of the English it carries: every name, figure, place, actor and relation (who does what to whom), the negation or question form, the qualifiers (almost, only, at least),
and the speaker's stance, and adds nothing.  A rewrite that is shorter because it left something out, that swaps a word for one with a different meaning, or that turns a thing into another
(a party into a vote, a situation into a result) is NOT acceptable.  Judge by meaning, not by wording.
Reply with JSON only: {"checks": [{"key": "u-03.2", "same_facts": true, "changed": "what is lost, changed or added, in a few words, or empty"}]}
"""

REWORK_BATCH_UNITS = 4
REWORK_MAX_CALLS = 12
REWORK_MIN_WORDS = 5


def _compact(variant: Mapping[str, Any]) -> str:
    held = []
    for line in variant.get("pairs", []):
        pair, _, rest = str(line).partition(":")
        counts = re.findall(r"(\d+) (?:news|spoken|gov)", rest)
        held.append(f"{pair}={sum(int(c) for c in counts)}")
    out = f"{variant['text']}\n    pairs: {'; '.join(held) or '-'}"
    if variant.get("pairs_no_real_text_holds"):
        out += f"\n    no text holds: {'; '.join(variant['pairs_no_real_text_holds'])}"
    if variant.get("commas"):
        out += "\n    commas: " + "; ".join(f"{c['between']} (news with comma {c['news_with_comma']}, without {c['news_without_comma']})" for c in variant["commas"])
    return out + f"\n    three-word stretches held: {variant.get('three_word_stretches_real_text_holds')}"


def rework(audit: Mapping[str, Any], client: Any, compare: Callable[[Sequence[str]], Mapping[str, Any]], find: Callable[[Sequence[str], int], Mapping[str, Any]], *,
           batch_units: int = REWORK_BATCH_UNITS, max_calls: int = REWORK_MAX_CALLS) -> dict[str, Any]:
    """Sentence by sentence: a model proposes arrangements and what to look up, the corpora are consulted (``compare`` is ``arrangement.compare_wordings``, ``find`` is ``arrangement.real_sentences``),
    and a second call says which arrangement real Zulu supports (or to keep the wording).  The units' proposals are returned as lesson proposals (ids R1..) with the full evidence beside them."""
    usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
    records: list[dict[str, Any]] = []
    units = list(audit.get("units", []))
    for start in range(0, len(units), batch_units):
        if usage["calls"] + 2 > max_calls:
            break
        batch = units[start:start + batch_units]
        listing = "\n\n".join(f"UNIT {u['item_id']}\nEnglish: {u['english']}\n" + "\n".join(f"{i}. {s['text']}" for i, s in enumerate(u["sentences"], 1)) for u in batch)
        proposed = _json_reply(client, REWORK_PROPOSER_SYSTEM, listing + "\n\nReply with the JSON only.", usage)
        work = []
        for entry in proposed.get("sentences") or []:
            if not isinstance(entry, dict):
                continue
            unit = next((u for u in batch if u["item_id"] == str(entry.get("unit"))), None)
            try:
                number = int(entry.get("i"))
            except (TypeError, ValueError):
                continue
            alts = [str(a).strip() for a in entry.get("alternatives") or [] if str(a).strip()][:3]
            if unit is None or not 1 <= number <= len(unit["sentences"]) or not alts or len(unit["sentences"][number - 1]["text"].split()) < REWORK_MIN_WORDS:
                continue
            original = unit["sentences"][number - 1]["text"]
            look = [str(x) for x in entry.get("look_for") or []][:3]
            work.append({"unit": unit["item_id"], "i": number, "original": original, "alternatives": alts,
                         "evidence": compare([original, *alts]), "real": find(look, 3) if look else {}})
        if not work:
            continue
        digest = []
        for w in work:
            variants = (w["evidence"] or {}).get("variants") or []
            lines = [f"SENTENCE {w['unit']}.{w['i']}"]
            for name, variant in zip(["keep", *[f"alt{k}" for k in range(1, len(w["alternatives"]) + 1)]], variants):
                lines.append(f"  [{name}] {_compact(variant)}")
            for label in ("news", "spoken"):
                for example in (w["real"].get(label) or [])[:2]:
                    lines.append(f"  real {label}: {example}")
            digest.append("\n".join(lines))
        decided = _json_reply(client, REWORK_DECIDER_SYSTEM, "\n\n".join(digest) + "\n\nReply with the JSON only.", usage)
        by_key = {(w["unit"], w["i"]): w for w in work}
        answered: set[tuple[str, int]] = set()
        for d in decided.get("decisions") or []:
            if not isinstance(d, dict):
                continue
            try:
                key = (str(d.get("unit")), int(d.get("i")))
            except (TypeError, ValueError):
                continue
            w = by_key.get(key)
            if w is None or key in answered:
                continue
            answered.add(key)
            choice = str(d.get("choice") or "keep").strip().lower()
            m = re.fullmatch(r"alt(\d)", choice)
            chosen = w["alternatives"][int(m.group(1)) - 1] if m and 1 <= int(m.group(1)) <= len(w["alternatives"]) else None
            records.append({"unit": w["unit"], "i": w["i"], "original": w["original"], "alternatives": w["alternatives"], "choice": choice if chosen else "keep", "chosen": chosen or w["original"],
                            "why": str(d.get("why") or "").strip(), "pattern": str(d.get("pattern") or "").strip(), "confidence": str(d.get("confidence") or "").strip(),
                            "real_news": (w["real"].get("news") or [])[:2]})
        for key, w in by_key.items():                         # a sentence the second call did not answer is shown, not lost
            if key not in answered:
                records.append({"unit": w["unit"], "i": w["i"], "original": w["original"], "alternatives": w["alternatives"], "choice": "keep", "chosen": w["original"],
                                "why": "(the second call gave no decision for this sentence)", "pattern": "", "confidence": "", "real_news": (w["real"].get("news") or [])[:2], "undecided": True})
    english = {u["item_id"]: u["english"] for u in units}
    changed = [r for r in records if r["choice"] != "keep"]
    for start in range(0, len(changed), 8):
        if usage["calls"] >= max_calls + 4:
            break
        group = changed[start:start + 8]
        checked = _json_reply(client, FACT_CHECK_SYSTEM, "\n\n".join(f"ITEM {r['unit']}.{r['i']}\nEnglish of the unit: {english.get(r['unit'], '')}\nORIGINAL: {r['original']}\nREWRITE: {r['chosen']}" for r in group)
                              + "\n\nReply with the JSON only.", usage)
        verdict = {str(c.get("key")): c for c in checked.get("checks") or [] if isinstance(c, dict)}
        for r in group:
            c = verdict.get(f"{r['unit']}.{r['i']}")
            r["fact_check"] = "not checked" if c is None else ("kept" if c.get("same_facts") is True else f"changes facts: {str(c.get('changed') or '').strip()}")
            if c is not None and c.get("same_facts") is not True:           # a rewrite that changes a fact teaches the wrong thing: it is shown, never proposed
                r["rejected"] = r["choice"]
                r["choice"] = "keep"
                r["chosen"] = r["original"]
    proposals = [{"id": f"R{n}", "unit": r["unit"], "written": r["original"], "problem": r["why"], "better": r["chosen"], "evidence": "compare_wordings + real_sentences (see rework.json)",
                  "pattern": r["pattern"], "confidence": r["confidence"], "fact_check": r.get("fact_check", "")} for n, r in enumerate([r for r in records if r["choice"] != "keep"], 1)]
    return {"sentences_reworked": len(records), "records": records, "proposals": proposals, "usage": usage}


def render_rework(result: Mapping[str, Any]) -> str:
    rejected = sum(1 for r in result["records"] if r.get("rejected"))
    lines = ["# Arrangement, sentence by sentence", "", f"{result['sentences_reworked']} sentences looked at; {len(result['proposals'])} where real Zulu supports a different arrangement that keeps every fact; {rejected} rewrites rejected for changing a fact.  Evidence and the model's reading, for a person to judge.", ""]
    for r in result["records"]:
        lines.append(f"## {r['unit']}.{r['i']}  ->  {r['choice']}" + (f"  (rejected {r['rejected']}: {r.get('fact_check')})" if r.get("rejected") else ""))
        lines.append(f"- written: {r['original']}")
        for k, alt in enumerate(r["alternatives"], 1):
            lines.append(f"- alt{k}: {alt}")
        lines.append(f"- why: {r['why']}")
        if r["pattern"]:
            lines.append(f"- pattern: {r['pattern']}")
        for example in r.get("real_news", []):
            lines.append(f"- real news: {example}")
        lines.append("")
    return "\n".join(lines)


# -- the command line ---------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _paths(work_dir: Path, job: str, run: str) -> tuple[Path, Path, Path]:
    job_dir = Path(work_dir) / "jobs" / job
    submission = Path(work_dir) / "experience" / "runs" / run / job[:8] / "r1" / "submission.json"
    out = Path(work_dir) / "zulu_reflection" / job[:8] / run
    return job_dir, submission, out


def _english_lookup(job_dir: Path) -> Callable[[Mapping[str, Any]], str]:
    segments = json.loads((job_dir / "native_dub" / "pass1_restored_transcript.json").read_text(encoding="utf-8"))["segments"]
    by_id = {str(s["segment_id"]): str(s.get("restored_text") or s.get("source_text") or "") for s in segments}
    return lambda item: " ".join(by_id.get(str(sid), "") for sid in item.get("source_segment_ids") or []).strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("audit", "read", "rework", "propose", "accept"))
    parser.add_argument("--job", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--units", default=None, help="audit: unit ids (u-03,u-04); default every unit")
    parser.add_argument("--ids", default=None, help="accept: proposal ids (L1,L3)")
    parser.add_argument("--max-calls", type=int, default=MAX_CALLS)
    args = parser.parse_args(argv)
    from .config import load_settings

    work_dir = Path(load_settings().work_dir)
    job_dir, submission, out = _paths(work_dir, args.job, args.run)
    out.mkdir(parents=True, exist_ok=True)
    if args.step == "audit":
        items = json.loads(submission.read_text(encoding="utf-8"))["items"]
        audit = audit_items(items, _english_lookup(job_dir), Evidence(work_dir), [u for u in (args.units or "").split(",") if u.strip()] or None)
        (out / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=1), encoding="utf-8")
        (out / "report.md").write_text(render_report(audit), encoding="utf-8")
        flagged = sum(1 for u in audit["units"] for s in u["sentences"] if has_findings(s))
        total = sum(len(u["sentences"]) for u in audit["units"])
        print(f"audited {len(audit['units'])} units, {total} sentences; {flagged} have something to look at.  resources: {audit['resources']}\nreport: {out / 'report.md'}")
        return 0
    if args.step == "read":
        from .dub_agent import native_client_config, new_agent_client

        audit = json.loads((out / "audit.json").read_text(encoding="utf-8"))
        comprehend(audit, new_agent_client(native_client_config()), max_calls=args.max_calls * 2)
        (out / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=1), encoding="utf-8")
        (out / "report.md").write_text(render_report(audit), encoding="utf-8")
        hard = sum(1 for u in audit["units"] for s in u["sentences"] if s.get("hard_to_follow"))
        diff = sum(len(u.get("differences") or []) for u in audit["units"])
        use = audit["comprehension_usage"]
        print(f"read {len(audit['units'])} units in {use['calls']} calls ({use['prompt_tokens']} prompt tokens): {hard} sentences hard to follow, {diff} differences from the English\nreport: {out / 'report.md'}")
        return 0
    if args.step == "rework":
        from . import arrangement
        from .dub_agent import native_client_config, new_agent_client

        audit = json.loads((out / "audit.json").read_text(encoding="utf-8"))
        result = rework(audit, new_agent_client(native_client_config()), lambda variants: arrangement.compare_wordings(work_dir, variants), lambda parts, n: arrangement.real_sentences(work_dir, parts, n),
                        max_calls=args.max_calls * 3)
        (out / "rework.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        (out / "rework.md").write_text(render_rework(result), encoding="utf-8")
        u = result["usage"]
        print(f"{result['sentences_reworked']} sentences looked at in {u['calls']} calls ({u['prompt_tokens']} prompt tokens); {len(result['proposals'])} where real Zulu supports another arrangement\nreport: {out / 'rework.md'}")
        for p in result["proposals"]:
            print(f"  {p['id']} [{p['unit']}, {p['confidence'] or '?'}] {p['written']}\n      -> {p['better']}\n      why: {p['problem']}")
        return 0
    if args.step == "propose":
        from .dub_agent import native_client_config, new_agent_client

        audit = json.loads((out / "audit.json").read_text(encoding="utf-8"))
        result = propose_lessons(audit, new_agent_client(native_client_config()), max_calls=args.max_calls)
        (out / "lessons_proposed.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{len(result['proposals'])} proposals from {result['units_read']} units in {result['usage']['calls']} model calls ({result['usage']['prompt_tokens']} prompt tokens): {out / 'lessons_proposed.json'}")
        for p in result["proposals"]:
            print(f"  {p['id']} [{p['unit']}, {p['confidence'] or '?'}] {p['written']}\n      problem: {p['problem']}\n      better:  {p['better'] or '-'}")
        return 0
    proposals: dict[str, Any] = {"proposals": []}
    for name in ("lessons_proposed.json", "rework.json"):
        if (out / name).is_file():
            proposals["proposals"] += json.loads((out / name).read_text(encoding="utf-8")).get("proposals", [])
    stored = accept(work_dir, proposals, [i for i in (args.ids or "").split(",") if i.strip()], args.job)
    print(f"{len(stored)} lessons stored for the agent (ear_lessons, source inferred); `python -m mathula_tv.ear_lessons retire` takes one out")
    return 0


if __name__ == "__main__":
    sys.exit(main())
