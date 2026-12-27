"""An independent fidelity judge for the agent's isiZulu.

The scorer measures timing and hard gates; it cannot tell whether the Zulu *means* what the English meant.
This judge is a screen for that, not ground truth. It works in two blind-then-compare passes so the verdict
is not anchored on the English:

1. back-translate: a model sees only the Zulu and writes plain English for it (marking what it cannot read);
2. compare: a model sees the source English, the back-translation and the Zulu, and scores meaning
   preserved 0-3 with typed issues (omission / addition / distortion / unclear).

It is the same model family as the agent, so its errors correlate with the agent's. Treat the output as a
way to rank units for the human reviewers (and, later, calibrate it against their verdicts), never as a
reason to skip them.  The improvement loop reads its counts (``fidelity_summary``): the gate refuses a candidate playbook that adds
more additions, distortions and omissions than the batch it came from, and the reflector sees them next to the timing result.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import zulu_evidence
from .delivery import strip_pauses

CHUNK = 10
GRAMMAR_PARALLEL = 6          # readings of the grammar reader asked at once (one unit each)
ISSUE_KINDS = ("omission", "addition", "distortion", "unclear")

BACK_TRANSLATE_PROMPT = """\
You translate isiZulu news speech into plain, literal English so a reviewer can see exactly what the Zulu says.
You are NOT given the original English: do not guess it, do not smooth over problems, do not add what is not
there. Keep every name, number and date as written. If a word or phrase is not understandable, write [unclear]
in its place.
Reply with JSON only: {"items":[{"id":"...","english":"..."}]} with one entry per input id.
"""

COMPARE_PROMPT = """\
You check whether an isiZulu dub preserves the meaning of the English it was made from.
For each item you get: the SOURCE English, the DUB (isiZulu) and BACK (a blind English back-translation of the
dub). Judge meaning, not word order: a good dub may reorder, merge or retell, but must not lose, add or change
facts, who did what, negation, quantities, names, dates or attitude.
Score meaning_preserved:
  3 = same meaning, nothing material lost or added
  2 = same facts, minor nuance or emphasis lost
  1 = a material omission, addition or distortion
  0 = wrong or unrelated meaning
List each problem in issues as {"kind":"omission|addition|distortion|unclear","detail":"<=20 words"}.
Spoken delivery may legitimately drop filler ("um", repeated words); do not count that. Be strict about facts.
This is news editing: courtesy closers (thanks, agreement, respect), connectives, discourse words and paraphrase are not
added facts and are not issues. A lesser detail left out while the core meaning holds scores 2, not 1; a new fact scores 1.
When the speaker plainly says a wrong name and the dub uses the person meant (the rest of the clip shows who), that is correct, not an error.
A claim made bigger or smaller is a distortion: 'some' become 'all', 'linked to' become 'belonging to', a mere possibility ('may have taken') become a fact ('took'). 'we could link' means 'we were able to link', and 'linked' is right for it.
Leaving out that someone only believes, thinks or alleges a thing turns it into a fact: a distortion.
Reply with JSON only: {"items":[{"id":"...","meaning_preserved":0-3,"issues":[...]}]} with one entry per input id.
"""

FOREIGN_PROMPT = """\
You read isiZulu text spoken by a Zulu voice that reads every word with Zulu letter rules, so English words kept inside it come out
wrong unless someone checks them. For each item list every English (or other non-Zulu) word or name the Zulu keeps as it is, in
whatever form it has: bare ("medical aid"), with a hyphen prefix ("ne-medical"), or with a Zulu prefix written straight onto it
("weScience", "iScience", "NeTechnology", "MaFighter"). Give "written" exactly as it appears in the text (the whole token) and
"english" as the bare English word, and "kind": "word" for an ordinary English word ("medical", "science", "benefit") or "name" for
the name of a person, place, party or organisation, or an acronym ("Malema", "Nkomazi", "EFF", "Leopard Creek"), a title or form of
address ("Fighters", "Commander"), a numbered label ("Ward 11"), or a month, weekday or date ("November", "Monday"): names are handled
elsewhere, from the speaker's audio, and an English listener cannot judge a South African name; dates stay English by design. Do not list ordinary isiZulu words, nor
English words that are fully adapted into Zulu spelling ("isikole", "ibhasi"), nor numbers.
For an ordinary English word (kind "word") also give "zulu": the word everyday isiZulu speakers use for it, if there is one, a native word
or an established loanword ("science" -> "isayensi", "technology" -> "ubuchwepheshe", "billion" -> "ibhiliyoni", "bus" -> "ibhasi"), written
without any prefix the sentence adds ("sayensi" is not it: give "isayensi"). Give "" when Zulu has no everyday word for it, and always for a name.
Reply with JSON only: {"items":[{"id":"...","words":[{"written":"...","english":"...","kind":"word|name","zulu":"..."}]}]} with one entry per input id.
"""

GRAMMAR_PROMPT = """\
You are an editor of isiZulu that will be SPOKEN in a news broadcast by a synthetic voice that reads it with Zulu letter rules. Each item is ONE sentence of a dub: "zulu" is the sentence, "english" is what the speaker said
in the passage it comes from (the sentence carries only part of it), and "glossary", when given, holds the names and terms of this story.
THE TEST for every complaint: does a listener come away with the speaker's basic message? Nobody hears a broadcast word for word: they take the sense of it and pass that on. Be excellent at that and nothing finer. A different
word or form, a textbook rule real speakers do not keep, or a small slip a listener passes over without noticing is NOT a fault.
- "grammar": the listener would come away with a different message (who did what to whom; the thing made where the doer is meant; "itself" where "them" is meant) or would be thrown and lose the thread. Where a concord
  or a passive decides who did what, check it.
- "fused": a stretch that is hard to say in one breath and gets rushed: a run of names followed directly by a conjunction or another noun, heavy consonant clusters stacked together
  ("u-Ayanda Nyathi nentatheli ephezulu": two names and "na-" run into one phrase), a long chain of words with no place to breathe, above all a long verb-noun followed by an adverb and an
  adjective in one phrase ("ukungaziphathi kahle okubucayi": the voice takes the chain for one long compound and clips the syllables in its middle, so "kahle" is lost). A comma, a different order,
  splitting the chain into two phrases or a relative clause fixes it.
An English name kept after a Zulu prefix with a hyphen (i-ANC, ne-Impendle, we-Municipal Systems Act) is deliberate: it is how the voice is told to say the name as the speaker does. Never suggest a
  native spelling for it or removing the hyphen; flag only a wrong prefix before it.
The reader is a synthetic voice and the audience is general listeners, not an expert Zulu speaker: also flag, as "fused", dense constructions the voice cannot improvise and give a plain rewrite in two simple phrases.
For each, give "phrase" exactly as it is written in the text (a few words, never the whole sentence), "kind" ("grammar" or "fused"), "problem" (one short sentence: for grammar, what the listener would take it to
mean or why it sounds wrong) and "fix": the same phrase rewritten in natural isiZulu with the same meaning. Every name, number and date must stay exactly as written, and a fix must not add facts or drop any. Report
only real problems, at most four per item, and nothing for a sentence that reads well. You are an opinion for the writer, who decides.
Reply with JSON only: {"items":[{"id":"...","issues":[{"phrase":"...","kind":"grammar|fused","problem":"...","fix":"..."}]}]} with one entry per input id.
"""

GRAMMAR_CONFIRM_PROMPT = """\
A first reader complained about a phrase in one sentence of an isiZulu news dub and proposed a change. Decide whether the change is needed. Each item gives what the speaker said in the passage (english), the sentence
(zulu), the phrase, the proposed fix, the complaint and, when known, zulu_in_real_text for the words the fix takes out and puts in.
First say what a listener takes the phrase AS WRITTEN to mean, then what the fix would mean. Listeners never hear a broadcast word for word: they take the basic message. DROP the complaint when they get the same
basic message from the phrase as written, even if a textbook would mark it: a preference, another way of saying the same thing, or a slip that passes unnoticed is not a fault. KEEP it only when the listener would
take a different message from the written phrase, or would be thrown by it and lose the thread. A count says a form exists, never what it means here.
Reply with JSON only: {"items":[{"id":"...","means_as_written":"...","fix_means":"...","verdict":"keep|drop"}]} with one entry per input id.
"""

REGISTER_PROMPT = """You compare how FORCEFULLY an English speaker says something with how its isiZulu dub says it. For each item you get the English the speaker said ("english") and the Zulu dub ("zulu").
Meaning has been checked elsewhere; you look only at what makes the speaker sound direct, accusing, blunt, hesitant or formal. Find the places where the Zulu is SOFTER, MORE ABSTRACT or more formal than the English, and only those:
- "quote": the speaker QUOTES words ("You ask her, 'What is your relationship?'") and the dub reports them ("umbuza ukuthi ...") so the quoted voice is lost.
- "person": "you" or "I" became an impersonal or passive construction ("you don't probe" -> "akuphenywa"; "what was the point of you having that discussion" -> "kumele kuphakame umbuzo").
- "punch": a short blunt sentence or tag ("And that's all you get.", "That's not the question you ask.") was dropped, joined into a longer sentence or turned into a hedge ("kubonakala sengathi ...", "mhlawumbe").
- "hedge": a softener was added that the speaker did not say ("it seems", "perhaps", a polite particle).
Do not flag what the dub had to cut to fit, unless what is left is softer than what was cut. Give "english" (the exact English words), "zulu" (the exact Zulu words that carry it, or "" when it was dropped), "shift" (one of quote, person,
punch, hedge) and "fix": the same stretch written with the English speaker's force, short and in natural isiZulu. At most three per item, and nothing for a dub that hits as hard as the English. You are an opinion for the writer.
Reply with JSON only: {"items":[{"id":"...","issues":[{"english":"...","zulu":"...","shift":"quote|person|punch|hedge","fix":"..."}]}]} with one entry per input id.
"""

CONFIRM_PROMPT = """A reviewer flagged each item below as losing material meaning. Check that claim strictly; flags are often wrong,
especially on long units, where a dub that follows the source clause by clause gets described as "adding"
things that the source already says.
For each item re-read SOURCE, DUB and BACK. List only problems you can prove with exact words:
  {"kind":"omission|distortion|addition","source_quote":"<exact words copied from SOURCE>",
   "dub_quote":"<exact words copied from BACK showing what the dub says instead, or empty for an omission>","detail":"<=20 words"}
An omission needs a source_quote that the dub genuinely does not carry; a distortion needs both quotes; an addition
needs a dub_quote that the source does not support. Retelling, reordering and dropping filler are not problems.
Then score meaning_preserved 0-3 as before (3 = nothing material lost). If you cannot quote a real problem, score 2 or 3.
Reply with JSON only: {"items":[{"id":"...","meaning_preserved":0-3,"issues":[...]}]}
"""


HEARD_PROMPT = """You are a listener of an isiZulu news broadcast. Each item is one sentence (dub) and nothing else. Say in plain English what you take from it, as its words have it: who did what to whom and for whose
benefit. Do not guess what the speaker must have meant; where the words make no sense or could be taken two ways, say so.
Reply with JSON only: {"items":[{"id":"...","listener_takes":"..."}]} with one entry per input id."""

MESSAGE_PROMPT = """You check whether a listener of a news dub got the talking point. Each item gives source (what the speaker said), sometimes talking_point (what it gets across) and listener_takes: what someone who heard
only the isiZulu took from it. Nobody hears a broadcast word for word: a dropped detail, another word or another order is fine when the point comes through. Who does what to whom, and for whose benefit, is the point.
meaning_preserved: 3 = the listener got it; 2 = they got it, but something the point depends on is missing; 1 = they took a different point or could not follow; 0 = nothing came through.
Give issues only for what changes the point, each {"kind":"omission|distortion|addition","detail":"<=20 words"}.
Reply with JSON only: {"items":[{"id":"...","meaning_preserved":0-3,"issues":[...]}]} with one entry per input id."""


def _norm(text: str) -> str:
    return re.sub(r"[^\w]+", " ", str(text or "").lower()).strip()


def _grounded(issue: Mapping[str, Any], source: str, back: str) -> bool:
    """A confirmed issue must quote real words: the source quote from the source, the dub quote from the dub's reading."""
    kind, sq, dq = issue.get("kind"), _norm(issue.get("source_quote")), _norm(issue.get("dub_quote"))
    if kind == "omission":
        return bool(sq) and sq in _norm(source)
    if kind == "distortion":
        return bool(sq) and sq in _norm(source) and bool(dq) and dq in _norm(back)
    if kind == "addition":
        return bool(dq) and dq in _norm(back)
    return False


def _parse_items(text: str) -> dict[str, dict[str, Any]]:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip())
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {}
    items = data.get("items") if isinstance(data, dict) else None
    return {str(i["id"]): i for i in items or [] if isinstance(i, dict) and "id" in i}


def _call_all(client: Any, system: str, payload: Sequence[Mapping[str, Any]], usage: dict[str, int]) -> dict[str, dict[str, Any]]:
    """``_call``, and the items the reply left out are asked again in halves: an unreadable batch is not a clean bill."""
    found = _call(client, system, payload, usage)
    missing = [item for item in payload if str(item["id"]) not in found]
    if missing and len(payload) > 1:
        half = max(1, len(missing) // 2)
        for part in (missing[:half], missing[half:]):
            if part:
                found.update(_call_all(client, system, part, usage))
    return found


def _with_real_text(system: str, payload: Sequence[Mapping[str, Any]]) -> tuple[str, Sequence[Mapping[str, Any]]]:
    """The grammar reader is shown what real isiZulu says of the words it is reading (zulu_evidence); with no resources nothing changes."""
    evidence = zulu_evidence.shared() if system == GRAMMAR_PROMPT else None
    if evidence is None:
        return system, payload
    try:
        given = [{**item, **({zulu_evidence.KEY: found} if (found := evidence.of([item.get("zulu", "")])) else {})} for item in payload]
    except Exception:          # noqa: BLE001 - a reading without counts beats no reading
        return system, payload
    return (system + "\n" + zulu_evidence.NOTE, given) if any(zulu_evidence.KEY in item for item in given) else (system, payload)


def _counts_for_fix(phrase: str, fix: str) -> dict[str, Any]:
    """What real isiZulu says of the words a fix takes out and puts in, so that the writer sees both before applying it."""
    evidence = zulu_evidence.shared()
    if evidence is None:
        return {}
    before, after = zulu_evidence.words_of(phrase), zulu_evidence.words_of(fix)
    try:
        found = evidence.of([phrase, fix])
    except Exception:          # noqa: BLE001
        return {}
    changed = {w: {k: v for k, v in found[w].items() if k != "example"} for w in found if (w in before) != (w in after)}
    return {zulu_evidence.KEY: changed} if changed else {}


def _call(client: Any, system: str, payload: Sequence[Mapping[str, Any]], usage: dict[str, int]) -> dict[str, dict[str, Any]]:
    system, payload = _with_real_text(system, payload)
    response = client.complete(
        [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(list(payload), ensure_ascii=False)}],
        json_mode=True, max_output_tokens=32000)          # the model's thinking counts against this: at 8000 a batch of ten came back empty
    for key in ("prompt_tokens", "completion_tokens"):
        usage[key] = usage.get(key, 0) + int((response.get("usage") or {}).get(key) or 0)
    message = (response.get("choices") or [{}])[0].get("message") or {}
    return _parse_items(message.get("content") or "")


def _sentences_of(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.?!])\s+", strip_pauses(str(text or ""))) if s.strip()]


def grammar_issues(client: Any, items: Sequence[Mapping[str, Any]], usage: dict[str, int], *, chunk: int = CHUNK) -> dict[str, list[dict[str, str]]]:
    """The phrases a model finds hard to say or ungrammatical in each (english, zulu[, glossary]) item: {id: [{phrase, kind, problem, fix}]}.  Text only.

    Each SENTENCE is read by itself (read as one long unit, a clip's passive without its doer was missed three times of three), and a "grammar" complaint is looked at again with the counts of what its fix
    changes: it stays only when a listener would take the written phrase to mean something else or would hear a mistake.  (``chunk`` is no longer used: the sentences are the calls.)"""
    jobs: list[tuple[str, dict[str, str]]] = []
    for item in items:
        glossary = item.get("glossary")
        extra = {"glossary": json.dumps(glossary, ensure_ascii=False)[:4000]} if glossary else {}
        for sentence in _sentences_of(item.get("zulu")):
            jobs.append((str(item["id"]), {"id": str(item["id"]), "english": str(item.get("english") or ""), "zulu": sentence, **extra}))

    def read(job: tuple[str, dict[str, str]]) -> tuple[list[dict[str, str]], dict[str, int]]:
        spent: dict[str, int] = {}
        payload = job[1]
        answers = _call(client, GRAMMAR_PROMPT, [payload], spent)
        if payload["id"] not in answers:          # a reply that cannot be read is not a clean bill: asked once more, and said when it stays unread
            answers = _call(client, GRAMMAR_PROMPT, [payload], spent)
            if payload["id"] not in answers:
                spent["sentences_unread"] = spent.get("sentences_unread", 0) + 1
        issues: list[dict[str, str]] = []
        for issue in (answers.get(payload["id"]) or {}).get("issues") or []:
            if isinstance(issue, dict) and str(issue.get("phrase") or "").strip() and str(issue.get("fix") or "").strip():
                kind = "fused" if str(issue.get("kind") or "").strip().lower() == "fused" else "grammar"
                phrase, fix = str(issue["phrase"]).strip()[:120], str(issue["fix"]).strip()[:200]
                issues.append({"phrase": phrase, "kind": kind, "problem": str(issue.get("problem") or "").strip()[:200], "fix": fix, **_counts_for_fix(phrase, fix)})
        issues = issues[:4]
        asked = [{**payload, "id": str(n), "phrase": i["phrase"], "fix": i["fix"], "complaint": i["problem"], **({zulu_evidence.KEY: i[zulu_evidence.KEY]} if zulu_evidence.KEY in i else {})}
                 for n, i in enumerate(issues) if i["kind"] == "grammar"]
        if asked:
            verdicts = _call(client, GRAMMAR_CONFIRM_PROMPT, asked, spent)          # no answer for an item keeps it: silence is not a verdict
            dropped = {key for key, v in verdicts.items() if str(v.get("verdict") or "").strip().lower() == "drop"}
            issues = [i for n, i in enumerate(issues) if i["kind"] != "grammar" or str(n) not in dropped]
        return issues, spent

    found: dict[str, list[dict[str, str]]] = {str(item["id"]): [] for item in items}
    if jobs:          # the readings are independent, so they are asked side by side
        with ThreadPoolExecutor(max_workers=max(1, min(GRAMMAR_PARALLEL, len(jobs)))) as pool:
            for (key, _), (issues, spent) in zip(jobs, pool.map(read, jobs)):
                found[key] += issues
                for name, value in spent.items():
                    usage[name] = usage.get(name, 0) + value
    return found


def register_issues(client: Any, items: Sequence[Mapping[str, str]], usage: dict[str, int], *, chunk: int = CHUNK) -> dict[str, list[dict[str, str]]]:
    """Where the Zulu is softer than the English the speaker said (a quote reported, "you" made impersonal, a blunt sentence dropped or hedged): {id: [{english, zulu, shift, fix}]}.  Text only."""
    found: dict[str, list[dict[str, str]]] = {}
    for start in range(0, len(items), chunk):
        part = [{"id": str(item["id"]), "english": str(item.get("english") or ""), "zulu": strip_pauses(str(item.get("zulu") or ""))} for item in items[start:start + chunk]]
        answers = _call(client, REGISTER_PROMPT, part, usage)
        for item in part:
            issues = []
            for issue in (answers.get(item["id"]) or {}).get("issues") or []:
                shift = str(issue.get("shift") or "").strip().lower() if isinstance(issue, dict) else ""
                if shift in {"quote", "person", "punch", "hedge"} and str(issue.get("english") or "").strip() and str(issue.get("fix") or "").strip():
                    issues.append({"english": str(issue["english"]).strip()[:160], "zulu": str(issue.get("zulu") or "").strip()[:160], "shift": shift, "fix": str(issue["fix"]).strip()[:240]})
            found[item["id"]] = issues[:3]
    return found


def _clean_issues(raw: Any) -> list[dict[str, str]]:
    issues = []
    for issue in raw if isinstance(raw, list) else []:
        if isinstance(issue, dict):
            kind = str(issue.get("kind", "")).lower()
            issues.append({"kind": kind if kind in ISSUE_KINDS else "distortion", "detail": str(issue.get("detail", ""))[:200]})
    return issues


def fidelity_summary(run_dir: Path, *, examples: int = 4) -> dict[str, Any]:
    """What a run's ``judge.json`` says in counts: units judged, the share fully faithful, the issues by kind, and a few examples; {} when the run has
    no verdicts.  Seven runs of one clip carried 7 to 12 additions each whatever the playbook, so a count of the issues is the number to compare."""
    path = Path(run_dir) / "judge.json"
    if not path.is_file():
        return {}
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return {}
    verdicts = [v for v in document.get("verdicts") or [] if isinstance(v, dict)]
    if not verdicts:
        return {}
    kinds = {kind: 0 for kind in ISSUE_KINDS}
    shown: list[str] = []
    for verdict in verdicts:
        for issue in verdict.get("issues") or []:
            kind = issue.get("kind") if issue.get("kind") in kinds else "distortion"
            kinds[kind] += 1
            if len(shown) < examples and kind in ("addition", "distortion", "omission"):
                shown.append(f"{kind}: {str(issue.get('detail', ''))[:110]}")
    summary = document.get("summary") or {}
    return {"units": len(verdicts), "faithful_pct": summary.get("pct_units_fully_faithful"), "issues": sum(kinds.values()),
            **{f"{kind}s": count for kind, count in kinds.items()}, "examples": shown}


def judge_units(client: Any, units: Sequence[Mapping[str, str]], *, chunk: int = CHUNK) -> dict[str, Any]:
    """Judge ``units`` ({"id","source","dub"}). Returns per-unit verdicts plus the token cost."""
    usage: dict[str, int] = {}
    verdicts: list[dict[str, Any]] = []
    units = [{**u, "dub": strip_pauses(u["dub"])} for u in units]       # ~pause800 is a direction to the voice, not part of the meaning
    for start in range(0, len(units), chunk):
        part = units[start:start + chunk]
        back = _call_all(client, BACK_TRANSLATE_PROMPT, [{"id": u["id"], "zulu": u["dub"]} for u in part], usage)
        compared = _call_all(client, COMPARE_PROMPT, [
            {"id": u["id"], "source": u["source"], "dub": u["dub"], "back": (back.get(u["id"]) or {}).get("english", "")}
            for u in part], usage)
        doubtful = [u for u in part if (compared.get(u["id"]) or {}).get("meaning_preserved") in (0, 1)]
        confirmed = _call(client, CONFIRM_PROMPT, [
            {"id": u["id"], "source": u["source"], "dub": u["dub"], "back": (back.get(u["id"]) or {}).get("english", "")}
            for u in doubtful], usage) if doubtful else {}
        for u in doubtful:
            second = confirmed.get(u["id"]) or {}
            proven = [i for i in second.get("issues") or [] if isinstance(i, dict)
                      and _grounded(i, u["source"], (back.get(u["id"]) or {}).get("english", ""))]
            if second.get("meaning_preserved") in (0, 1) and proven:
                compared[u["id"]] = {**second, "issues": proven}
            else:                                         # not provable with quotes: a doubt, not a defect
                compared[u["id"]] = {"meaning_preserved": 2, "issues": compared[u["id"]].get("issues"), "unconfirmed": True}
        for u in part:
            result = compared.get(u["id"])
            score = result.get("meaning_preserved") if result else None
            verdicts.append({
                "id": u["id"], "source": u["source"], "dub": u["dub"],
                "back_translation": (back.get(u["id"]) or {}).get("english"),
                "meaning_preserved": int(score) if isinstance(score, (int, float)) and 0 <= score <= 3 else None,
                "issues": _clean_issues(result.get("issues") if result else None),
                **({"unconfirmed": True} if result and result.get("unconfirmed") else {}),
            })
    return {"verdicts": verdicts, "summary": summarise(verdicts), "usage": usage}


def foreign_words(client: Any, texts: Sequence[str], usage: dict[str, int], *, chunk: int = CHUNK) -> list[dict[str, str]]:
    """The English words a model finds kept inside ``texts`` (isiZulu), each as {"written", "english"}. Text only: no audio, no source."""
    found: dict[tuple[str, str], dict[str, str]] = {}
    for start in range(0, len(texts), chunk):
        part = [{"id": str(start + i), "zulu": strip_pauses(text)} for i, text in enumerate(texts[start:start + chunk])]
        for item in _call(client, FOREIGN_PROMPT, part, usage).values():
            for word in item.get("words") or []:
                if isinstance(word, dict) and str(word.get("written") or "").strip() and str(word.get("english") or "").strip():
                    written, english = str(word["written"]).strip(), str(word["english"]).strip()
                    kind = "name" if str(word.get("kind") or "").strip().lower() == "name" else "word"
                    zulu = "" if kind == "name" else str(word.get("zulu") or "").strip()
                    found.setdefault((written.casefold(), english.casefold()), {"written": written, "english": english, "kind": kind, "zulu": zulu})
    return list(found.values())


class UnitJudge:
    """A judge that remembers its verdicts, keyed by the exact (source, dub) text pair.

    The judge is a sampled model, so asking twice can give different scores. Inside one run the agent
    resubmits mostly-unchanged units; re-judging them would turn that noise into a moving target the agent
    chases. With the cache a unit keeps its verdict until its text changes, and only changed units cost tokens.
    """

    def __init__(self, client: Any, *, chunk: int = CHUNK) -> None:
        self.client, self.chunk = client, chunk
        self._cache: dict[str, dict[str, Any]] = {}
        self.usage: dict[str, int] = {}

    @staticmethod
    def _key(unit: Mapping[str, str]) -> str:
        return hashlib.sha1(f"{unit['source']}\x00{unit['dub']}".encode("utf-8")).hexdigest()

    def message(self, units: Sequence[Mapping[str, str]]) -> list[dict[str, Any]]:
        """Whether a listener gets the talking point of each (id, source, dub[, talking_point]) unit: verdicts shaped as ``judge``'s.  The isiZulu is heard first WITHOUT the English (read beside it, the model filled in
        what was meant and passed a sentence that turned who was protected around), and what was heard is then compared."""
        cache = self.__dict__.setdefault("_message", {})
        keyed = {str(u["id"]): hashlib.sha1(f"{u.get('source')}\x00{u.get('dub')}".encode("utf-8")).hexdigest() for u in units}
        fresh = [u for u in units if keyed[str(u["id"])] not in cache]
        size = max(self.chunk, 60)          # a clip's sentences in one call, not ten at a time one after the other
        for start in range(0, len(fresh), size):
            part = fresh[start:start + size]
            heard = _call_all(self.client, HEARD_PROMPT, [{"id": u["id"], "dub": u["dub"]} for u in part], self.usage)
            found = _call_all(self.client, MESSAGE_PROMPT, [{**{k: v for k, v in u.items() if k != "dub"}, "listener_takes": str(heard[str(u["id"])].get("listener_takes") or "")} for u in part if str(u["id"]) in heard], self.usage)
            for u in part:
                if str(u["id"]) in found:          # an item with no verdict is left unread, which the caller says, never counted as passed
                    cache[keyed[str(u["id"])]] = {**found[str(u["id"])], "listener_takes": heard[str(u["id"])].get("listener_takes")}
        return [{**cache[keyed[str(u["id"])]], "id": str(u["id"])} for u in units if keyed[str(u["id"])] in cache]

    def grammar(self, units: Sequence[Mapping[str, str]]) -> dict[str, list[dict[str, str]]]:
        """The phrases to polish in each (id, english, zulu) unit: one model call per ten new units, and a unit keeps its answer until its text changes (a sampled model would otherwise move the target)."""
        cache = self.__dict__.setdefault("_grammar", {})
        keyed = {str(u["id"]): hashlib.sha1(f"{u.get('english')}\x00{u.get('zulu')}".encode("utf-8")).hexdigest() for u in units}
        fresh = [u for u in units if keyed[str(u["id"])] not in cache]
        if fresh:
            read = grammar_issues(self.client, fresh, self.usage, chunk=1)          # one reading per unit, asked side by side
            for u in fresh:
                cache[keyed[str(u["id"])]] = read.get(str(u["id"]), [])
        return {str(u["id"]): cache.get(keyed[str(u["id"])], []) for u in units}

    def register(self, units: Sequence[Mapping[str, str]]) -> dict[str, list[dict[str, str]]]:
        """Where each (id, english, zulu) unit is softer than the English: one model call per new unit, and a unit keeps its answer until its text changes."""
        cache = self.__dict__.setdefault("_register", {})
        keyed = {str(u["id"]): hashlib.sha1(f"{u.get('english')}\x00{u.get('zulu')}".encode("utf-8")).hexdigest() for u in units}
        for u in units:
            if keyed[str(u["id"])] not in cache:
                cache[keyed[str(u["id"])]] = register_issues(self.client, [u], self.usage, chunk=1).get(str(u["id"]), [])
        return {str(u["id"]): cache.get(keyed[str(u["id"])], []) for u in units}

    def foreign_words(self, texts: Sequence[str]) -> list[dict[str, str]]:
        """English words kept in the Zulu texts. One model call per ten new texts; a text keeps its answer until it changes."""
        cache = self.__dict__.setdefault("_foreign", {})
        fresh = [t for t in dict.fromkeys(texts) if t not in cache]
        for start in range(0, len(fresh), self.chunk):
            part = fresh[start:start + self.chunk]
            for text in part:
                cache[text] = []
            for word in foreign_words(self.client, part, self.usage, chunk=self.chunk):
                for text in part:
                    if word["written"] in strip_pauses(text):
                        cache[text].append(word)
        merged: dict[tuple[str, str], dict[str, str]] = {}
        for text in texts:
            for word in cache.get(text, []):
                merged.setdefault((word["written"].casefold(), word["english"].casefold()), word)
        return list(merged.values())

    def judge(self, units: Sequence[Mapping[str, str]]) -> list[dict[str, Any]]:
        fresh = {self._key(u): u for u in units if self._key(u) not in self._cache}
        if fresh:
            # Unit ids are only labels for the model; the cache is keyed by text, so two units with equal text share one call.
            labelled = [{"id": key, "source": u["source"], "dub": u["dub"]} for key, u in fresh.items()]
            result = judge_units(self.client, labelled, chunk=self.chunk)
            for verdict in result["verdicts"]:
                if verdict["meaning_preserved"] is not None:        # an unjudged unit is retried next time
                    self._cache[verdict["id"]] = verdict
            for key, value in result["usage"].items():
                self.usage[key] = self.usage.get(key, 0) + value
        out = []
        for unit in units:
            cached = self._cache.get(self._key(unit))
            out.append({**(cached or {"meaning_preserved": None, "issues": [], "back_translation": None}), "id": unit["id"],
                        "source": unit["source"], "dub": unit["dub"]})
        return out


def summarise(verdicts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    scored = [v for v in verdicts if v["meaning_preserved"] is not None]
    words = lambda v: max(1, len(str(v["source"]).split()))  # noqa: E731 - weight by how much speech a unit carries
    total = sum(words(v) for v in scored)
    return {
        "units": len(verdicts), "unjudged": len(verdicts) - len(scored),
        "mean_score": round(sum(v["meaning_preserved"] for v in scored) / len(scored), 2) if scored else None,
        "word_weighted_mean": round(sum(v["meaning_preserved"] * words(v) for v in scored) / total, 2) if total else None,
        "pct_units_fully_faithful": round(100 * sum(v["meaning_preserved"] == 3 for v in scored) / len(scored), 1) if scored else None,
        "units_with_material_problems": [v["id"] for v in scored if v["meaning_preserved"] <= 1],
    }


def units_from_scorecard(run_dir: Path) -> list[dict[str, str]]:
    card = json.loads((Path(run_dir) / "scorecard.json").read_text(encoding="utf-8"))
    return [{"id": str(g["group_id"]), "source": g["source_text"], "dub": g["spoken_text"]}
            for g in card["groups"] if g.get("source_text") and g.get("spoken_text")]


def judge_run(client: Any, run_dir: Path) -> dict[str, Any]:
    result = judge_units(client, units_from_scorecard(run_dir))
    (Path(run_dir) / "judge.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mathula_tv.dub_judge")
    parser.add_argument("--run", required=True, help="run id, e.g. base-v2")
    parser.add_argument("--clip", required=True)
    parser.add_argument("--repeats", type=int, nargs="+", default=[1, 2, 3])
    args = parser.parse_args(argv)

    from .config import load_settings
    from .dub_agent import native_client_config, new_chat_client
    from .experience_store import ExperienceStore

    store = ExperienceStore(load_settings().work_dir)
    client = new_chat_client(native_client_config())
    for repeat in args.repeats:
        run_dir = store.repeat_dir(args.run, args.clip, repeat)
        if not (run_dir / "scorecard.json").is_file():
            print(f"r{repeat}: no scorecard, skipped")
            continue
        result = judge_run(client, run_dir)
        print(f"r{repeat}: {json.dumps(result['summary'], ensure_ascii=False)} tokens={result['usage']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
