"""Repair the language of the writer's script BEFORE any voice is drawn: text only, at most ``ROUNDS`` rounds (2026-12-27).

    python -m mathula_tv.language_repair --job <job id> --run <run id> [--report-only]

The user: repairs were kept small because each one cost an OmniVoice finish and the lengths moved under it; a loop that only reads and writes text does not.  Each round

1. reads the script for faults: agreement and word-form slips, one sentence a call, with what real isiZulu writes of the words (the reviewer told to pass what a listener passes over caught 0 of 60
   planted agreement errors, a reading for these alone 57 of 60), each report then upheld or thrown out by an examiner that has to name the broken rule; meaning (meaning_read: one call hears the isiZulu without the English, one compares); a sentence cut at a unit edge and a phrase
   said over and over (script_checks);
2. has each faulty unit repaired as exact replacements, inside the unit's length and with its figures and hyphenated names kept;
3. reads the changed unit again and keeps the change only when it has fewer faults and no more meaning faults than before.

Both readers and the repair read the English the writer wrote from.  Where the restoration changed a word the recogniser heard ("leave" to "enter", job 9863fa63) no repair chooses between them: it is
listed for a person.  Nothing is spoken here.  The finish makes ``<run>-lr`` when anything changed (``output/repaired_run.txt``); ``output/language_repair.json`` says what was changed and what is left.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from . import meaning_read, script_checks
from .dub_judge import _call, _call_all

REPORT = "language_repair.json"
ROUNDS = 2
ROOM = 20          # how much text weight a unit may grow or shrink by (15 is about a second): the writer fitted it to its window at the length it had
SIDE_BY_SIDE = 8
_DIGITS = re.compile(r"\d+")
_NAMES = re.compile(r"\b[a-z]{1,4}-[A-Z][A-Za-z']*")          # an English name behind its Zulu prefix (i-ANC, ku-John): how the voice is told to say it
_SPLIT_DATE = re.compile(r"\b([A-Za-z]*?)([Mm]hla)\s+(?:ka|zingama|zingu|ziyi|zi)\s?-?\s?(3[01]|[12]\d|[1-9])\b(?!\s+ku[A-Z])")


def one_word_dates(text: str) -> str:
    """A day without its month as one word, "ngomhlaka-31" (the user, 2026-12-27): the voice splits "ngomhla ka-31" in two and drags the figure of "mhla zingama-31".  A day with its month is left."""
    return _SPLIT_DATE.sub(lambda m: f"{m.group(1)}{m.group(2)}ka-{m.group(3)}", text)


PAIR_PROMPT = """\
You check isiZulu that a synthetic voice will read in a news dub. Each item is one sentence ("zulu") with the English of the passage it comes from ("english").
Look ONLY at words that stand together or depend on each other, one pair at a time: a noun and its possessive, adjective, relative or demonstrative; the subject and object concords of a verb against the nouns they stand for,
also when the noun stands sentences earlier in the passage; the form a word takes after the one before it (kanye na-, ngenxa ya-, locatives); and two words no Zulu speaker would put together. Report every pair that does not fit,
also a small one a listener might pass over. Do not report style, a word you would merely have chosen differently, English names kept behind a hyphenated prefix, or how figures are written.
When "zulu_in_real_text" is given: a form real news writes often is not a fault by its form alone, though it can still disagree with THIS sentence.
Reply with JSON only: {"items":[{"id":"...","issues":[{"phrase":"the words exactly as written","problem":"one short sentence","fix":"the same words corrected"}]}]} with one entry per input id, and empty issues when the pairs fit."""

# The pair reading alone reported something in 20 of 120 untouched sentences (10 of them false); a second pass that has to name the broken rule left 6 (2 false) and still caught 114 of 120 planted errors (2026-12-27).
# It is given no news counts: with them it caught no more, and with per-word counts it upheld more false reports.
EXAMINE_PROMPT = """\
You are an examiner of isiZulu grammar. A first reader says that some words in one sentence of a news script are wrong. Readers often report forms that are correct. For each item decide whether the sentence as written really is wrong.
First name the word that governs the reported one, its noun class (or the person it stands for, which may take class 1 concords), and the form that rule requires; then compare it with what is written. It is wrong only when what is written
breaks a rule of isiZulu grammar or is not an isiZulu word. A form that isiZulu news also writes, an agreement with the meaning (a person, a group of people) in place of the noun's class, and a choice of style are not wrong.
Reply with JSON only: {"items":[{"id":"...","rule":"one short sentence","wrong":true or false}]} with one entry per input id."""

REPAIR_PROMPT = """\
You are the editor of an isiZulu news dub, before it is voiced. Each item is one unit: "english" (what the speaker said), "zulu" (the script), "before" and "after" (the units around it), "faults" (what readers found in it).
Mend every fault with the fewest changes, as exact replacements. "old" is copied exactly from "zulu" and long enough to stand there once; "new" takes its place.
Say what the speaker said and meant: no fact added or dropped, an act and its strength as spoken, a plain slip of the speaker's mended to what they meant. Where the speaker's sentence carries on into the next unit, end with a
comma and leave no word pointing at what is not yet said. Keep names, figures and English names behind hyphenated prefixes exactly. Change nothing that has no fault. The unit must stay about as long: where you add words,
take out a filler or a repeat from the same unit. A complaint you judge to be no fault: leave that text as it is.
An English frame phrase that carries nothing ("that on its own") is left out, never carried over ("lokho ngokwakho" is heard as "that by yourself"). Never invent a word; use one isiZulu speakers use.
Reply with JSON only: {"items":[{"id":"...","edits":[{"old":"...","new":"..."}]}]} with one entry per input id."""


def restoration_changes(segments: Sequence[Mapping[str, Any]]) -> dict[str, list[str]]:
    """{segment id: where the restored English says another word than the recogniser heard}.  Only a swapped word or an added or removed "not": spelling, punctuation and near spellings are restoration's work."""
    found: dict[str, list[str]] = {}
    for segment in segments:
        heard = re.findall(r"[a-z']+", str(segment.get("source_text") or "").lower())
        restored = re.findall(r"[a-z']+", str(segment.get("restored_text") or "").lower())
        if not heard or not restored:
            continue
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, heard, restored, autojunk=False).get_opcodes():
            old, new = heard[i1:i2], restored[j1:j2]
            negation = {"not", "no", "never"} & set(old + new) and tag in ("insert", "delete")
            swapped = tag == "replace" and len(old) == len(new) == 1 and min(len(old[0]), len(new[0])) >= 4 and difflib.SequenceMatcher(None, old[0], new[0]).ratio() < 0.5
            if negation or swapped:
                found.setdefault(str(segment.get("segment_id")), []).append(f"heard \"{' '.join(old)}\", restored \"{' '.join(new)}\"")
    return found


def _weight(text: str) -> int:
    from .speech_density import text_weight

    return text_weight(text)


def apply_edits(text: str, edits: Sequence[Mapping[str, Any]]) -> tuple[str, list[str]]:
    """(the text with every replacement that stands there once, why the others were not made)."""
    out, problems = text, []
    for edit in edits:
        old, new = str(edit.get("old") or ""), str(edit.get("new") or "")
        if not old or old == new:
            continue
        if out.count(old) != 1:
            problems.append(f"\"{old}\" stands {out.count(old)} times")
        else:
            out = out.replace(old, new)
    return out, problems


def guard(old: str, new: str, grown: int) -> str:
    """Why a changed sentence may not stand, or "": no figure and no hyphenated name changes, and the unit (``grown`` text weight so far) stays about as long as it was."""
    if sorted(_DIGITS.findall(new)) != sorted(_DIGITS.findall(old)):
        return "a figure changes"
    if sorted(_NAMES.findall(new)) != sorted(_NAMES.findall(old)):
        return "a name behind a hyphen changes"
    total = grown + _weight(new) - _weight(old)
    if abs(total) > ROOM:
        return f"the length would change by {total:+d} (at most {ROOM} either way)"
    return ""


def _plain(text: str) -> str:
    return " ".join(str(text or "").lower().split()).strip(" .,?!;:…")


def _about(faults: Sequence[Mapping[str, str]], sentences: Sequence[str]) -> list[Mapping[str, str]]:
    """The faults that are about one of these sentences: the words a fault names stand in it, or it stands in them."""
    found = []
    for fault in faults:
        where = _plain(fault.get("where", ""))
        if where and any(where in _plain(s) or (_plain(s) and _plain(s) in where) for s in sentences):
            found.append(fault)
    return found


class Reader:
    """The readings and the repair, over one job's units.  ``client`` reads pairs (the judges' standing level); ``careful`` reads meaning and writes the repairs."""

    def __init__(self, english: Mapping[str, str], client: Any, careful: Any, *, evidence: Any = None, changed: Mapping[str, list[str]] | None = None) -> None:
        self.english, self.client, self.careful, self.evidence = english, client, careful, evidence
        self.changed = changed or {}
        self.usage: dict[str, int] = {}

    def english_of(self, item: Mapping[str, Any]) -> str:
        return " ".join(self.english.get(str(x), "") for x in item.get("source_segment_ids") or []).strip()

    def _pairs(self, item: Mapping[str, Any]) -> list[dict[str, str]]:
        def one(row: tuple[int, str]) -> list[dict[str, str]]:
            n, sentence = row
            payload: dict[str, Any] = {"id": str(n), "english": self.english_of(item), "zulu": sentence}
            if self.evidence is not None:
                try:
                    counts = self.evidence.of([sentence])
                    if counts:
                        payload["zulu_in_real_text"] = counts
                except Exception:          # noqa: BLE001 - a reading without counts beats no reading
                    pass
            spent: dict[str, int] = {}
            answer = _call(self.client, PAIR_PROMPT, [payload], spent).get(str(n)) or {}
            for key, value in spent.items():
                self.usage[key] = self.usage.get(key, 0) + value
            return [{"kind": "agreement", "where": str(i.get("phrase") or ""), "what": str(i.get("problem") or ""), "suggested": str(i.get("fix") or "")}
                    for i in answer.get("issues") or [] if isinstance(i, dict) and str(i.get("phrase") or "").strip() and str(i.get("phrase")) != str(i.get("fix"))]

        def stands(row: tuple[str, dict[str, str]]) -> bool:
            sentence, fault = row
            payload = {"id": "1", "english": self.english_of(item), "zulu": sentence, "reported": fault["where"], "why": fault["what"], "reader_would_write": fault["suggested"]}
            spent: dict[str, int] = {}
            answer = _call(self.careful, EXAMINE_PROMPT, [payload], spent).get("1") or {}
            for key, value in spent.items():
                self.usage[key] = self.usage.get(key, 0) + value
            return answer.get("wrong") is not False          # no answer leaves the report standing

        sentences = list(enumerate(meaning_read.sentences_of(item.get("zulu_text")), 1))
        with ThreadPoolExecutor(SIDE_BY_SIDE) as pool:
            reported = [(sentence, fault) for (_, sentence), found in zip(sentences, pool.map(one, sentences)) for fault in found]
            if self.careful is None:
                return [fault for _, fault in reported]
            return [fault for (_, fault), kept in zip(reported, pool.map(stands, reported)) if kept]

    def _meaning(self, items: Sequence[Mapping[str, Any]], wanted: set[str]) -> dict[str, list[dict[str, str]]]:
        """Meaning faults of the wanted units; each is heard with the unit before it, so that "them" and "that" have something to point at."""
        ids = [str(i.get("item_id")) for i in items]
        near = {n for n, unit in enumerate(ids) if unit in wanted}
        near |= {n - 1 for n in near if n > 0}
        units = [{"id": ids[n], "sentences": meaning_read.sentences_of(items[n].get("zulu_text")), "english": self.english_of(items[n])} for n in sorted(near)]
        units = [u for u in units if u["sentences"]]
        heard = _call_all(self.careful, meaning_read.HEARD_PROMPT, [{"id": u["id"], "sentences": [{"n": n, "zulu": z} for n, z in enumerate(u["sentences"], 1)]} for u in units], self.usage)
        takes = {(u["id"], str(x.get("n"))): str(x.get("takes") or "") for u in units for x in (heard.get(u["id"]) or {}).get("sentences") or [] if isinstance(x, dict)}
        payload = [{"id": u["id"], "english": u["english"], "sentences": [{"n": n, "zulu": z, "heard": takes[(u["id"], str(n))]} for n, z in enumerate(u["sentences"], 1) if takes.get((u["id"], str(n)))]}
                   for u in units if u["id"] in wanted]
        answers = _call_all(self.careful, meaning_read.COMPARE_PROMPT, [p for p in payload if p["sentences"]], self.usage)
        found: dict[str, list[dict[str, str]]] = {}
        for u in units:
            for row in (answers.get(u["id"]) or {}).get("sentences") or []:
                n = str(row.get("n") or "")
                if u["id"] in wanted and str(row.get("weight")) == "2" and n.isdigit() and 0 < int(n) <= len(u["sentences"]):
                    found.setdefault(u["id"], []).append({"kind": "meaning", "where": u["sentences"][int(n) - 1], "what": str(row.get("difference") or "")})
        return found

    def faults(self, items: Sequence[Mapping[str, Any]], wanted: set[str]) -> dict[str, list[dict[str, str]]]:
        meaning = self._meaning(items, wanted)
        out = {str(i.get("item_id")): self._pairs(i) + meaning.get(str(i.get("item_id")), []) for i in items if str(i.get("item_id")) in wanted}
        for cut in script_checks.cut_sentences(items, self.english_of):
            if cut["item_id"] in out:
                out[cut["item_id"]].append({"kind": "cut sentence", "where": cut["zulu_closes_with"], "what": f"the speaker's sentence carries on into the next unit (the English here stops at \"{cut['english_stops_at']}\"), but this closes with a full stop"})
        for often in script_checks.said_often(items):
            for unit in often["units"]:
                if unit in out:
                    out[unit].append({"kind": "repeat", "where": often["phrase"], "what": f"this phrase stands {often['times']} times in the script; a filler carried over from the English is left out"})
        return {unit: found for unit, found in out.items() if found}

    def mend(self, items: Sequence[Mapping[str, Any]], faults: Mapping[str, list[dict[str, str]]], refused: Mapping[str, str] | None = None) -> dict[str, list[Mapping[str, Any]]]:
        ids = [str(i.get("item_id")) for i in items]
        payload = []
        for n, unit in enumerate(ids):
            if unit in faults:
                row = {"id": unit, "english": self.english_of(items[n]), "zulu": str(items[n].get("zulu_text") or ""), "before": str(items[n - 1].get("zulu_text") or "") if n else "",
                       "after": str(items[n + 1].get("zulu_text") or "") if n + 1 < len(items) else "", "faults": faults[unit]}
                doubtful = [line for x in items[n].get("source_segment_ids") or [] for line in self.changed.get(str(x), [])]
                if doubtful:
                    row["leave_these_as_the_script_has_them"] = doubtful
                if refused and unit in refused:          # said why, so the second try is not the first one again
                    row["your_last_repair_was_refused"] = refused[unit]
                payload.append(row)
        answers = _call_all(self.careful, REPAIR_PROMPT, payload, self.usage)
        return {unit: [e for e in (answers.get(unit) or {}).get("edits") or [] if isinstance(e, Mapping)] for unit in faults}


def _score(faults: Sequence[Mapping[str, str]]) -> tuple[int, int]:
    return sum(f["kind"] == "meaning" for f in faults), len(faults)


def better(before: Sequence[Mapping[str, str]], after: Sequence[Mapping[str, str]]) -> bool:
    """Fewer faults of one sort and no more of the other."""
    (m0, n0), (m1, n1) = _score(before), _score(after)
    return m1 <= m0 and n1 <= n0 and (m1, n1) != (m0, n0)


def only_named(old: str, new: str, faults: Sequence[Mapping[str, str]]) -> str:
    """A fault of agreement, a repeat or a cut names its words: only those may change (mending "sikubonile" also turned a correct "kuqeqeshwa" into a wrong form).  A meaning fault frees the sentence."""
    if any(f["kind"] == "meaning" for f in faults):
        return new
    named = {_plain(w) for f in faults for w in str(f.get("where", "")).split()}
    was, now, out = old.split(), new.split(), []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, was, now, autojunk=False).get_opcodes():
        out += now[j1:j2] if tag != "equal" and i2 > i1 and all(_plain(w) in named for w in was[i1:i2]) else was[i1:i2]
    return " ".join(out)


def _changes(old: Sequence[str], new: Sequence[str]) -> list[tuple[str, int, int, int, int]]:
    """difflib's blocks, a block of as many new sentences as old taken one sentence at a time: neighbours that both changed are two changes, not one."""
    out = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if tag == "replace" and i2 - i1 == j2 - j1:
            out += [(tag, i1 + k, i1 + k + 1, j1 + k, j1 + k + 1) for k in range(i2 - i1)]
        else:
            out.append((tag, i1, i2, j1, j2))
    return out


def repair_items(items: Sequence[Mapping[str, Any]], reader: Reader, *, rounds: int = ROUNDS, progress: Callable[[str], None] = print) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """(the items with the repairs that held, {"applied": [...], "left": {unit: faults}, "refused": [...]}).  Each changed SENTENCE is judged by itself, so one bad replacement does not lose the good ones."""
    out = [dict(i) for i in items]
    applied: list[dict[str, Any]] = []
    refused: list[dict[str, str]] = []
    why_not: dict[str, str] = {}
    for item in out:          # a rule, not a reading: it needs no model and counts as a repair, so the run is made again
        text = str(item.get("zulu_text") or "")
        if one_word_dates(text) != text:
            item["zulu_text"] = one_word_dates(text)
            applied.append({"unit": str(item.get("item_id")), "round": 0, "old": text, "new": item["zulu_text"], "mended": [{"kind": "date", "where": "mhla", "what": "a day without its month is one word"}], "still": []})
    faults = reader.faults(out, {str(i.get("item_id")) for i in out})
    progress(f"[language] read: {sum(map(len, faults.values()))} fault(s) in {len(faults)} of {len(out)} unit(s)")
    for round_number in range(1, rounds + 1):
        if not faults:
            break
        edits = reader.mend(out, faults, why_not)
        trial = [dict(i) for i in out]
        changed: set[str] = set()
        for item in trial:
            unit = str(item.get("item_id"))
            if unit not in faults:
                continue
            text, problems = apply_edits(str(item.get("zulu_text") or ""), edits.get(unit) or [])
            why_not[unit] = "; ".join(problems)
            if text != str(item.get("zulu_text") or ""):
                item["zulu_text"] = text
                changed.add(unit)
        if not changed:
            break
        again = reader.faults(trial, changed)
        for n, item in enumerate(trial):
            unit = str(item.get("item_id"))
            if unit not in changed:
                continue
            old = meaning_read.sentences_of(out[n].get("zulu_text"))
            new = meaning_read.sentences_of(item.get("zulu_text"))
            grown = _weight(str(out[n].get("zulu_text") or "")) - _weight(str(items[n].get("zulu_text") or ""))
            kept: list[str] = []
            left: list[Mapping[str, str]] = []
            touched: list[Mapping[str, str]] = []
            reasons: list[str] = [why_not[unit]] if why_not[unit] else []
            for tag, i1, i2, j1, j2 in _changes(old, new):
                if tag == "equal":
                    kept += old[i1:i2]
                    continue
                was, now = " ".join(old[i1:i2]), " ".join(new[j1:j2])
                before = _about(faults[unit], old[i1:i2])
                after = _about(again.get(unit, []), new[j1:j2])
                touched += before
                now = only_named(was, now, before)
                why = ("" if now != was else "it changed only words that no fault names") or guard(was, now, grown) or ("" if better(before, after) else f"read again \"{now}\" is no better: " + "; ".join(f["what"] for f in after)[:300])
                if why:
                    kept += old[i1:i2]
                    left += before
                    reasons.append(why)
                    refused.append({"unit": unit, "round": str(round_number), "was": was, "now": now, "why": why})
                else:
                    kept += [now]
                    left += after
                    grown += _weight(now) - _weight(was)
                    applied.append({"unit": unit, "round": round_number, "old": was, "new": now, "mended": before, "still": after})
                    out[n] = {**out[n], "zulu_text": " ".join(kept + old[i2:])}
            why_not[unit] = "; ".join(reasons)[:900]
            left += [f for f in faults[unit] if f not in touched]
            if left:
                faults[unit] = left
            else:
                faults.pop(unit)
        progress(f"[language] round {round_number}: {len(applied)} repair(s) held so far; {sum(map(len, faults.values()))} fault(s) left")
    return out, {"applied": applied, "left": faults, "refused": refused}


def repair(settings: Any, *, job_id: str, run_id: str, report_only: bool = False, progress: Callable[[str], None] = print) -> dict[str, Any]:
    """Repair a run's script into ``<run>-lr`` and say in ``output/repaired_run.txt`` which run the finish is to make.  A reading that cannot be made leaves the run as it is."""
    from .dub_agent import native_client_config, new_chat_client
    from .dub_grammar_fix import _keep
    from . import zulu_evidence

    work = Path(settings.work_dir)
    job_root, short = work / "jobs" / job_id, job_id[:8]
    run_root = work / "experience" / "runs" / run_id
    data = json.loads((run_root / short / "r1" / "submission.json").read_text(encoding="utf-8"))
    items = list(data.get("items") or [])
    if not report_only:
        _keep(work, job_id, run_id)
    try:
        segments = json.loads((job_root / "native_dub" / "pass1_restored_transcript.json").read_text(encoding="utf-8")).get("segments") or []
    except (OSError, ValueError):
        segments = []
    config = native_client_config()
    changed = restoration_changes(segments)
    reader = Reader(meaning_read.english_by_segment(job_root), new_chat_client(config), new_chat_client(meaning_read._careful(config)), evidence=zulu_evidence.shared(), changed=changed)
    fixed, report = repair_items(items, reader, progress=progress)
    report.update({"run": run_id, "restoration_changed_a_word": sorted({line for lines in changed.values() for line in lines}), "usage": reader.usage})
    for line in report["restoration_changed_a_word"]:
        progress(f"[language] for a person: the restored English differs from what was heard: {line}")
    if report["applied"] and not report_only:
        new_run = f"{run_id}-lr"
        target = work / "experience" / "runs" / new_run
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(run_root, target)          # the whole run, so its voice.json (pace, slack) comes along
        (target / short / "r1" / "submission.json").write_text(json.dumps({**data, "items": fixed, "run_id": new_run}, ensure_ascii=False, indent=2), encoding="utf-8")
        _keep(work, job_id, new_run)
        report["new_run"] = new_run
    out = job_root / "output" / REPORT
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({**report, "items": fixed} if report_only else report, ensure_ascii=False, indent=1), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mathula_tv.language_repair")
    parser.add_argument("--job", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--report-only", action="store_true", help="read and repair on paper: no run is made and repaired_run.txt is not touched")
    args = parser.parse_args(argv)
    from .config import load_settings

    try:
        report = repair(load_settings(), job_id=args.job, run_id=args.run, report_only=args.report_only)
    except Exception as exc:          # noqa: BLE001 - a repair is never a reason a dub fails: the finish makes the writer's script
        print(f"[language] not repaired: {type(exc).__name__}: {str(exc)[:300]}")
        return 0
    left = sum(map(len, report["left"].values()))
    print(f"[language] done: {len(report['applied'])} repair(s), {left} fault(s) left; {report.get('new_run') or 'the script is as the writer left it'}; tokens {report['usage']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
