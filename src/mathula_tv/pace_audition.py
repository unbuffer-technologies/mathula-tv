"""The pace audition: how much longer than its natural draw a speaker's fastest Zulu sentence has to be before it stops sounding rushed, heard by the listener and kept for the speaker's future jobs.

Syllable counts and rates of every kind were tried as the test for a rushed sentence and none agreed with the ear on its own (see the notes in memory).  So the ear sets the speaker's pace once, on the
hardest case, and the number it sets is relative to what the voice itself does:

* for each source speaker the 4-second stretch of their English with the highest syllable rate is found (the stretch most likely to be rushed in Zulu too);
* the Zulu sentence that covers that stretch is drawn as the voice naturally says it, and again with its duration pinned 5, 10 ... 50% longer (``LADDER``);
* the listener plays the English and then the ladder and commits the first rung that no longer sounds rushed;
* what is kept is that rung and the rate it comes to: ``zulu_rate_ok`` syllables a second (the natural draw's rate divided by the rung), with the English rate of the stretch it was heard on.

A sentence the speaker's future jobs write that comes out above ``zulu_rate_ok`` is lengthened to it by the voice's own pin (omnivoice_tts ``_paced``), or reworded.  A later job whose speaker has an English
stretch faster than the one the audition was heard on makes the audition stale (``needs_reaudition``): the hardest case moved, so the listener hears the new one.  Evidence set by ear, never a threshold
from a corpus; nothing here decides by itself.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

LADDER = (0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50)          # percent longer than the natural draw; 0 is the draw itself
REGION_S = 4.0
STEP_S = 0.25
MIN_WORDS = 8
STALE_MARGIN = 1.05          # a later job's fastest English stretch must beat the heard one by this much to make the audition stale
STORE_NAME = "pace_auditions.json"


def _syllables(text: str) -> int:
    word = re.sub(r"[^a-z]", "", str(text).lower())
    count = len(re.findall(r"[aeiouy]+", word))
    if word.endswith("e") and count > 1 and not word.endswith(("le", "ee")):
        count -= 1
    return max(count, 1)


def fastest_region(words: Sequence[Mapping[str, Any]], turns: Sequence[tuple[float, float]], *, length_s: float = REGION_S) -> dict[str, Any] | None:
    """The ``length_s`` stretch of one speaker's English with the most syllables in it, inside one of their turns: {start, end, text, syllables, rate}.  ``words`` are {start, end, text} in time order,
    ``turns`` the (start, end) seconds the speaker holds the floor.  None when no turn is long enough to hold a stretch of at least MIN_WORDS words."""
    best: dict[str, Any] | None = None
    ws = sorted(words, key=lambda w: float(w["start"]))
    for a, b in turns:
        if b - a < length_s:
            continue
        t = a
        while t + length_s <= b + 1e-9:
            inside = [w for w in ws if t <= float(w["start"]) and float(w["end"]) <= t + length_s]
            if len(inside) >= MIN_WORDS:
                count = sum(_syllables(w["text"]) for w in inside)
                if best is None or count > best["syllables"]:
                    best = {"start": round(t, 2), "end": round(t + length_s, 2), "text": " ".join(str(w["text"]) for w in inside), "syllables": count, "rate": round(count / length_s, 2)}
            t += STEP_S
    return best


def choose_span(spans: Sequence[str], fraction: float) -> int:
    """Which of a unit's Zulu sentences covers the place ``fraction`` (0 to 1) of the way through the unit's window, by where each sentence falls in the unit's syllables."""
    from .speech_density import pace_syllables

    weights = [max(pace_syllables(s), 1) for s in spans]
    total = sum(weights)
    if not weights:
        raise ValueError("a unit with no sentences")
    target = min(max(fraction, 0.0), 0.999999) * total
    done = 0
    for index, weight in enumerate(weights):
        done += weight
        if target < done:
            return index
    return len(weights) - 1


def rung_rate(natural_rate: float, percent: int) -> float:
    """The syllables a second of a draw asked to last ``percent`` longer than the natural one."""
    return round(natural_rate / (1.0 + percent / 100.0), 2)


def record(*, person: str, job: str, speaker: str, english: Mapping[str, Any], zulu_text: str, natural_rate: float, percent: int, rate_ok: float | None = None, note: str = "") -> dict[str, Any]:
    """What a committed audition keeps: the rung the listener chose, and the rate it comes to (the rate measured on the rung the listener heard; the natural rate over the rung when none is given:
    the voice's pin lands a little short of what is asked, +30% came back +23%)."""
    ok = round(float(rate_ok), 2) if rate_ok else rung_rate(float(natural_rate), percent)
    if percent not in LADDER:
        raise ValueError(f"the ladder is {LADDER}")
    return {
        "person": person, "job": job, "speaker": speaker, "percent": percent,
        "english_region": {"start": english["start"], "end": english["end"], "text": english["text"], "rate": english["rate"]},
        "zulu_text": zulu_text, "natural_rate": round(float(natural_rate), 2), "zulu_rate_ok": ok,
        "ratio_to_english": round(ok / float(english["rate"]), 2) if english.get("rate") else None, "note": str(note)[:300],
    }


def needs_reaudition(kept: Mapping[str, Any] | None, fastest_now: Mapping[str, Any] | None) -> str | None:
    """Why the kept audition no longer stands (a sentence), or None: there is none yet, or the speaker's fastest English stretch in this job is faster than the one the audition was heard on."""
    if not kept:
        return "this speaker has not been auditioned"
    if not fastest_now:
        return None
    heard = float((kept.get("english_region") or {}).get("rate") or 0.0)
    if heard and float(fastest_now["rate"]) > heard * STALE_MARGIN:
        return f"this job's fastest stretch of the speaker is {fastest_now['rate']} syllables a second against {heard} when they were auditioned"
    return None


def load(path: Path | str) -> dict[str, Any]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"people": {}}
    return data if isinstance(data, dict) and isinstance(data.get("people"), dict) else {"people": {}}


def commit(path: Path | str, kept: Mapping[str, Any]) -> dict[str, Any]:
    """Keep one audition under the person it was heard for (one per person: a new one replaces the old, and the old goes into ``history``)."""
    store = load(path)
    person = str(kept["person"]).strip()
    if not person:
        raise ValueError("a person's name is needed")
    old = store["people"].get(person)
    entry = dict(kept)
    entry["history"] = ([{k: v for k, v in old.items() if k != "history"}] + list(old.get("history") or []))[:10] if old else []
    store["people"][person] = entry
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(store, indent=1, ensure_ascii=False), encoding="utf-8")
    return entry


def kept_for(path: Path | str, person: str) -> dict[str, Any] | None:
    return load(path)["people"].get(str(person).strip())


def match_person(store_path: Path | str, role: str) -> dict[str, Any] | None:
    """The kept audition of the person a speaker's role names in this job's context ledger ("SABC News anchor (Heidi)" -> Heidi Giokos): a name of four letters or more in the person's name that the
    role contains.  A first name alone can match another person with it, so the answer carries the person's full name for the agent and the listener to see."""
    words = {w for w in re.findall(r"[a-z][a-z'-]{3,}", str(role).casefold())}
    for person, entry in load(store_path)["people"].items():
        names = {w for w in re.findall(r"[a-z][a-z'-]{3,}", person.casefold())}
        if names & words:
            return entry
    return None
