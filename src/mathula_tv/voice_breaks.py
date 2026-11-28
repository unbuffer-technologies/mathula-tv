"""What the voice does at a comma, measured, put in front of the agent where it reads its own text.

``scripts/comma_pause_experiment.py`` and ``scripts/fullstop_pause_experiment.py`` speak real Zulu news sentences with and without a comma, and with the comma turned into a full stop, and read the voice's own
word timings.  ``scripts/voice_breaks_table.py`` summarises them by boundary class (the tag of the word before and of the word after, class numbers dropped: N->V, REL->V, ADV->V ...).  The finding they
carry: the voice takes its breaks from the structure of the sentence.  It pauses at a comma after an adverb, and after a possessive phrase before a conjunction or a noun, and between complete sentences (0.16-0.62 s in 24 of 24 real pairs), but not at a
comma after a noun, a relative or a verb (before a verb, a conjunction or a noun), and it keeps a subject phrase and its verb together at a full stop too.

``check_text`` uses this to say, for each comma of the agent's own text that sits at such a boundary, what was measured there (only where the voice's median pause at such a comma stayed within ``QUIET``).  A fact, not a gate: the agent decides, and the ear is the judge.  The table belongs to one
voice (the OmniVoice reference and settings of the experiment): when the voice changes, run the experiments again.
"""
from __future__ import annotations

import json
import re
import statistics
from pathlib import Path
from typing import Any

from . import zulu_pos

TABLE = "voice_breaks.json"
QUIET = 0.12             # the median pause at a comma, in seconds, up to which the voice is reported as not pausing there (an ordinary gap between two words measured 0.06 s): a way of choosing what to mention, not a score
_cache: dict[str, dict[str, Any] | None] = {}


def coarse(tag: str) -> str:
    return re.sub(r"\d+[a-z]?$", "", tag)


def table_path(work_dir: Path) -> Path:
    return Path(work_dir) / "grammar" / "comma_experiment" / TABLE


def build_table(comma_rows: list[dict[str, Any]], fullstop_pairs: list[dict[str, Any]], fullstop_cut: list[dict[str, Any]]) -> dict[str, Any]:
    """By boundary class: the pause at a comma, without it, and at a full stop put there (medians in seconds, with how many sentences)."""
    classes: dict[str, dict[str, Any]] = {}
    for r in comma_rows:
        c = classes.setdefault(r["class"], {"commas": [], "full_stops": []})
        c["commas"].append(r)
    for r in fullstop_cut:
        classes.setdefault(r["class"], {"commas": [], "full_stops": []})["full_stops"].append(r)
    table: dict[str, Any] = {}
    for cls, c in classes.items():
        rows, stops = c["commas"], c["full_stops"]
        if not rows:
            continue
        adds = [r["pause_with_comma"] - r["pause_without"] for r in rows]
        entry = {"n": len(rows), "pause_with_comma_s": round(statistics.median(r["pause_with_comma"] for r in rows), 2), "pause_without_s": round(statistics.median(r["pause_without"] for r in rows), 2),
                 "median_added_s": round(statistics.median(adds), 2), "added_more_than_0_1_s_in": sum(a > 0.1 for a in adds)}
        if stops:
            entry.update({"full_stop_n": len(stops), "pause_with_full_stop_s": round(statistics.median(r["pause_full_stop"] for r in stops), 2), "full_stop_over_0_1_s_in": sum(r["pause_full_stop"] > 0.1 for r in stops)})
        table[cls] = entry
    pauses = [r["pause_one_text"] for r in fullstop_pairs]
    return {"classes": table, "between_sentences": {"n": len(pauses), "min_s": min(pauses), "max_s": max(pauses), "median_s": round(statistics.median(pauses), 2)} if pauses else None}


def load(work_dir: Path) -> dict[str, Any] | None:
    key = str(work_dir)
    if key not in _cache:
        try:
            _cache[key] = json.loads(table_path(work_dir).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            _cache[key] = None
    return _cache[key]


def notes_for(text: str, tagger: Any, table: dict[str, Any]) -> list[dict[str, Any]]:
    """For each comma of ``text`` that sits between two words of a class the voice was measured NOT to pause at: what was measured there."""
    clean = " ".join(re.sub(r"~pause\d+", " ", str(text or "")).split())
    tagged = tagger.tag_text(clean)
    notes = []
    for i, (word, tag) in enumerate(tagged):
        if word != "," or not 0 < i < len(tagged) - 1:
            continue
        (before, bt), (after, at) = tagged[i - 1], tagged[i + 1]
        if bt == "PUNC" or at == "PUNC":
            continue
        cls = f"{coarse(bt)}->{coarse(at)}"
        entry = (table.get("classes") or {}).get(cls)
        if not entry or entry["pause_with_comma_s"] > QUIET:
            continue
        stop = (f"; with a full stop at this kind of boundary the pause was {entry['pause_with_full_stop_s']} s and over 0.1 s in {entry['full_stop_over_0_1_s_in']} of {entry['full_stop_n']}"
                if "full_stop_n" in entry else "")
        notes.append({"between": f"{before}, {after}", "boundary": cls,
                      "measured": (f"the voice's pause at a comma of this kind was {entry['pause_with_comma_s']} s with the comma and {entry['pause_without_s']} s without it (median of {entry['n']} real sentences; "
                                   f"the comma added more than 0.1 s in {entry['added_more_than_0_1_s_in']} of them){stop}")})
    return notes


def check(work_dir: Path, text: str) -> dict[str, Any] | None:
    """The ``check_text`` flag for a text, or None (no table or no tagger on this machine, or no such comma)."""
    table = load(work_dir)
    if not table or "," not in str(text):
        return None
    tagger = zulu_pos.Tagger.load(work_dir)
    if tagger is None:
        return None
    notes = notes_for(text, tagger, table)
    if not notes:
        return None
    between = table.get("between_sentences")
    return {"flag": "comma_the_voice_may_not_pause_at", "evidence": notes,
            "note": ("Soft evidence from measuring this voice, not a gate: the voice takes its breaks from the structure of the sentence and keeps a subject phrase and its verb together at a comma"
                     + (f"; between two complete sentences its pause was {between['min_s']}-{between['max_s']} s in {between['n']} of {between['n']} real pairs" if between else "")
                     + ". Where you want a listener to hear a break, the text has to give the voice a structural one. You decide.")}
