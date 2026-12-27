"""How fast a stretch of Zulu is said against typical Zulu, the counterpart of english_speed: 100% is the middle speaker, over 100% is faster.

A word is compared with the typical length of words with as many syllables in the same place (inside a phrase, or last before a pause).  Pauses are not in it.  The typical lengths come from African Next Voices
recordings timed by the same aligner (word_align).  THE DATASET'S CARD FORBIDS ITS USE FOR TEXT-TO-SPEECH: the user was told and asked for Zulu lengths relative to Zulu pacing (2026-12-25).  Keep the table on
the server, out of anything handed on.

    python -m mathula_tv.zulu_speed build --aligned aligned.jsonl [--kind unscripted] [--work working]          writes working/resources/zulu_typical.json
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import omnivoice_duration as od
from .draw_defects import zulu_syllables

PAUSE_S = 0.25          # a silence this long ends a phrase
SURE = 0.5          # a word the aligner is less sure of is not measured


def _timed(words: Sequence[Mapping[str, Any]]) -> list[tuple[str, float]]:
    """(syllables|last before a pause, seconds) of every word sure enough to measure.  ``words``: {"text", "start", "end", "score"?} in order, one speaker."""
    out = []
    for i, w in enumerate(words):
        text = re.sub(r"^\W+|\W+$", "", str(w["text"])).casefold()
        seconds = float(w["end"]) - float(w["start"])
        final = i + 1 == len(words) or float(words[i + 1]["start"]) - float(w["end"]) >= PAUSE_S
        if re.search("[a-z]", text) and seconds > 0.03 and float(w.get("score", 1.0)) >= SURE:
            out.append((f"{min(zulu_syllables(text) or 1, 6)}|{int(final)}", seconds))
    return out


def speed(words: Sequence[Mapping[str, Any]], table: Mapping[str, Any]) -> float | None:
    """Speed against typical Zulu in %; None when no word could be measured."""
    pairs = [(table["syllables"][key], seconds) for key, seconds in _timed(words) if key in table["syllables"]]
    return round(100.0 * (100.0 * sum(t for t, _ in pairs) / sum(s for _, s in pairs)) / table["middle"], 1) if pairs else None


def weight_per_s(recordings: Sequence[Mapping[str, Any]], kind: str = "") -> float | None:
    """The middle speaker's text weight a second of talking (pauses out): what a sentence's length at normal pace is worked out from."""
    people: dict[Any, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for r in recordings:
        words = [w for w in r.get("words") or [] if w.get("s") is not None]
        if len(words) < 20 or (kind and r.get("type") != kind):
            continue
        talking, opened = 0.0, words[0]["s"]
        for a, b in zip(words, words[1:]):
            if b["s"] - a["e"] >= PAUSE_S:
                talking, opened = talking + a["e"] - opened, b["s"]
        talking += words[-1]["e"] - opened
        if talking > 3:
            people[r.get("speaker")][0] += od.weight(" ".join(w["w"] for w in words))
            people[r.get("speaker")][1] += talking
    return round(statistics.median(a / b for a, b in people.values()), 4) if people else None


def build_table(recordings: Sequence[Mapping[str, Any]], kind: str = "") -> dict[str, Any]:
    """``recordings``: {"speaker", "type", "words": [{"w", "s", "e", "c"}]}.  Typical lengths over all of them; 100% is the middle speaker of ``kind`` ("scripted": read aloud, "unscripted": talking freely, "": both)."""
    rows = []          # (speaker, kind, key, seconds)
    for r in recordings:
        words = [{"text": w["w"], "start": w["s"], "end": w["e"], "score": w.get("c", 1.0)} for w in r.get("words") or [] if w.get("s") is not None]
        rows += [(r.get("speaker"), r.get("type"), key, seconds) for key, seconds in _timed([w for w in words if float(w["score"]) >= SURE])]
    by_key = defaultdict(list)
    for _, _, key, seconds in rows:
        by_key[key].append(seconds)
    typical = {k: statistics.median(v) for k, v in by_key.items()}
    people: dict[Any, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for who, how, key, seconds in rows:
        if not kind or how == kind:
            people[who][0] += typical[key]
            people[who][1] += seconds
    return {"syllables": {k: round(v, 4) for k, v in typical.items()}, "middle": round(statistics.median(100.0 * a / b for a, b in people.values()), 4), "speakers": len(people), "kind": kind or "all", "weight_per_s": weight_per_s(recordings, kind)}


def table_path(work: Path) -> Path:
    return Path(work) / "resources" / "zulu_typical.json"


def load_table(work: Path) -> dict[str, Any] | None:
    path = table_path(work)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The typical Zulu word lengths a take's speed is read against.")
    parser.add_argument("command", choices=["build"])
    parser.add_argument("--aligned", required=True)
    parser.add_argument("--kind", default="unscripted", help='whose middle speaker is 100%%: unscripted, scripted, or "" for both')
    parser.add_argument("--work", default="working")
    args = parser.parse_args(argv)
    work = Path(args.work)
    table = build_table([json.loads(line) for line in open(args.aligned, encoding="utf-8")], args.kind)
    table_path(work).parent.mkdir(parents=True, exist_ok=True)
    table_path(work).write_text(json.dumps(table), encoding="utf-8")
    print(f"{table['speakers']} {table['kind']} speakers; the middle one scored {table['middle']} before rescaling -> {table_path(work)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
