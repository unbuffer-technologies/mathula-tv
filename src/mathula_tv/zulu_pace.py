"""One measure of Zulu pace, used both to PLAN a length and to JUDGE a take (measured 2026-12-25).

Speed: how long a normal speaker takes on a phrase is worked out from its sounds (ng, hl or tsh is one), its number of words and its last word, fitted on real speakers; 100% is the middle free-talking speaker,
over 100 is faster.  Sounds predicted a real speaker's phrase better (9.0% typical miss) than letters, which the voice's text weight counts (9.3%), and syllables (9.4%).
Length to ask of the voice: of an asked length the voice gives only part to the words (of each extra second about 0.45 s), the rest to pauses and silence.  Fitted on 108 generations: words' time =
c0 + c1 x asked + c2 x normal time.  One generation on 28 unseen sentences: speed within 8% of the aim in 93%, within 12% in all.

The recordings are African Next Voices, timed by word_align.  THE DATASET'S CARD FORBIDS ITS USE FOR TEXT-TO-SPEECH: the user was told and asked for Zulu lengths relative to Zulu pacing (2026-12-25).  Keep
the tables on the server, out of anything handed on.

    python -m mathula_tv.zulu_pace phrases --aligned aligned.jsonl [more.jsonl]      writes working/resources/zulu_phrase_model.json
    python -m mathula_tv.zulu_pace voice --results results.jsonl                     writes working/resources/voice_fill_model.json   (rows: {"text", "asked", "words": [{"start", "end"}]})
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

import numpy as np

PAUSE_S = 0.25          # a silence this long ends a phrase
STOP_S = 0.7          # a full stop: the middle silence the voice leaves there (349 in one job's takes) and near real Zulu speakers' (0.74, 262 in the ANV recordings)
SURE = 0.4          # a recording's phrase with a word the aligner is less sure of is not fitted on
_DIGRAPHS = sorted("ntsh ngc ngq ngx tsh nhl ndl mbh ndw bh ch dl gc gq gx hh hl kh kl ng nj nk ny ph qh sh th xh nc nq nx mb nd nz nt mp mf mv dy ts".split(), key=len, reverse=True)
_SOUND = re.compile("|".join(_DIGRAPHS) + "|[a-z]")


def sounds(word: str) -> int:
    """The sounds of a written word: a cluster written for one sound is one."""
    return len(_SOUND.findall(re.sub(r"[^a-z]", "", word.casefold())))


def phrases(words: Sequence[Mapping[str, Any]]) -> list[list[Mapping[str, Any]]]:
    """Timed words ({"text", "start", "end"}) cut at their pauses."""
    out, now = [], []
    for i, w in enumerate(words):
        now.append(w)
        if i + 1 == len(words) or float(words[i + 1]["start"]) - float(w["end"]) >= PAUSE_S:
            out.append(now)
            now = []
    return out


def _features(texts: Sequence[str]) -> list[float]:
    counted = [sounds(t) for t in texts]
    return [1.0, float(len(counted)), float(sum(counted)), float(counted[-1])]


def phrase_s(texts: Sequence[str], table: Mapping[str, Any]) -> float:
    """Seconds the middle speaker takes to say these words as one phrase."""
    return float(table["normal"]) * sum(a * b for a, b in zip(_features(texts), table["coef"]))


def speech_s(text: str, table: Mapping[str, Any]) -> float:
    """Seconds of talking, pauses left out, a normal speaker takes on a text: phrase by phrase at its punctuation."""
    parts = [p.split() for p in re.split(r"(?<=[.,;:?!])\s+", text.strip()) if p.strip()]
    return sum(phrase_s(p, table) for p in parts)


def speed(words: Sequence[Mapping[str, Any]], table: Mapping[str, Any]) -> float | None:
    """A timed stretch's speed against the middle speaker, in %; None without words."""
    cut = phrases(words)
    had = sum(float(p[-1]["end"]) - float(p[0]["start"]) for p in cut)
    return round(100.0 * sum(phrase_s([str(w["text"]) for w in p], table) for p in cut) / had, 1) if had > 0 else None


def stop_s(word: str) -> float:
    """The silence a word ending a sentence is owed (STOP_S after ".", "?" or "!"), 0 for any other word."""
    return STOP_S if str(word).rstrip("\"'”’)").endswith((".", "?", "!")) else 0.0


def stops_inside_s(text: str) -> float:
    """The silence owed by the full stops inside a text (not the one that ends it)."""
    return sum(stop_s(w) for w in text.split()[:-1])


def ask_s(text: str, target: float, table: Mapping[str, Any], voice: Mapping[str, Any]) -> float:
    """The length to ask the voice for so that its words come out at ``target`` % of normal.  Each full stop inside the text adds its own silence: the voice takes it out of the asked length, and the words
    were hurried by it (518 takes, 2026-12-26: a full stop took 0.71 s of talking time, its own pause)."""
    c0, c1, c2 = voice["coef"]
    normal = speech_s(text, table)
    return round(max((normal * 100.0 / target - c0 - c2 * normal) / c1, float(voice["overhead"]) + 0.5) + stops_inside_s(text), 3)


def length_s(text: str, target: float, table: Mapping[str, Any], voice: Mapping[str, Any]) -> float:
    """First word to last word of a generation asked at ``target``: known before anything is voiced."""
    return ask_s(text, target, table, voice) - float(voice["overhead"])


def speech_that_fits(room_s: float, target: float, voice: Mapping[str, Any]) -> float:
    """The most normal talking time (``speech_s``) whose sentence at ``target`` % ends inside ``room_s``."""
    c0, c1, c2 = voice["coef"]
    return max(0.0, (c0 + c1 * (room_s + float(voice["overhead"]))) / (100.0 / target - c2))


def fit_phrases(recordings: Sequence[Mapping[str, Any]], free: str = "unscripted") -> dict[str, Any]:
    """``recordings``: {"speaker", "type", "words": [{"w", "s", "e", "c"}]}.  Fitted over all; 100% is the middle speaker of the ``free``-talking ones."""
    rows, seen = [], set()
    for r in recordings:
        words = [w for w in r.get("words") or [] if w.get("s") is not None]
        phrase: list[Mapping[str, Any]] = []
        for i, w in enumerate(words):
            phrase.append(w)
            if i + 1 == len(words) or words[i + 1]["s"] - w["e"] >= PAUSE_S:
                seconds = phrase[-1]["e"] - phrase[0]["s"]
                key = (r.get("speaker"), round(seconds, 3), len(phrase), phrase[0]["e"] - phrase[0]["s"])          # the two recording sets share clips
                usable = all(re.search("[a-z]", x["w"].lower()) and not re.search("[0-9]", x["w"]) and float(x.get("c", 1.0)) >= SURE for x in phrase)
                if usable and 0.2 < seconds < 15 and key not in seen:
                    seen.add(key)
                    rows.append((r.get("speaker"), r.get("type"), _features([x["w"] for x in phrase]), seconds))
                phrase = []
    x, y = np.array([r[2] for r in rows]), np.array([r[3] for r in rows])
    coef = np.linalg.lstsq(x, y, rcond=None)[0]
    people: dict[Any, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for (who, how, _, seconds), fitted in zip(rows, x @ coef):
        if how == free or not free:
            people[who][0] += seconds
            people[who][1] += fitted
    return {"coef": [round(float(c), 6) for c in coef], "normal": round(float(statistics.median(a / b for a, b in people.values())), 6), "speakers": len(people), "phrases": len(rows)}


def fit_voice(rows: Sequence[Mapping[str, Any]], table: Mapping[str, Any]) -> dict[str, Any]:
    """``rows``: generations {"text", "asked", "words": [{"start", "end"}] in the order of the text}.  The words' time against the asked length, and what the asked length holds beyond the sentence."""
    x, talk, over = [], [], []
    for r in rows:
        if not r.get("words") or any(w is None for w in r["words"]) or len(r["words"]) != len(r["text"].split()):
            continue
        timed = [{"text": t, "start": float(w["start"]), "end": float(w["end"])} for t, w in zip(r["text"].split(), r["words"])]
        x.append([1.0, float(r["asked"]), speech_s(r["text"], table)])
        talk.append(sum(p[-1]["end"] - p[0]["start"] for p in phrases(timed)))
        over.append(float(r["asked"]) - (timed[-1]["end"] - timed[0]["start"]))
    coef = np.linalg.lstsq(np.array(x), np.array(talk), rcond=None)[0]
    return {"coef": [round(float(c), 6) for c in coef], "overhead": round(float(statistics.median(over)), 4), "generations": len(talk)}


def _path(work: Path, name: str) -> Path:
    return Path(work) / "resources" / name


def load(work: Path) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """(the phrase model, the voice's fill model), each None when it has not been fitted."""
    return tuple(json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None for p in (_path(work, "zulu_phrase_model.json"), _path(work, "voice_fill_model.json")))


def _lines(path: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fit the Zulu pace models.")
    parser.add_argument("command", choices=["phrases", "voice"])
    parser.add_argument("--aligned", nargs="+")
    parser.add_argument("--results")
    parser.add_argument("--work", default="working")
    args = parser.parse_args(argv)
    work = Path(args.work)
    if args.command == "phrases":
        target, made = _path(work, "zulu_phrase_model.json"), fit_phrases([r for p in args.aligned for r in _lines(p)])
    else:
        table = load(work)[0]
        if table is None:
            raise SystemExit("fit the phrase model first")
        target, made = _path(work, "voice_fill_model.json"), fit_voice(_lines(args.results), table)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(made, indent=1), encoding="utf-8")
    print(f"{made} -> {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
