"""How fast a stretch of English is said against typical English, from its word times: 100% is the middle speaker, over 100% is faster.

A word is compared with the typical length of the same word in the same place (inside a phrase, or last before a pause), or, for a rare word, of words with as many syllables.  Pauses are not in it: it is how fast the
words are said.  The typical lengths come from our own source clips, timed by the same aligner (word_align) as what is measured against them (user, 2026-12-25: "if english is 10% faster than baseline, we can
then target being 10% faster in Zulu").

    python -m mathula_tv.english_speed build --aligned english_aligned.jsonl [--exclude JOB8] [--work working]          writes working/resources/english_typical.json
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

PAUSE_S = 0.25          # a silence this long ends a phrase
SURE = 0.5          # a word the aligner is less sure of is not measured
MIN_TIMES = 5          # a word said fewer times than this is compared by its syllables
CHUNK_S = 18.0          # the most sound aligned at once


def bare(word: str) -> str:
    return re.sub(r"^[^a-z0-9]+|[^a-z0-9]+$", "", str(word).casefold().replace("’", "'"))


def syllable_counts(work: Path) -> dict[str, int]:
    """CMUdict's vowel count of every word it has; empty when it is not on this machine."""
    path = Path(work) / "resources" / "cmudict" / "cmudict.dict"
    counts: dict[str, int] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split("#")[0].split()
            if parts and "(" not in parts[0]:
                counts[parts[0]] = sum(p[-1].isdigit() for p in parts[1:])
    return counts


def syllables(word: str, counts: Mapping[str, int]) -> int:
    return max(1, counts.get(word) or len(re.findall(r"[aeiouy]+", word)))


def _timed(words: Sequence[Mapping[str, Any]]) -> list[tuple[str, float, bool]]:
    """(word, seconds, last before a pause) of every word sure enough to measure.  ``words``: {"text", "start", "end", "score"?} in order, one speaker."""
    out = []
    for i, w in enumerate(words):
        seconds = float(w["end"]) - float(w["start"])
        final = i + 1 == len(words) or float(words[i + 1]["start"]) - float(w["end"]) >= PAUSE_S
        if bare(w["text"]) and seconds > 0.02 and float(w.get("score", 1.0)) >= SURE:
            out.append((bare(w["text"]), seconds, final))
    return out


def _sums(words: Sequence[Mapping[str, Any]], table: Mapping[str, Any], counts: Mapping[str, int]) -> tuple[float, float, int]:
    typical = said = 0.0
    n = 0
    for word, seconds, final in _timed(words):
        value = table["words"].get(f"{word}|{int(final)}") or table["syllables"].get(f"{min(syllables(word, counts), 6)}|{int(final)}")
        if value:
            typical, said, n = typical + value, said + seconds, n + 1
    return typical, said, n


def speed(words: Sequence[Mapping[str, Any]], table: Mapping[str, Any], counts: Mapping[str, int]) -> tuple[float | None, int]:
    """(speed against typical in %, the words it was read from); (None, 0) when no word could be measured."""
    typical, said, n = _sums(words, table, counts)
    return (round(100.0 * (100.0 * typical / said) / table["middle"], 1), n) if said else (None, 0)


def build_table(clips: Sequence[Mapping[str, Any]], counts: Mapping[str, int], exclude: Sequence[str] = ()) -> dict[str, Any]:
    """``clips``: {"job", "words": [{"w", "s", "e", "c", "speaker"}]} (the aligned source clips).  The typical lengths, and what the middle speaker scores against them (word lengths lean long, so it is not 100)."""
    speakers: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for clip in clips:
        if str(clip["job"])[:8] in exclude:
            continue
        for w in clip["words"]:
            speakers[(clip["job"], str(w.get("speaker")))].append({"text": w["w"], "start": w["s"], "end": w["e"], "score": w.get("c", 1.0)})
    by_word, by_syllables = defaultdict(list), defaultdict(list)
    for words in speakers.values():
        for word, seconds, final in _timed(words):
            by_word[f"{word}|{int(final)}"].append(seconds)
            by_syllables[f"{min(syllables(word, counts), 6)}|{int(final)}"].append(seconds)
    table = {"words": {k: round(statistics.median(v), 4) for k, v in by_word.items() if len(v) >= MIN_TIMES}, "syllables": {k: round(statistics.median(v), 4) for k, v in by_syllables.items()}, "middle": 100.0,
             "clips": len({job for job, _ in speakers}), "speakers": len(speakers)}
    scores = []
    for words in speakers.values():
        typical, said, n = _sums(words, table, counts)
        if n >= 50:
            scores.append(100.0 * typical / said)
    if scores:
        table["middle"] = round(statistics.median(scores), 4)
    return table


def time_words(audio: Any, rate: int, words: Sequence[Mapping[str, Any]], align: Callable[..., Any]) -> list[dict[str, Any]]:
    """The recogniser's words ({"text", "start", "end", "speaker"}) timed again by the aligner, a turn's stretch at a time.  A figure or a symbol cannot be placed and is left out."""
    chunks: list[list[Mapping[str, Any]]] = []
    for w in words:
        if chunks:
            first, last = chunks[-1][0], chunks[-1][-1]
            if w.get("speaker") == last.get("speaker") and float(w["start"]) - float(last["end"]) < 0.6 and float(w["end"]) - float(first["start"]) <= CHUNK_S:
                chunks[-1].append(w)
                continue
        chunks.append([w])
    out = []
    for chunk in chunks:
        a, z = max(0.0, float(chunk[0]["start"]) - 0.15), float(chunk[-1]["end"]) + 0.25
        text = " ".join(re.sub(r"\s+", "-", str(w["text"]).strip()) for w in chunk)
        for w, t in zip(chunk, align(text, audio[int(a * rate):int(z * rate)], rate)):
            if t:
                out.append({"text": str(w["text"]), "start": round(a + float(t["start"]), 4), "end": round(a + float(t["end"]), 4), "score": round(float(t.get("score", 1.0)), 4), "speaker": w.get("speaker")})
    return out


def table_path(work: Path) -> Path:
    return Path(work) / "resources" / "english_typical.json"


def load_table(work: Path) -> dict[str, Any] | None:
    path = table_path(work)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The typical English word lengths a speaker's speed is read against.")
    parser.add_argument("command", choices=["build"])
    parser.add_argument("--aligned", required=True, help="one aligned source clip per line: {job, words: [{w, s, e, c, speaker}]}")
    parser.add_argument("--exclude", action="append", default=[], help="the first 8 characters of a job left out (repeat)")
    parser.add_argument("--work", default="working")
    args = parser.parse_args(argv)
    work = Path(args.work)
    clips = [json.loads(line) for line in open(args.aligned, encoding="utf-8")]
    table = build_table(clips, syllable_counts(work), tuple(args.exclude))
    table_path(work).parent.mkdir(parents=True, exist_ok=True)
    table_path(work).write_text(json.dumps(table), encoding="utf-8")
    print(f"{table['clips']} clips, {table['speakers']} speakers, {len(table['words'])} word places; the middle speaker scored {table['middle']} before rescaling -> {table_path(work)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
