"""One pace per speaker through the job (user, 2026-12-24, job cdcb5e0f: "the pace is all over the place, we should be pinning 1 pace per speaker through out the job ... adjust specific word and cross fade them in
like priming").  Every generation is its own draw: the sentences of one speaker ran from 12.6 to 19.2 text weight a second.  A speaker now has ONE goal, from their reference clip (the same clip for every unit):

* a sentence drawn far from it is drawn again with its length pinned (omnivoice_tts speak), and the draw near the goal is the one used;
* a word that is far too fast or too slow inside a sentence that is otherwise right is taken from another draw of that sentence and cross-faded in (``fix_words``), so one word does not cost the whole sentence.

OFF unless ``OMNIVOICE_ONE_PACE=1``: the uneven pace it was built for came from one sentence per generation (2026-12-23); with several sentences to a generation again (user, 2026-12-24) it is not needed."""
from __future__ import annotations

import os
import re
from typing import Any, Callable, Mapping, Sequence

from . import omnivoice_duration as od

# Real isiZulu newsreaders (scripts/roundtrip_pace.py, 2026-12-24, 24 SABC news items): 15.1 weight a second of speech, pauses out (half of them 14.2 to 15.7); 14.9 with pauses (half of them 13.2 to 15.6).
GOAL_MIN = 13.2          # no speaker is held slower than the slow end of their usual range: a sentence at 10-12 is heard as sluggish (job cdcb5e0f, the reporter with 20% asked for)
GOAL_MAX = 15.1          # nor faster than the typical newsreader
BAND = 0.08          # a sentence this close to the goal is left as it is
RETAKES = 2          # at most this many further draws for sentences off the goal
PIN_MIN, PIN_MAX = 0.75, 1.35          # how far one pin moves a length
PAUSE_S = 0.25          # a silence between two words longer than this is a pause, not speech
MIN_WEIGHT = 20          # a shorter sentence says too little about its pace
WORD_MIN_WEIGHT = 4.0          # a word alone lighter than this says nothing about its pace
# a word's (or a phrase's) seconds against what the goal gives it (user, 2026-12-24: "i-agenda ye-xenophobia seems like the perfect place to see our word pacing fixing the inbalance": i-ajenda 8% slow, ye-xenophobia 28% fast)
WORD_FAST, WORD_SLOW = 0.75, 1.3          # one word
RUN_FAST, RUN_SLOW = 0.82, 1.22          # two or more words in a row, all to the same side
WORD_MIN_OFF_S = 0.12
WORD_GOOD = (0.85, 1.2)          # what a replacement may be
REDRAWS = 2          # draws made for one word or phrase when no draw at hand says it well
RUNS_PER_SENTENCE = 4


def enabled() -> bool:
    return (os.environ.get("OMNIVOICE_ONE_PACE") or "0").strip().lower() not in {"0", "off", "false", "no"}          # OFF by default: see the top of this file


def goal(clip_points_per_s: float | None, stretch: float = 1.0) -> float | None:
    """The speaker's one pace in text weight a second of speech: the reference clip's own, slower by the speaker's percentage, held between GOAL_MIN and GOAL_MAX.  None without a clip to measure.
    (A goal taken from how slowly the speaker talks in English, 13.2 for job cdcb5e0f's Mashaba, was tried on 2026-12-24 and lost by ear to the clip's own 15.0: sluggish.)"""
    if not clip_points_per_s or clip_points_per_s <= 0:
        return None
    return round(min(GOAL_MAX, max(GOAL_MIN, float(clip_points_per_s) / (float(stretch) or 1.0))), 2)


def ratio(words: Sequence[Mapping[str, Any]], text: str, goal_per_s: float | None) -> float | None:
    """A sentence's pace against the goal (above 1: too fast), from its word times, pauses left out.  None when the sentence is too short to say."""
    weight = od.weight(str(text))
    if not goal_per_s or len(words) < 3 or weight < MIN_WEIGHT:
        return None
    pauses = sum(max(0.0, float(b["start"]) - float(a["end"])) for a, b in zip(words, words[1:]) if float(b["start"]) - float(a["end"]) > PAUSE_S)
    speech = float(words[-1]["end"]) - float(words[0]["start"]) - pauses
    return round(weight / speech / goal_per_s, 3) if speech > 0.3 else None


def pinned_seconds(generation_s: float, pace_ratio: float, edge_s: float = od.EDGE_PAD_S) -> float:
    """The length to ask for so that a draw of ``generation_s`` that ran at ``pace_ratio`` of the goal comes out at the goal."""
    factor = min(PIN_MAX, max(PIN_MIN, float(pace_ratio)))
    return round(max(0.0, generation_s - edge_s) * factor + edge_s, 3)


def _bare(word: str) -> str:
    return re.sub(r"^\W+|\W+$", "", str(word)).casefold().split("-")[-1]


def _expected(words: Sequence[Mapping[str, Any]], first: int, last: int, goal_per_s: float) -> float:
    return sum(od.weight(str(w["text"])) for w in words[first:last + 1]) / goal_per_s


def _took(words: Sequence[Mapping[str, Any]], first: int, last: int) -> float:
    return float(words[last]["end"]) - float(words[first]["start"])


def off_runs(words: Sequence[Mapping[str, Any]], goal_per_s: float) -> list[tuple[int, int]]:
    """The words and phrases (first, last) inside the sentence (never its first or last word: a mix needs a word either side) far faster or slower than the goal gives them, the worst first."""
    side = []
    for k, w in enumerate(words):
        expected = od.weight(str(w["text"])) / goal_per_s
        r = _took(words, k, k) / expected if expected > 0 else 1.0
        inner = 0 < k < len(words) - 1
        side.append(0 if not inner else -1 if r < RUN_FAST else 1 if r > RUN_SLOW else 0)
    found: list[tuple[float, int, int]] = []
    k = 0
    while k < len(words):
        if not side[k]:
            k += 1
            continue
        z = k
        while z + 1 < len(words) and side[z + 1] == side[k]:
            z += 1
        expected, took = _expected(words, k, z, goal_per_s), _took(words, k, z)
        low, high = (WORD_FAST, WORD_SLOW) if z == k else (RUN_FAST, RUN_SLOW)
        if abs(took - expected) >= WORD_MIN_OFF_S and (took < low * expected or took > high * expected) and (z > k or od.weight(str(words[k]["text"])) >= WORD_MIN_WEIGHT):
            found.append((abs(took - expected), k, z))
        k = z + 1
    return [(a, z) for _, a, z in sorted(found, reverse=True)][:RUNS_PER_SENTENCE]


def fix_words(core: Any, rate: int, words: Sequence[Mapping[str, Any]], others: Sequence[tuple[Any, Sequence[Mapping[str, Any]], int]], goal_per_s: float, mix: Callable[..., Any],
              redraw: Callable[[int, int, float, int], tuple[Any, Sequence[Mapping[str, Any]], int] | None] | None = None) -> tuple[Any, list[dict[str, Any]], list[dict[str, Any]]]:
    """``core`` with each off word or phrase taken from the draw that says it nearest to the goal and cross-faded in by ``mix`` (omnivoice_tts.mix_word_run): first the draws at hand (``others``: audio, word
    times, and how many words come before the sentence's own), then up to REDRAWS new ones (``redraw(first, last, factor, attempt)``: the sentence drawn again with its length scaled by what the word
    missed).  (audio, word times, what was changed); what no draw says better stays."""
    times = [dict(w) for w in words]
    changed: list[dict[str, Any]] = []
    bare = lambda ws: [{"start": w["start"], "end": w["end"]} if w else None for w in ws]          # noqa: E731
    for first, last in off_runs(times, goal_per_s):
        expected, before = _expected(times, first, last, goal_per_s), _took(times, first, last)
        said = [w["text"] for w in times[first:last + 1]]

        def candidate(source: tuple[Any, Sequence[Any], int] | None) -> tuple[float, Any, Sequence[Any], int] | None:
            if source is None:
                return None
            audio, theirs, lead = source
            run = list(theirs[lead + first:lead + last + 1])
            if len(run) != len(said) or not all(run) or [w["text"] for w in run] != said:
                return None
            took = float(run[-1]["end"]) - float(run[0]["start"])
            return (abs(took - expected), audio, theirs, lead) if WORD_GOOD[0] * expected <= took <= WORD_GOOD[1] * expected else None

        def put(choice: tuple[float, Any, Sequence[Any], int]) -> bool:
            nonlocal core, times
            _, audio, theirs, lead = choice
            out = mix(core, rate, bare(times), first, last, audio, bare(theirs), lead + first, lead + last)
            if out is None:
                return False
            core, moved = out
            times = [{"text": w["text"], "start": round(float(m["start"]), 3), "end": round(float(m["end"]), 3)} if m else w for w, m in zip(times, moved)]
            changed.append({"words": " ".join(said), "was_s": round(before, 2), "now_s": round(_took(times, first, last), 2), "expected_s": round(expected, 2)})
            return True

        if any(put(c) for c in sorted((c for c in map(candidate, others) if c), key=lambda c: c[0])):
            continue
        for attempt in range(REDRAWS if redraw else 0):
            choice = candidate(redraw(first, last, expected / before if before > 0 else 1.0, attempt))
            if choice and put(choice):
                break
    return core, times, changed
