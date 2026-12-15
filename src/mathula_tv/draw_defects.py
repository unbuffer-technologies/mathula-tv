"""What can be seen of a draw's defects from its audio and its word times: a word stretched far past the pace of its neighbours, a doubled syllable swallowed, a hole of silence inside a word, and a join that left exact digital zeros (a word cut short).

A display for the listener (the Studio shows it beside the sentence), never a gate and never a pick: the ear decides.  Each check is a ratio against the unit's OWN words, not a corpus figure.
Seen in a real draw (job 105f8a7b, first speaker u1, reference V): 'ocabangelwayo' took 1.26 s for six syllables (0.21 s a syllable, the unit's median 0.12) with a 0.29 s hole inside it, and
the listener heard the speech break there.  The stutter heard in another draw of the same unit has no signature here yet: this module does not claim to see it.
"""
from __future__ import annotations

import re
import statistics
from typing import Any, Mapping, Sequence

import numpy as np

from .abbreviations import NUMBER_WORDS
from .internal_silence import FRAME_S, silent_runs

STRETCH_RATIO = 1.6          # a word taking this many times the unit's median seconds a syllable is stretched (a last word of a sentence is lengthened by the speech itself: 2.0 for those)
FINAL_STRETCH_RATIO = 2.0
MIN_SYLLABLES = 3            # shorter words are too brief for a rate to mean anything
HOLE_MIN_S = 0.15            # quiet this long strictly inside a word is a hole (a consonant closure is 0.05-0.1)
RUSHED_ACRONYM_RATIO = 0.65  # a spelled acronym ("u-MEC") whose letters go by at under this share of the unit's median seconds a syllable is run together: the letters are gone and the listener hears a word ("mixi" for MEC, job fa2398a8 3:19)
LONG_GAP_S = 1.2             # silence this long between two words of one sentence, after a word that does not end a clause with a full stop, is the speech breaking (job 498abe36 live-5 1:09: 1.66 s after "eledlule,"); a comma pause is 0.2-0.5 s
EDGE_S = 0.05               # the quiet within this much of a word's edges belongs to the pause beside it, not to the word
SWALLOW_RATIO = 0.85         # a word with a syllable said twice in a row (ku-ku-gxe-ka) whose seconds a syllable are under this share of the unit's median has lost one of them: one syllable of four to six gone is 0.75-0.83 of the time (job e323ddc4 'ukukugxeka', 0.80, the listener heard "ukugxeka" in 3 of 3 listens; the unit's other doubled-syllable words ran 1.2-1.4)
SWALLOW_MIN_SYLLABLES = 4
SPLICE_ZERO_S = 0.003        # exact digital zeros this long inside speech: no voice makes them (it has a noise floor), a join does.  A name mixed in where our voice has no pause (job 498abe36 0:47, "esihlanganisa | i-ActionSA") ends the word before it mid-vowel and leaves them
SPLICE_EDGE_S = 0.15         # zeros this close to the start or end of the audio are the padding of a take or a unit, not a join


def is_figure_word(text: str) -> bool:
    """A figure written as the English words it is said with after a Zulu prefix ("ka-twenty-twenty-nine,", "no-twenty-thirty-one."): said slowly, word by word, with a gap between the words.  A listener took all of these as
    great (job 498abe36 live-6, 2026-12-05) while the stretch and hole checks flagged them, so they are not judged by the Zulu pace of the unit."""
    return any(part.lower() in NUMBER_WORDS for part in re.split(r"-", re.sub(r"[^A-Za-z-]", "", str(text))))


def zulu_syllables(word: str) -> int:
    """Zulu syllables are open, one vowel each: the vowels of the word (an all-capital acronym is spelled out, one syllable a letter, 'W' three)."""
    total = 0
    for part in re.split(r"-", str(word)):                    # a prefix and an acronym ("njenge-ANC": nje-nge and three letter names, not three syllables)
        letters = re.sub(r"[^A-Za-z]", "", part)
        if not letters:
            continue
        if letters.isupper() and 2 <= len(letters) <= 5 or letters == "W":
            total += len(letters) + letters.count("W") * 2
        else:
            total += len(re.findall(r"[aeiouAEIOU]", letters))
    return total


def doubled_syllable_word(text: str) -> bool:
    """A Zulu word of SWALLOW_MIN_SYLLABLES or more with a syllable said twice in a row (ukukugxeka, kakade-like words are too short): where the voice can drop one of them.  Names, acronyms and dash-joined words are not."""
    if re.search(r"[A-Z]{2,}|-", str(text)):
        return False
    letters = re.sub(r"[^a-z]", "", str(text).lower())
    return zulu_syllables(letters) >= SWALLOW_MIN_SYLLABLES and bool(re.search(r"([bcdfghjklmnpqrstvwxyz]+[aeiou])\1", letters))


def check_words(audio: np.ndarray, rate: int, words: Sequence[Mapping[str, Any]], *, offset_s: float = 0.0) -> list[dict[str, Any]]:
    """The defects of one stretch of audio.  ``words``: [{"text", "start_s", "end_s", "span"?}] in seconds from the start of ``audio``; ``offset_s`` is added to every time reported (the unit's start on the
    dub's own timeline).  [{"kind": "stretched_word" | "hole_in_word" | "rushed_acronym", "word", "span", "at_s", ...}], in time order."""
    rows = [(str(w.get("text") or ""), float(w["start_s"]), float(w["end_s"]), w.get("span")) for w in words if w.get("start_s") is not None and w.get("end_s") is not None]
    rates = [(e - s) / zulu_syllables(t) for t, s, e, _ in rows if zulu_syllables(t) >= 2 and e > s and not is_figure_word(t)]
    median = statistics.median(rates) if rates else 0.0
    mono = audio.mean(axis=1) if getattr(audio, "ndim", 1) > 1 else audio
    runs = [(a * FRAME_S, b * FRAME_S) for a, b in silent_runs(mono, rate, min_run_s=HOLE_MIN_S, margin_db=14.0)]
    out: list[dict[str, Any]] = []
    for i, (text, start, end, span) in enumerate(rows):
        if re.search(r"[–—]", text):          # two words joined by a dash: the quiet at the dash is the pause between them, not a hole in a word
            continue
        if is_figure_word(text):
            continue
        syll = zulu_syllables(text)
        final = bool(re.search(r"[.?!]$", text.strip())) or i + 1 == len(rows) or (rows[i + 1][3] != span)
        if syll >= MIN_SYLLABLES and median > 0:
            per = (end - start) / syll
            if per >= (FINAL_STRETCH_RATIO if final else STRETCH_RATIO) * median:
                out.append({"kind": "stretched_word", "word": text, "span": span, "at_s": round(start + offset_s, 2), "seconds": round(end - start, 2), "syllables": syll,
                            "seconds_a_syllable": round(per, 3), "unit_median": round(median, 3)})
        if median > 0 and end > start and doubled_syllable_word(text) and (end - start) / syll <= SWALLOW_RATIO * median:
            out.append({"kind": "swallowed_syllable", "word": text, "span": span, "at_s": round(start + offset_s, 2), "seconds": round(end - start, 2), "syllables": syll,
                        "seconds_a_syllable": round((end - start) / syll, 3), "unit_median": round(median, 3)})
        spelled = [part for part in re.split(r"-", text) if re.fullmatch(r"[A-Z]{2,5}", re.sub(r"[^A-Za-z]", "", part))]
        if spelled and median > 0 and end > start and (end - start) / syll <= RUSHED_ACRONYM_RATIO * median:
            out.append({"kind": "rushed_acronym", "word": text, "span": span, "at_s": round(start + offset_s, 2), "seconds": round(end - start, 2), "syllables": syll,
                        "seconds_a_syllable": round((end - start) / syll, 3), "unit_median": round(median, 3)})
        for a, b in runs:
            if a >= start + EDGE_S and b <= end - EDGE_S:
                out.append({"kind": "hole_in_word", "word": text, "span": span, "at_s": round(a + offset_s, 2), "seconds": round(b - a, 2)})
    for (text, _start, end, span), (_next_text, next_start, _next_end, next_span) in zip(rows, rows[1:]):
        gap = next_start - end
        if span == next_span and gap >= LONG_GAP_S and not re.search(r"[.?!:;–—]$", text.strip()):
            out.append({"kind": "long_gap_in_sentence", "word": text, "span": span, "at_s": round(end + offset_s, 2), "seconds": round(gap, 2)})
    out += _splice_gaps(mono, rate, rows, offset_s)
    return sorted(out, key=lambda d: d["at_s"])


def _splice_gaps(mono: np.ndarray, rate: int, rows: Sequence[tuple[str, float, float, Any]], offset_s: float) -> list[dict[str, Any]]:
    """Runs of exact zeros (at least SPLICE_ZERO_S) inside the audio, named by the word they follow (the word the join cut short)."""
    if not len(mono) or not rows:
        return []
    zero = (np.abs(mono) < 1e-6).astype(np.int8)
    edges = np.diff(np.concatenate(([0], zero, [0])))
    out = []
    for a, b in zip(np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]):
        start, length = a / rate, (b - a) / rate
        if length < SPLICE_ZERO_S or start < SPLICE_EDGE_S or b / rate > len(mono) / rate - SPLICE_EDGE_S:
            continue
        before = [r for r in rows if r[1] <= start]
        word = before[-1] if before else rows[0]
        out.append({"kind": "splice_gap", "word": word[0], "span": word[3], "at_s": round(start + offset_s, 2), "seconds": round(length, 4)})
    return out


RUSH_RATIO = 1.3            # a stretch of the dub whose syllables a second are this many times the speaker's own English over the same stretch is rushed
RUSH_STEP_S = 5.0
RUSH_MIN_ENGLISH_SYLLABLES = 8
SLOW_DRAW_RATIO = 1.10      # a draw whose speech takes this many times the fastest draw of the same text is slow


def slow_draws(seconds_by_draw: Mapping[Any, float], ratio: float = SLOW_DRAW_RATIO) -> list[dict[str, Any]]:
    """Draws of ONE text (same words, same reference) whose finished length is ``ratio`` times the shortest draw's or more.  The finished length is the speech: sound before the first word and the follow word
    are cut from every draw, so a draw that runs longer than another spoke the same words more slowly, and what it adds sits inside the speech as holds and pauses (draw 3 of the first speaker's u1: 11.15 s against
    9.89 s, the one the listener heard stuttering).  [{"kind": "slow_draw", "draw", "seconds", "fastest", "times_fastest"}], longest first; empty with fewer than two draws."""
    clean = {k: float(v) for k, v in seconds_by_draw.items() if v and float(v) > 0}
    if len(clean) < 2:
        return []
    fastest = min(clean.values())
    return sorted(({"kind": "slow_draw", "draw": k, "seconds": round(v, 2), "fastest": round(fastest, 2), "times_fastest": round(v / fastest, 2)} for k, v in clean.items() if v >= ratio * fastest),
                  key=lambda d: -d["times_fastest"])


def english_syllables(text: str) -> int:
    from .omnivoice_tts import syllables

    return syllables(text)


def rushed_stretches(zulu_words: Sequence[Mapping[str, Any]], english_words: Sequence[Mapping[str, Any]], unit_s: float, *, offset_s: float = 0.0, step_s: float = RUSH_STEP_S,
                     ratio: float = RUSH_RATIO) -> list[dict[str, Any]]:
    """Where the Zulu says its syllables much faster than the speaker said theirs over the SAME stretch of the unit: in each ``step_s`` stretch, the Zulu's syllables a second (words by their start) over the English's
    (the speaker's own words in the source, times from the unit's start).  A unit can end on time and still rush its opening if the translation packs long words there (job 105f8a7b, second speaker u6: the
    first 10 s ran 5.9-6.7 syllables a second against her 4.2, the listener heard rushed tongue twisters, and the next 10 s were close to her pace).  The Zulu/English ratio is the cross-language yardstick
    (African Next Voices Zulu 3.9 syllables a second against the English interviews' 3.7); 1.3 is well above it.  [{"kind": "rushed_stretch", "at_s", "zulu_per_s", "english_per_s", "times_english"}]."""
    out: list[dict[str, Any]] = []
    at = 0.0
    while at < unit_s - 1.0:
        end = min(at + step_s, unit_s)
        length = end - at
        z = sum(zulu_syllables(str(w.get("text") or "")) for w in zulu_words if w.get("start_s") is not None and at <= float(w["start_s"]) < end)
        en_text = " ".join(str(w.get("text") or "") for w in english_words if at <= float(w["start_s"]) < end)
        e = english_syllables(en_text)
        if e >= RUSH_MIN_ENGLISH_SYLLABLES and length >= 2.0 and z / length >= ratio * e / length:
            out.append({"kind": "rushed_stretch", "at_s": round(at + offset_s, 1), "seconds": round(length, 1), "zulu_per_s": round(z / length, 2), "english_per_s": round(e / length, 2), "times_english": round(z / e, 2)})
        at = end
    return out


def lines(defects: Sequence[Mapping[str, Any]]) -> list[str]:
    """The defects as one readable line each, for a log or the finish."""
    out = []
    for d in defects:
        if d["kind"] == "stretched_word":
            out.append(f"{d['at_s']:.1f} s  '{d['word']}' is stretched: {d['seconds']:.2f} s for {d['syllables']} syllables ({d['seconds_a_syllable']:.2f} s each, the unit's median {d['unit_median']:.2f})")
        elif d["kind"] == "swallowed_syllable":
            out.append(f"{d['at_s']:.1f} s  '{d['word']}' has a syllable said twice in a row and goes by in {d['seconds']:.2f} s for {d['syllables']} syllables ({d['seconds_a_syllable']:.2f} s each, the unit's median {d['unit_median']:.2f}): one of them is likely swallowed")
        elif d["kind"] == "rushed_acronym":
            out.append(f"{d['at_s']:.1f} s  the acronym '{d['word']}' is run together: {d['seconds']:.2f} s for {d['syllables']} letters and prefix syllables ({d['seconds_a_syllable']:.2f} s each, the unit's median {d['unit_median']:.2f})")
        elif d["kind"] == "rushed_stretch":
            out.append(f"{d['at_s']:.0f}-{d['at_s'] + d['seconds']:.0f} s  rushed: {d['zulu_per_s']:.1f} syllables a second against the speaker's {d['english_per_s']:.1f} ({d['times_english']:.2f}x)")
        elif d["kind"] == "slow_draw":
            out.append(f"draw {d['draw']} takes {d['seconds']:.2f} s for the words another draw says in {d['fastest']:.2f} s ({d['times_fastest']:.2f}x): the extra sits inside the speech")
        elif d["kind"] == "long_gap_in_sentence":
            out.append(f"{d['at_s']:.1f} s  {d['seconds']:.2f} s of silence after '{d['word']}' inside its sentence: the speech breaks there")
        elif d["kind"] == "splice_gap":
            out.append(f"{d['at_s']:.1f} s  a join leaves {1000 * d['seconds']:.0f} ms of digital silence after '{d['word']}': the word is cut short and the next starts from nothing")
        else:
            out.append(f"{d['at_s']:.1f} s  a hole of {d['seconds']:.2f} s inside '{d['word']}'")
    return out
