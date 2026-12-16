"""One plan for a unit from the numbers of one measurement: time fitting by the WORDS.

The speech should end inside its window: at most its breath margin early, never late.  The listener's rule (2026-12-09): the duration markers ``~stretchN`` / ``~compressN`` (delivery) are not used to fit a
window, because a unit that is stretched or compressed to fit speaks at a different pace from the sentence before it and the one after it, and the speech stops being consistent from sentence to sentence.  The
window is fitted by changing what is said: gap filling is rephrasing and filling words (what the English left out, then the courtesies of discourse); compacting to the window is rephrasing and fact reduction.
Pace matching is a separate question (pace_vs_source), and a marker for it is one setting for a speaker's whole dub, never a per-unit fit."""
from __future__ import annotations

from typing import Any

END_MARGIN_S = 0.1               # the speech ends this much before the window's end at the latest
MAX_ADD_WORDS_PCT = 15           # the words may grow by this share of the unit's syllables at most (a fuller unit, not padding); the rest of a gap is the speaker's own pause
MAX_CUT_WORDS_PCT = 25           # ... and may shrink by this share by rephrasing; a bigger cut is the plan too, flagged, because the window is a hard limit

FILL_LADDER = ["rephrase: say what the English says more fully (a fuller construction, not new facts)",
               "fill words: what the English left out (english_left_out), then the courtesies of discourse (see Closing the window)"]
COMPACT_LADDER = ["rephrase: the same meaning in fewer syllables",
                  "fact reduction: leave out the least important fact, once, where there is most room (never a name or a figure the English leans on)"]


def plan(*, spoken_s: float, window_s: float, breath_s: float, words: int, syllables: int, source_words_per_s: float | None = None, factor_now: float = 1.0,
         pace_ceiling: float = 5.8) -> dict[str, Any]:
    """The plan for a unit measured at ``spoken_s`` seconds of speech, for a window of ``window_s`` seconds of which ``breath_s`` may stay silent at the end: nothing to change, or how many syllables to add or take
    out and the ladder to do it by.  (``words``, ``source_words_per_s``, ``factor_now`` and ``pace_ceiling`` are kept for the callers; the fit does not use a marker.)"""
    if spoken_s <= 0 or window_s <= 0 or not syllables:
        return {}
    end_lo, end_hi = max(window_s - breath_s, 0.0), max(window_s - END_MARGIN_S, 0.1)
    out: dict[str, Any] = {"spoken_s": round(spoken_s, 2), "window_s": round(window_s, 2), "ends_between_s": [round(end_lo, 2), round(end_hi, 2)]}
    if end_lo <= spoken_s <= end_hi:
        out.update(mode="fits", say="the speech ends inside its window: change nothing for time")
        return out
    seconds_per_syllable = spoken_s / syllables
    change = round(((window_s - breath_s / 2.0) - spoken_s) / seconds_per_syllable)         # syllables to add (+) or take out (-) to end in the middle of the breath margin
    adding = change > 0
    room = round(syllables * (MAX_ADD_WORDS_PCT if adding else MAX_CUT_WORDS_PCT) / 100.0)
    limited = abs(change) > room
    out.update(mode="words", direction="add" if adding else "cut", syllables=abs(change), ladder=FILL_LADDER if adding else COMPACT_LADDER, **({"limited": True} if limited else {}),
               say=(f"change the words: {'add' if adding else 'take out'} about {abs(change)} syllables ({'gap filling' if adding else 'compacting to the window'}), by the ladder, then measure again"
                    + (f"; the English has room for about {room} syllables more, so add that and let the rest be the speaker's own pause at the end" if limited and adding else "")
                    + (f"; that is a large cut ({abs(change)} of {syllables} syllables): rephrase first, then leave out the least important fact" if limited and not adding else "")))
    return out
