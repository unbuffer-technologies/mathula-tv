"""A measured unit as the render will place it: sentence by sentence, with the silence after each one and how much of it falls where the English speaker is talking.

The measuring tools report a unit's length as one number, but the render does more than speak the unit: it moves each sentence to where the English phrase it answers begins (block_sync.retime), and the
silence that makes up the difference is dead air whenever the Zulu sentence is shorter than the English one.  Job 66b33a83 (Newzroom 405) had 17 such silences of 0.4 s and more, 9.4 s of them over a speaker
who was talking, and the agent, which saw only the unit's total (inside its window), reported "zero residual dead air" after a whole bounded pass.  This module is the view that was missing: arithmetic over
the measured words, the targets the render uses and the English words, nothing decided."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

RUN_BREAK_S = 0.4              # a pause between two English words this long ends a run of speech (as Workbench._english_speaking reads it)
MIN_SILENCE_S = 0.5            # a silence shorter than this is a breath, not a hole
MIN_OVER_SPEECH_S = 0.4        # a silence that has this much of the speaker's talking inside it is dead air
NOTE = ("placed_sentences is the unit as the render will lay it out: each sentence moved to where the English phrase it answers begins (at_s counts from the speaker's first word), with the silence after it "
        "(silence_after_s), how much of that silence is over English speech (over_speech_s, what the speaker says there in english_says) and the join's cap (a join is never made longer than 1.4 s). "
        "dead_air lists the silences over speech: the Zulu sentence before the join ends before the English phrase does. The syllables to add are for THAT sentence (at this unit's own pace): it is not made "
        "longer by moving words, only by saying more in the sentence that answers the English; the unit's other sentences do not move. Shown, never decided on.")


def _runs(english: Sequence[Mapping[str, Any]]) -> list[list[float]]:
    runs: list[list[float]] = []
    for word in english:
        a, b = float(word["start"]), float(word["end"])
        if runs and a - runs[-1][1] < RUN_BREAK_S:
            runs[-1][1] = max(runs[-1][1], b)
        else:
            runs.append([a, b])
    return runs


def _over_speech(runs: Sequence[Sequence[float]], a: float, b: float) -> float:
    return sum(max(0.0, min(b, hi) - max(a, lo)) for lo, hi in runs)


def _says(english: Sequence[Mapping[str, Any]], a: float, b: float, limit: int = 8) -> str:
    words = [str(w["text"]) for w in english if a - 0.05 <= (float(w["start"]) + float(w["end"])) / 2.0 <= b + 0.05]
    return " ".join(words[:limit]) + (" ..." if len(words) > limit else "")


def view(words: Sequence[Mapping[str, Any]], texts: Sequence[str], changes: Sequence[float], targets: Sequence[float | None], english: Sequence[Mapping[str, Any]],
         window_end_s: float, unit_syllables: int, *, join_cap_s: float = 1.4) -> dict[str, Any] | None:
    """``words``: the unit's words as the render places them ({"span", "start_s", "end_s"}, after block_sync.retime); ``texts``: the text of each span; ``changes``: what retime changed at each join (s);
    ``targets``: the English phrase starts (s after the English speaker's first word, None where the words anchor nothing); ``english``: the English words of the window ({"text", "start", "end"}, absolute
    seconds); ``window_end_s``: where the window ends (absolute); ``unit_syllables``: the unit's syllables, for the pace the advice is in.  None when there is nothing to show."""
    spans: dict[int, list[float]] = {}
    for w in words:
        k = int(w["span"])
        a, b = float(w["start_s"]), float(w["end_s"])
        spans[k] = [min(a, spans[k][0]), max(b, spans[k][1])] if k in spans else [a, b]
    order = sorted(spans)
    if len(order) < 1 or len(english) < 2:
        return None
    first = spans[order[0]][0]
    anchor = float(english[0]["start"])
    absolute = lambda t: anchor + (t - first)          # noqa: E731 - the unit's first word sounds where the English speaker's does
    runs = _runs(english)
    speech_s = sum(spans[k][1] - spans[k][0] for k in order)
    pace = (unit_syllables / speech_s) if speech_s > 0 and unit_syllables > 0 else None
    rows: list[dict[str, Any]] = []
    dead: list[dict[str, Any]] = []
    for position, k in enumerate(order):
        start, end = spans[k]
        last = position == len(order) - 1
        following = window_end_s if last else absolute(spans[order[position + 1]][0])
        gap_a, gap_b = absolute(end), following
        silence = max(0.0, gap_b - gap_a)
        over = _over_speech(runs, gap_a, gap_b) if silence > 0 else 0.0
        row: dict[str, Any] = {"n": position + 1, "starts": str(texts[k] if k < len(texts) else "")[:28], "at_s": round(start - first, 2), "ends_s": round(end - first, 2),
                               ("silence_to_window_end_s" if last else "silence_after_s"): round(silence, 2)}
        if over >= 0.05:
            row["over_speech_s"] = round(over, 2)
            row["english_says"] = _says(english, gap_a, gap_b)
        if not last and position < len(targets) and targets[position] is not None and float(targets[position]) >= 0:          # -1.0 = block_sync.RUN_ON: the English does not pause there, no phrase start to show
            row["english_phrase_begins_s"] = round(float(targets[position]) + 0.0, 2)
            if position < len(changes) and silence >= join_cap_s - 0.03:
                row["join_at_its_cap"] = True
        rows.append(row)
        if silence >= MIN_SILENCE_S and over >= MIN_OVER_SPEECH_S:
            entry = {"after_sentence": position + 1 if not last else "last (to the window's end)", "silence_s": round(silence, 2), "over_speech_s": round(over, 2), "english_says": _says(english, gap_a, gap_b)}
            if pace:
                entry["syllables_to_add_to_sentence"] = {"n": position + 1, "about": max(1, int(round(over * pace)))}
            dead.append(entry)
    out: dict[str, Any] = {"sentences": rows, "dead_air_total_s": round(sum(float(d["over_speech_s"]) for d in dead), 2)}
    if dead:
        out["dead_air"] = dead
    if pace:
        out["unit_pace_syllables_per_s"] = round(pace, 1)
    return out
