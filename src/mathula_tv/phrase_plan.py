"""The English of a window as phrase blocks, with what each block asks of the isiZulu: the seconds the English speaker takes over it, the pause he takes after it and the syllables the voice speaks in that time.

The render puts each isiZulu sentence where the English phrase it answers begins.  A sentence shorter than its phrase leaves the English speaker talking over silence (job 66b33a83: 7-8 s of it in a
clip of two minutes, "the audio dies and comes back all over the video"); one longer than its phrase pushes the next one late.  The agent used to learn which sentences these were only after it had
written and measured them.  This is the other half, before it writes: one sentence to a block, the syllables that fill the block at the voice's pace, so that the silence between two sentences falls
where the English speaker also pauses.  Arithmetic over the word times, nothing decided: the agent keeps every fact and every choice of words.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

GAP_S = 0.25            # an English silence this long ends a phrase block (the speaker's own breath between two phrases)
MIN_BLOCK_S = 1.6       # a block that takes less than this is joined to the next one: a sentence cannot be so short and stay one
MAX_BLOCK_S = 9.0       # a block longer than this is split where the speaker is quietest inside it
LOW, HIGH = 0.92, 1.03  # the sentence fills its block: from this much of the budget (a little short is a breath) to this much (never past it)

NOTE = ("Write ONE isiZulu sentence for each block, with about the syllables shown (syllables_low to syllables_high), in the order of the blocks. The render puts a sentence where its English phrase "
        "begins, so a sentence with fewer syllables than its block leaves the speaker talking over silence, and one with more pushes the sentence after it late. A short block next to a long one can "
        "share a sentence (add their syllables). The pause after a block is the English speaker's own: it is where the silence between two of your sentences should fall. Facts and wording are yours: a "
        "shortfall is filled with what the English says there (a qualifier, who, where, the reason), never with an address word or a repeated phrase. voice_syllables_per_s is the pace used; "
        "your measurements show the true length.")


def _runs(words: Sequence[Mapping[str, Any]], gap_s: float) -> list[list[Mapping[str, Any]]]:
    runs: list[list[Mapping[str, Any]]] = []
    for word in words:
        if runs and float(word["start"]) - float(runs[-1][-1]["end"]) < gap_s:
            runs[-1].append(word)
        else:
            runs.append([word])
    return runs


def _split_long(run: list[Mapping[str, Any]], max_s: float) -> list[list[Mapping[str, Any]]]:
    """A run longer than ``max_s`` cut at its largest silence (at least 0.1 s), recursively."""
    if len(run) < 4 or float(run[-1]["end"]) - float(run[0]["start"]) <= max_s:
        return [run]
    gaps = [(round(float(run[i + 1]["start"]) - float(run[i]["end"]), 2), -abs(i + 1 - len(run) / 2.0), i) for i in range(1, len(run) - 2)]          # the largest silence, of equal ones the one nearest the middle
    biggest = max(gaps, default=(0.0, 0.0, 0))
    if biggest[0] < 0.1:
        return [run]
    cut = biggest[2] + 1
    return _split_long(run[:cut], max_s) + _split_long(run[cut:], max_s)


def blocks(words: Sequence[Mapping[str, Any]], voice_per_s: float, *, window_end_s: float | None = None, gap_s: float = GAP_S, min_block_s: float = MIN_BLOCK_S, max_block_s: float = MAX_BLOCK_S) -> list[dict[str, Any]]:
    """The phrase blocks of ``words`` ({"text", "start", "end"} in seconds, in order): [{n, english, at_s, speaks_s, pause_after_s, syllables_about, syllables_low, syllables_high}], ``at_s`` from the first word.
    ``voice_per_s``: the syllables a second the voice speaks; ``window_end_s``: where the window ends, so that the last block's pause is the silence he keeps to the end."""
    words = [w for w in words if str(w.get("text") or "").strip()]
    if not words or voice_per_s <= 0:
        return []
    runs = [part for run in _runs(words, gap_s) for part in _split_long(run, max_block_s)]
    merged: list[list[Mapping[str, Any]]] = []
    for run in runs:
        if merged and float(merged[-1][-1]["end"]) - float(merged[-1][0]["start"]) < min_block_s:
            merged[-1] = merged[-1] + run
        else:
            merged.append(run)
    if len(merged) > 1 and float(merged[-1][-1]["end"]) - float(merged[-1][0]["start"]) < min_block_s:
        merged[-2] = merged[-2] + merged[-1]          # a short last block joins the one before it
        merged.pop()
    first = float(merged[0][0]["start"])
    out: list[dict[str, Any]] = []
    for n, run in enumerate(merged, 1):
        start, end = float(run[0]["start"]), float(run[-1]["end"])
        after = (float(merged[n][0]["start"]) - end) if n < len(merged) else (max(0.0, float(window_end_s) - end) if window_end_s is not None else 0.0)
        about = (end - start) * voice_per_s
        inside = [{"at_s": round(float(run[i + 1]["start"]) - first, 2), "silence_s": round(float(run[i + 1]["start"]) - float(run[i]["end"]), 2), "after": " ".join(str(w["text"]).strip() for w in run[max(0, i - 2): i + 1])}
                  for i in range(len(run) - 1) if float(run[i + 1]["start"]) - float(run[i]["end"]) >= gap_s]          # his silences inside a block that was joined from shorter ones: where a sentence of yours may end
        out.append({"n": n, "english": " ".join(str(w["text"]).strip() for w in run), "at_s": round(start - first, 2), "speaks_s": round(end - start, 2), "pause_after_s": round(after, 2),
                    "syllables_about": int(round(about)), "syllables_low": int(round(about * LOW)), "syllables_high": int(round(about * HIGH)), **({"his_pauses_inside": inside} if inside else {})})
    return out
