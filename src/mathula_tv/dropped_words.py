"""The speaker's words the English the agent translates from has left out, and the seconds he spent saying them.

The remastered English (english_remaster) is the speaker's finished thought: fillers, false starts and self-repairs are taken out.  A unit still has the speaker's whole window, and the time he spent
on those words is in it.  A Zulu unit translated from the remastered English alone therefore ends early by about that much, and the silence sits wherever the dropped words were (job 667cc6a1, prod-w6,
unit 8: "Now what they need," 1.24 s at the end of the unit and 0.6 s of "uh" were dropped; the unit ended 2.0 s early and the Zulu stood silent for two seconds while his lips moved).

This reads the source audio's word timings against the English the agent is shown and says which words of the speaker are not in it and how long each stretch took.  Evidence the agent weighs, never a
gate: it may put a short Zulu lead-in where a real lead-in was dropped, or lengthen a sentence it meant to keep, or leave the early end as it is.  Nothing is invented: the words are the speaker's own.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any, Mapping, Sequence

EDGE_S = 0.3             # a dropped stretch that starts or ends this close to the unit's edge sits at that edge: the silence it leaves is at the start or the end of the unit
SHOWN = 4                # the longest stretches shown for a unit; the total always covers all of them

NOTE = ("Soft evidence, not a gate. The English you were given has these words of the speaker's left out (fillers, false starts, a repeated or repaired phrase), but the unit's window still holds the time he "
        "spent saying them, so a Zulu unit built from the English alone ends early by about that much (unless it was made longer elsewhere), and the silence sits where the words were (at the end of the unit when the dropped stretch is its last words). "
        "Where a dropped stretch is a real lead-in (\"Now what they need,\") you may keep a short Zulu rendering of it; fillers (uh, you know) are not worth a word. Add nothing the speaker did not say, and "
        "leave the early end as it is when the unit reads best that way.")


def tokens(text: object) -> list[str]:
    """Lower-case words without punctuation (apostrophes kept), the same on both sides of a comparison."""
    return re.findall(r"[a-z0-9']+", str(text or "").lower().replace("’", "'").replace("‘", "'"))


def _words_inside(words: Sequence[Mapping[str, Any]], start_ms: int, end_ms: int) -> list[Mapping[str, Any]]:
    inside = [w for w in words if float(w["start"]) >= start_ms / 1000 - 0.05 and float(w["end"]) <= end_ms / 1000 + 0.05]
    inside.sort(key=lambda w: float(w["start"]))
    return inside


def left_out(words: Sequence[Mapping[str, Any]], english: str, start_ms: int, end_ms: int) -> dict[str, Any] | None:
    """What the speaker said in ``[start_ms, end_ms)`` that ``english`` does not carry: ``{"seconds", "stretches": [{"said", "seconds", "at"}]}``, or None when nothing is missing.

    The source audio's words are compared with the English by a sequence match.  A word the English says somewhere else (the remaster moves a ``because`` clause) is not missing, and a stretch the
    English rewords with words of its own (a corrected name, ``you know, if`` -> ``that if``) is not counted: the figure is what was certainly left out, a stretch with no English words left to say it."""
    inside = _words_inside(words, start_ms, end_ms)
    flat: list[tuple[str, int]] = [(t, i) for i, w in enumerate(inside) for t in tokens(w.get("text"))]              # one entry per token, remembering its word
    now = tokens(english)
    if not flat or not now:
        return None
    ops = [op for op in SequenceMatcher(None, [t for t, _ in flat], now, autojunk=False).get_opcodes() if op[0] != "equal"]
    spare: dict[str, list[int]] = {}                                  # English tokens no audio token was matched to, by the op they sit in: what a word said elsewhere can be matched with
    for n, (_, _, _, b1, b2) in enumerate(ops):
        for t in now[b1:b2]:
            spare.setdefault(t, []).append(n)
    room = [b2 - b1 for _, _, _, b1, b2 in ops]                      # English tokens each op still has to say its own stretch with
    unmatched: list[list[int]] = []
    for n, (_, a1, a2, _, _) in enumerate(ops):
        mine = []
        for k in range(a1, a2):
            homes = spare.get(flat[k][0])
            if homes:
                room[homes.pop(0)] -= 1                              # said elsewhere in the English: moved, not dropped
            else:
                mine.append(k)
        unmatched.append(mine)
    stretches: list[dict[str, Any]] = []
    unit_start, unit_end = start_ms / 1000.0, end_ms / 1000.0
    for n, mine in enumerate(unmatched):
        if not mine:
            continue
        if ops[n][0] == "replace" and room[n] > 0:                    # the English has words of its own for this stretch: it was reworded, not left out
            continue
        first, last = inside[flat[mine[0]][1]], inside[flat[mine[-1]][1]]
        began, ended = float(first["start"]), float(last["end"])
        seconds = ended - began
        if seconds <= 0:
            continue
        text = " ".join(str(inside[i].get("text", "")).strip() for i in range(flat[mine[0]][1], flat[mine[-1]][1] + 1)).strip()
        if began - unit_start <= EDGE_S:
            at = "the start of the unit"
        elif unit_end - ended <= EDGE_S:
            at = "the end of the unit"
        else:
            at = f"{began - unit_start:.1f} s into the unit, {unit_end - ended:.1f} s before it ends"
        stretches.append({"said": text, "seconds": round(seconds, 2), "at": at})
    if not stretches:
        return None
    stretches.sort(key=lambda x: -x["seconds"])
    return {"seconds": round(sum(x["seconds"] for x in stretches), 2), "stretches": stretches[:SHOWN], **({"more_stretches": len(stretches) - SHOWN} if len(stretches) > SHOWN else {})}


def segments_for(source_text: str, english_by_segment: Sequence[tuple[str, str]]) -> list[str] | None:
    """The segment ids whose English, in order, makes exactly ``source_text`` (words only): the unit an agent is checking when it sends text without saying which unit it is.  None when no run of
    segments matches (the text was reworded, so nothing is claimed about its window)."""
    want = tokens(source_text)
    if not want:
        return None
    parts = [(sid, tokens(text)) for sid, text in english_by_segment]
    for i in range(len(parts)):
        joined: list[str] = []
        for j in range(i, len(parts)):
            joined = joined + parts[j][1]
            if joined == want:
                return [sid for sid, _ in parts[i:j + 1]]
            if len(joined) >= len(want):
                break
    return None
