"""Which words of a sentence open up when the sentence is made longer, and which only get slower.

The pace audition (pace_audition.py) draws one sentence at the natural length and at 5 ... 50 percent longer.  A longer sentence is not clearer all through: a short word the voice
gives 0.2 s (ukuthi, benu) stays squeezed whatever the sentence's length, while a word that was squeezed at the natural pace can come out whole at +30 percent.  This reads, for every word
of every version, how long it is, how loud, and how well the aligner can place its sounds (``conf``, 0 to 1: a word whose sounds run together scores low), and says per word what the
longer versions did.

It is a display for the listener (and the agent), never a verdict that picks or ranks anything: the ear says which words are rushed (feedback_pronunciation_by_ear, feedback_recogniser_display_only).
"""
from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np

CLEAR = 0.95            # the confidence from which a word's sounds are taken as resolved (the aligner scores a word said whole at 0.95 to 1.0; the squeezed ones in job 6baff641 scored 0.58 to 0.90)
FRAME_S = 0.01          # delivery.track's frame: 10 ms


def word_rows(text: str, audio: np.ndarray, rate: int, align: Callable[[str, Any, int], Sequence[Any]],
              track: Callable[[np.ndarray, int], tuple[np.ndarray, np.ndarray]]) -> list[dict[str, Any]]:
    """One row per word of ``text`` in the audio of one version: its place, length, loudness and aligner confidence (None where the aligner cannot place the word)."""
    words = str(text).split()
    placed = list(align(" ".join(words), audio, rate) or [])
    _semitones, loudness = track(audio, rate)
    rows: list[dict[str, Any]] = []
    for index, word in enumerate(words):
        found = placed[index] if index < len(placed) else None
        if not found:
            rows.append({"word": word, "conf": None})
            continue
        start, end = float(found["start"]), float(found["end"])
        first = int(start / FRAME_S)
        frames = loudness[first:max(int(end / FRAME_S), first + 1)]
        rows.append({"word": word, "start": round(start, 3), "end": round(end, 3), "dur": round(end - start, 3), "conf": round(float(found.get("score") or 0.0), 2),
                     "loud": round(float(np.percentile(frames, 90)), 1) if len(frames) else None})
    return rows


def _label(percent: int) -> str:
    return "the natural draw" if percent == 0 else f"+{percent}%"


def response(versions: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """What lengthening did to each word.  ``versions`` is [{"percent": 0, "words": word_rows(...)}, ...] for the versions heard (the natural one first or not: sorted here).

    Per word a verdict: ``clear`` (resolved at the natural draw: a longer sentence only makes it slower), ``opens`` (not resolved at the natural draw, resolved from some longer version: ``opens_at``),
    ``stays_low`` (not resolved at any version heard: its length is not what holds it, so it needs time of its own), ``unknown`` (not resolved and no longer version heard yet), ``unmeasured``."""
    heard = sorted((v for v in versions if v.get("words")), key=lambda v: int(v["percent"]))
    if not heard:
        return {"words": [], "heard": [], "note": "no version of this sentence is made yet"}
    natural = heard[0]
    longer = heard[1:]
    out: list[dict[str, Any]] = []
    for index, base in enumerate(natural["words"]):
        series = [(int(v["percent"]), v["words"][index]) for v in heard if index < len(v["words"])]
        strip = " · ".join(f"{_label(p)} {r['conf']:.2f}" for p, r in series if r.get("conf") is not None)
        item: dict[str, Any] = {"word": base["word"], "strip": strip, "conf": {str(p): r.get("conf") for p, r in series}, "dur": {str(p): r.get("dur") for p, r in series}}
        if base.get("conf") is None:
            item.update(verdict="unmeasured", say="the aligner could not place this word")
        elif base["conf"] >= CLEAR:
            item.update(verdict="clear", say=f"clear at the natural draw ({base['conf']:.2f})" + ("; a longer version only makes it slower" if longer else ""))
        else:
            opened = next(((p, r) for p, r in series[1:] if r.get("conf") is not None and r["conf"] >= CLEAR), None)
            if opened is not None:
                grown = f", {base['dur']:.2f} s to {opened[1]['dur']:.2f} s" if base.get("dur") and opened[1].get("dur") else ""
                item.update(verdict="opens", opens_at=opened[0], say=f"opens at {_label(opened[0])} ({base['conf']:.2f} to {opened[1]['conf']:.2f}{grown})")
            elif longer:
                best = max((r["conf"] for _p, r in series if r.get("conf") is not None), default=base["conf"])
                item.update(verdict="stays_low", say=f"not clear at any version heard (best {best:.2f}, {base.get('dur', 0):.2f} s): length is not what holds it")
            else:
                item.update(verdict="unknown", say=f"not clear at the natural draw ({base['conf']:.2f}); make a longer version to see whether more time opens it")
        out.append(item)
    needed = [w["opens_at"] for w in out if w["verdict"] == "opens"]
    low = [w["word"] for w in out if w["verdict"] == "stays_low"]
    note = f"{len(heard)} version(s) heard: {', '.join(_label(int(v['percent'])) for v in heard)}. A display: play the marked words and trust the ear."
    return {"words": out, "heard": [int(v["percent"]) for v in heard], "opens_by": max(needed) if needed else None, "stays_low": low, "note": note}
