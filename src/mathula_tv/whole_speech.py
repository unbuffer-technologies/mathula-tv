"""The units that follow each other in one speaker's speech, seen as one speech.

A dub is made one unit at a time, each against its own window, but a speaker's consecutive units are one run of speech: a clause that does not fit at the end of one unit can open the next, and a unit that runs
short has a neighbour with a fact to spare.  Job ec94dc84 (one speaker, 203 s, seven units) had six units ending 0.3-1.3 s early and none running over: nothing to borrow there, the whole speech was short.  A clip with
one unit over and its neighbour early is the case this view is for.

Free arithmetic over the last submission; it says where the time is and which neighbour can take it, and decides nothing.  What moves, and whether the English allows it (the clause the Zulu carries across must be
one the English of the receiving unit also says, or the sentence must run across the boundary), is the agent's judgement.
"""
from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

MOVE_MIN_S = 0.4              # a unit this far early or over is worth moving a clause for (the fit noise of one unit is about 2%)
WORDS_SHOWN = 7               # words of the English at each side of a boundary
RUNS_SHOWN = 6
_TERMINAL = re.compile(r"[.?!][\"'”’)\]]*\s*$")


def unit_rows(groups: Sequence[Mapping[str, Any]], items: Sequence[Mapping[str, Any]], english_of: Any) -> list[dict[str, Any]]:
    """One row per unit, in time order: its window, how far it runs over or ends early (the time the render spreads between its own sentences taken out of the early), its English and its Zulu.
    ``english_of(item)`` is the English of the item's source segments."""
    by_id = {str(i.get("item_id")): i for i in items}
    rows: list[dict[str, Any]] = []
    for g in groups:
        item = by_id.get(str(g.get("group_id")))
        if item is None:
            continue
        window, measured = int(g.get("window_ms") or 0), int(g.get("measured_ms") or 0)
        rows.append({"item_id": str(g["group_id"]), "speaker": str(g.get("speaker_id") or item.get("speaker_id") or ""), "start_ms": int(item.get("start_ms") or 0), "end_ms": int(item.get("end_ms") or 0),
                     "window_ms": window, "measured_ms": measured,
                     "early_ms": max(0, int(g.get("shortfall_ms") or 0) - int(g.get("spread_pause_ms") or 0)), "over_ms": max(0, measured - window),
                     "english": str(english_of(item) or "").strip(), "zulu": str(item.get("zulu_text") or "").strip()})
    rows.sort(key=lambda r: r["start_ms"])
    for a, b in zip(rows, rows[1:]):
        a["gap_after_ms"] = max(0, b["start_ms"] - a["end_ms"])
    return rows


def runs(rows: Sequence[Mapping[str, Any]]) -> list[list[Mapping[str, Any]]]:
    """Units that follow each other with the same speaker: a run ends where another voice speaks."""
    out: list[list[Mapping[str, Any]]] = []
    for row in rows:
        if out and out[-1][-1]["speaker"] == row["speaker"]:
            out[-1].append(row)
        else:
            out.append([row])
    return out


def _words(text: str, n: int, tail: bool) -> str:
    parts = text.split()
    return " ".join(parts[-n:] if tail else parts[:n])


def _boundary(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, Any]:
    return {"after": a["item_id"], "before": b["item_id"], "gap_s": round(a.get("gap_after_ms", 0) / 1000.0, 1), "english_continues": not _TERMINAL.search(a["english"]),
            "english_ends": _words(a["english"], WORDS_SHOWN, True), "english_resumes": _words(b["english"], WORDS_SHOWN, False)}


def _moves(run: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    moves = []
    for a, b in zip(run, run[1:]):
        gap = a.get("gap_after_ms", 0) / 1000.0
        for src, dst, direction in ((a, b, "forward"), (b, a, "back")):
            over, room = src["over_ms"] / 1000.0, dst["early_ms"] / 1000.0
            if over >= MOVE_MIN_S and room >= MOVE_MIN_S:
                about = round(min(over, room), 1)
                if direction == "forward":
                    how = f"{src['item_id']} runs {over:.1f} s over and {dst['item_id']} ends {room:.1f} s early: its closing clause ({about} s) can open {dst['item_id']}"
                else:
                    how = f"{src['item_id']} runs {over:.1f} s over and {dst['item_id']} before it ends {room:.1f} s early: its opening clause ({about} s) can close {dst['item_id']}"
                moves.append({"from": src["item_id"], "to": dst["item_id"], "about_s": about, "between": [a["item_id"], b["item_id"]], "gap_between_s": round(gap, 1), "how": how,
                              "english_continues": not _TERMINAL.search(a["english"])})
    return moves


NOTE = ("Units of one speaker that follow each other are one speech. over_s / early_s are the seconds the unit runs past its window or ends before it (after the render's own breath). A unit that runs over can hand its closing "
        "clause to the next unit when that unit ends early (moves), the more clearly where english_continues is true (the English sentence itself runs across the boundary); a clause the next unit's English does not "
        "say there must not be moved. Where several units run over and none ends early, leave out ONE least-important fact in the unit with the most to spare instead of squeezing all of them; where every unit ends "
        "early and none runs over, the whole speech is short: nothing to borrow, the time belongs to what the English still says (english_left_out). Never change a fact to make room.")


def view(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """The submission's runs of same-speaker units that follow each other (two or more units), with where their time is; None when no speaker has two units in a row."""
    shown = []
    for run in runs(rows):
        if len(run) < 2:
            continue
        early = sum(r["early_ms"] for r in run) / 1000.0
        over = sum(r["over_ms"] for r in run) / 1000.0
        shown.append({"speaker": run[0]["speaker"], "units": [r["item_id"] for r in run], "early_s": round(early, 1), "over_s": round(over, 1),
                      "per_unit": [f"{r['item_id']} {'+' if r['over_ms'] else '-'}{(r['over_ms'] or r['early_ms']) / 1000.0:.1f}s" for r in run if r["over_ms"] or r["early_ms"] >= 250],
                      "boundaries": [_boundary(a, b) for a, b in zip(run, run[1:])] if len(run) <= 8 else [], "moves": _moves(run),
                      "whole": ("short overall: every unit that is off ends early" if early > 0 and over == 0 else "over overall: units run past their windows and none has room" if over > 0 and early == 0 else None)})
    if not shown:
        return None
    shown.sort(key=lambda r: -(r["early_s"] + r["over_s"]))
    return {"runs": shown[:RUNS_SHOWN], "note": NOTE}


def neighbours(rows: Sequence[Mapping[str, Any]], item_id: str, reach: int = 1) -> dict[str, Any]:
    """The units of the same speaker before and after ``item_id`` (up to ``reach`` each side, never across another voice): their English and current Zulu, window, how far each runs over or ends early, the gap between."""
    ordered = list(rows)
    index = next((i for i, r in enumerate(ordered) if r["item_id"] == str(item_id)), None)
    if index is None:
        return {"error": "unknown_unit", "detail": f"{item_id} is not a unit of your current submission"}
    me = ordered[index]

    def show(r: Mapping[str, Any]) -> dict[str, Any]:
        return {"item_id": r["item_id"], "window_s": round(r["window_ms"] / 1000.0, 1), "measured_s": round(r["measured_ms"] / 1000.0, 1),
                "over_s": round(r["over_ms"] / 1000.0, 1), "early_s": round(r["early_ms"] / 1000.0, 1), "english": r["english"], "zulu": r["zulu"]}

    before, after = [], []
    for k in range(1, reach + 1):
        if index - k < 0 or ordered[index - k]["speaker"] != me["speaker"]:
            break
        before.insert(0, ordered[index - k])
    for k in range(1, reach + 1):
        if index + k >= len(ordered) or ordered[index + k]["speaker"] != me["speaker"]:
            break
        after.append(ordered[index + k])
    out: dict[str, Any] = {"unit": show(me), "before": [show(r) for r in before], "after": [show(r) for r in after]}
    if before:
        out["boundary_before"] = _boundary(before[-1], me)
    if after:
        out["boundary_after"] = _boundary(me, after[0])
    out["note"] = NOTE
    return out
