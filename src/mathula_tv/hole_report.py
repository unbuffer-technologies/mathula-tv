"""The holes of a finished run, each traced to the mechanism that made it (job 66b33a83, 2026-12-20: a hole is a symptom, and a word edit mends it only when the edit meets its cause).

    holes(settings, job_id, run_id) -> [{"kind": "unit_short" | "overrun" | "held" | "inside", ...}]

Read from the studio's placed audio (``Console.studio_run``: every word with its start and end) against the English speaker's own words (``transcript_en_raw.json``):

* ``unit_short``  the unit's last word ends before its window does and the English is still speaking in the gap before the next unit: the unit says too little, and WORDS (what the English still says) are the cure.
* ``overrun``     inside a unit, the sentence before the join ends after the English phrase the next sentence answers has begun: the join sits at its floor and the rest of the hole is the floor; shorten THAT sentence.
* ``collision``   a unit's last word ends after the next unit's first word has begun: the two voices talk over each other (job 801d7c80 r3, 1:17: a unit lengthened by 13 syllables came out 4 s longer and ran 1.6 s into the next); the unit says too much, cut words from ITS end.
* ``held``        the join waits for the English speaker's own pause (a matched pause, not a defect; reported, never repaired).
* ``inside``      one generation's own pause at a comma or full stop (the voice's; wording does not cure it; reported, never repaired).

``repairable`` lists unit_short, overrun and collision, the ones a rewording can mend.  Nothing here decides anything: it is what ``dub_repair`` is told.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

HOLE_S = 0.4                     # a stretch of silence between two words this long is a hole
UNIT_SHORT_S = 0.6               # a unit ending this much before its window with the English still speaking is open
COLLISION_S = 0.15               # two units' words overlapping this long are a collision
OVERRUN_LATE_S = 0.3             # a sentence ending this much after the English phrase for the next begins
FLOOR_MS = 450                   # block_sync's join floor


def _speech_in(words: Sequence[tuple[float, float, str]], a: float, b: float) -> float:
    return sum(max(0.0, min(b, e) - max(a, s)) for s, e, _t in words if e > a and s < b)


def _english(words: Sequence[tuple[float, float, str]], a: float, b: float) -> str:
    return " ".join(t for s, _e, t in words if a - 0.05 <= s <= b + 0.05)


def find(answer: Mapping[str, Any], windows: Mapping[str, tuple[float, float]], english_words: Sequence[tuple[float, float, str]],
         targets_of: Any = None) -> list[dict[str, Any]]:
    """The holes of a studio ``answer`` (units, sentences with words).  ``windows``: item id -> (start s, end s).  ``targets_of(unit id)``: the join targets of a unit (or None: joins are not classified)."""
    units = {u["index"]: u["id"] for u in answer.get("units") or []}
    words: list[tuple[float, float, str, int, str]] = []
    for sentence in answer.get("sentences") or []:
        uid = units.get(sentence["unit"])
        for w in sentence.get("words") or []:
            words.append((float(w["start"]), float(w["end"]), uid, int(sentence["index"]), w["text"]))
    words.sort()
    found: list[dict[str, Any]] = []
    for (s1, e1, u1, i1, t1), (s2, e2, u2, i2, t2) in zip(words, words[1:]):
        gap = s2 - e1
        if gap < HOLE_S:
            continue
        inside = _speech_in(english_words, e1, s2)
        base = {"from_s": round(e1, 2), "to_s": round(s2, 2), "seconds": round(gap, 2), "english_inside_s": round(inside, 2), "after": t1, "before": t2, "unit": u1,
                "english": _english(english_words, e1 - 1.2, s2 + 0.6)}
        if u1 == u2 and i1 == i2:
            found.append({**base, "kind": "inside", "sentence": i1})
        elif u1 == u2:
            targets = targets_of(u1) if targets_of else None
            target = targets[i1] if targets and i1 < len(targets) else None
            a_end = max(w[1] for w in words if w[2] == u1 and w[3] == i1)
            if target is not None and target >= 0 and a_end - target > -0.05 and a_end - target >= OVERRUN_LATE_S:
                found.append({**base, "kind": "overrun", "sentence": i1, "late_s": round(a_end - target, 2), "english_phrase_begins_s": round(target, 2)})
            elif target is not None and target >= 0 and target - a_end > 0.05:
                found.append({**base, "kind": "held", "sentence": i1, "waits_s": round(target - a_end, 2)})
            else:
                found.append({**base, "kind": "join", "sentence": i1})
        else:
            w1 = windows.get(u1, (0.0, 0.0))
            short = w1[1] - e1
            if short >= UNIT_SHORT_S and inside >= HOLE_S:
                found.append({**base, "kind": "unit_short", "next_unit": u2, "unit_ends_before_window_s": round(short, 2), "window_end_s": round(w1[1], 2)})
    order = sorted(windows, key=lambda uid: windows[uid][0])
    for a, b in zip(order, order[1:]):
        ends = [w[1] for w in words if w[2] == a]
        starts = [w[0] for w in words if w[2] == b]
        if ends and starts and max(ends) - min(starts) >= COLLISION_S:
            found.append({"kind": "collision", "unit": a, "next_unit": b, "overlap_s": round(max(ends) - min(starts), 2), "unit_end_s": round(max(ends), 2),
                          "window_end_s": round(windows[a][1], 2), "next_starts_s": round(min(starts), 2), "english_inside_s": 0.0,
                          "english": _english(english_words, min(starts) - 1.0, max(ends) + 0.2)})
    return found


def repairable(found: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [h for h in found if h.get("kind") in ("unit_short", "overrun", "collision")]


def over_english(found: Sequence[Mapping[str, Any]]) -> float:
    """The seconds of English speech the repairable holes sit over, plus the seconds two units talk over each other: the figure the repair is compared by (never a gate for a person's ear, only for keeping the better of two renders)."""
    return round(sum(float(h.get("english_inside_s") or 0.0) + float(h.get("overlap_s") or 0.0) for h in repairable(found)), 2)


def compare_measured(groups: Sequence[Mapping[str, Any]], answer: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Per unit: the length the agent measured (the run's scorecard), the length of the audio the studio finished (first word to last word of the unit), the window, and how many sentences the unit has.
    A unit that is one generation matches to a few hundredths of a second (job 801d7c80: units 1 and 3, 0.00 and -0.04 s); a unit of several sentences came out 1.2 and 3.3 s shorter in the finish than in the
    measurement (units 4 and 2).  The two paths plan the unit alike (same spans, gaps and settings), so the difference is in the takes: this table is what the next job gets to show where it comes from."""
    measured = {str(g.get("group_id")): g for g in groups}
    rows = []
    for unit in answer.get("units") or []:
        card = measured.get(str(unit["id"]))
        if not card or not card.get("measured_ms"):
            continue
        sentences = [x for x in answer.get("sentences") or [] if x.get("unit") == unit["index"]]
        finished = (float(unit["end_s"]) - float(unit["start_s"])) * 1000.0
        rows.append({"unit": unit["id"], "window_ms": int(card["end_ms"]) - int(card["start_ms"]), "measured_ms": int(card["measured_ms"]), "finished_ms": int(round(finished)),
                     "finished_minus_measured_ms": int(round(finished - int(card["measured_ms"]))), "sentences": len(sentences)})
    return rows


def measured_vs_finished(settings: Any, job_id: str, run_id: str) -> list[dict[str, Any]]:
    from .console import Console

    work = Path(settings.work_dir)
    card = json.loads((work / "experience" / "runs" / run_id / job_id[:8] / "r1" / "scorecard.json").read_text(encoding="utf-8"))
    return compare_measured(card.get("groups") or [], Console(work).studio_run(job_id, run_id))


def holes(settings: Any, job_id: str, run_id: str) -> list[dict[str, Any]]:
    from .console import Console

    work = Path(settings.work_dir)
    short = job_id[:8]
    con = Console(work)
    answer = con.studio_run(job_id, run_id)
    sub = json.loads((work / "experience" / "runs" / run_id / short / "r1" / "submission.json").read_text(encoding="utf-8"))
    windows = {i["item_id"]: (i["start_ms"] / 1000.0, i["end_ms"] / 1000.0) for i in sub["items"]}
    src = json.loads((work / "experience" / "corpus" / short / "analysis" / "transcript_en_raw.json").read_text(encoding="utf-8"))
    english = [(float(w["start"]), float(w["end"]), w["text"]) for w in (src.get("words") or [])]
    index = {u["id"]: u["index"] for u in answer.get("units") or []}
    cache: dict[str, Any] = {}

    def targets_of(uid: str) -> list[float | None] | None:
        if uid not in cache:
            try:
                k = int(index[uid]) if uid in index else None
                if k is None:
                    cache[uid] = None
                else:
                    corpus, group, spans, _gaps, _ref = con._draw_unit(job_id, run_id, k)
                    voice = con._run_voice(job_id, run_id, group.get("group_id") or group.get("item_id"))
                    backend = con._omni_with(voice)
                    targets, _room = backend.block_targets(group, spans, corpus)
                    raw = backend._raw_window(group, corpus)
                    first = float(raw[0]["start"]) if raw else 0.0
                    cache[uid] = [None if t is None else (t if t < 0 else first + t) for t in targets]
            except Exception:                                                          # noqa: BLE001 - a join that cannot be classified is reported plainly
                cache[uid] = None
        return cache[uid]

    return find(answer, windows, english, targets_of)
