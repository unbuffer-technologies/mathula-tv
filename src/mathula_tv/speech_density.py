"""How long a unit's speech is and how much text a window holds, in the voice's own terms.

OmniVoice fixes a length from the TEXT WEIGHT alone (a letter 1, a space 0.2, a punctuation mark 0.5, a digit 3.5: omnivoice_duration.weight) at the pace of the reference clip (and its speed), so everything here
counts weight, never syllables (user, 2026-12-24: the syllable rules are retired).  The voice never says text faster than that pace: more text makes it longer, not denser.  So there is no "packed" speech to
warn of, only a window that is over- or under-filled.  The reference pace of a professional is the SABC isiZulu newsreaders' (voice_pace).

This is shown beside a measurement and never decided on: no gate, no score.  The agent reads it and chooses what to say.
"""
from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from . import omnivoice_duration as od
from . import voice_pace as vp

REFERENCE_PER_S = vp.NEWS_POINTS_PER_S          # weight a second: a professional newsreader, when the voice's own pace is not known
WINDOW_S = 10.0                # a stretch long enough that its pauses are in it
MIN_UNIT_S = 8.0               # a shorter unit has no stretches to compare: only its whole

SPARSE_BELOW = 0.85            # a stretch under this share of the reference pace, while the English speaker is talking, is sparse: the viewer sees lips move over thin speech
SPARSE_ACTIVE = 0.5            # ... and "while he is talking" is at least this share of the stretch spoken in the source audio
SPARSE_TARGET_PER_S = 13.5     # what a sparse stretch could carry, weight a second

NOTE = "weight_per_s is the text weight the voice says a second in this unit (a professional newsreader: {ref}). A sparse stretch is thin Zulu where the speaker is talking."

# A representative stretch of Zulu news speech (no names, no figures): a reference clip's pace for Zulu is read by computing how the voice would say it.
PROBE_TEXT = ("Ngingakuqinisekisa ukuthi sikulo mfelandawonye okwesikhathi eside, futhi lo mfelandawonye uzinzile kulesi sifundazwe. Lawa ngamaqembu akhuluma ngesonto eledlule, aphothula lesi sivumelwano "
              "esinaso lapha kulesi sikhathi samanje. Esigxile kakhulu kukho wukuhlinzekwa kwezidingo zabantu, ukufeza amagunya ethu kanye nezithembiso esazenza ngesikhathi somkhankaso wokhetho.")

FILL_NOTE = ("Where the speaker is talking and your Zulu is thin (sparse: a stretch well under the voice's pace, with the room_weight it could carry), level the unit: first say a fact from a crowded stretch "
             "nearby here instead (same topic and speaker, a sentence at a time, never a name or figure on screen at that moment, logged in approach_notes), then a fact you left out for the time, shorter; only then "
             "a short discourse particle real speech uses (check how often with attested_zulu), a few in the unit. Never a restated fact, an intensifier the speaker did not "
             "use or a copy of his stall. A pause is better than a particle that is not natural there.")


BREATH_MIN_S = 0.3             # the breath a unit keeps: a tenth of its window, never under 0.3 s nor over 1.5 s (a unit that ends this much before its window is not short: the render puts the time between its sentences)
BREATH_MAX_S = 1.5
BREATH_SHARE = 0.10

_PACE_PAUSE_S = 0.35          # a gap this long between two words is a pause, not part of the talking


def _clean(text: str) -> str:
    """What is spoken of a text: ~pause and ~stretch markers and [brackets] are not."""
    from .delivery import PAUSE_MARKER, STRETCH_MARKER

    return " ".join(re.sub(r"~\w*|\[[^\]]*\]", " ", PAUSE_MARKER.sub(" ", STRETCH_MARKER.sub(" ", str(text or "")))).split())


def text_weight(text: str) -> int:
    """The weight the voice gives a text, to the nearest whole point."""
    return int(round(od.weight(_clean(text))))


def english_pace(words: list[dict[str, Any]], start_s: float, end_s: float) -> dict[str, Any]:
    """How fast the English speaker talks in a window, from the source's own word times: words and text weight a second over the stretch from their first word to their last (pauses counted), the weight a second
    while they are talking (gaps of 0.35 s or more left out), and the share of the stretch that is pause.  Empty when the window holds fewer than four timed words."""
    ws = [w for w in words if start_s - 0.05 <= float(w["start"]) < end_s]
    if len(ws) < 4:
        return {}
    span = float(ws[-1]["end"]) - float(ws[0]["start"])
    if span <= 0:
        return {}
    talking = 0.0
    for i, w in enumerate(ws):
        talking += float(w["end"]) - float(w["start"])
        if i + 1 < len(ws):
            gap = float(ws[i + 1]["start"]) - float(w["end"])
            if 0 < gap < _PACE_PAUSE_S:
                talking += gap
    total = od.weight(" ".join(str(w["text"]).strip() for w in ws))
    return {"words_per_s": round(len(ws) / span, 2), "weight_per_s": round(total / span, 1), "talking_weight_per_s": round(total / max(talking, 0.1), 1), "pause_share_pct": round(max(0.0, 1.0 - talking / span) * 100.0)}


def dub_pace(text: str, seconds: float) -> dict[str, Any]:
    """The same figures for the Zulu a unit was measured at, over the seconds of speech the voice took, pauses counted."""
    clean = _clean(text)
    words = clean.split()
    if not words or seconds <= 0:
        return {}
    return {"words_per_s": round(len(words) / seconds, 2), "weight_per_s": round(od.weight(clean) / seconds, 1)}


def sentence_weights(text: str) -> list[dict[str, Any]]:
    """[{"starts", "weight"}] for each sentence of a text: where in the text the weight is."""
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-ɏ\"'(])", _clean(text)) if p.strip()]
    return [{"starts": p[:28], "weight": text_weight(p)} for p in parts]


def breath_margin_s(window_s: float) -> float:
    """The time a unit may end before its window without being short of it."""
    return round(max(BREATH_MIN_S, min(BREATH_MAX_S, BREATH_SHARE * max(0.0, float(window_s)))), 2)


def voice_pace(ref_text: str, ref_seconds: float, speed: float = 1.0) -> float | None:
    """The text weight a second of speech this voice says Zulu at when it clones this reference clip at this speed: PROBE_TEXT computed as the voice would say it (voice_estimator).  None without a clip."""
    from . import voice_estimator

    if not str(ref_text or "").strip() or float(ref_seconds or 0) <= 0:
        return None
    sentences = [s.strip() for s in re.split(r"(?<=\.)\s+", PROBE_TEXT) if s.strip()]
    seconds = sum(voice_estimator.sentence_seconds(sentences, od.seconds_per_weight(str(ref_text), float(ref_seconds)), speed or 1.0))
    return round(od.weight(PROBE_TEXT) / seconds, 1) if seconds > 0 else None


def budget(window_s: float, pace: float | None = None) -> dict[str, Any]:
    """{"about", "dense_from", "breath_s"} for a window: the text weight that fills the window less its breath (``about``) at the voice's pace (``pace``, weight a second; the newsreaders' when unknown), and the
    weight from which the unit runs past its window (``dense_from``)."""
    window = max(0.0, float(window_s))
    breath = breath_margin_s(window)
    rate = float(pace) if pace and pace > 0 else REFERENCE_PER_S
    out = {"about": int(round(max(0.0, window - breath) * rate / 5.0)) * 5, "dense_from": int(round(window * rate / 5.0)) * 5, "breath_s": breath}
    if pace and pace > 0:
        out["voice_per_s"] = round(float(pace), 1)
    return out


def fit_advice(window_ms: float, measured_ms: float, weight: int) -> dict[str, Any] | None:
    """The gap between a unit and its window in text weight at the unit's own measured pace, with the breath it keeps: {"to_window_ms", "ms_per_weight", "breath_ms", "weight_to_change", "at_budget"}.
    Negative ``weight_to_change`` is a cut (the unit runs past its window); positive is room to add, beyond the breath margin only.  None without a unit, a window or a measurement."""
    try:
        window, measured, count = float(window_ms), float(measured_ms), int(weight)
    except (TypeError, ValueError):
        return None
    if window <= 0 or measured <= 0 or count <= 0:
        return None
    per = measured / count
    gap = window - measured
    breath = breath_margin_s(window / 1000.0) * 1000.0
    if gap < 0:
        return {"to_window_ms": int(round(gap)), "ms_per_weight": round(per, 1), "breath_ms": int(breath), "weight_to_change": int(round(gap / per)), "at_budget": False}
    usable = max(0.0, gap - breath)
    return {"to_window_ms": int(round(gap)), "ms_per_weight": round(per, 1), "breath_ms": int(breath), "weight_to_change": int(round(usable / per)), "at_budget": usable <= 0}


def reading(weight: int, window_s: float, pace: float | None = None) -> dict[str, Any]:
    """How a text's weight stands against its window: {"weight", "budget_about", "dense_from", "over_by_about" | "room_for_about", "reading"}."""
    b = budget(window_s, pace)
    out: dict[str, Any] = {"weight": int(weight), "budget_about": b["about"], "dense_from": b["dense_from"]}
    if weight > b["dense_from"]:
        out["over_by_about"] = int(round((weight - b["about"]) / 5.0)) * 5
        out["reading"] = "past the window at the voice's pace: the unit runs long; take text out (what was repeated, a connective, a hedge; never a name, a number or a claim)"
    elif weight > b["about"]:
        out["over_by_about"] = int(round((weight - b["about"]) / 5.0)) * 5
        out["reading"] = "fills the window into its breath"
    else:
        out["room_for_about"] = int(round((b["about"] - weight) / 5.0)) * 5
        out["reading"] = "inside the budget: the time left is the breath between its sentences, not a gap to fill"
    return out


def stretches(words: Sequence[Mapping[str, Any]], unit_s: float, *, window_s: float = WINDOW_S, english: Sequence[tuple[float, float]] | None = None) -> dict[str, Any] | None:
    """{"unit_per_s", "reference_per_s", "sparse"?} for a measured unit, from its words on the unit's timeline, in weight a second; None when the unit is too short to compare.  With ``english`` (the seconds, on
    the unit's timeline, in which the source speaker is talking) it lists ``sparse``: the stretches where he talks and the Zulu is thin, with the weight the stretch has room for (``room_weight``)."""
    rows = [(float(w["start_s"]), od.weight(str(w.get("text") or "")) + 0.2) for w in words if w.get("start_s") is not None]
    rows = [(at, n) for at, n in rows if n > 0.2]
    if not rows or unit_s < MIN_UNIT_S:
        return None
    count = max(1, int(unit_s // window_s))
    edges = [i * unit_s / count for i in range(count + 1)]          # equal stretches that end at the unit's end: no short tail to read a pause as slowness
    sparse = []
    for lo, hi in zip(edges, edges[1:]):
        per = sum(n for at, n in rows if lo <= at < hi or (hi >= unit_s and at >= hi)) / (hi - lo)
        if english is not None and per < SPARSE_BELOW * REFERENCE_PER_S:
            talking = sum(max(0.0, min(hi, b) - max(lo, a)) for a, b in english) / (hi - lo)
            room = int(round(max(0.0, SPARSE_TARGET_PER_S - per) * (hi - lo) / 5.0)) * 5
            if talking >= SPARSE_ACTIVE and room >= 10:
                sparse.append({"at_s": round(lo, 1), "to_s": round(hi, 1), "per_s": round(per, 1), "speaker_talking_pct": int(round(talking * 100)), "room_weight": room})
    sparse.sort(key=lambda r: -r["room_weight"])
    out: dict[str, Any] = {"unit_per_s": round(sum(n for _, n in rows) / unit_s, 1), "reference_per_s": REFERENCE_PER_S}
    if sparse:
        out["sparse"] = sparse[:3]
    return out


def note() -> str:
    return NOTE.format(ref=REFERENCE_PER_S)
