"""How densely a measured unit's speech is packed, against real spoken isiZulu rather than against the English the unit was written from.

The agent writes a unit to fill the time its English speaker occupied.  Zulu has more syllables than the English for the same meaning, so a unit that fills the window can be packed: the voice then runs its
syllables together and swallows some (job 498abe36: "okwesikhathi eside" at 0:43, the unit's first 14 s).  Nothing the agent saw measured that: its length guide is in characters, the English is the
yardstick of the older ``draw_defects.rushed_stretches``, and the word-level pace of a swallowed phrase is not unusual (a count per word did not separate the phrases the ear flagged, 2026-11-23).  What is
measurable and Zulu's own is the stretch: syllables a second, pauses included, over ten seconds of the unit against the same figure for 478 h of human-transcribed spoken Zulu monologues
(African Next Voices: 3.9 a second, 3.5-4.2 by domain; see the project memory on syllable pace).

This is shown beside a measurement and never decided on: no gate, no score.  The agent reads it and chooses what to leave out.
"""
from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

REFERENCE_PER_S = 3.9          # spoken Zulu monologues, syllables a second with their pauses (African Next Voices, 478 h)
WINDOW_S = 10.0                # a stretch long enough that its pauses are in it
MIN_UNIT_S = 8.0               # a shorter unit has no stretches to compare: only its whole
SHOW_FROM = 1.25               # a stretch is listed from this many times the reference
SHOW_MAX = 3

NOTE = ("how packed the unit's speech is, in syllables a second with the pauses counted, against real spoken isiZulu (monologues of 478 h of recordings run at {ref} a second; news is read a little faster). "
        "It is shown, not judged: a stretch well above the reference is where the voice runs syllables together and a listener hears the end of a phrase swallowed. The cure is fewer syllables there "
        "(what the speaker repeated, a connective, a hedge: never a name, a number or a claim), not a different order of the same ones; the time that frees is a pause.")


SPARSE_BELOW = 0.85            # a stretch under this share of the reference pace, while the English speaker is talking, is sparse: the viewer sees lips move over thin speech
SPARSE_ACTIVE = 0.5            # ... and "while he is talking" is at least this share of the stretch spoken in the source audio
SPARSE_TARGET_PER_S = 3.7      # what a sparse stretch could carry: a little under the reference, news pace without packing

# A representative stretch of Zulu news speech (no names, no figures), counted and "spoken" by the free estimator to read a reference clip's pace in syllables a second.
PROBE_TEXT = ("Ngingakuqinisekisa ukuthi sikulo mfelandawonye okwesikhathi eside, futhi lo mfelandawonye uzinzile kulesi sifundazwe. Lawa ngamaqembu akhuluma ngesonto eledlule, aphothula lesi sivumelwano "
              "esinaso lapha kulesi sikhathi samanje. Esigxile kakhulu kukho wukuhlinzekwa kwezidingo zabantu, ukufeza amagunya ethu kanye nezithembiso esazenza ngesikhathi somkhankaso wokhetho.")

FILL_NOTE = ("Where the speaker is talking and your Zulu is thin (sparse: a stretch well under the pace of spoken Zulu, with room_syllables it could carry), level the unit: first say a fact from a packed stretch "
             "nearby here instead (same topic and speaker, a sentence at a time, never a name or figure on screen at that moment, logged in approach_notes), then a fact you left out for the time, shorter; only then "
             "a short discourse particle real speech uses (check how often with attested_zulu), a few in the unit. Never in a stretch at or above the pace, never a restated fact, an intensifier the speaker did not "
             "use or a copy of his stall. A pause is better than a particle that is not natural there.")


BREATH_MIN_S = 0.3             # the breath a unit keeps: a tenth of its window, never under 0.3 s nor over 1.5 s (a unit that ends this much before its window is not short: the render puts the time between its sentences)
BREATH_MAX_S = 1.5
BREATH_SHARE = 0.10


def _syllables(text: str) -> int:
    from .draw_defects import zulu_syllables

    return zulu_syllables(text)


def text_syllables(text: str) -> int:
    """The syllables a Zulu text is spoken with, counted exactly the way the density view counts them (one vowel one syllable; a spelled acronym its letters, the prefix before its hyphen as a word); a ~pauseN
    marker and a [bracket] are not spoken.  A count the writer can read before anything is spoken: the model writing the Zulu does not count syllables reliably (its own '53' was 61)."""
    from .delivery import PAUSE_MARKER

    clean = re.sub(r"~|\[[^\]]*\]", "", PAUSE_MARKER.sub(" ", str(text or "")))
    return sum(_syllables(word) for word in clean.split())


def sentence_syllables(text: str) -> list[dict[str, Any]]:
    """[{"starts", "syllables"}] for each sentence of a text (a full stop, question mark or exclamation mark followed by a space and a capital ends one): where in the text the syllables are."""
    from .delivery import PAUSE_MARKER

    clean = PAUSE_MARKER.sub(" ", str(text or ""))
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-ɏ\"'(])", clean) if p.strip()]
    return [{"starts": p[:28], "syllables": text_syllables(p)} for p in parts]


def breath_margin_s(window_s: float) -> float:
    """The time a unit may end before its window without being short of it."""
    return round(max(BREATH_MIN_S, min(BREATH_MAX_S, BREATH_SHARE * max(0.0, float(window_s)))), 2)


def voice_pace(ref_text: str, ref_seconds: float) -> float | None:
    """The syllables a second this voice speaks Zulu at when it clones this reference clip: the free estimator's reading of PROBE_TEXT at the clip's pace (the voice copies its reference's pace and pauses).
    None without a clip text or length.  A slower, pausing reference gives fewer syllables a second, so the same window holds fewer syllables before the voice rushes."""
    from . import omnivoice_duration as od

    if not str(ref_text or "").strip() or float(ref_seconds or 0) <= 0:
        return None
    seconds = od.estimate_seconds([PROBE_TEXT], [], str(ref_text), float(ref_seconds), 1.0, acronym_factor=od.ACRONYM_FACTOR) - od.EDGE_PAD_S
    return round(text_syllables(PROBE_TEXT) / seconds, 2) if seconds > 0 else None


def budget(window_s: float, pace: float | None = None) -> dict[str, Any]:
    """{"about", "dense_from", "breath_s"} for a window: the syllables real spoken Zulu fills the window less its breath with (``about``), and the count from which the unit's pace is listed as packed (``dense_from``,
    SHOW_FROM times the reference over the whole window).  News is read a little faster than monologues: between the two is ordinary, above the second is where the voice swallowed ends of phrases (job 498abe36).

    With ``pace`` (the voice's own syllables a second on this unit's reference clip) it also says how many syllables the voice needs to FILL the window (``fills_at_voice_pace``) and how many seconds of the window a
    unit written to ``about`` leaves unspoken (``unspoken_at_budget_s``): job 498abe36's voice spoke about 5 a second, so 390 syllables left 21 s of silence while the speaker talked."""
    window = max(0.0, float(window_s))
    breath = breath_margin_s(window)
    out = {"about": int(round(max(0.0, window - breath) * REFERENCE_PER_S / 5.0)) * 5, "dense_from": int(round(window * REFERENCE_PER_S * SHOW_FROM / 5.0)) * 5, "breath_s": breath}
    if pace and pace > 0:
        fills = int(round(max(0.0, window - breath) * pace / 5.0)) * 5
        out.update({"voice_per_s": round(float(pace), 1), "fills_at_voice_pace": fills, "unspoken_at_budget_s": round(max(0.0, (fills - out["about"]) / float(pace)), 1)})
    return out


def fit_advice(window_ms: float, measured_ms: float, syllables: int) -> dict[str, Any] | None:
    """The gap between a unit and its window in syllables at the unit's own measured pace, with the breath it keeps: {"to_window_ms", "ms_per_syllable", "breath_ms", "syllables_to_change", "at_budget"}.
    Negative ``syllables_to_change`` is a cut (the unit runs past its window); positive is room to add, and only the room beyond the breath margin and only up to the budget of spoken Zulu (``at_budget``
    says the unit is already there, so the time left stays the breath between its sentences).  None without a unit, a window or a measurement."""
    try:
        window, measured, count = float(window_ms), float(measured_ms), int(syllables)
    except (TypeError, ValueError):
        return None
    if window <= 0 or measured <= 0 or count <= 0:
        return None
    per = measured / count
    gap = window - measured
    breath = breath_margin_s(window / 1000.0) * 1000.0
    if gap < 0:
        return {"to_window_ms": int(round(gap)), "ms_per_syllable": round(per, 1), "breath_ms": int(breath), "syllables_to_change": int(round(gap / per)), "at_budget": False}
    usable = max(0.0, gap - breath)
    add = int(round(usable / per))
    room = max(0, budget(window / 1000.0)["about"] - count)
    out = {"to_window_ms": int(round(gap)), "ms_per_syllable": round(per, 1), "breath_ms": int(breath), "syllables_to_change": min(add, room), "at_budget": add > room}
    if add > room:                      # at the budget with time to spare: what stays silent is more than the breath, and no syllables are to be added to close it
        out["left_after_budget_ms"] = int(round(max(0.0, usable - room * per)))
    return out


def reading(syllables: int, window_s: float) -> dict[str, Any]:
    """How a text's syllables stand against its window's budget: {"syllables", "about", "dense_from", "over_by_about" | "room_for_about", "reading"}."""
    b = budget(window_s)
    out: dict[str, Any] = {"syllables": int(syllables), "budget_about": b["about"], "dense_from": b["dense_from"]}
    if syllables > b["dense_from"]:
        out["over_by_about"] = int(round((syllables - b["about"]) / 5.0)) * 5
        out["reading"] = "packed: the voice will run syllables together and swallow phrase ends; take syllables out (see the note)"
    elif syllables > b["about"]:
        out["over_by_about"] = int(round((syllables - b["about"]) / 5.0)) * 5
        out["reading"] = "above the pace of spoken Zulu but within what news is read at: fine if nothing in it is a run of long words"
    else:
        out["room_for_about"] = int(round((b["about"] - syllables) / 5.0)) * 5
        out["reading"] = "inside the budget: the time left is the breath between its sentences, not a gap to fill"
    return out


def stretches(words: Sequence[Mapping[str, Any]], unit_s: float, *, window_s: float = WINDOW_S, english: Sequence[tuple[float, float]] | None = None) -> dict[str, Any] | None:
    """{"unit_per_s", "reference_per_s", "times_reference", "fastest": [{"at_s", "to_s", "per_s", "times_reference"}]} for a measured unit, from its words on the unit's timeline; None when the unit is too short to compare.

    With ``english`` (the seconds, on the unit's timeline, in which the source speaker is talking) it also lists ``sparse``: the stretches where he talks and the Zulu is thin (under SPARSE_BELOW of the reference), with
    the syllables the stretch has room for (``room_syllables``): the filler map, where a natural particle costs the pace nothing."""
    rows = [(float(w["start_s"]), _syllables(str(w.get("text") or ""))) for w in words if w.get("start_s") is not None]
    rows = [(at, n) for at, n in rows if n > 0]
    if not rows or unit_s < MIN_UNIT_S:
        return None
    count = max(1, int(unit_s // window_s))
    edges = [i * unit_s / count for i in range(count + 1)]          # equal stretches that end at the unit's end: no short tail to read a pause as slowness
    fastest, sparse = [], []
    for lo, hi in zip(edges, edges[1:]):
        per = sum(n for at, n in rows if lo <= at < hi or (hi >= unit_s and at >= hi)) / (hi - lo)
        if per >= SHOW_FROM * REFERENCE_PER_S:
            fastest.append({"at_s": round(lo, 1), "to_s": round(hi, 1), "per_s": round(per, 1), "times_reference": round(per / REFERENCE_PER_S, 2)})
        elif english is not None and per < SPARSE_BELOW * REFERENCE_PER_S:
            talking = sum(max(0.0, min(hi, b) - max(lo, a)) for a, b in english) / (hi - lo)
            room = int(round(max(0.0, SPARSE_TARGET_PER_S - per) * (hi - lo) / 5.0)) * 5
            if talking >= SPARSE_ACTIVE and room >= 5:
                sparse.append({"at_s": round(lo, 1), "to_s": round(hi, 1), "per_s": round(per, 1), "speaker_talking_pct": int(round(talking * 100)), "room_syllables": room})
    whole = sum(n for _, n in rows) / unit_s
    fastest.sort(key=lambda r: -r["per_s"])
    sparse.sort(key=lambda r: -r["room_syllables"])
    out = {"unit_per_s": round(whole, 1), "reference_per_s": REFERENCE_PER_S, "times_reference": round(whole / REFERENCE_PER_S, 2), "fastest": fastest[:SHOW_MAX]}
    if sparse:
        out["sparse"] = sparse[:SHOW_MAX]
    return out


def note() -> str:
    return NOTE.format(ref=REFERENCE_PER_S)
