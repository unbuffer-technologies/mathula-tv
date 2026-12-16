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
    from .delivery import PAUSE_MARKER, STRETCH_MARKER

    clean = re.sub(r"~|\[[^\]]*\]", "", PAUSE_MARKER.sub(" ", STRETCH_MARKER.sub(" ", str(text or ""))))
    return sum(_syllables(word) for word in clean.split())


PACE_PAUSE_S = 0.35          # a gap this long between two words is a pause, not part of the talking


def english_pace(words: list[dict[str, Any]], start_s: float, end_s: float) -> dict[str, Any]:
    """How fast the English speaker talks in a window, from the source's own word times: words a second and syllables a second over the stretch from their first word to their last (pauses counted), the syllables
    a second while they are talking (gaps of 0.35 s or more left out), and the share of the stretch that is pause.  Empty when the window holds fewer than four timed words.  Syllables are counted by groups of
    vowels (omnivoice_tts.syllables), the same count that is used for the Zulu in dub_pace, so the two are comparable."""
    from .omnivoice_tts import syllables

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
            if 0 < gap < PACE_PAUSE_S:
                talking += gap
    syl = sum(syllables(str(w["text"])) for w in ws)
    return {"words_per_s": round(len(ws) / span, 2), "syllables_per_s": round(syl / span, 2), "talking_syllables_per_s": round(syl / max(talking, 0.1), 2), "pause_share_pct": round(max(0.0, 1.0 - talking / span) * 100.0)}


def dub_pace(text: str, seconds: float) -> dict[str, Any]:
    """The same figures for the Zulu a unit was measured at: its words and syllables (vowel groups, as english_pace) over the seconds of speech the voice took, pauses counted."""
    from .omnivoice_tts import syllables

    clean = re.sub(r"~|\[[^\]]*\]", "", re.sub(r"~(?:pause|stretch|compress)\d+", " ", str(text or "")))
    words = clean.split()
    if not words or seconds <= 0:
        return {}
    return {"words_per_s": round(len(words) / seconds, 2), "syllables_per_s": round(syllables(clean) / seconds, 2)}


def sentence_syllables(text: str) -> list[dict[str, Any]]:
    """[{"starts", "syllables"}] for each sentence of a text (a full stop, question mark or exclamation mark followed by a space and a capital ends one): where in the text the syllables are."""
    from .delivery import PAUSE_MARKER, STRETCH_MARKER

    clean = PAUSE_MARKER.sub(" ", STRETCH_MARKER.sub(" ", str(text or "")))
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


DENSE_MARGIN = 1.15          # a sentence is dense when the voice speaks it this much faster than the pace ceiling (the unit's average is held to the ceiling, so what is above it is a sentence the others are paying for)
_SENTENCE_END = re.compile(r"[.?!\u2026][\"'\u2019\u201d)]*$")


def _word_span(word: Mapping[str, Any]) -> tuple[float, float] | None:
    a = word.get("start_s", word.get("start"))
    b = word.get("end_s", word.get("end"))
    if a is None or b is None:
        return None
    return float(a), float(b)


def pace_syllables(text: str) -> int:
    """The syllables of a text as the PACE CEILING counts them (omnivoice_tts.syllables: groups of vowels, an acronym its letters), markers taken out: the ceiling's 5.8 is a rate in this count, and the density view's
    count (one vowel one syllable) runs about 15% higher, so a rate against the ceiling must use this one."""
    from .delivery import PAUSE_MARKER, STRETCH_MARKER
    from .omnivoice_tts import syllables

    return syllables(re.sub(r"~|\[[^\]]*\]", "", PAUSE_MARKER.sub(" ", STRETCH_MARKER.sub(" ", str(text or "")))))


def sentence_rates(words: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The sentences of a measured take with how fast the voice said each: syllables over the time from its first word to its last (the pauses inside it count; the silence between sentences does not).
    ``words`` carry ``text`` and ``start_s``/``end_s`` (or ``start``/``end``); a sentence ends on a word that ends in . ? ! or an ellipsis, with its closing quotes."""
    out: list[dict[str, Any]] = []
    current: list[Mapping[str, Any]] = []

    def close() -> None:
        spans = [x for x in (_word_span(w) for w in current) if x is not None]
        if not spans:
            return
        text = " ".join(str(w.get("text") or "") for w in current)
        start, end = spans[0][0], spans[-1][1]
        syl = pace_syllables(text)
        if end > start and syl:
            out.append({"text": text, "syllables": syl, "start_s": round(start, 2), "end_s": round(end, 2), "seconds": round(end - start, 2), "syllables_per_s": round(syl / (end - start), 1)})

    for word in words:
        if not isinstance(word, Mapping) or word.get("text") is None:
            continue
        current.append(word)
        if _SENTENCE_END.search(str(word["text"]).strip()):
            close()
            current = []
    if current:
        close()
    return out


RUN_MARGIN = 1.1          # a run of words between two pauses is rushed when the voice says it this much faster than the pace ceiling
RUN_PAUSE_S = 0.25          # a silence this long (or a sentence end) closes a run
RUN_MIN_SYLLABLES = 10          # a shorter run is a phrase, not a stretch of speech


def rushed_runs(words: Sequence[Mapping[str, Any]], ceiling: float) -> list[dict[str, Any]]:
    """The stretches of a take between two pauses (a silence of RUN_PAUSE_S or a sentence end) that the voice says faster than the pace ceiling allows (RUN_MARGIN), fastest first.  The sentence rate counts the
    pauses inside the sentence, so a sentence with two held commas can average 5.4 syllables a second while every run between them is said at 6.8 (job 6baff641 u1, 0:10 to 0:20: the voice hurries the words it
    has between its holds).  A display and a scoring term, never a gate."""
    if not ceiling or ceiling <= 0:
        return []
    runs: list[list[Mapping[str, Any]]] = [[]]
    previous_end: float | None = None
    for word in words:
        if not isinstance(word, Mapping) or word.get("text") is None:
            continue
        span = _word_span(word)
        if span is None:
            continue
        if previous_end is not None and span[0] - previous_end >= RUN_PAUSE_S and runs[-1]:
            runs.append([])
        runs[-1].append(word)
        previous_end = span[1]
        if _SENTENCE_END.search(str(word["text"]).strip()):
            runs.append([])
    found = []
    for run in runs:
        spans = [x for x in (_word_span(w) for w in run) if x is not None]
        if not spans:
            continue
        start, end = spans[0][0], spans[-1][1]
        text = " ".join(str(w.get("text") or "") for w in run)
        syl = pace_syllables(text)
        if syl >= RUN_MIN_SYLLABLES and end > start and syl / (end - start) >= ceiling * RUN_MARGIN:
            found.append({"text": text, "syllables": syl, "start_s": round(start, 2), "end_s": round(end, 2), "seconds": round(end - start, 2), "syllables_per_s": round(syl / (end - start), 1)})
    return sorted(found, key=lambda r: -r["syllables_per_s"])


ARTICULATION_BASELINE = 6.7          # syllables per second of WORD time (the forced aligner's word start to word end, the space between words and the pauses left out): the pace of the anchor Heidi Giokos (6.69) and the female reporter (6.60), the speakers the user holds up as the optimum fast pace; the Zulu dub is read the same way
ARTICULATION_TOLERANCE = 0.05          # a reading is over the baseline only when it clears it by more than the rounding of the word times


def word_time_rate(words: Sequence[Mapping[str, Any]]) -> float | None:
    """Syllables over the sum of the words' own durations (not the clock from the first word to the last): how fast the words are said.  Needs the aligner's word times."""
    spans = [x for x in (_word_span(w) for w in words) if x is not None]
    if not spans:
        return None
    seconds = sum(max(b - a, 0.0) for a, b in spans)
    syl = pace_syllables(" ".join(str(w.get("text") or "") for w in words))
    return round(syl / seconds, 2) if seconds >= 0.3 and syl else None


def word_time_dense(words: Sequence[Mapping[str, Any]], baseline: float = ARTICULATION_BASELINE, *, min_syllables: int = 8) -> list[dict[str, Any]]:
    """The sentences and the runs between two pauses of a take whose words are said faster than the baseline (word time, ``word_time_rate``), fastest first.  Each carries ``window_syllables_per_s``, the
    old reading over the clock, so the agent sees both.  A display and a scoring term, never a gate."""
    out = []
    seen: set[tuple[float, float]] = set()
    for kind, rows in (("sentence", sentence_rates(words)), ("run between two pauses", rushed_runs(words, 0.01))):
        for row in rows:
            key = (row["start_s"], row["end_s"])
            if key in seen or row["syllables"] < min_syllables:
                continue
            inside = [w for w in words if isinstance(w, Mapping) and (_word_span(w) or (None, None))[0] is not None and row["start_s"] - 0.005 <= _word_span(w)[0] and _word_span(w)[1] <= row["end_s"] + 0.005]
            value = word_time_rate(inside)
            if value is None or value <= baseline + ARTICULATION_TOLERANCE:
                continue
            seen.add(key)
            out.append({"text": row["text"], "syllables": row["syllables"], "start_s": row["start_s"], "end_s": row["end_s"], "seconds": row["seconds"], "syllables_per_s": value,
                        "window_syllables_per_s": row["syllables_per_s"], "kind": kind})
    return sorted(out, key=lambda r: -r["syllables_per_s"])


def voiced_dense(words: Sequence[Mapping[str, Any]], samples: Any, rate: int, ceiling: float, *, min_syllables: int = 8) -> list[dict[str, Any]]:
    """The sentences and the runs between pauses of a take that the voice says denser than the pace ceiling allows, read over the VOICED sound (speaker_pacing.articulation): syllables a second of the words
    themselves, with the space between words and the pauses left out.  The source baseline is read the same way (Heidi Giokos 5.8 over her voiced sound against 4.4 over her turns), so a take is held to the
    ceiling on the same footing; read over the window a Zulu sentence of 5.4 was 7.5 over its voiced sound (job 6baff641 u1).  Densest first; ``window_syllables_per_s`` is the old reading."""
    from . import speaker_pacing as sp

    if not ceiling or ceiling <= 0:
        return []
    candidates = [(dict(r), "sentence") for r in sentence_rates(words)] + [(dict(r), "run between two pauses") for r in rushed_runs(words, 0.01)]
    seen: set[tuple[float, float]] = set()
    unique = []
    for row, kind in candidates:          # a run that is a whole sentence is listed once, as the sentence
        key = (row["start_s"], row["end_s"])
        if key in seen or row["syllables"] < min_syllables:
            continue
        seen.add(key)
        unique.append((row, kind))
    if not unique:
        return []
    rates = sp.articulation(samples, rate, [(r["start_s"], r["end_s"]) for r, _ in unique], [r["syllables"] for r, _ in unique], reference_spans=[(float(words[0].get("start_s", words[0].get("start"))), float(words[-1].get("end_s", words[-1].get("end"))))] if words else None)
    found = []
    for (row, kind), value in zip(unique, rates):
        if value is not None and value >= ceiling * DENSE_MARGIN:
            found.append({"text": row["text"], "syllables": row["syllables"], "start_s": row["start_s"], "end_s": row["end_s"], "seconds": row["seconds"], "syllables_per_s": value,
                          "window_syllables_per_s": row["syllables_per_s"], "kind": kind})
    return sorted(found, key=lambda r: -r["syllables_per_s"])


def dense_sentences(words: Sequence[Mapping[str, Any]], ceiling: float, *, min_syllables: int = 12) -> list[dict[str, Any]]:
    """The sentences of a take that run denser than the pace ceiling allows for (``DENSE_MARGIN``), densest first: what the agent restructures (split, shorter words, fewer long nouns in a row)."""
    if not ceiling or ceiling <= 0:
        return []
    found = [r for r in sentence_rates(words) if r["syllables"] >= min_syllables and r["syllables_per_s"] >= ceiling * DENSE_MARGIN]
    return sorted(found, key=lambda r: -r["syllables_per_s"])
