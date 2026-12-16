"""How each speaker paces their English, and how the Zulu dub paces the same speaker: pauses, steadiness, dragged words.

A calm Commissioner speaks in long flowing stretches (261 words, 6 pauses of a quarter second or more in the SABC cross-examination); a dub that stops at every comma turns that speaker into someone
else.  This is the source-audio-first reading of the speaker's own pacing, taken from the word times of the job (``analysis/azure_stt.json``, speakers from ``analysis/azure_diarization.json``)
and, for the dub, from the word times of the finished audio.  It is evidence set side by side for the agent and for the listener: no number here decides anything, and no label ("calm", "halting")
is given from a threshold: the speakers are described by their own figures, and the dub by the same ones.
"""
from __future__ import annotations

import json
import re
import statistics
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

PAUSE_S = 0.25               # a silence this long between two words is a pause the speaker (or the voice) took
WINDOW_S = 3.0               # the pace is read over windows of this length
DRAGGED_S = 0.7              # a word this long, said at three syllables a second or fewer, is dragged out


def _syllables(text: str) -> int:
    word = re.sub(r"[^a-z]", "", str(text).lower())
    count = len(re.findall(r"[aeiouy]+", word))
    if word.endswith("e") and count > 1 and not word.endswith(("le", "ee")):
        count -= 1
    return max(count, 1)


def source_words(job_root: Path | str) -> list[dict[str, Any]]:
    """The source's words with the speaker of each (the diarization turn that contains it): {start, end, text, speaker}."""
    root = Path(job_root) / "analysis"
    stt = json.loads((root / "azure_stt.json").read_text(encoding="utf-8"))
    turns = json.loads((root / "azure_diarization.json").read_text(encoding="utf-8")).get("turns") or []
    spans = [(float(t["start"]), float(t["end"]), str(t.get("speaker"))) for t in turns]
    words = []
    for phrase in stt.get("phrases") or []:
        for w in phrase.get("words") or []:
            start = w["offsetMilliseconds"] / 1000.0
            end = start + w["durationMilliseconds"] / 1000.0
            speaker = next((s for a, b, s in spans if a - 0.05 <= start < b + 0.05), "?")
            words.append({"start": start, "end": end, "text": str(w["text"]), "speaker": speaker})
    return sorted(words, key=lambda w: w["start"])


def _quantiles(values: Sequence[float]) -> list[float] | None:
    ordered = sorted(values)
    return [round(ordered[int(len(ordered) * p)], 2) for p in (0.1, 0.5, 0.9)] if ordered else None


def profile(words: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """The pacing of one stretch of words ({start, end, text}, in time order, of one speaker): pauses per hundred words, how long they are, the pace over three-second windows, dragged words."""
    ws = sorted(words, key=lambda w: float(w["start"]))
    if len(ws) < 5:
        return {"words": len(ws)}
    gaps = [float(b["start"]) - float(a["end"]) for a, b in zip(ws, ws[1:])]
    pauses = [g for g in gaps if PAUSE_S <= g < 3.0]
    n_inside = n_between = 0
    for a, b in zip(ws, ws[1:]):
        if PAUSE_S <= float(b["start"]) - float(a["end"]) < 3.0:
            if re.search(r"[.?!]$", str(a["text"]).strip()):
                n_between += 1
            else:
                n_inside += 1
    speech_s = sum(float(w["end"]) - float(w["start"]) for w in ws)
    rates = []
    first, last = float(ws[0]["start"]), float(ws[-1]["end"])
    t = first
    while t + WINDOW_S <= last:
        inside = [w for w in ws if t <= float(w["start"]) < t + WINDOW_S]
        if inside:
            rates.append(sum(_syllables(w["text"]) for w in inside) / WINDOW_S)
        t += WINDOW_S
    dragged = [w["text"] for w in ws if float(w["end"]) - float(w["start"]) >= DRAGGED_S and _syllables(w["text"]) / (float(w["end"]) - float(w["start"])) <= 3.0]
    return {
        "words": len(ws),
        "pauses": len(pauses),
        "speech_s": round(speech_s),
        "pauses_per_speech_minute": round(60 * len(pauses) / speech_s, 1) if speech_s else None,   # per minute, not per word: Zulu says the same thing in about half the words
        "inside_sentence_per_speech_minute": round(60 * n_inside / speech_s, 1) if speech_s else None,
        "between_sentences_per_speech_minute": round(60 * n_between / speech_s, 1) if speech_s else None,
        "pause_median_s": round(statistics.median(pauses), 2) if pauses else None,
        "pause_longest_s": round(max(pauses), 2) if pauses else None,
        "pace_windows_p10_p50_p90": _quantiles(rates),
        "pace_sd": round(statistics.pstdev(rates), 2) if len(rates) > 1 else None,
        "dragged_words": dragged[:6],
    }


def by_speaker(words: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for w in words:
        grouped.setdefault(str(w.get("speaker")), []).append(w)
    return {speaker: profile(items) for speaker, items in grouped.items()}


def compare(source: Mapping[str, Any], dub: Mapping[str, Any], name: str = "") -> str:
    """One line a writer or a listener can read: the speaker's pacing against the dub's."""
    if source.get("pauses_per_speech_minute") is None or dub.get("pauses_per_speech_minute") is None:
        return f"{name}: not enough words to compare"
    return (f"{name}: English {source['pauses_per_speech_minute']} pauses per minute of speech ({source['inside_sentence_per_speech_minute']} inside sentences; median {source['pause_median_s']} s, longest {source['pause_longest_s']} s), pace sd {source['pace_sd']}; "
            f"Zulu {dub['pauses_per_speech_minute']} per minute ({dub['inside_sentence_per_speech_minute']} inside sentences; median {dub['pause_median_s']} s, longest {dub['pause_longest_s']} s), pace sd {dub['pace_sd']}"
            + (f"; dragged: {', '.join(dub['dragged_words'])}" if dub.get("dragged_words") else ""))


# -- pauses read from the audio ----------------------------------------------------------------------------
# The recogniser's word times are padded in fluent speech (a reporter who plainly breathes between phrases came out with 0 pauses in 210 s, the anchor Heidi Giokos with 3.6 a minute against 6.0 in the
# audio), so the pauses a speaker takes, and the ones the dub makes, are read the same way from the audio itself: a silence is a stretch of 0.25 s or more whose level sits in the lowest 30% between the
# speaker's own noise floor (10th percentile of the level in their turns) and their loud speech (90th), inside their turn and away from its edges.  Counted per 60 seconds of speech, so a 76-second
# stretch and a 6-minute one give a figure on the same scale, and in either language.
FLOOR_TO_LOUD = 0.3
FRAME_S = 0.01


def audio_profile(samples: Any, rate: int, turns: Sequence[tuple[float, float]], *, syllables: int | None = None) -> dict[str, Any]:
    """The pauses of one speaker's turns read from the audio: per 60 s of speech (and per 100 syllables when ``syllables`` is given), their median and longest length, and the levels used.
    ``samples`` is mono; ``turns`` are (start, end) seconds of that speaker, the dub's units or the source's diarization turns."""
    import numpy as np

    audio = np.asarray(samples, dtype="float32")
    hop = max(int(rate * FRAME_S), 1)
    frames = len(audio) // hop
    if frames == 0 or not turns:
        return {"speech_s": 0}
    level = 20 * np.log10(np.sqrt((audio[: frames * hop].reshape(frames, hop) ** 2).mean(1)) + 1e-6)
    per_s = int(round(1 / FRAME_S))
    chosen = [level[int(a * per_s): int(b * per_s)] for a, b in turns if b > a]
    chosen = [c for c in chosen if len(c)]
    if not chosen:
        return {"speech_s": 0}
    loud = np.concatenate(chosen)
    floor, top = float(np.percentile(loud, 10)), float(np.percentile(loud, 90))
    threshold = floor + FLOOR_TO_LOUD * (top - floor)
    speech_s = sum(len(c) for c in chosen) * FRAME_S
    found: list[float] = []
    for c in chosen:
        quiet = list(c < threshold) + [False]
        run = 0
        for i, flag in enumerate(quiet):
            if flag:
                run += 1
                continue
            if run * FRAME_S >= PAUSE_S and i - run > 15 and i < len(quiet) - 1:          # not at the turn's own edges
                found.append(run * FRAME_S)
            run = 0
    out: dict[str, Any] = {
        "speech_s": round(speech_s),
        "pauses": len(found),
        "pauses_per_speech_minute": round(60 * len(found) / speech_s, 1) if speech_s else None,
        "pause_median_s": round(float(np.median(found)), 2) if found else None,
        "pause_longest_s": round(max(found), 2) if found else None,
        "floor_db": round(floor), "loud_db": round(top),
    }
    if syllables:
        out["pauses_per_100_syllables"] = round(100 * len(found) / syllables, 1)
        out["syllables_per_speech_second"] = round(syllables / speech_s, 2) if speech_s else None
    return out


def source_profiles(job_root: Path | str) -> dict[str, dict[str, Any]]:
    """Each source speaker's pacing for the agent: the pauses read from the job's audio (``audio_profile``, per 60 s of speech) with the pace over three-second windows and the dragged words from the recogniser's
    word times (``profile``).  Speakers with fewer than 20 words are left out."""
    import soundfile as sf

    root = Path(job_root)
    audio, rate = sf.read(str(root / "audio" / "analysis_mono.wav"), dtype="float32", always_2d=True)
    mono = audio.mean(1)
    turns = json.loads((root / "analysis" / "azure_diarization.json").read_text(encoding="utf-8")).get("turns") or []
    words = source_words(root)
    out: dict[str, dict[str, Any]] = {}
    for speaker in sorted({str(w["speaker"]) for w in words}):
        mine = [w for w in words if str(w["speaker"]) == speaker]
        if len(mine) < 20:
            continue
        ranges = [(float(t["start"]), float(t["end"])) for t in turns if str(t.get("speaker")) == speaker]
        heard = audio_profile(mono, rate, ranges, syllables=sum(_syllables(w["text"]) for w in mine))
        said = profile(mine)
        out[speaker] = {**heard, "pace_windows_p10_p50_p90": said.get("pace_windows_p10_p50_p90"), "pace_sd": said.get("pace_sd"), "dragged_words": said.get("dragged_words")}
    return out


# -- how fast the words themselves are said -----------------------------------------------------------------
# The rate that tells whether syllables are packed too densely is the rate of the voiced sound, not of the clock: a stretch with held commas and the space between words in it reads slower than the
# voice is actually speaking (a Zulu sentence of 5.4 syllables a second over its window was 7.5 over its voiced sound; job 6baff641 u1, 0:10 to 0:20).  The source baseline was read the same way: the anchor
# Heidi Giokos says 5.7 syllables a second over her voiced sound (4.4 over her turns, 4.6 over the recogniser's word times, which are padded), and the pace ceiling of 5.8 is that baseline.
LOUD_BAND_DB = 18.0          # a frame is voiced when it is within this many dB of the speaker's loud level (90th percentile) and above their noise floor by FLOOR_TO_LOUD of the way up


def voiced_threshold_db(level_db: Any) -> float:
    import numpy as np

    floor, top = float(np.percentile(level_db, 10)), float(np.percentile(level_db, 90))
    return max(floor + FLOOR_TO_LOUD * (top - floor), top - LOUD_BAND_DB)


def _levels(samples: Any, rate: int) -> Any:
    import numpy as np

    audio = np.asarray(samples, dtype="float32")
    hop = max(int(rate * FRAME_S), 1)
    frames = len(audio) // hop
    return 20 * np.log10(np.sqrt((audio[: frames * hop].reshape(frames, hop) ** 2).mean(1)) + 1e-6) if frames else np.zeros(0)


def voiced_seconds(samples: Any, rate: int, spans: Sequence[tuple[float, float]], *, reference_spans: Sequence[tuple[float, float]] | None = None) -> list[float]:
    """The seconds of voiced sound inside each (start, end) span, against one threshold read from ``reference_spans`` (all the speaker's turns; the spans themselves by default)."""
    import numpy as np

    level = _levels(samples, rate)
    per_s = int(round(1 / FRAME_S))
    ref = [level[int(a * per_s): int(b * per_s)] for a, b in (reference_spans or spans) if b > a]
    ref = [r for r in ref if len(r)]
    if not ref:
        return [0.0 for _ in spans]
    threshold = voiced_threshold_db(np.concatenate(ref))
    return [float((level[int(a * per_s): int(b * per_s)] >= threshold).sum()) * FRAME_S for a, b in spans]


def articulation(samples: Any, rate: int, spans: Sequence[tuple[float, float]], syllable_counts: Sequence[int], *, reference_spans: Sequence[tuple[float, float]] | None = None) -> list[float | None]:
    """Syllables per second of voiced sound for each span (None for a span with no voiced sound): how fast the words are said, with the spaces between them and the pauses left out."""
    voiced = voiced_seconds(samples, rate, spans, reference_spans=reference_spans)
    return [round(count / v, 2) if v >= 0.3 else None for count, v in zip(syllable_counts, voiced)]
