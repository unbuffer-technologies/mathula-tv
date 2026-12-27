"""The per-sentence path: a finished dub is locked as its own sound, cut at the pauses into sentences; one sentence at a time is voiced again, heard in place, and put into a copy of the video.  Every other
sentence is the locked audio.  It sits beside the normal pipeline and changes nothing of it (user, 2026-12-24: "a per sentence fork ... a toolset that can have better control of the speech").

    python -m mathula_tv.sentence_dub lock NAME --job J --run RUN --video final.mp4 [--master master.mp4] --unit NAME.json ...   (the Studio units the video was made from)
    python -m mathula_tv.sentence_dub list NAME
    python -m mathula_tv.sentence_dub old NAME N                  the draws the locked version already had of sentence N, as takes (no voice used)
    python -m mathula_tv.sentence_dub draw NAME N [--takes 1] [--text "..." [--as-written]] [--english a,b] [--native c] [--range 5.9-6.4] [--reference 1000700]
    python -m mathula_tv.sentence_dub use NAME N TAKE [--shift -0.2]     TAKE "locked": the sentence as it is, only moved
    python -m mathula_tv.sentence_dub unuse NAME N
    python -m mathula_tv.sentence_dub build NAME --tag s1
    python -m mathula_tv.sentence_dub plan NAME [--plan plan.json]      before anything is voiced: each sentence's calculated length, its room, and how much of its words has to go (no voice used)
    python -m mathula_tv.sentence_dub run NAME [--sentences 1,2,4] [--takes 1] [--fresh] [--plan plan.json]   every sentence at its English speed: an earlier take that already passes is used, else up to --takes are drawn;
                                                                  one that does not fit is left as it is in the video and listed.  plan.json: {"2": {"take": "t26", "after": 0.6}, "11": {"reference": 1000600}}

A take's pace follows the English (user, 2026-12-25): the Zulu is wanted at the speed this speaker's English was said, against the typical speaker of each language (english_speed, zulu_pace).  One measure plans and
judges: the length to ask of the voice is worked out from the words' sounds and what the voice does with an asked length (zulu_pace, fitted 2026-12-25), so ONE generation a sentence is the normal case; a retake
is asked longer or shorter.  A take that runs into the next sentence is said, not redrawn (the wording is shortened).  ``--range`` holds a draw to syllables a second instead.

Run from the project folder (the work folder is ``working``).  The sheet is ``working/sentences/NAME/sheet.json``.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import soundfile as sf
from scipy.ndimage import minimum_filter1d, uniform_filter1d
from scipy.signal import fftconvolve, istft, resample_poly, stft

from . import english_speed as es
from . import omnivoice_duration as od
from . import room_tone
from . import zulu_pace as zp
from .draw_defects import zulu_syllables
from .one_pace import pinned_seconds

RATE = 48000          # the locked sound: the video's own rate, one channel
PAUSE_S = 0.25          # a silence between two words this long is a pause, not speech
SPEED_BAND = 0.08          # a take this close to the wanted speed is good: one generation lands within it 93% of the time (28 unseen sentences); takes the user heard as good measured up to 10% over, a rushed one 18%
ROOM_MARGIN_S = 0.3          # kept free before the next sentence when a length is only calculated: draws vary by a few percent
OVERFLOW_S, CLEAR_S = 0.3, 0.05          # a sentence may take this much of the full stop's silence before the next one, never the last CLEAR_S (the listener, 2026-12-26: "we can afford overflow our windows by 0.3s")
LEAD_MAX_WEIGHT = 25.0          # the most of the sentence before that leads a take in
DURATION_GAIN = 1.8          # of each extra second asked only about 0.45 s goes to the words (108 generations, 2026-12-25; 102 takes before them): the length change is the speed gap raised to this
LENGTH_BAND = 0.10          # a take this far from its calculated length is never at the wanted pace, whatever its words measure (heard 2026-12-25: "pace right" by words, 19% short, rushing)
FADED_DB = -8.0          # a word this far under its sentence was swallowed in the take the listener caught (-9 dB); word ends in good takes reach -7
SILENT_S = 1.0          # more of the speaker's talking than this with no dubbed word is a hole the viewer sees (the listener, 2026-12-26)
BED_DB = -38.0          # the level of the one background under the whole video, in dB of full scale (the level the listener heard and chose, 2026-12-26)
MIX_REACH_S = 0.10          # a name mixed in from its English-tagged draw takes no more than this of the Zulu word beside it (the user heard "kuthiwani" in a white accent: its second half was the English draw's)
SAME_BREATH_S = 0.5          # the speaker's words this close together are one stretch of talking
LEAD_IN_S, TAIL_S = 0.15, 0.35          # kept of a take in front of its first word and behind its last


# -- figures -------------------------------------------------------------------------------------------------------------------------------------------------------------------

def figures(words: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """A sentence's figures from its word times: how long, how much of it is pauses, text weight and syllables a second (pauses out and in), and the breaks inside phrases."""
    if not words:
        return {}
    start, end = float(words[0]["start"]), float(words[-1]["end"])
    gaps = [(a, b, float(b["start"]) - float(a["end"])) for a, b in zip(words, words[1:])]
    paused = sum(g for _, _, g in gaps if g >= PAUSE_S)
    text = " ".join(str(w["text"]) for w in words)
    weight, syllables = od.weight(text), sum(zulu_syllables(str(w["text"])) for w in words)
    seconds, talking = max(0.01, end - start), max(0.01, end - start - paused)
    return {"start": round(start, 2), "end": round(end, 2), "seconds": round(seconds, 2), "pauses_s": round(paused, 2), "weight": round(weight), "syllables": syllables,
            "weight_per_s": round(weight / talking, 1), "weight_per_s_with_pauses": round(weight / seconds, 1), "syllables_per_s": round(syllables / talking, 1),
            "syllables_per_s_with_pauses": round(syllables / seconds, 1),
            "breaks": [[str(a["text"]), str(b["text"]), round(g, 2)] for a, b, g in gaps if g >= PAUSE_S and str(a["text"])[-1:] not in ".?!,;:…"]}


# -- the locked sound ----------------------------------------------------------------------------------------------------------------------------------------------------------

def quietest(audio: np.ndarray, rate: int, start_s: float, end_s: float, window_s: float = 0.03) -> float:
    """The middle of the quietest ``window_s`` between two times; the middle of the two when there is no room for a window."""
    a, z, n = max(0, int(start_s * rate)), min(len(audio), int(end_s * rate)), int(window_s * rate)
    if z - a <= n:
        return (start_s + end_s) / 2.0
    power = np.concatenate([[0.0], np.cumsum(np.square(audio[a:z], dtype=np.float64))])
    means = power[n:] - power[:-n]
    quiet = np.flatnonzero(means <= means.min() * 1.05 + 1e-12)          # of equally quiet windows, the one nearest the middle
    best = quiet[np.argmin(np.abs(quiet + n / 2 - (z - a) / 2))]
    return (a + best + n / 2) / rate


def cut_points(audio: np.ndarray, rate: int, sentences: Sequence[Mapping[str, Any]]) -> list[float]:
    """n + 1 times for n sentences: sentence i is the sound between cut i and cut i + 1, each cut in the quietest place of the pause."""
    cuts = [max(0.0, float(sentences[0]["words"][0]["start"]) - 0.3)]
    for before, after in zip(sentences, sentences[1:]):
        end, start = float(before["words"][-1]["end"]), float(after["words"][0]["start"])
        cuts.append(quietest(audio, rate, end, start) if start > end else (start + end) / 2.0)
    cuts.append(min(len(audio) / rate, float(sentences[-1]["words"][-1]["end"]) + 0.4))
    return cuts


def room(audio: np.ndarray, rate: int, sentences: Sequence[Mapping[str, Any]], near: int, length: int, quiet: bool = False) -> np.ndarray:
    """``length`` samples of the locked sound's own pauses (the nearest to sentence ``near`` first, the loud ones left out), joined with 10 ms cross-fades: what lies under a replaced sentence."""
    pieces = []
    for i, (before, after) in enumerate(zip(sentences, sentences[1:])):
        a, z = int((float(before["words"][-1]["end"]) + 0.07) * rate), int((float(after["words"][0]["start"]) - 0.07) * rate)
        if z - a >= int(0.08 * rate):
            piece = audio[a:z]
            pieces.append((abs(i + 0.5 - near), float(np.sqrt(np.mean(np.square(piece, dtype=np.float64)))), piece))
    if not pieces:
        return np.zeros(length, dtype=np.float32)
    levels = sorted(level for _, level, _ in pieces)
    most = levels[len(levels) // 4] if quiet else 2.0 * statistics.median(levels)          # ``quiet``: a new voice sample: the old one's hiss, matched into its pauses when the version was finished, is not laid under it
    kept = [p for _, level, p in sorted(pieces, key=lambda p: p[0]) if level <= most] or [min(pieces, key=lambda p: p[1])[2]]
    fade = int(0.01 * rate)
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    out, i = np.array(kept[0], dtype=np.float32), 1
    while len(out) < length:
        piece = np.array(kept[i % len(kept)], dtype=np.float32)
        out[-fade:] = out[-fade:] * (1.0 - ramp) + piece[:fade] * ramp
        out, i = np.concatenate([out, piece[fade:]]), i + 1
    return out[:length]


def speech_rms(audio: np.ndarray, rate: int, words: Sequence[Mapping[str, Any]]) -> float:
    parts = [audio[int(float(w["start"]) * rate):int(float(w["end"]) * rate)] for w in words]
    joined = np.concatenate([p for p in parts if len(p)] or [np.zeros(1, dtype=np.float32)])
    return float(np.sqrt(np.mean(np.square(joined, dtype=np.float64))))


def limit(audio: np.ndarray, rate: int, ceiling: float = 0.97) -> np.ndarray:
    """``audio`` with only its peaks over ``ceiling`` turned down, over 5 ms either side: one tall peak must not make a whole sentence quieter."""
    if not len(audio) or float(np.abs(audio).max()) <= ceiling:
        return audio
    n = 2 * int(0.005 * rate) + 1
    need = np.minimum(1.0, ceiling / np.maximum(np.abs(audio), 1e-9))
    held = uniform_filter1d(minimum_filter1d(need, n), n)          # the mean of minima that all cover the sample: never above what it needs
    return (audio * held).astype(np.float32)


def clip_of(take_audio: np.ndarray, take_rate: int, words: Sequence[Mapping[str, Any]], rate: int = RATE) -> tuple[np.ndarray, float]:
    """(a take's speech at the locked sound's rate with a short lead and tail, faded; the seconds in it before its first word)."""
    audio = np.asarray(take_audio, dtype=np.float32)
    if take_rate != rate:
        audio = resample_poly(audio, rate, take_rate).astype(np.float32)
    first, last = float(words[0]["start"]), float(words[-1]["end"])
    a, z = max(0, int((first - LEAD_IN_S) * rate)), min(len(audio), int((last + TAIL_S) * rate))
    clip = audio[a:z].copy()
    head, tail = min(int(0.01 * rate), len(clip)), min(int(0.06 * rate), len(clip))
    if head:
        clip[:head] *= np.linspace(0.0, 1.0, head, dtype=np.float32)
    if tail:
        clip[-tail:] *= np.linspace(1.0, 0.0, tail, dtype=np.float32)
    return clip, first - a / rate


def clean(audio: np.ndarray, rate: int, floor_db: float = -20.0) -> np.ndarray:
    """``audio`` without its own steady noise: a Wiener filter against the noise read per frequency from its quiet frames, smoothed over time so it does not warble.  A cloned voice carries the noise of its
    reference clip, so two speakers cloned from two recordings sound recorded in two places (the listener, 2026-12-26)."""
    if len(audio) < 2048:
        return np.asarray(audio, dtype=np.float32)
    _, _, spectrum = stft(audio, rate, nperseg=1024, noverlap=768)
    power = np.abs(spectrum) ** 2
    noise = np.percentile(power, room_tone.FLOOR_LOW_PERCENTILE, axis=1) / room_tone.FLOOR_BIAS + 1e-14
    floor, gains, held = 10 ** (floor_db / 20), np.empty_like(power), np.ones(len(noise))
    for k in range(power.shape[1]):
        ratio = 0.96 * held / noise + 0.04 * np.maximum(power[:, k] / noise - 1, 0)
        gains[:, k] = np.maximum(ratio / (1 + ratio), floor)
        held = gains[:, k] ** 2 * power[:, k]
    _, out = istft(spectrum * gains, rate, nperseg=1024, noverlap=768)
    return out[:len(audio)].astype(np.float32)


def background(work: Path, sheet: Mapping[str, Any], length: int) -> np.ndarray | None:
    """One background for the whole video: steady noise with the colour of the video's own, at one level.  None when the job's source audio has none."""
    source = work / "jobs" / str(sheet.get("job")) / "input" / "source_audio.wav"
    if not source.exists():
        return None
    tone, _ = room_tone.find_room_tone(source)
    if not np.any(tone):
        return None
    bed = room_tone.tile(tone, length)
    return (bed * (10 ** (BED_DB / 20) / np.sqrt(np.mean(np.square(bed, dtype=np.float64))))).astype(np.float32)


def splice(base: np.ndarray, rate: int, sentences: Sequence[Mapping[str, Any]], cuts: Sequence[float], changes: Mapping[int, Mapping[str, Any]], offset_s: float = 0.0,
           bed: np.ndarray | None = None) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """The locked sound with the sentences of ``changes`` ({index: {"audio", "rate", "words", "shift"}}) replaced, and where each went.  Outside the replaced stretches every sample is the locked one.
    A new take starts where the old sentence started (plus its shift), at the old sentence's speech level.  ``offset_s``: how much later the same sound lies in this file (the master against the video with the hook card).
    With ``bed`` (``background``) the track is built on that one background instead: every voice, the locked ones too, has its own noise taken off and nothing else of the locked sound is kept."""
    out = np.array(base if bed is None else bed, dtype=np.float32)
    at = lambda t: max(0, min(len(out), int(round((t + offset_s) * rate))))          # noqa: E731
    shifted = [{**s, "words": [{**w, "start": w["start"] + offset_s, "end": w["end"] + offset_s} for w in s["words"]]} for s in sentences]
    fade = int(0.01 * rate)
    for i in range(len(sentences)) if bed is not None else []:          # a sentence that keeps its locked voice comes over without the locked background
        if i not in changes:
            a, z = at(float(sentences[i]["words"][0]["start"]) - LEAD_IN_S), at(float(sentences[i]["words"][-1]["end"]) + TAIL_S)
            piece = clean(np.asarray(base[a:z], dtype=np.float32), rate)
            ramp = np.linspace(0.0, 1.0, min(fade, len(piece) // 2), dtype=np.float32)
            if len(ramp):
                piece[:len(ramp)] *= ramp
                piece[-len(ramp):] *= ramp[::-1]
            out[a:z] += piece
    for i in sorted(changes) if bed is None else []:          # first every old sentence out, then every new one in: a new take may reach a little into the next stretch
        a, z = at(cuts[i]), at(cuts[i + 1])
        if changes[i].get("clean"):          # the whole pause either side goes with the old voice, up to just clear of the neighbours' words
            a = 0 if i == 0 else at(float(sentences[i - 1]["words"][-1]["end"]) + 0.2)
            z = len(out) if i + 1 == len(sentences) else at(float(sentences[i + 1]["words"][0]["start"]) - 0.1)
        under = room(base, rate, shifted, i, z - a, quiet=bool(changes[i].get("clean")))
        ramp = np.linspace(0.0, 1.0, min(fade, (z - a) // 2), dtype=np.float32)
        if len(ramp):
            under[:len(ramp)] = out[a:a + len(ramp)] * (1.0 - ramp) + under[:len(ramp)] * ramp
            under[-len(ramp):] = under[-len(ramp):] * (1.0 - ramp) + out[z - len(ramp):z] * ramp
        out[a:z] = under
    placed = []
    for i in sorted(changes):
        change, old = changes[i], shifted[i]
        clip, lead = clip_of(change["audio"], change["rate"], change["words"], rate)
        words = change["words"]
        clip_words = [{"start": w["start"] - words[0]["start"] + lead, "end": w["end"] - words[0]["start"] + lead} for w in words]
        mine, theirs = speech_rms(clip, rate, clip_words), speech_rms(base, rate, old["words"])
        gain = min(4.0, max(0.25, theirs / mine)) if mine > 0 else 1.0
        start = float(sentences[i]["words"][0]["start"]) + float(change.get("shift") or 0.0)
        p = int(round((start - lead + offset_s) * rate))
        a, z = max(0, p), min(len(out), p + len(clip))
        out[a:z] += limit((clip if bed is None else clean(clip, rate)) * gain, rate)[a - p:z - p]
        placed.append({"index": i, "start": round(start, 3), "end": round(start + float(words[-1]["end"]) - float(words[0]["start"]), 3), "gain": round(gain, 2)})
    return out, placed


def neighbours(sentences: Sequence[Mapping[str, Any]], placed: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The pause before and after each replaced sentence, with the other replacements where they now are."""
    where = {p["index"]: (p["start"], p["end"]) for p in placed}
    span = lambda i: where.get(i, (float(sentences[i]["words"][0]["start"]), float(sentences[i]["words"][-1]["end"])))          # noqa: E731
    out = []
    for i in sorted(where):
        out.append({"index": i, "gap_before": None if i == 0 else round(span(i)[0] - span(i - 1)[1], 2), "gap_after": None if i + 1 >= len(sentences) else round(span(i + 1)[0] - span(i)[1], 2),
                    "was_after": None if i + 1 >= len(sentences) else round(float(sentences[i + 1]["words"][0]["start"]) - float(sentences[i]["words"][-1]["end"]), 2)})
    return out


def talking_in(words: Sequence[Sequence[float]], start_s: float, end_s: float) -> float:
    """Seconds between two times in which the English speaker is saying words: a pause of the dub over speech is a hole the viewer sees."""
    return round(sum(max(0.0, min(end_s, b) - max(start_s, a)) for a, b in words), 2)


def dub_words(sheet: Mapping[str, Any]) -> list[tuple[float, float, int]]:
    """(start, end, sentence number) of every dubbed word where a build of the sheet would put it."""
    out = []
    for n, s in enumerate(sheet["sentences"], 1):
        choice = s.get("choice")
        words = s["words"] if not choice or choice["take"] == "locked" else take_of(s, choice["take"])["words"]
        start = float(s["words"][0]["start"]) + float(choice["shift"] if choice else 0.0)
        out += [(start + float(w["start"]) - float(words[0]["start"]), start + float(w["end"]) - float(words[0]["start"]), n) for w in words]
    return sorted(out)


def silences(dub: Sequence[Sequence[float]], english: Sequence[Sequence[float]], longer_s: float = SILENT_S, join_s: float = SAME_BREATH_S) -> list[tuple[float, float, float]]:
    """(start, end, seconds of it the English speaker is talking) of every stretch without a dubbed word in which the speaker talks for more than ``longer_s``.
    English words less than ``join_s`` apart are one stretch of talking.  The stretches before the first dubbed word and after the last count too."""
    talking: list[list[float]] = []
    for a, b in sorted((float(w[0]), float(w[1])) for w in english):
        if talking and a - talking[-1][1] < join_s:
            talking[-1][1] = max(talking[-1][1], b)
        else:
            talking.append([a, b])
    if not talking:
        return []
    out, quiet_from = [], 0.0
    for a, b in [*sorted((float(w[0]), float(w[1])) for w in dub), (talking[-1][1], talking[-1][1])]:
        said = talking_in(talking, quiet_from, a)
        if said > longer_s:
            out.append((round(quiet_from, 2), round(a, 2), said))
        quiet_from = max(quiet_from, b)
    return out


def silence_report(work: Path, sheet: Mapping[str, Any]) -> list[str]:
    """One line for each silence over the speaker's talking (``silences``), with what the speaker says in it."""
    kept = folder(work, sheet["name"]) / "english_words.json"
    english = [(w["start"], w["end"], str(w.get("text") or w.get("word") or "")) for w in json.loads(kept.read_text(encoding="utf-8"))] if kept.is_file() else [(a, b, "") for a, b in sheet.get("english_words") or []]
    if not english:
        return ["  silences: no English word times beside this sheet, not checked"]
    dub = dub_words(sheet)
    lines = []
    for a, z, said in silences(dub, english):
        before = max((w for w in dub if w[1] <= a + 0.01), key=lambda w: w[1], default=None)
        words = " ".join(t for s, e, t in english if min(z, float(e)) - max(a, float(s)) > (float(e) - float(s)) / 2)
        lines.append(f"  SILENT {a:.2f}-{z:.2f} s, the speaker talking for {said:.1f} s of it ({'before sentence 1' if before is None else f'after sentence {before[2]}'}): {words}".rstrip(": "))
    return lines or [f"  no silence with more than {SILENT_S:g} s of the speaker's talking in it"]


# -- files ----------------------------------------------------------------------------------------------------------------------------------------------------------------------

def decode(path: Path | str, rate: int = RATE) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def lag(have: np.ndarray, piece: np.ndarray, rate: int) -> tuple[float, float]:
    """(seconds into ``have`` at which ``piece`` sits best, how alike they are there: 1 is the same)."""
    p = np.asarray(piece, dtype=np.float64) - np.mean(piece)
    # a last unit's audio can run a little past the video's end (job 48246d26: 39.1 s starting at 78.5 in 117.1 s): search over that tail too
    have = np.concatenate([np.asarray(have, dtype=np.float64), np.zeros(min(len(p), 2 * rate))])
    k = int(np.argmax(fftconvolve(have, p[::-1], mode="valid")))
    seg = np.asarray(have[k:k + len(p)], dtype=np.float64)
    seg = seg - seg.mean()
    return k / rate, float(np.dot(p, seg) / (np.linalg.norm(p) * np.linalg.norm(seg) + 1e-12))


def folder(work: Path, name: str) -> Path:
    if not re.match(r"^[A-Za-z0-9._-]{1,40}$", name):
        raise SystemExit("a name is letters, figures, dots, dashes")
    return work / "sentences" / name


def load(work: Path, name: str) -> dict[str, Any]:
    return json.loads((folder(work, name) / "sheet.json").read_text(encoding="utf-8"))


def save(work: Path, sheet: Mapping[str, Any]) -> None:
    target = folder(work, sheet["name"]) / "sheet.json"
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(sheet, indent=1, ensure_ascii=False), encoding="utf-8")
    temp.replace(target)


def sentence(sheet: Mapping[str, Any], n: int) -> dict[str, Any]:
    if not 1 <= n <= len(sheet["sentences"]):
        raise SystemExit(f"sentences are 1 to {len(sheet['sentences'])}")
    return sheet["sentences"][n - 1]


def take_of(entry: Mapping[str, Any], take: str) -> dict[str, Any]:
    found = next((t for t in entry["takes"] if t["id"] == take), None)
    if found is None:
        raise SystemExit(f"no take {take}; there is: {', '.join(t['id'] for t in entry['takes']) or 'none'}")
    return found


def locked_take(base: np.ndarray, entry: Mapping[str, Any], shift: float, rate: int = RATE) -> dict[str, Any]:
    """The locked sentence itself as a take, so that it can be moved (``use NAME N locked --shift -1.5``) without being voiced again."""
    first = float(entry["words"][0]["start"])
    a, z = max(0.0, first - LEAD_IN_S), min(len(base) / rate, float(entry["words"][-1]["end"]) + TAIL_S)
    words = [{**w, "start": w["start"] - a, "end": w["end"] - a} for w in entry["words"]]
    return {"audio": base[int(a * rate):int(z * rate)], "rate": rate, "words": words, "shift": shift}


def change_of(work: Path, sheet: Mapping[str, Any], entry: Mapping[str, Any], take: str, shift: float) -> dict[str, Any]:
    if take == "locked":
        return locked_take(sf.read(str(folder(work, sheet["name"]) / "base.wav"), dtype="float32")[0], entry, shift)
    found = take_of(entry, take)
    audio, rate = sf.read(str(folder(work, sheet["name"]) / found["file"]), dtype="float32")
    new_voice = abs(float(found.get("reference", entry.get("ref_start", 0.0))) - float(entry.get("ref_start", 0.0))) > 0.06
    return {"audio": audio, "rate": rate, "words": found["words"], "shift": shift, "clean": new_voice}


def chosen(work: Path, sheet: Mapping[str, Any]) -> dict[int, dict[str, Any]]:
    return {i: change_of(work, sheet, s, s["choice"]["take"], s["choice"]["shift"]) for i, s in enumerate(sheet["sentences"]) if s.get("choice")}


def preview(work: Path, sheet: Mapping[str, Any], base: np.ndarray, n: int, take: str, shift: float = 0.0) -> tuple[Path, dict[str, Any]]:
    """Sentence n with its neighbours, exactly as the build would lay them with this take: the sound to judge."""
    sentences, cuts, i = sheet["sentences"], sheet["cuts"], n - 1
    changes = {**chosen(work, sheet), i: change_of(work, sheet, sentences[i], take, shift)}
    track, placed = splice(base, RATE, sentences, cuts, changes, bed=background(work, sheet, len(base)))
    a, z = max(cuts[max(0, i - 1)], cuts[i] - 5.0), min(cuts[min(len(sentences), i + 2)], cuts[i + 1] + 5.0)          # a few seconds either side
    target = folder(work, sheet["name"]) / "preview" / f"n{n:02d}_{take}.wav"
    target.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(target), track[int(a * RATE):int(z * RATE)], RATE, subtype="PCM_16")
    return target, next(x for x in neighbours(sentences, placed) if x["index"] == i)


def show(entry: Mapping[str, Any], take: Mapping[str, Any], goal: float | None) -> str:
    f = take["figures"]
    old = entry["words"]
    longer = f["seconds"] - (old[-1]["end"] - old[0]["start"])
    pace = f"{f['weight_per_s']} wt/s talking ({f['weight_per_s_with_pauses']} with pauses), {f['syllables_per_s']} syl/s"
    near = "" if not goal else f" | {100 * (f['weight_per_s'] / goal - 1):+.0f}% of the speaker's pace"
    breaks = "; ".join(f"{a} | {b} {g}s" for a, b, g in f["breaks"]) or "none"
    asked = " | length asked for" if take.get("pin") else ""
    return f"  take {take['id']}: {f['seconds']} s ({longer:+.2f} s on the old) | {pace}{near} | breaks inside phrases: {breaks}{asked}"


# -- the commands that need the voice or the job ----------------------------------------------------------------------------------------------------------------------------------

def _console(work: Path) -> Any:
    from .console import Console

    return Console(work)


def _backend(console: Any, entry: Mapping[str, Any], tagged: Mapping[str, str]) -> Any:
    """The voice as the locked version was made: its settings, its reference clip for this speaker, and the words said the English way for this sentence."""
    backend = console._omni_with(dict(entry["settings"]))
    start = entry["ref_start"]
    backend.unit_reference_start = lambda group, job_root: start          # not the pins of today: the clip this version was voiced from
    backend.tagged_words = dict(tagged)
    backend.onsets_by_meaning = False
    backend.mix_reach_s = MIX_REACH_S
    backend.natural_pace = False          # this path asks its own lengths (zulu_pace, sentence by sentence)
    return backend


def _group(entry: Mapping[str, Any], text: str) -> dict[str, Any]:
    start, end = int(entry["start_ms"]), int(entry["end_ms"])
    return {"group_id": entry["unit"], "speaker_id": entry["speaker"], "start_ms": start, "source_end_ms": end, "source_span_ms": end - start,
            "parts": [{"type": "text", "segment_id": "s", "text": text}]}


def _corpus(console: Any, sheet: Mapping[str, Any]) -> Path:
    from .dub_pronunciation import register_clip_pronunciation

    store = console._store()
    try:
        register_clip_pronunciation(store, sheet["job"][:8])
    except Exception:          # noqa: BLE001 - no research of this job's names: as the Studio does
        pass
    return Path(store.root) / "corpus" / sheet["job"][:8]


def _tagged(entry: Mapping[str, Any], english: str, native: str) -> dict[str, str]:
    """The words of this sentence said the English way: what the locked version had, plus ``english``, less ``native``."""
    words = {str(k).casefold(): str(v) for k, v in (entry.get("tagged") or {}).items()}
    words.update({w.strip().casefold(): "en" for w in english.split(",") if w.strip()})
    for w in native.split(","):
        words.pop(w.strip().casefold(), None)
    return words


def _letters(text: str) -> str:
    return re.sub(r"[\W\d_]+", "", text).casefold()


def _pin(backend: Any, spans: Sequence[str], pins: Mapping[int, float]) -> Any:
    """Ask the voice for a length for the given spans in every request of the next speak (the plain pass and the primed ones); returns what puts it back."""
    client, real = backend.client, backend.client.synthesize

    def synthesize(**ask: Any) -> Any:
        sent = list(ask.get("spans") or [])
        wanted = list(ask.get("durations_s") or []) + [None] * len(sent)
        for i, text in enumerate(sent):
            mine = i if len(sent) == len(spans) else next((k for k, s in enumerate(spans) if _letters(s) in _letters(text)), None)
            if mine in pins:
                wanted[i] = pins[mine]
        return real(**{**ask, "durations_s": wanted[:len(sent)]})

    client.synthesize = synthesize
    return lambda: setattr(client, "synthesize", real)


def pace_off(take: Mapping[str, Any], lo: float, hi: float) -> float:
    """0 when the take talks inside lo..hi syllables a second, else how far outside: +0.10 is 10% over the top, -0.10 is 10% under the bottom."""
    pace = float(take["figures"]["syllables_per_s"])
    return pace / hi - 1.0 if pace > hi else pace / lo - 1.0 if pace < lo else 0.0


def lead_after(previous: str | None) -> str | None:
    """What leads a take in: nothing after a sentence that ends with "." or "?" (nothing is spoken after such a sentence either; the user's rule), else the end of the sentence before."""
    from . import voice_takes

    if not previous or re.search(r"""[.?]["'\u201d\u2019)\]]*\s*$""", previous):
        return None
    return short_lead(voice_takes.lead_sentence(previous))


def faults(take: Mapping[str, Any]) -> tuple[int, int, int, float]:
    """What is wrong with a take, worst first: a faded word, not at the wanted pace (``take["off"]``), how far off it, breaks inside phrases.  All zero: a good take."""
    off = round(abs(float(take.get("off", 0.0))), 3)
    return (int(take.get("quietest", ["", 0.0])[1] < FADED_DB), int(off > 0), off, len(take["figures"]["breaks"]))


def short_lead(lead: str | None) -> str | None:
    """The end of the sentence before, as much as LEAD_MAX_WEIGHT holds: with a long lead-in the voice shares the asked length unevenly and the sentence's own length cannot be steered (the same ask gave 9.5 s and 7.3 s)."""
    if not lead or od.weight(lead) <= LEAD_MAX_WEIGHT:
        return lead
    words = lead.split()
    keep = words[-2:]
    for word in reversed(words[:-2]):
        if od.weight(" ".join([word, *keep])) > LEAD_MAX_WEIGHT:
            break
        keep = [word, *keep]
    return " ".join(keep)


def talking_s(take: Mapping[str, Any]) -> float:
    return float(take["figures"]["seconds"]) - float(take["figures"]["pauses_s"])


def in_range(lo: float, hi: float) -> Any:
    """Judges a take by syllables a second (--range): (how far outside, the length ratio that would have put it in the middle)."""
    def judge(take: Mapping[str, Any]) -> tuple[float, float]:
        return pace_off(take, lo, hi), float(take["figures"]["syllables_per_s"]) / ((lo + hi) / 2.0)

    return judge


def at_speed(target: float, planned: Any = None) -> Any:
    """Judges a take by its speed against typical Zulu (``take["zulu_speed"]``) beside ``target`` %: (how far off, +fast; the length ratio that would have met it).  ``planned(take)``: its calculated length;
    a take more than LENGTH_BAND from it is off whatever its words measure, and no retry is asked further from it than that."""
    def judge(take: Mapping[str, Any]) -> tuple[float, float]:
        ratio = float(take["zulu_speed"]) / target
        off = ratio - 1.0 if abs(ratio - 1.0) > SPEED_BAND else 0.0
        factor = ratio ** DURATION_GAIN
        if planned and take.get("words"):
            kept, plan = take["words"][-1]["end"] - take["words"][0]["start"], planned(take)
            if abs(kept / plan - 1.0) > LENGTH_BAND:
                off, factor = max(off, plan / kept - 1.0, key=abs), plan / kept
            else:
                factor = min(max(factor, (1.0 - LENGTH_BAND) * plan / kept), (1.0 + LENGTH_BAND) * plan / kept)
        return off, factor

    return judge


def zulu_speed_of(audio: np.ndarray, rate: int, text: str, align: Any, table: Mapping[str, Any]) -> float | None:
    """A take's speed against typical Zulu, its words placed by the same aligner as the real speakers'."""
    times = align(text, audio, rate) or []
    return zp.speed([{"text": w, "start": float(t["start"]), "end": float(t["end"])} for w, t in zip(text.split(), times) if t], table)


def speaker_words(sheet: Mapping[str, Any], n: int, words: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Everything sentence n's speaker says in the clip: a speaker is aimed at one pace, theirs as a whole.  Read from a sentence's own few words the aim swung between 92% and 111% for one speaker
    (18 words said 108% where the speaker is at 99%, and the take rushed)."""
    entry = sheet["sentences"][n - 1]
    a, z = entry.get("english_start"), entry.get("english_end")
    if a is None or z is None:
        return []
    inside = [str(w.get("speaker")) for w in words if a - 0.05 <= (w["start"] + w["end"]) / 2.0 <= z + 0.05]
    if not inside:
        return []
    main = statistics.mode(inside)          # not a few words of the other speaker at the edge
    return [dict(w) for w in words if str(w.get("speaker")) == main]


def planned_length(target: float, table: Mapping[str, Any], voice: Mapping[str, Any]) -> Any:
    """The calculated length of a take's words at the wanted pace."""
    return lambda take: zp.length_s(take["text"], target, table, voice)


def models(work: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    table, voice = zp.load(work)
    if table is None or voice is None:
        raise SystemExit("no Zulu pace models in working/resources (python -m mathula_tv.zulu_pace phrases ... and voice ...)")
    return table, voice


def quietest_word(audio: np.ndarray, rate: int, words: Sequence[Mapping[str, Any]]) -> list[Any]:
    """[the faintest word, its level in dB against the sentence]: a swallowed word shows as one far under the rest."""
    whole = speech_rms(audio, rate, words) or 1.0
    level, text = min((20.0 * np.log10(max(speech_rms(audio, rate, [w]), 1e-9) / whole), w["text"]) for w in words)
    return [text, round(float(level), 1)]


def adjust_until(one: Any, first: int, ceiling: int, judge: Any, pins: Mapping[int, float] | None = None) -> list[dict[str, Any]]:
    """Takes until one is good, never more than ``ceiling``.  ``one(number, pins)`` gives (take, report); ``judge(take)`` gives (how far off, the length ratio that would have met the aim).  The first is the
    voice's own unless ``pins`` already says what to ask; while a take is off, the next is asked for the length that would have put THAT take right (the voice answers an asked length unevenly)."""
    made, pins = [], dict(pins or {})
    for k in range(ceiling):
        take, report = one(first + k, pins)
        made.append(take)
        off, ratio = judge(take)
        take["off"] = round(off, 3)
        if faults(take) == (0, 0, 0, 0.0):
            break
        if off:
            if len(report["spans"]) == 1 and take.get("pin") and take.get("words") and not take.get("lead"):
                # the change goes on what was ASKED: what comes back is trimmed of silence, and scaling that asked a too-fast sentence for LESS than before
                kept = take["words"][-1]["end"] - take["words"][0]["start"]
                pins = {0: round(take["pin"] + pinned_seconds(kept, ratio, 0.0) - kept, 3)}
            else:
                pins = {i: pinned_seconds(float(span["gen_s"]), ratio) for i, span in enumerate(report["spans"])}
    return made


def english_words_of(work: Path, sheet: Mapping[str, Any], align: Any) -> list[dict[str, Any]]:
    """The job's English words timed by the aligner; made once and kept beside the sheet."""
    kept = folder(work, sheet["name"]) / "english_words.json"
    if kept.is_file():
        return json.loads(kept.read_text(encoding="utf-8"))
    job = next(iter(sorted((work / "jobs").glob(f"{sheet['job'][:8]}*"))))
    words = [w for w in json.loads((job / "analysis" / "transcript_en_raw.json").read_text(encoding="utf-8"))["words"] if str(w.get("text", "")).strip()]
    audio, rate = sf.read(str(job / "audio" / "analysis_mono.wav"), dtype="float32", always_2d=True)
    timed = es.time_words(audio.mean(1), int(rate), words, align)
    kept.write_text(json.dumps(timed, ensure_ascii=False), encoding="utf-8")
    return timed


def english_speed_here(work: Path, sheet: Mapping[str, Any], n: int, align: Any, table: Mapping[str, Any]) -> tuple[float | None, int, list[int]]:
    """The English speed sentence n answers, the words it was read from, and their sentences."""
    said = speaker_words(sheet, n, english_words_of(work, sheet, align))
    speaker = sheet["sentences"][n - 1]["speaker"]
    used = [k for k, e in enumerate(sheet["sentences"], 1) if e["speaker"] == speaker]
    speed, counted = es.speed(said, table, es.syllable_counts(work))
    return speed, counted, used


def wording(entry: Mapping[str, Any], spec: Mapping[str, Any]) -> tuple[str, dict[str, str], float]:
    """(the words, the ones said the English way, the voice sample) a run gives sentence: those of the take the plan names, else the sheet's words with "..." written as a comma."""
    if spec.get("take"):
        take = take_of(entry, spec["take"])
        return take["text"].replace("...", ","), dict(take.get("tagged") or {}), float(spec.get("reference") or take.get("reference") or entry["ref_start"])
    return str(spec.get("text") or entry["text"]).replace("...", ","), _tagged(entry, "", ""), float(spec.get("reference") or entry["ref_start"])


def end_s(words: Sequence[Mapping[str, Any]]) -> float:
    """The silence the last word is owed: a full stop's when it ends a sentence."""
    return zp.stop_s(words[-1].get("text", "")) if words else 0.0


def ended(audio: np.ndarray, rate: int, words: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """A take that ends a full stop's silence after its last word: cut there when it runs on, silence added when it stops short (the voice trims its own end to about 0.1 s)."""
    audio = np.asarray(audio, dtype=np.float32)
    if not end_s(words) or audio.ndim != 1:
        return audio
    wanted = int(round((float(words[-1]["end"]) + end_s(words)) * rate))
    if len(audio) <= wanted:
        return np.concatenate([audio, np.zeros(wanted - len(audio), dtype=np.float32)])
    out = audio[:wanted].copy()
    fade = min(len(out), int(0.01 * rate))
    out[len(out) - fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return out


def space_s(words: Sequence[Mapping[str, Any]]) -> float:
    """The least silence before the next sentence starts: a full stop's less the overflow a window may take, and never none (the two never collide)."""
    return max(CLEAR_S, end_s(words) - OVERFLOW_S)


def fits(sheet: Mapping[str, Any], n: int, take: Mapping[str, Any], shift: float) -> float:
    """How far sentence n, said as ``take``, runs past what it may before the next sentence (0 when it does not): into the space kept in front of the next one's start."""
    sentences = sheet["sentences"]
    if n == len(sentences):
        return 0.0
    end = sentences[n - 1]["figures"]["start"] + shift + take["words"][-1]["end"] - take["words"][0]["start"]
    return round(max(0.0, end - (sentences[n]["figures"]["start"] - space_s(take["words"]))), 2)


def budget(sheet: Mapping[str, Any], n: int, text: str, target: float, table: Mapping[str, Any], voice: Mapping[str, Any], shift: float = 0.0) -> dict[str, Any]:
    """Before anything is voiced: how long sentence n comes out at its pace, the room it has, and the share of its words that has to go (the last sentence has no next one to run into)."""
    sentences = sheet["sentences"]
    seconds = zp.length_s(text, target, table, voice)
    if n == len(sentences):
        return {"seconds": seconds, "room": None, "cut": 0.0}
    room = sentences[n]["figures"]["start"] - sentences[n - 1]["figures"]["start"] - shift
    words = text.split()
    owed = max(ROOM_MARGIN_S, (zp.stop_s(words[-1]) if words else 0.0) - OVERFLOW_S) + zp.stops_inside_s(text)          # the room holds the full stops' silences as well as the words
    holds = zp.speech_that_fits(room - owed, target, voice)
    return {"seconds": seconds, "room": room, "cut": max(0.0, 1.0 - holds / zp.speech_s(text, table))}


def cut_note(b: Mapping[str, Any]) -> str:
    if b["room"] is None:
        return f"{b['seconds']:.2f} s, the last sentence"
    return f"{b['seconds']:.2f} s in {b['room']:.2f} s" + (f": CUT {100 * b['cut']:.0f}% of the words" if b["cut"] else ": fits")


def plan_sheet(work: Path, sheet: Mapping[str, Any], numbers: Sequence[int], plan: Mapping[str, Any]) -> None:
    from . import word_align

    english_table, (table, voice_model) = es.load_table(work), models(work)
    if english_table is None:
        raise SystemExit("no typical English table in working/resources")
    align = word_align.load("cpu")
    opened: float | None = None          # where a sentence that "opens" is calculated to end: the sentence after it is placed behind that, as a run places it
    for n in numbers:
        entry, spec = sentence(sheet, n), plan.get(str(n)) or {}
        text, _tagged_words, _voice = wording(entry, spec)
        target = english_speed_here(work, sheet, n, align, english_table)[0] or 100.0
        start = entry["figures"]["start"]
        if spec.get("opens"):
            length = zp.length_s(text, target, table, voice_model)
            opened = start + length
            print(f"{n:2d} {entry['speaker']} at {target}% | {length:.2f} s, opens the turn: its room is checked with sentence {n + 1}")
            continue
        shift = opened + float(spec["after"]) - start if opened is not None and spec.get("after") is not None else 0.0
        opened = None
        print(f"{n:2d} {entry['speaker']} at {target}% | {cut_note(budget(sheet, n, text, target, table, voice_model, shift))}")


def run(work: Path, sheet: dict[str, Any], numbers: Sequence[int], *, takes: int, plan: Mapping[str, Any], fresh: bool = False) -> None:
    """Every sentence of ``numbers`` at the pace its English asks.  A sentence with "opens" in the plan has its room checked with the sentence after it (which is placed "after" seconds behind it)."""
    from . import word_align

    english_table, (table, voice_model) = es.load_table(work), models(work)
    if english_table is None:
        raise SystemExit("no typical English table in working/resources")
    align = word_align.load("cpu")
    report: list[str] = []
    for n in numbers:
        spec = plan.get(str(n)) or {}
        entry = sentence(sheet, n)
        text, tagged, voice = wording(entry, spec)
        previous = sheet["sentences"][n - 2] if n > 1 else None
        shift = 0.0
        if spec.get("after") is not None and previous and previous.get("choice"):
            before = take_of(previous, previous["choice"]["take"])
            end = previous["figures"]["start"] + previous["choice"]["shift"] + before["words"][-1]["end"] - before["words"][0]["start"]
            shift = round(end + float(spec["after"]) - entry["figures"]["start"], 3)
        target, _counted, _used = english_speed_here(work, sheet, n, align, english_table)
        target = target or 100.0
        judge = at_speed(target, planned_length(target, table, voice_model))
        over = (lambda take: 0.0) if spec.get("opens") else (lambda take: fits(sheet, n, take, shift))
        same = [] if fresh else [t for t in entry["takes"] if t["id"].startswith("t") and t["text"] == text and float(t.get("reference") or entry["ref_start"]) == voice]
        for take in same:
            audio, rate = sf.read(str(folder(work, sheet["name"]) / take["file"]), dtype="float32", always_2d=True)
            take["zulu_speed"] = zulu_speed_of(audio.mean(1), int(rate), take["text"], align, table)
            take.setdefault("quietest", quietest_word(audio.mean(1), int(rate), take["words"]))
            take["off"] = round(judge(take)[0], 3)
        ready = [t for t in same if faults(t)[:2] == (0, 0) and not over(t) and (not takes or not faults(t)[3])]          # takes 0: only choose among what there is
        print(f"\n=== sentence {n} ({entry['speaker']}): English {target}% | {len(same)} earlier take(s) of these words", flush=True)
        if ready:
            best, how = min(ready, key=lambda t: (faults(t), abs(t["zulu_speed"] - target))), "an earlier take"
        elif not takes and not same:
            report.append(f"{n:2d}: no take of these words yet")
            continue
        elif not takes:
            best, how = min(same, key=lambda t: (over(t) > 0, faults(t))), "the nearest there is"
        else:
            b = budget(sheet, n, text, target, table, voice_model, shift)
            print(f"  before drawing: {cut_note(b)}")
            if b["cut"] and not spec.get("opens"):
                report.append(f"{n:2d}: not drawn, the words are too long: {cut_note(b)}")
                if spec.get("after") is not None and previous:
                    previous["choice"] = None
                    save(work, sheet)
                continue
            english = ",".join(tagged)
            native = ",".join(w for w in (entry.get("tagged") or {}) if w.casefold() not in {k.casefold() for k in tagged})
            made = draw(work, sheet, n, takes=takes, text=text, english=english, native=native, reference=voice, as_written=True)
            entry = sentence(sheet, n)
            best, how = min(made + same, key=lambda t: (over(t) > 0, faults(t))), "drawn"
        left = over(best)
        had = entry.get("choice")
        keeps = bool(left and had and had["take"] != "locked" and not over(take_of(entry, had["take"])))          # a new take that does not fit does not throw away one that did
        entry["choice"] = had if keeps else None if left else {"take": best["id"], "shift": shift}
        if left and spec.get("after") is not None and previous:          # the two are one turn: neither is used without the other
            previous["choice"] = None
            report.append(f"{n - 1:2d}: not used, it shares a turn with sentence {n}")
        save(work, sheet)
        faded, _, off, breaks = faults(best)
        report.append(f"{n:2d}: {best['id']} ({how}) Zulu {best['zulu_speed']}% for English {target}% | {breaks} break(s){' | a faded word' if faded else ''} | " + (f"DOES NOT FIT: {left} s over, the video keeps {'take ' + had['take'] if keeps else 'the old sentence'}" if left else "used"))
    print("\n--- the run\n" + "\n".join(report))


def draw(work: Path, sheet: dict[str, Any], n: int, *, takes: int, text: str | None, english: str, native: str, pace_range: str | None = None, reference: float | None = None, as_written: bool = False) -> list[dict[str, Any]]:
    from . import draws, omnivoice_tts, voice_takes

    entry = sentence(sheet, n)
    console = _console(work)
    corpus = _corpus(console, sheet)
    voice = entry["ref_start"] if reference is None else reference
    backend = _backend(console, {**entry, "ref_start": voice}, entry.get("tagged") or {})
    words = _tagged(entry, english, native)
    for written, spelled in omnivoice_tts.spoken_spellings().items():          # a swapped word keeps the tag of the word as written ("xenophobia" -> "zenophobia")
        if written.casefold() in words:
            words[spelled.casefold()] = words[written.casefold()]
    backend.tagged_words = words
    noisy = backend.bank_for(corpus).noise_note(voice)
    if noisy:
        print(f"  note: {noisy}")
    group = _group(entry, text or entry["text"])
    spans, gaps = backend.plan(group, {"selected_voice": backend.default_voice}, corpus) if text and not as_written else ([text or entry["text"]], [])
    spans = [omnivoice_tts.respell_words(s) for s in spans]          # the take records what the voice is given
    before = sheet["sentences"][n - 2] if n > 1 else None          # the sentence in front leads in (cut away): as it now is, with its chosen take's words
    lead = lead_after(None if before is None else take_of(before, before["choice"]["take"])["text"] if before.get("choice") and before["choice"]["take"] != "locked" else before["text"])
    draws.load = lambda job_root: {"marks": {}}          # this path keeps its own choices: a mark committed in the Studio does not steer a take here
    lo, hi = sorted(float(x) for x in pace_range.split("-")) if pace_range else (None, None)
    english_table, (table, voice_model) = es.load_table(work), zp.load(work)
    align = target = None
    if not pace_range:
        if english_table is None or table is None or voice_model is None:
            print("  no typical English table or Zulu pace models in working/resources: the voice's own pace is kept")
        else:
            from . import word_align

            align = word_align.load("cpu")
            target, counted, used = english_speed_here(work, sheet, n, align, english_table)
            print(f"  English here: {target}% of typical speed (everything this speaker says in the clip, {counted} words): the Zulu is wanted at {target}% of typical Zulu" if target else "  no English words here to read a speed from: the voice's own pace is kept")
    plan_of = planned_length(target, table, voice_model) if target else None
    judge = in_range(lo, hi) if pace_range else at_speed(target, plan_of) if target else (lambda take: (0.0, 1.0))
    done = 1 + max([int(t["id"][1:]) for t in entry["takes"] if t["id"].startswith("t")] or [-1])
    wanted_note = f"{lo}-{hi} syl/s talking" if pace_range else f"{target}% of typical Zulu" if target else "the voice's own"
    print(f"sentence {n}: {' '.join(spans)}\n  pace wanted: {wanted_note} | English-tagged: {', '.join(sorted(w for w in words if re.search(rf'(?i){re.escape(w)}', ' '.join(spans)))) or 'none'}")
    base = decode(folder(work, sheet["name"]) / "base.wav")

    def one(number: int, pins: Mapping[int, float]) -> tuple[dict[str, Any], dict[str, Any]]:
        restore = _pin(backend, spans, pins) if pins else (lambda: None)
        try:
            audio, rate, _answer, report, _ref = backend.speak(group, spans, gaps, corpus, retakes={i: number for i in range(len(spans))}, lead_in=lead)
        finally:
            restore()
        audio, _strays = console._remove_strays(entry["settings"], corpus, spans, audio, rate)
        said = [{"text": w["text"], "start": w["start_s"], "end": w["end_s"]} for w in report["words"]]
        if not said:
            raise SystemExit("the voice gave no word times for this take")
        audio = ended(audio, rate, said)          # before any take is compared with another
        name = f"takes/n{n:02d}_t{number}.wav"
        (folder(work, sheet["name"]) / "takes").mkdir(parents=True, exist_ok=True)
        sf.write(str(folder(work, sheet["name"]) / name), audio, rate)
        take = {"id": f"t{number}", "file": name, "text": " ".join(spans), "words": said, "figures": figures(said), "tagged": words, "reference": voice, "lead": lead or "", "quietest": quietest_word(np.asarray(audio, dtype=np.float32), rate, said), **({"pin": round(sum(pins.values()), 2)} if pins else {})}
        entry["takes"] = [t for t in entry["takes"] if t["id"] != take["id"]] + [take]
        save(work, sheet)
        if target:
            take["zulu_speed"] = zulu_speed_of(np.asarray(audio, dtype=np.float32), rate, take["text"], align, table)
        path, gap = preview(work, sheet, base, n, take["id"])
        take["over_s"] = round(max(0.0, -(gap["gap_after"] or 0.0)), 2)
        word, level = take["quietest"]
        off = judge(take)[0]
        if pace_range:
            verdict = "pace in range" if not off else f"pace {100 * off:+.0f}% outside"
        elif target:
            verdict = f"Zulu {take['zulu_speed']}% of typical" + (": pace right" if not off else f": {100 * abs(off):.0f}% too {'fast' if off > 0 else 'slow'}")
        else:
            verdict = "the voice's own pace"
        print(show(entry, take, None) + f"\n    {verdict} | faintest word {word!r} {level:+.1f} dB{' FADED' if level < FADED_DB else ''}")
        print(f"    pause before {gap['gap_before']} s, after {gap['gap_after']} s (was {gap['was_after']} s){' | OVERLAPS the next sentence' if (gap['gap_after'] or 0) < 0 else ''}\n    hear: {path}")
        return take, report

    seed: dict[int, float] = {}
    if target and len(spans) == 1:          # the length is worked out before anything is voiced, not found by trial
        said = " ".join(spans)
        lead_s = zp.speech_s(lead, table) + 0.3 if lead else 0.0          # a lead-in is spoken in the same length and cut away
        seed = {0: round(zp.ask_s(said, target, table, voice_model) + lead_s, 3)}
        length = zp.length_s(said, target, table, voice_model)
        room = None if n == len(sheet["sentences"]) else sheet["sentences"][n]["figures"]["start"] - entry["figures"]["start"]
        over = "" if room is None else f" | the next sentence starts {room:.2f} s after this one" + (f": {length - room:.2f} s over" if length > room else ": it fits")
        print(f"  calculated: {zp.speech_s(said, table):.2f} s of talking at normal pace -> {length:.2f} s at {target}%{over}\n  asking {seed[0]} s" + (f" ({lead_s:.2f} s of it is the lead-in, cut away)" if lead else ""))
    made = adjust_until(one, done, takes, judge, seed)
    save(work, sheet)          # each take's distance from the aim
    best = min(made, key=faults)
    faded, _, off, breaks = faults(best)
    said_at = f"{talking_s(best):.2f} s talking" + (f", {best['zulu_speed']}% of typical Zulu" if target else f", {best['figures']['syllables_per_s']} syl/s")
    if best.get("over_s"):
        said_at += f", {best['over_s']} s into the next sentence"
    if (faded, off, breaks) == (0, 0, 0):
        print(f"  GOOD: {best['id']} ({said_at}) after {len(made)} take(s): use {sheet['name']} {n} {best['id']}")
    else:
        wrong = [w for w, bad in (("a faded word", faded), (f"{breaks} break(s) inside phrases", breaks), (f"pace off by {100 * off:.0f}%", off)) if bad]
        print(f"  NONE GOOD in {len(made)} takes. Nearest: {best['id']} ({said_at}) with {', '.join(wrong)}. Listen to it, or change the words.")
    return made


def old(work: Path, sheet: dict[str, Any], n: int) -> None:
    """The draws the locked version already had of this sentence (the Studio keeps each as audio): listed as takes, their word times read by the aligner.  No voice is used."""
    from . import word_align

    entry = sentence(sheet, n)
    align = word_align.load("cpu")
    base = decode(folder(work, sheet["name"]) / "base.wav")
    for k, name in enumerate(entry.get("old_takes") or []):
        audio, rate = sf.read(str(work / "console" / "audio" / name), dtype="float32")
        times = align(entry["text"], audio, rate)
        said = [{"text": w, "start": round(float(t["start"]), 3), "end": round(float(t["end"]), 3)} for w, t in zip(entry["text"].split(), times or []) if t]
        if len(said) != len(entry["text"].split()):
            print(f"  take a{k}: the aligner could not place every word; left out")
            continue
        target = f"takes/n{n:02d}_a{k}.wav"
        (folder(work, sheet["name"]) / "takes").mkdir(parents=True, exist_ok=True)
        sf.write(str(folder(work, sheet["name"]) / target), audio, rate)
        take = {"id": f"a{k}", "file": target, "text": entry["text"], "words": said, "figures": figures(said), "tagged": entry.get("tagged") or {}}
        entry["takes"] = [t for t in entry["takes"] if t["id"] != take["id"]] + [take]
        save(work, sheet)
        path, gap = preview(work, sheet, base, n, take["id"])
        print(show(entry, take, sheet["goal"].get(entry["speaker"])) + (" | the one in the video" if k == entry.get("old_picked") else ""))
        print(f"    pause before {gap['gap_before']} s, after {gap['gap_after']} s (was {gap['was_after']} s)\n    hear: {path}")


def lock(work: Path, name: str, *, job: str, run: str, video: Path, master: Path | None, units: Sequence[str]) -> None:
    home = folder(work, name)
    if (home / "sheet.json").is_file():
        raise SystemExit(f"{name} is already locked; pick another name")
    home.mkdir(parents=True, exist_ok=True)
    base = decode(video)
    plain = decode(master) if master else None
    items = json.loads((work / "experience" / "runs" / run / job[:8] / "r1" / "submission.json").read_text(encoding="utf-8"))["items"]
    console = _console(work)
    sheet: dict[str, Any] = {"name": name, "job": job, "run": run, "video": str(video), "master": str(master) if master else None, "sentences": []}
    corpus = _corpus(console, sheet)
    found = []
    for unit in units:
        data = json.loads((work / "console" / "audio" / unit).read_text(encoding="utf-8"))
        audio, rate = sf.read(str(work / "console" / "audio" / Path(unit).with_suffix(".wav").name), dtype="float32")
        offset, alike = lag(base, resample_poly(audio, RATE, rate), RATE)
        if alike < 0.75:
            raise SystemExit(f"{unit} is not in this video's sound (likeness {alike:.2f})")
        found.append((offset, data, alike))
    for offset, data, alike in sorted(found, key=lambda f: f[0]):
        middle = (offset + float(data["seconds"]) / 2.0) * 1000.0
        item = next((i for i in items if i["speaker_id"] == data["speaker"] and i["start_ms"] <= middle < i["end_ms"]), None)
        if item is None:
            raise SystemExit(f"no unit of {run} at {middle / 1000:.1f} s for {data['speaker']}")
        print(f"unit {item['item_id']} at {offset:.3f} s (likeness {alike:.3f})")
        tagged = {str(k).casefold(): str(v) for k, v in (data["settings"].get("tagged_words") or {}).items()}
        entries = []
        for k, span in enumerate(data["spans"]):
            words = [{"text": w["text"], "start": round(offset + w["start_s"], 3), "end": round(offset + w["end_s"], 3)} for w in data["words"] if int(w["span"]) == k]
            if not words:
                raise SystemExit(f"no word times for sentence {k} of {item['item_id']}")
            entries.append({"unit": item["item_id"], "speaker": data["speaker"], "start_ms": item["start_ms"], "end_ms": item["end_ms"], "ref_start": data["reference"]["start_s"],
                            "settings": data["settings"], "tagged": tagged, "text": span, "words": words, "figures": figures(words),
                            "old_takes": (data.get("takes") or {}).get(str(k)) or [], "old_picked": (data.get("picked") or [0] * len(data["spans"]))[k], "takes": [], "choice": None})
        backend = _backend(console, entries[0], tagged)
        group = _group(entries[0], " ".join(data["spans"]))
        targets, _room = backend.block_targets(group, data["spans"], corpus)
        said = [w for w in backend.bank_for(corpus).refined_words() if item["start_ms"] / 1000 - 0.05 <= w["start"] and w["end"] <= item["end_ms"] / 1000 + 0.05]
        first = float(said[0]["start"]) if said else item["start_ms"] / 1000.0
        onsets = [first] + [None if t is None else round(first + t, 2) for t in (targets or [None] * (len(entries) - 1))]
        for k, entry in enumerate(entries):          # the English each sentence answers: from its onset to the next one that could be told
            entry["english_start"] = None if onsets[k] is None else round(onsets[k], 2)
            if onsets[k] is not None:
                until = next((t for t in onsets[k + 1:] if t is not None), item["end_ms"] / 1000.0)
                entry["english"] = " ".join(str(w.get("text") or w.get("word") or "") for w in said if onsets[k] - 0.05 <= w["start"] < until - 0.05).strip()
                entry["english_end"] = round(until, 2)
        sheet["sentences"] += entries
        sheet.setdefault("english_words", []).extend([round(float(w["start"]), 2), round(float(w["end"]), 2)] for w in said)
    sheet["cuts"] = cut_points(base, RATE, sheet["sentences"])
    sheet["goal"] = {s: round(statistics.median(e["figures"]["weight_per_s"] for e in sheet["sentences"] if e["speaker"] == s and e["figures"]["weight"] >= 20), 1)
                     for s in {e["speaker"] for e in sheet["sentences"]} if any(e["speaker"] == s and e["figures"]["weight"] >= 20 for e in sheet["sentences"])}
    if plain is not None:
        a = int(sheet["sentences"][len(sheet["sentences"]) // 2]["words"][0]["start"] * RATE)
        at, alike = lag(base, plain[a:a + 10 * RATE], RATE)
        sheet["master_lag_s"] = round(a / RATE - at, 4)          # the master holds the same sound this much later (or, negative, earlier) than the video with the hook card
    sf.write(str(home / "base.wav"), base, RATE, subtype="FLOAT")
    save(work, sheet)
    print(f"locked {len(sheet['sentences'])} sentences; speaker pace (wt/s talking): {sheet['goal']}")


def listing(sheet: Mapping[str, Any]) -> None:
    sentences = sheet["sentences"]
    for n, s in enumerate(sentences, 1):
        f = s["figures"]
        before = "-" if n == 1 else round(f["start"] - sentences[n - 2]["figures"]["end"], 2)
        after = "-" if n == len(sentences) else round(sentences[n]["figures"]["start"] - f["end"], 2)
        english = "" if s.get("english_start") is None else f" | English {s['english_start']:.2f}-{s['english_end']:.2f}"
        over = "" if n == len(sentences) else talking_in(sheet.get("english_words") or [], f["end"], sentences[n]["figures"]["start"])
        over = f" (the speaker is talking for {over} s of it)" if over and over >= 0.5 else ""
        print(f"\n{n:2d}. {s['speaker']} {f['start']:.2f}-{f['end']:.2f} ({f['seconds']} s){english} | pause before {before}, after {after}{over}" + (f" | USING take {s['choice']['take']}" if s.get("choice") else ""))
        print(f"    {f['weight_per_s']} wt/s talking, {f['weight_per_s_with_pauses']} with pauses | {f['syllables_per_s']} syl/s, {f['syllables_per_s_with_pauses']} with pauses | breaks: {'; '.join(f'{a} | {b} {g}s' for a, b, g in f['breaks']) or 'none'}")
        print(f"    {s['text']}")
        if s.get("english"):
            print(f"    EN: {s['english']}")


def build(work: Path, sheet: Mapping[str, Any], tag: str) -> None:
    home = folder(work, sheet["name"])
    out = home / "out" / tag
    if out.exists():
        raise SystemExit(f"{out} exists; pick another tag")
    changes = chosen(work, sheet)
    if not changes:
        raise SystemExit("nothing is chosen: use NAME N TAKE first")
    base = decode(home / "base.wav")
    out.mkdir(parents=True)
    targets = [("final_dubbed", sheet["video"], base, 0.0)]
    if sheet.get("master"):
        targets.append(("dubbed_master", sheet["master"], decode(sheet["master"]), float(sheet.get("master_lag_s") or 0.0)))
    for kind, video, sound, offset in targets:
        bed = background(work, sheet, len(sound))
        track, placed = splice(sound, RATE, sheet["sentences"], sheet["cuts"], changes, offset, bed=bed)
        gaps = neighbours(sheet["sentences"], placed)
        if any((g["gap_after"] is not None and g["gap_after"] < 0) or (g["gap_before"] is not None and g["gap_before"] < 0) for g in gaps):
            raise SystemExit(f"a chosen take overlaps its neighbour: {gaps}; shift it (use ... --shift) or take a shorter one")
        wav = out / f"{kind}.wav"
        sf.write(str(wav), track, RATE, subtype="FLOAT")
        target = out / f"{kind}_{sheet['job']}.mp4"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(video), "-i", str(wav), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", str(RATE), "-ac", "2",
                        "-movflags", "+faststart", str(target)], check=True)
        again = decode(target)
        keep = np.ones(len(track), dtype=bool)
        for i in changes:
            keep[max(0, int((sheet["cuts"][i] + offset - 0.5) * RATE)):max(0, int((sheet["cuts"][i + 1] + offset + 0.5) * RATE))] = False          # a negative start would count from the end and leave sentence 1 in
        n = min(len(again), len(sound))
        if bed is not None:
            print(f"{target} | built on one background, every voice cleared of its own")
        elif keep[:n].sum() < RATE:
            print(f"{target} | every stretch was replaced: nothing left to compare with the sound before")
        else:
            same = np.array_equal(track[keep], sound[keep])
            alike = float(np.corrcoef(again[:n][keep[:n]], sound[:n][keep[:n]])[0, 1])
            print(f"{target} | outside the changed sentence(s): samples the same before encoding: {same}; after encoding, likeness {alike:.5f}")
        for g in gaps:
            print(f"  sentence {g['index'] + 1}: pause before {g['gap_before']} s, after {g['gap_after']} s (was {g['was_after']} s)")
        wav.unlink()
    print("\n".join(silence_report(work, sheet)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mathula_tv.sentence_dub", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", default="working")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("lock")
    p.add_argument("name")
    p.add_argument("--job", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--video", required=True)
    p.add_argument("--master")
    p.add_argument("--unit", action="append", required=True, help="the json of one Studio unit in working/console/audio (repeat)")
    sub.add_parser("list").add_argument("name")
    sub.add_parser("silences", help="every stretch with no dubbed word while the English speaker talks").add_argument("name")
    p = sub.add_parser("draw")
    p.add_argument("name")
    p.add_argument("sentence", type=int)
    p.add_argument("--takes", type=int, default=1, help="the most takes to make; it stops at the first good one")
    p.add_argument("--text")
    p.add_argument("--as-written", action="store_true", help="give the voice --text exactly as written: no pauses added by the planner")
    p.add_argument("--english", default="", help="words of this sentence to say the English way, comma-separated")
    p.add_argument("--native", default="", help="words to take off the English tag")
    p.add_argument("--range", dest="pace_range", help="hold this draw to syllables a second of talking, e.g. 5.9-6.4, instead of the English speaker's speed")
    p.add_argument("--reference", type=float, help="the start second of another sample of the speaker's voice (a fetched one is 1000000 and up)")
    p = sub.add_parser("old")
    p.add_argument("name")
    p.add_argument("sentence", type=int)
    p = sub.add_parser("use")
    p.add_argument("name")
    p.add_argument("sentence", type=int)
    p.add_argument("take")
    p.add_argument("--shift", type=float, default=0.0, help="seconds later (negative: earlier) than the locked sentence started")
    p = sub.add_parser("unuse")
    p.add_argument("name")
    p.add_argument("sentence", type=int)
    p = sub.add_parser("plan")
    p.add_argument("name")
    p.add_argument("--plan")
    p = sub.add_parser("run")
    p.add_argument("name")
    p.add_argument("--sentences", default="", help="which, comma-separated (all)")
    p.add_argument("--takes", type=int, default=1)
    p.add_argument("--fresh", action="store_true", help="draw each sentence anew, not from the takes there are")
    p.add_argument("--plan", help="json: per sentence number, the take whose words to use, the voice sample, the silence after the sentence before")
    p = sub.add_parser("build")
    p.add_argument("name")
    p.add_argument("--tag", required=True)
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    work = Path(args.work)
    if args.command in ("lock", "draw", "old", "run", "plan"):
        from .dub_service_mcp import load_env

        os.environ.update(load_env())
    if args.command == "lock":
        lock(work, args.name, job=args.job, run=args.run, video=Path(args.video), master=Path(args.master) if args.master else None, units=args.unit)
        return 0
    sheet = load(work, args.name)
    if args.command == "list":
        listing(sheet)
    elif args.command == "silences":
        print("\n".join(silence_report(work, sheet)))
    elif args.command == "draw":
        if not 1 <= args.takes <= 6:
            raise SystemExit("1 to 6 takes at a time")
        draw(work, sheet, args.sentence, takes=args.takes, text=args.text, english=args.english, native=args.native, pace_range=args.pace_range, reference=args.reference, as_written=args.as_written)
    elif args.command == "old":
        old(work, sheet, args.sentence)
    elif args.command == "plan":
        plan_sheet(work, sheet, range(1, len(sheet["sentences"]) + 1), json.loads(Path(args.plan).read_text(encoding="utf-8")) if args.plan else {})
    elif args.command == "run":
        if not 0 <= args.takes <= 6:
            raise SystemExit("0 (only choose among the takes there are) to 6 takes at a time")
        numbers = [int(x) for x in args.sentences.split(",") if x.strip()] or list(range(1, len(sheet["sentences"]) + 1))
        run(work, sheet, numbers, takes=args.takes, plan=json.loads(Path(args.plan).read_text(encoding="utf-8")) if args.plan else {}, fresh=args.fresh)
    elif args.command in ("use", "unuse"):
        entry = sentence(sheet, args.sentence)
        if args.command == "use":
            if args.take != "locked":
                take_of(entry, args.take)
            entry["choice"] = {"take": args.take, "shift": args.shift}
            path, gap = preview(work, sheet, decode(folder(work, args.name) / "base.wav"), args.sentence, args.take, args.shift)
            print(f"sentence {args.sentence} uses take {args.take} | pause before {gap['gap_before']} s, after {gap['gap_after']} s (was {gap['was_after']} s)\n  hear: {path}")
        else:
            entry["choice"] = None
            print(f"sentence {args.sentence} is the locked one again")
        save(work, sheet)
    else:
        build(work, sheet, args.tag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
