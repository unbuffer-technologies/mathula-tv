"""Words another speaker says over the one who has the floor (user, 2026-12-24, job cdcb5e0f 1:34: "reporter interjects while Masha is speaking and that speech is lost").

The transcript holds one voice at a time, so an interjection is dropped or written under the wrong speaker and the unit of the speaker who has the floor swallows it.  Where the transcript's speakers change quickly,
Gemini listens to the source audio there and writes what EACH voice says, overlaps included, with isiZulu for what the other speaker threw in.  An interjection of a speaker who has no dub unit at that moment is
spoken in that speaker's voice and laid over the dub, which dips under it, as in the source.

``find`` asks once per job (jobs/<job>/native_dub/cut_ins.json); ``lay`` writes the track with them.  MATHULA_CUT_INS=0 switches it off."""
from __future__ import annotations

import base64
import io
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import soundfile as sf

QUICK_S = 0.6          # a change of speaker with less silence than this may hide one talking over the other
AROUND_S = 7.0          # how much audio around such a change is listened to
DUCK_DB = -9.0          # the dub under an interjection
RAMP_S = 0.08
FILLERS = {"mm", "mmm", "hmm", "uh", "um", "yeah", "yes", "okay", "ok", "right", "sure", "mhm", "ja", "eh", "ah"}
QUESTION = ("This clip is from a South African broadcast interview. One person has the floor and another sometimes speaks over them or cuts in briefly. The transcript of the clip so far (it often misses or "
            "misattributes overlapping words) is:\n{lines}\n\nListen carefully and list every INTERJECTION: something a second voice says while the other person holds the floor (a question, a figure, a short "
            "remark). Not the floor holder's own words, not agreement noises (mm, yes, okay). Give its start and end in seconds from the start of this clip, which speaker of the transcript says it (the letter), "
            "the English words, and natural spoken isiZulu for it as a newsreader would say it: figures and money as digits the way South African news writes them (R8.1 million), and a question kept a question with its "
            "question mark. Reply with JSON only: "
            '{{"interjections": [{{"speaker": "A", "start": 0.0, "end": 0.0, "english": "...", "zulu": "..."}}]}} (an empty list when there is none).')


def enabled() -> bool:
    return (os.environ.get("MATHULA_CUT_INS") or "1").strip().lower() not in {"0", "off", "false", "no"}


def _speaker(word: Mapping[str, Any]) -> str:
    return str(word.get("speaker") or word.get("speaker_id") or "")


def spots(words: Sequence[Mapping[str, Any]], around_s: float = AROUND_S) -> list[tuple[float, float]]:
    """The stretches of the source to listen to: around each change of speaker with hardly a silence in it, the stretches that touch joined into one."""
    found: list[tuple[float, float]] = []
    for a, b in zip(words, words[1:]):
        if _speaker(a) != _speaker(b) and float(b["start"]) - float(a["end"]) < QUICK_S:
            lo, hi = max(0.0, float(a["end"]) - around_s), float(b["start"]) + around_s
            if found and lo <= found[-1][1]:
                found[-1] = (found[-1][0], max(found[-1][1], hi))
            else:
                found.append((lo, hi))
    return found


def _lines(words: Sequence[Mapping[str, Any]], lo: float, hi: float) -> tuple[str, dict[str, str]]:
    letters: dict[str, str] = {}
    runs: list[tuple[str, list[str]]] = []
    for w in words:
        if not (lo <= float(w["start"]) <= hi):
            continue
        letter = letters.setdefault(_speaker(w), "ABCDEFGH"[min(len(letters), 7)])
        if runs and runs[-1][0] == letter:
            runs[-1][1].append(str(w.get("text") or ""))
        else:
            runs.append((letter, [str(w.get("text") or "")]))
    return "\n".join(f"{letter}: {' '.join(said)}" for letter, said in runs), {v: k for k, v in letters.items()}


def unit_speakers(words: Sequence[Mapping[str, Any]], items: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """{transcript speaker: the dub's speaker id}, by where each transcript speaker's words fall among the units."""
    votes: dict[str, Counter] = {}
    for w in words:
        at = float(w["start"]) * 1000.0
        for item in items:
            if float(item["start_ms"]) <= at < float(item["end_ms"]):
                votes.setdefault(_speaker(w), Counter())[str(item["speaker_id"])] += 1
    return {raw: count.most_common(1)[0][0] for raw, count in votes.items()}


def lost(found: Sequence[Mapping[str, Any]], items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The interjections worth dubbing that no unit of their speaker covers: more than a noise, said at a moment when the dub is speaking someone else."""
    out: list[dict[str, Any]] = []
    for x in sorted(found, key=lambda f: float(f["start_s"])):
        said = [t for t in re.findall(r"[^\W_]+", str(x.get("english") or "").casefold()) if t not in FILLERS]
        if not said or not str(x.get("zulu") or "").strip() or (len(said) < 2 and not re.search(r"\d|\?", str(x.get("english")))):
            continue
        middle = (float(x["start_s"]) + float(x["end_s"])) / 2.0 * 1000.0
        if any(str(i["speaker_id"]) == str(x["speaker_id"]) and float(i["start_ms"]) <= middle < float(i["end_ms"]) for i in items):
            continue
        if out and float(x["start_s"]) < float(out[-1]["end_s"]):
            continue          # heard twice (two stretches), or two on top of each other: the first
        out.append(dict(x))
    return out


def find(job_dir: Path, items: Sequence[Mapping[str, Any]], ask: Callable[[list[dict[str, Any]]], Mapping[str, Any]], *, progress: Callable[[str], None] = print) -> list[dict[str, Any]]:
    """The job's interjections ({speaker_id, start_s, end_s, english, zulu}), asked once and kept in native_dub/cut_ins.json (edit that file to change or drop one)."""
    kept = Path(job_dir) / "native_dub" / "cut_ins.json"
    if kept.is_file():
        return list(json.loads(kept.read_text(encoding="utf-8")).get("interjections") or [])
    words = json.loads((Path(job_dir) / "analysis" / "transcript_en_raw.json").read_text(encoding="utf-8")).get("words") or []
    speakers = unit_speakers(words, items)
    stretches = spots(words)
    heard: list[dict[str, Any]] = []
    if stretches:
        audio, rate = sf.read(str(Path(job_dir) / "audio" / "mix_source_stereo.wav"), dtype="float32", always_2d=True)
        mono = audio.mean(axis=1)
        for lo, hi in stretches:
            lines, who = _lines(words, lo, hi)
            buffer = io.BytesIO()
            sf.write(buffer, mono[int(lo * rate):int(hi * rate)], rate, format="WAV", subtype="PCM_16")
            answer = ask([{"inline_data": {"mime_type": "audio/wav", "data": base64.b64encode(buffer.getvalue()).decode()}}, {"text": QUESTION.format(lines=lines)}])
            if not answer:
                raise RuntimeError("Gemini gave no answer about the overlapping speech")
            for x in answer.get("interjections") or []:
                raw = who.get(str(x.get("speaker") or "").strip()[:1].upper())
                try:
                    start, end = lo + float(x["start"]), lo + float(x["end"])
                except (KeyError, TypeError, ValueError):
                    continue
                if raw in speakers and 0.1 < end - start < 6.0 and end <= hi + 1.0:
                    heard.append({"speaker_id": speakers[raw], "start_s": round(start, 2), "end_s": round(end, 2), "english": str(x.get("english") or ""), "zulu": str(x.get("zulu") or "")})
    found = lost(heard, items)
    kept.parent.mkdir(parents=True, exist_ok=True)
    kept.write_text(json.dumps({"interjections": found, "heard": heard}, ensure_ascii=False, indent=2), encoding="utf-8")
    progress(f"[cut-ins] listened at {len(stretches)} change(s) of speaker: {len(found)} interjection(s) the dub did not carry")
    return found


def over(track: np.ndarray, rate: int, clips: Sequence[tuple[float, np.ndarray]], duck_db: float = DUCK_DB) -> np.ndarray:
    """``track`` (samples x channels) with each clip (start seconds, mono audio at ``rate``) laid over it, the track dipped under the clip."""
    out = np.array(track, dtype=np.float32, copy=True)
    if out.ndim == 1:
        out = out[:, None]
    ramp = max(1, int(RAMP_S * rate))
    for start_s, clip in clips:
        at = max(0, int(start_s * rate))
        piece = np.asarray(clip, dtype=np.float32)[: max(0, len(out) - at)]
        if not len(piece):
            continue
        lo, hi = max(0, at - ramp), min(len(out), at + len(piece) + ramp)
        gain = np.full(hi - lo, 10.0 ** (duck_db / 20.0), dtype=np.float32)
        n = min(ramp, len(gain) // 2)
        gain[:n] = np.linspace(1.0, gain[0], n)
        gain[-n:] = np.linspace(gain[-n - 1], 1.0, n)
        out[lo:hi] *= gain[:, None]
        out[at:at + len(piece)] += piece[:, None]
    return np.clip(out, -0.999, 0.999)


def lay(track: Path, found: Sequence[Mapping[str, Any]], speak: Callable[[Mapping[str, Any]], tuple[np.ndarray, int]], destination: Path) -> Path:
    """The dub track with each interjection spoken (``speak(interjection) -> (audio, rate)``, in that speaker's voice) over it."""
    audio, rate = sf.read(str(track), dtype="float32", always_2d=True)
    speech = audio[np.abs(audio[:, 0]) > 0.01, 0]
    level = float(np.sqrt(np.mean(speech ** 2))) if len(speech) else 0.0
    clips = []
    for x in found:
        clip, clip_rate = speak(x)
        clip = np.asarray(clip, dtype=np.float32)
        clip = clip.mean(axis=1) if clip.ndim > 1 else clip
        if clip_rate != rate:
            from scipy.signal import resample_poly

            clip = resample_poly(clip, rate, clip_rate).astype(np.float32)
        loud = clip[np.abs(clip) > 0.01]
        mine = float(np.sqrt(np.mean(loud ** 2))) if len(loud) else 0.0
        if level and mine:
            clip = clip * min(4.0, level / mine)          # at the dub's own speech level
        clips.append((float(x["start_s"]), clip))
    sf.write(str(destination), over(audio, rate, clips), rate)
    return destination
