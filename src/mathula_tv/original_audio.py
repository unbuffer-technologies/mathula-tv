"""The speaker's source audio where the dub leaves the talking to other voices.

When voices talk over each other and the diarizer cannot tell them apart (job 62a71898: a reporter, a second reporter and the president under one speaker), the agent starts its unit where the
speaker's own words begin and says in ``leaves_out`` which English it left to the others.  Nothing is dubbed for them, so the dub track there is only the room's quiet, and a listener hears the
picture's people talking over silence.  The film is not cut for it (a cut is a bigger edit than the problem); the ORIGINAL audio of that stretch is played instead, so the others are heard as they
spoke, in their own language, and the dub begins where its speaker does.

Everything here reads the words the source audio was recognised with (their times) and the ``leaves_out`` text the agent copied from the English: a stretch is found by a sequence match, never
guessed from a number.  A stretch is played only where no unit of the dub is speaking.  An improvement, never a reason a finish fails.
"""
from __future__ import annotations

import re
import subprocess
import tempfile
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Mapping, Sequence

CROSSFADE_S = 0.3           # the original is crossfaded (equal power) into what is under it at each edge of its stretch; the clip's own start and end have nothing to cross to
JOIN_S = 1.0                # a stretch that ends within this of a unit's start (or starts within it of a unit's end) is carried to that unit, so the original meets the dub with no gap
MIN_STRETCH_S = 0.3         # a left-out stretch shorter than this is not worth a change of sound
GAIN_DB = 12.0              # the original is brought to the speech level of the dub, by at most this many dB either way


def _tokens(text: object) -> list[str]:
    return re.findall(r"[a-z0-9']+", str(text or "").lower().replace("’", "'").replace("‘", "'"))


def stretches(words: Sequence[Mapping[str, Any]], leaves_out: str) -> list[tuple[float, float]]:
    """Where in the source the English ``leaves_out`` was said, as (start_s, end_s): the first to the last of its words that the source words match.  [] when it cannot be found."""
    flat: list[tuple[str, int]] = [(t, i) for i, w in enumerate(words) for t in _tokens(w.get("text"))]
    wanted = _tokens(leaves_out)
    if not flat or not wanted:
        return []
    blocks = [b for b in SequenceMatcher(None, [t for t, _ in flat], wanted, autojunk=False).get_matching_blocks() if b.size]
    solid = [b for b in blocks if b.size >= 2] or blocks
    if not solid:
        return []
    first, last = flat[solid[0].a][1], flat[solid[-1].a + solid[-1].size - 1][1]
    return [(float(words[first]["start"]), float(words[last]["end"]))]


def outside(spans: Sequence[tuple[float, float]], units: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """``spans`` with every second a unit of the dub speaks in taken out: the original is played only where the dub is silent."""
    out = [(a, b) for a, b in spans if b > a]
    for u0, u1 in sorted(units):
        cut: list[tuple[float, float]] = []
        for a, b in out:
            if u1 <= a or u0 >= b:
                cut.append((a, b))
                continue
            if u0 > a:
                cut.append((a, u0))
            if u1 < b:
                cut.append((u1, b))
        out = cut
    return [(a, b) for a, b in out if b - a >= MIN_STRETCH_S]


def left_to_others(words: Sequence[Mapping[str, Any]], items: Sequence[Mapping[str, Any]], units: Sequence[Mapping[str, Any]]) -> list[tuple[float, float]]:
    """The seconds of the source the dub leaves to other voices and does not speak itself, from the units' ``leaves_out``."""
    found: list[tuple[float, float]] = []
    for item in items:
        text = str(item.get("leaves_out") or "").strip()
        if text:
            found += stretches(words, text)
    return outside(found, [(float(u["start_s"]), float(u["end_s"])) for u in units])


def _joined(a: float, b: float, units: Sequence[tuple[float, float]]) -> tuple[float, float]:
    """A stretch carried up to the unit that follows it (and back to the unit that precedes it) when that unit is within ``JOIN_S``: the original then plays right up to the dub's first word instead of
    stopping at the last English word and leaving a gap of quiet before the dub, and the crossfade happens at the join."""
    for u0, u1 in units:
        if 0.0 <= u0 - b <= JOIN_S:
            b = u0
        if 0.0 <= a - u1 <= JOIN_S:
            a = u1
    return a, b


def lay(track: Path, source_video: Path, spans: Sequence[tuple[float, float]], units: Sequence[Mapping[str, Any]], output: Path) -> Path:
    """The dub track with the source's own audio over ``spans`` (crossfaded at both edges, brought to the loudness of the dub's speech).  The track is returned unchanged (same path) when there are no spans."""
    if not spans:
        return Path(track)
    import numpy as np
    import soundfile as sf

    from . import speech_level

    audio, rate = sf.read(str(track), dtype="float32")
    audio = audio.mean(axis=1) if audio.ndim > 1 else audio
    with tempfile.TemporaryDirectory() as folder:
        wav = Path(folder) / "source.wav"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(source_video), "-vn", "-ac", "1", "-ar", str(rate), str(wav)], check=True)
        source, _ = sf.read(str(wav), dtype="float32")
    source = source.mean(axis=1) if source.ndim > 1 else source
    spoken = [audio[int(float(u["start_s"]) * rate):int(float(u["end_s"]) * rate)] for u in units]
    heard = [source[int(a * rate):int(b * rate)] for a, b in spans]
    target = speech_level.speech_db(np.concatenate(spoken), rate) if spoken else None          # the level of the speech frames (not of the pauses): dense talk is not louder for having no rests
    current = speech_level.speech_db(np.concatenate(heard), rate) if heard else None
    gain = 10 ** (max(-GAIN_DB, min(GAIN_DB, target[0] - current[0])) / 20.0) if target and current else 1.0
    edges = [(float(u["start_s"]), float(u["end_s"])) for u in units]
    for a, b in spans:
        a, b = _joined(a, b, edges)
        i, j = int(a * rate), min(int(b * rate), len(audio), len(source))
        if j <= i:
            continue
        piece = source[i:j] * gain
        peak = float(np.abs(piece).max())
        if peak > 0.9:
            piece = piece * (0.9 / peak)
        weight = np.ones(len(piece), dtype=np.float32)               # how much of the original is heard: 1 inside, a ramp at each edge that has something to cross to
        fade = min(int(CROSSFADE_S * rate), len(piece) // 2)
        if fade and a > 0.0:
            weight[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        if fade and j < len(audio):
            weight[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)[: len(weight[-fade:])]
        # equal power: the original goes out as what is under it (the room's quiet, then the dub's first word at the end of the stretch) comes in
        audio[i:j] = audio[i:j] * np.cos(weight * np.pi / 2) + piece * np.sin(weight * np.pi / 2)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output), audio, rate, subtype="PCM_16")
    return Path(output)
