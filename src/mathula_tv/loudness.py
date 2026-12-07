"""The last stage of a dub's sound: its integrated loudness (EBU R128, ITU BS.1770) brought to one target, with a peak limiter above it.

A dub is mastered in two steps: the units are brought to one speech level (speech_level: every voice equal to the others), and the finished master is brought to the loudness a feed is played at
(TikTok's feed plays near -14 LUFS with true peaks under about -1 dBFS; a dub at -21 LUFS is heard as quiet next to the videos around it).  The loudness is measured on the finished audio, not on the
track, because the stereo up-mix and the encode change it.  One gain is applied to the whole master (no compressor, nothing changes between its voices); the few peaks the gain would push over the
ceiling are held by a look-ahead limiter, and the loudness is measured again and reported.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any

TARGET_LUFS = -14.0           # TikTok normalises and recommends about -14 LUFS integrated (the same as config.target_lufs); -16 played quieter than the videos around it
CEILING_DB = -3.0            # the limiter's ceiling: the AAC encode adds up to ~1.5 dB of overshoot (a -1.5 ceiling came out at -0.1 dBTP at -14 LUFS), and TikTok wants true peaks under about -1 dBTP
MAX_GAIN_DB = 18.0           # a master that would need more than this has something wrong with it (silence, a broken track): it is left alone


def measure(path: Path) -> dict[str, float] | None:
    """{"lufs": integrated loudness, "peak_db": sample peak in dBFS} of a file's audio, by ffmpeg's ebur128; None when it cannot be measured (silence, no audio)."""
    out = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-vn", "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True).stderr
    return parse(out)


def parse(report: str) -> dict[str, float] | None:
    """The summary block of an ebur128 report (the numbers after its last 'Summary:')."""
    summary = report.rsplit("Summary:", 1)
    if len(summary) < 2:
        return None
    text = summary[1]
    integrated = re.search(r"\bI:\s+(-?\d+(?:\.\d+)?)\s+LUFS", text)
    peak = re.search(r"\bPeak:\s+(-?\d+(?:\.\d+)?)\s+dBFS", text)
    if not integrated:
        return None
    return {"lufs": float(integrated.group(1)), "peak_db": float(peak.group(1)) if peak else 0.0}


def gain_to(lufs: float, target: float = TARGET_LUFS) -> float:
    """The gain in dB that moves a master measured at ``lufs`` to ``target`` (0 when it is out of reach: see MAX_GAIN_DB)."""
    gain = target - lufs
    return gain if abs(gain) <= MAX_GAIN_DB else 0.0


def audio_filter(gain_db: float, ceiling_db: float = CEILING_DB) -> str:
    """The ffmpeg audio filter: the gain, then a look-ahead limiter at the ceiling (5 ms attack, 80 ms release; its own auto-levelling off)."""
    return f"volume={gain_db:.2f}dB,alimiter=limit={10 ** (ceiling_db / 20.0):.4f}:attack=5:release=80:level=0"


def result(before: dict[str, float] | None, after: dict[str, float] | None, gain_db: float) -> dict[str, Any]:
    return {"target_lufs": TARGET_LUFS, "before": before, "after": after, "gain_db": round(gain_db, 2)}
