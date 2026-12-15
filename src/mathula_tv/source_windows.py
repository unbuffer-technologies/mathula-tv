"""A unit's window starts where its speaker starts speaking, not where the turn was cut.

The segments of Pass 1 are cut at speaker turns, so a segment can begin well before its speaker says anything: the turn is cut where the speaker before him stops, and a second or two of silence (or of the
other person's last breath) sits at the front.  The dub is laid at the start of the window, so the Zulu begins while the mouth on screen is still closed, and the agent, which budgets by the window, writes
words for silence.  Job e323ddc4 (2026-12-15): segment 4 began 2.3 s and segment 6 1.6 s before the English speaker spoke; the dub talked over a closed mouth for 1.3 s and 1.1 s.

``trim`` moves each segment's start forward to where the first word said inside it starts, when it starts earlier; ``run`` does it on the job's Pass 1 file (once: a trimmed
segment carries ``window_start_trimmed_from_ms``) from the words of ``analysis/azure_diarization.json``.  The English text is not touched.  The reverse (a window that starts after its speech) is
``source_suspects.extend_start_to_speech``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping, MutableMapping, Sequence

PREROLL_MS = 0          # a window starts where its first word starts (the recogniser's own time): no allowance of ours
MIN_LEAD_MS = 1
TAIL_SLACK_MS = 300


def first_word_ms(segment: Mapping[str, Any], words: Sequence[Mapping[str, Any]]) -> int | None:
    """Start (ms) of the first word anyone says inside the segment's window, or None when there is none.  Any speaker: the diarization labels its words AZURE_1/AZURE_2, not the segment's SPEAKER_nn, and a word of another voice at the front (a cut-in) is speech, not the silence this trims."""
    start, end = int(segment["start_ms"]), int(segment["end_ms"])
    starts = []
    for word in words:
        try:
            w0, w1 = float(word["start"]) * 1000.0, float(word["end"]) * 1000.0
        except (KeyError, TypeError, ValueError):
            continue
        if w0 >= start - 50 and w1 <= end + TAIL_SLACK_MS:
            starts.append(w0)
    return int(min(starts)) if starts else None


def trim(segments: Sequence[MutableMapping[str, Any]], words: Sequence[Mapping[str, Any]], *, min_lead_ms: int = MIN_LEAD_MS, preroll_ms: int = PREROLL_MS) -> list[dict[str, Any]]:
    """Move the start of each segment whose first word comes min_lead_ms or more after it to preroll_ms before that word (in place).  Returns [{segment_id, from_ms, to_ms}]."""
    moved: list[dict[str, Any]] = []
    for segment in segments:
        if segment.get("window_start_trimmed_from_ms") is not None:
            continue
        first = first_word_ms(segment, words)
        if first is None:
            continue
        start = int(segment["start_ms"])
        if first - start < min_lead_ms:
            continue
        new_start = max(start + 1, first - preroll_ms)
        if new_start >= int(segment["end_ms"]):
            continue
        segment["start_ms"] = new_start
        if "start" in segment:
            segment["start"] = new_start / 1000.0
        segment["window_start_trimmed_from_ms"] = start
        moved.append({"segment_id": segment.get("segment_id"), "from_ms": start, "to_ms": new_start})
    return moved


def run(job_root: Path, *, progress: Callable[[str], None] = print) -> list[dict[str, Any]]:
    """Trim the windows of the job's Pass 1 file in place.  Returns what moved; never raises for a missing file."""
    job_root = Path(job_root)
    path = job_root / "native_dub" / "pass1_restored_transcript.json"
    try:
        pass1 = json.loads(path.read_text(encoding="utf-8"))
        diarization = json.loads((job_root / "analysis" / "azure_diarization.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    moved = trim(pass1.get("segments") or [], diarization.get("words") or [])
    if moved:
        path.write_text(json.dumps(pass1, ensure_ascii=False, indent=1), encoding="utf-8")
        for m in moved:
            progress(f"[windows] {m['segment_id']}: the speaker starts {(m['to_ms'] - m['from_ms']) / 1000:.1f} s into its window; the window now starts at {m['to_ms'] / 1000:.2f} s")
    return moved
