"""Where each sentence of a dubbed unit starts, asked of the text model from the words alone.

The placement (block_sync) took the English word the aligner's letter positions pointed to.  Where the two languages split and order their sentences differently that was far off (job 3f34bfbf unit 2: a sentence
placed 9 s late, an 11 s hole while the speaker talked).  The model reads both and says at which English word the speaker begins saying what each sentence says.  The answer is kept in the job's corpus folder
(``analysis/sentence_onsets.json``), so a measurement and the finish place a unit the same way.  Best effort: without an answer the aligner's targets stand."""
from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

FILE = "sentence_onsets.json"
PAUSE_MARK_S = 0.3          # a silence of the speaker this long is written "/" before the next word: a likely place for a sentence to begin
_LOCK = threading.Lock()

PROMPT = """An English speaker is dubbed into isiZulu.  Each isiZulu sentence is voiced on its own and must start when the speaker starts saying what that sentence says.

The speaker's words, each with its number ("/" marks a pause):
{english}

The isiZulu sentences, in order:
{sentences}

For every sentence from S2 on, give the number of the English word at which the speaker BEGINS saying what that sentence says.  The sentences follow the speaker's order, so the numbers never go down.  A sentence
that only rounds off or repeats something starts where it fits between its neighbours.  Answer with JSON only: {{"starts": [number for S2, number for S3, ...]}} with exactly {count} numbers."""


def numbered(english: Sequence[Mapping[str, Any]]) -> str:
    out, last = [], None
    for i, word in enumerate(english):
        if last is not None and float(word["start"]) - last >= PAUSE_MARK_S:
            out.append("/")
        out.append(f"[{i}] {str(word['text']).strip()}")
        last = float(word["end"])
    return " ".join(out)


def to_targets(starts: Any, english: Sequence[Mapping[str, Any]], joins: int) -> list[float] | None:
    """The answer as block_sync's targets (seconds after the speaker's first word), or None when it is not one whole number per join, inside the words, never going down."""
    if not isinstance(starts, list) or len(starts) != joins:
        return None
    if not all(isinstance(n, int) and not isinstance(n, bool) and 0 < n < len(english) for n in starts) or any(b < a for a, b in zip(starts, starts[1:])):
        return None
    first = float(english[0]["start"])
    return [round(float(english[n]["start"]) - first, 3) for n in starts]


def _ask(prompt: str) -> Any:
    import requests

    from .source_questions import _client

    client, url = _client()
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"maxOutputTokens": 8000, "responseMimeType": "application/json", "thinkingConfig": {"thinkingLevel": "low"}}}
    answer = requests.post(url, headers=client._headers(), json=body, timeout=60).json()
    parts = answer["candidates"][0]["content"]["parts"]
    return json.loads("".join(p.get("text", "") for p in parts if not p.get("thought"))).get("starts")


def targets(spans: Sequence[str], english: Sequence[Mapping[str, Any]], job_root: Path | str | None, ask: Callable[[str], Any] | None = None) -> list[float] | None:
    """One target per join of ``spans`` (see block_sync.boundary_targets), or None when there is no usable answer."""
    joins = len(spans) - 1
    if joins < 1 or len(english) < 3:
        return None
    key = hashlib.sha256(json.dumps([[[str(w["text"]), round(float(w["start"]), 2)] for w in english], list(spans)], ensure_ascii=False).encode("utf-8")).hexdigest()[:24]
    path = Path(str(job_root)) / "analysis" / FILE if job_root else None
    with _LOCK:
        kept = _read(path)
    if key in kept:
        return to_targets(kept[key], english, joins)
    prompt = PROMPT.format(english=numbered(english), sentences="\n".join(f"S{i + 1}: {' '.join(str(s).split())}" for i, s in enumerate(spans)), count=joins)
    try:
        starts = (ask or _ask)(prompt)
    except Exception as exc:          # noqa: BLE001 - the placement is an improvement, never a reason a unit cannot be spoken
        print(f"[onsets] no answer ({type(exc).__name__}: {str(exc)[:120]}): the aligned words place this unit")
        return None
    out = to_targets(starts, english, joins)
    if out is None:
        print(f"[onsets] an unusable answer ({str(starts)[:120]}): the aligned words place this unit")
        return None
    if path is not None:
        with _LOCK:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_name(f"{path.name}.{threading.get_ident()}.tmp")
                temporary.write_text(json.dumps({**_read(path), key: starts}), encoding="utf-8")
                temporary.replace(path)
            except OSError:
                pass
    return out


def _read(path: Path | None) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8")) if path else {}
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}
