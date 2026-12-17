"""Gemini listens to the candidate reference clips of each speaker and says which to clone from (the voice copies the reference's pace, pauses and edges: a slow, hesitant or tail-leaking clip makes the whole
speaker's dub slow, gappy or haunted by its last word; see the notes on reference fluency and the "ready" tail leak).

For each speaker the best ``CANDIDATES`` clips by the bank's own ranking (``ReferenceBank._rank_key``) are put to the listener in ``CALLS`` blind calls, the clips in a different order each time, with their
transcripts.  For every clip the listener says how the pace is, whether the clip ends cleanly on a finished sentence (no word left hanging that a voice could echo into its pauses), whether its start is clipped, whether
another voice or music or noise is in it, and the tone; it names the clip it would clone from and the ones to avoid.  ``choose`` rules a clip out when most calls found a blocking fault in it and takes the one named
best most often among the rest (a tie goes to the bank's own order).

The choice is written as the speaker's reference pin only where the listener (a person) has set none (``reference_overrides.json``, the file the console writes), and the evidence is kept in
``native_dub/reference_listen.json`` next to the bank's own first choice, so the ear can compare the two.  Our own audio only is sent.
"""
from __future__ import annotations

import base64
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

CANDIDATES = 6
CALLS = 3
MAJORITY = 2
BLOCKING = ("hesitant", "uneven", "rushed")          # pace words that rule a clip out when most calls say them

ASK = ("You are a speech expert. Below are {n} short clips of ONE speaker (a person at a public inquiry or in the news), lettered, each with its transcript. A voice-cloning model will copy this speaker's voice, "
       "PACE, pauses and the way each clip begins and ends from ONE chosen clip, and then speak a different language in that voice for a whole video. Listen to each clip. For EACH say: pace (steady | uneven | rushed | "
       "hesitant | slow), ends_clean (true if it ends on a finished sentence with the voice settling; false if it stops mid-thought, trails off, or ends on a word that could echo into later pauses), clipped_start (true if "
       "the first word is cut), other_voice (true if another person, music or clear background noise is audible), tone (natural | flat | strained | emotional). Then name the ONE clip you would clone from, and any to avoid. "
       "Reply with JSON only: {{\"clips\": {{\"<letter>\": {{\"pace\": \"...\", \"ends_clean\": true|false, \"clipped_start\": true|false, \"other_voice\": true|false, \"tone\": \"...\"}}}}, \"best\": \"<letter>\", "
       "\"avoid\": [\"<letters>\"]}}")


def _letter(label: Any) -> str:
    text = str(label).strip()
    return re.sub(r"[^A-Za-z]", "", text.split()[-1] if text else "").upper()


def tally(answers: Sequence[Mapping[str, Any]], labels: Sequence[Mapping[str, int]]) -> dict[int, Counter]:
    """{clip index: Counter of 'heard', 'best', 'avoid' and each fault} from the calls; ``labels[i]`` maps the letter of call i to its clip index."""
    counts: dict[int, Counter] = defaultdict(Counter)
    for reply, lab in zip(answers, labels):
        if not isinstance(reply, Mapping):
            continue
        for letter, verdict in (reply.get("clips") or {}).items():
            index = lab.get(_letter(letter))
            if index is None or not isinstance(verdict, Mapping):
                continue
            counts[index]["heard"] += 1
            if str(verdict.get("pace")).lower() in BLOCKING:
                counts[index]["pace"] += 1
            if verdict.get("ends_clean") is False:
                counts[index]["ends"] += 1
            if verdict.get("clipped_start") is True:
                counts[index]["clipped"] += 1
            if verdict.get("other_voice") is True:
                counts[index]["other_voice"] += 1
        if lab.get(_letter(reply.get("best"))) is not None:
            counts[lab[_letter(reply["best"])]]["best"] += 1
        for letter in reply.get("avoid") or []:
            if lab.get(_letter(letter)) is not None:
                counts[lab[_letter(letter)]]["avoid"] += 1
    return counts


def choose(counts: Mapping[int, Mapping[str, int]], count: int) -> dict[str, Any] | None:
    """The index (into the bank's own order, 0 first) of the clip to clone from, or None when the listener gave nothing to go on or every clip had a blocking fault (then the bank's order stands).  A clip is ruled
    out when MAJORITY calls found one fault in it (pace, a hanging end, a clipped start, another voice) or named it to avoid; of the rest the one named best most often, the earlier in the bank's order on a tie."""
    heard = {i: counts.get(i) or {} for i in range(count) if (counts.get(i) or {}).get("heard")}
    if not heard:
        return None
    out = {i for i, c in heard.items() if any(int(c.get(k, 0)) >= MAJORITY for k in ("pace", "ends", "clipped", "other_voice", "avoid"))}
    rest = [i for i in heard if i not in out]
    if not rest:
        return None
    top = max(rest, key=lambda i: (int(heard[i].get("best", 0)), -i))
    if int(heard[top].get("best", 0)) == 0 and 0 in rest:
        top = 0                  # nobody was named best: the bank's own first clip stands when it has no fault
    return {"index": int(top), "ruled_out": sorted(out), "counts": {str(i): dict(c) for i, c in sorted(heard.items())}}


def blind_calls(clips: Sequence[tuple[bytes, str]], ask: Callable[[list[dict[str, Any]]], Mapping[str, Any]], *, calls: int = CALLS) -> tuple[list[Mapping[str, Any]], list[dict[str, int]]]:
    """``calls`` times every clip with its transcript, in a new order each call; (answers, the letter-to-index map of each).  A letter belongs to a clip in every call, only the order changes."""
    letters = list("ABCDEFGHIJ")[: len(clips)]
    answers: list[Mapping[str, Any]] = []
    labels: list[dict[str, int]] = []
    for seed in range(1, calls + 1):
        order = list(zip(letters, range(len(clips))))
        random.Random(seed).shuffle(order)
        parts: list[dict[str, Any]] = [{"text": ASK.format(n=len(clips))}]
        for letter, index in order:
            wav, text = clips[index]
            parts += [{"text": f"Clip {letter} (transcript: \"{text}\"):"}, {"inline_data": {"mime_type": "audio/wav", "data": base64.b64encode(wav).decode()}}]
        answers.append(ask(parts))
        labels.append({letter: index for letter, index in order})
    return answers, labels


def pin_unless_set(work_dir: Path | str, corpus_id: str, speaker: str, start_s: float) -> bool:
    """Write ``start_s`` as the speaker's reference pin in ``reference_overrides.json`` unless a pin is already there (a person's choice stands); True when written."""
    path = Path(work_dir) / "reference_overrides.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    mine = data.setdefault(corpus_id, {})
    if speaker in mine:
        return False
    mine[speaker] = round(float(start_s), 2)
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return True


def decide_for_job(settings: Any, job_id: str, client: Any, backend: Any, *, apply: bool = True, ask: Callable[[list[dict[str, Any]]], Mapping[str, Any]] | None = None, log: Callable[[str], None] = print) -> dict[str, float]:
    """{speaker: start second of the clip chosen} for each speaker the listener could judge, and ``native_dub/reference_listen.json``.  Pins the choice (see ``pin_unless_set``) when ``apply``."""
    from .pace_decision import make_asker

    job_root = Path(settings.work_dir) / "jobs" / job_id
    corpus = Path(settings.work_dir) / "experience" / "corpus" / job_id[:8]
    bank = backend.bank_for(corpus)
    ask = ask or make_asker(client)
    speakers = sorted({str(c["speaker"]) for c in bank._candidates})
    chosen: dict[str, float] = {}
    report: dict[str, Any] = {"candidates": CANDIDATES, "calls": CALLS, "speakers": {}}
    for speaker in speakers:
        entry: dict[str, Any] = {}
        report["speakers"][speaker] = entry
        try:
            mine = sorted((c for c in bank._candidates if c["speaker"] == speaker), key=lambda c: bank._rank_key(speaker, c))[:CANDIDATES]
            if len(mine) < 2:
                entry["skipped"] = "fewer than two candidate clips"
                continue
            clips = [(bank._clip(float(c["start"]), float(c["end"])), str(c.get("text") or "")) for c in mine]
            answers, labels = blind_calls(clips, ask)
            result = choose(tally(answers, labels), len(mine))
            entry["candidates"] = [{"start": round(float(c["start"]), 2), "end": round(float(c["end"]), 2), "text": c.get("text")} for c in mine]
            entry["answers"] = [dict(a) if isinstance(a, Mapping) else {} for a in answers]
            entry["labels"] = labels
            if result is None:
                entry["skipped"] = "the listener named no clip without a fault; the bank's own order stands: " + "; ".join(getattr(ask, "errors", [])[-2:])
                continue
            entry.update(result)
            start = float(mine[result["index"]]["start"])
            entry["chosen_start"] = round(start, 2)
            entry["bank_first_start"] = round(float(mine[0]["start"]), 2)
            chosen[speaker] = start
            entry["pinned"] = bool(apply and pin_unless_set(Path(settings.work_dir), job_id[:8], speaker, start)) if result["index"] != 0 else False
            log(f"[reference] {speaker}: clip {result['index'] + 1} of {len(mine)} at {start:.1f} s (the bank's first is at {mine[0]['start']:.1f} s; ruled out {result['ruled_out']}; pinned {entry['pinned']})")
        except Exception as exc:        # noqa: BLE001 - the bank's own choice stands
            entry["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
            log(f"[reference] {speaker}: not decided ({entry['error']})")
    try:
        (job_root / "native_dub" / "reference_listen.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass
    return chosen
