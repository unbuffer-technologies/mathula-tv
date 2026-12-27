"""The pace decision: the listener's hearing of each speaker's pace, made by Gemini before the agent starts (job e323ddc4: +30% was set by ear for the Commissioner; this does the listening itself).

The one per-speaker adjustment (``omnivoice_tts`` ``speaker_pace``: the percent longer than the voice's own draw) is chosen the way the user chose it, by listening:

* the speaker's fastest 4 seconds of English are found (``pace_audition.fastest_region``) and the turn that holds them is put into isiZulu (one plain translation, a draft: the pace of the voice does not
  depend on the exact words);
* the sentence that covers the stretch is drawn once at each rung of ``RUNGS`` through the production path, with no pace ceiling;
* Gemini hears the English and the rungs in three blind calls, the rungs in a different order each time, and says for each whether it matches the English pace and whether it rushes or drags, and which is best;
* ``choose`` turns the three answers into one rung: the lowest that at least one call named best, among those most calls did not hear as rushed or sluggish; failing that, the lowest one most calls named acceptable.

The evidence is kept beside the job (``native_dub/pace_decision.json``: every answer, the clips' lengths) so the listener can check it by ear, and a percentage the person set for the job (the environment or the
voice settings) always wins.  Our own audio only goes to the model.  A listener's opinion that picks a setting, because the user asked for it; nothing else here is a gate.
"""
from __future__ import annotations

import base64
import io
import json
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

RUNGS = (15, 20, 25, 30, 35, 40, 45)          # percent longer than the voice's own draw, in steps of 5: below +15 rushed, +40 and up drags in the listening tests of 2026-12-16
CALLS = 3                          # the listener's calls for one speaker, each hearing the rungs in a new order
DRAWS = 1                          # draws of each rung: the lowest rung that is not rushed is all that is wanted, and a rung's first draw is enough to hear that (the user, 2026-12-17); with more than one, call k hears draw k
MAJORITY = 2                       # of CALLS: a rung that this many calls heard as rushed or sluggish is out

ASK = ("The first clip is an English speaker at a public inquiry; listen to HIS tempo and gravity. The other clips are isiZulu dubs of the SAME stretch in the cloned voice, labelled with letters. "
       "For EACH dub say whether its overall pace matches the English speaker's pace (it can be faster, matching or slower than him), whether it sounds rushed (words run together, no room to breathe) and whether it "
       "sounds sluggish (dragging, unnaturally slow, over-long pauses). A dub that is slower than the English only because Zulu words are longer is fine; sluggish means it drags. Reply with JSON only: "
       "{\"clips\": {\"<label>\": {\"vs_english\": \"faster|matches|slower\", \"sluggish\": true|false, \"rushed\": true|false}}, \"best\": \"<label that matches the English pace best without sounding "
       "rushed or sluggish>\", \"also_acceptable\": [\"<labels>\"]}")

TRANSLATE = ("Translate this English, spoken at a public inquiry, into natural, plain isiZulu for a news dub: keep names and figures as they are, write what a native speaker would say, no explanation. "
             "Reply with the isiZulu text only.\n\n")


def _letter(label: Any) -> str:
    """The letter of a clip as the listener wrote it: "C", "Dub C" and "dub c." all name clip C."""
    return re.sub(r"[^A-Za-z]", "", str(label).strip().split()[-1] if str(label).strip() else "").upper()


def tally(answers: Sequence[Mapping[str, Any]], labels: Sequence[Mapping[str, int]]) -> dict[int, Counter]:
    """{rung: Counter of 'best', 'ok', 'rushed', 'sluggish', 'matches'} from the answers of the calls; ``labels[i]`` maps the letter of call i to its rung.  An answer the call did not give for a rung counts nothing."""
    counts: dict[int, Counter] = defaultdict(Counter)
    for reply, lab in zip(answers, labels):
        if not isinstance(reply, Mapping):
            continue
        for letter, verdict in (reply.get("clips") or {}).items():
            rung = lab.get(_letter(letter))
            if rung is None or not isinstance(verdict, Mapping):
                continue
            counts[rung]["heard"] += 1
            if verdict.get("rushed") is True:
                counts[rung]["rushed"] += 1
            if verdict.get("sluggish") is True:
                counts[rung]["sluggish"] += 1
            if str(verdict.get("vs_english")) == "matches":
                counts[rung]["matches"] += 1
        if lab.get(_letter(reply.get("best"))) is not None:
            counts[lab[_letter(reply["best"])]]["best"] += 1
        for letter in reply.get("also_acceptable") or []:
            if lab.get(_letter(letter)) is not None:
                counts[lab[_letter(letter)]]["ok"] += 1
    return counts


def choose(counts: Mapping[int, Mapping[str, int]], rungs: Sequence[int] = RUNGS) -> dict[str, Any] | None:
    """The rung to use, or None when the listener gave nothing to go on.  Among the rungs fewer than MAJORITY calls heard as rushed or as sluggish: the LOWEST one that at least one call named best (the least slowing
    that the listener has called the best pace; the user's rule, 2026-12-17).  When no call named any of them best, the LOWEST rung the listener endorsed (named acceptable in MAJORITY of the calls): a rung nobody complained about is not a rung
    anybody approved (job e323ddc4: +15% had no vote of any kind and was chosen for being lowest).  With no endorsed rung either, the one with the most votes net of faults."""
    heard = {r: counts.get(r) or {} for r in rungs if (counts.get(r) or {}).get("heard")}
    if not heard:
        return None
    best = {r: int(c.get("best", 0)) for r, c in heard.items()}
    votes = {r: best[r] + int(c.get("ok", 0)) for r, c in heard.items()}
    faults = {r: int(c.get("rushed", 0)) + int(c.get("sluggish", 0)) for r, c in heard.items()}
    clean = [r for r, c in heard.items() if int(c.get("rushed", 0)) < MAJORITY and int(c.get("sluggish", 0)) < MAJORITY]
    named = [r for r in clean if best[r] > 0]
    endorsed = sorted(r for r in clean if votes[r] >= MAJORITY)
    if named:
        top, why = min(named), "the lowest rung that at least one call named best, among those not heard as rushed or sluggish by most calls"
    elif endorsed:
        top, why = endorsed[0], "no call named a clean rung best; the lowest rung most calls named acceptable"
    elif any(votes.values()):
        top, why = max(heard, key=lambda r: (votes[r] - faults[r], -r)), "no rung was endorsed by most calls; the one with the most best-or-acceptable votes net of faults"
    else:
        return None
    return {"percent": int(top), "why": why, "counts": {str(r): dict(heard[r]) for r in sorted(heard)}}


def wav_bytes(audio: Any, rate: int) -> bytes:
    import numpy as np
    import soundfile as sf

    buffer = io.BytesIO()
    sf.write(buffer, np.asarray(audio, dtype="float32"), int(rate), format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def blind_calls(english: bytes, clips: Sequence[Mapping[int, bytes]], ask: Callable[[list[dict[str, Any]]], Mapping[str, Any]], *, calls: int = CALLS) -> tuple[list[Mapping[str, Any]], list[dict[str, int]]]:
    """The listener's answers: ``calls`` times the English and every rung's clip, the rungs played in a new order each call; (answers, the letter-to-rung map of each).  ``clips[k]`` is the draw of every rung
    that call k hears (the last one again when there are fewer draws than calls)."""
    answers: list[Mapping[str, Any]] = []
    labels: list[dict[str, int]] = []
    for seed in range(1, calls + 1):
        mine = clips[min(seed - 1, len(clips) - 1)]
        rungs = sorted(mine)
        letters = list("ABCDEFGHIJ")[: len(rungs)]
        order = list(zip(letters, rungs))
        random.Random(seed).shuffle(order)
        parts: list[dict[str, Any]] = [{"text": "English speaker:"}, {"inline_data": {"mime_type": "audio/wav", "data": base64.b64encode(english).decode()}}]
        for letter, rung in order:
            parts += [{"text": f"Dub {letter}:"}, {"inline_data": {"mime_type": "audio/wav", "data": base64.b64encode(mine[rung]).decode()}}]
        parts.append({"text": ASK})
        answers.append(ask(parts))
        labels.append({letter: rung for letter, rung in order})
    return answers, labels


def make_asker(client: Any, *, retries: int = 3, max_tokens: int = 4096) -> Callable[[list[dict[str, Any]]], Mapping[str, Any]]:
    """One audio question to Gemini through the agent's own client (its URL and headers); the JSON of the answer, or {} when it gave none."""
    import requests

    url, headers = client.config.url(), client._headers()

    def ask(parts: list[dict[str, Any]]) -> Mapping[str, Any]:
        body = {"contents": [{"role": "user", "parts": parts}], "generationConfig": {"maxOutputTokens": max_tokens, "responseMimeType": "application/json"}}
        for attempt in range(retries):
            reply = requests.post(url, headers=headers, json=body, timeout=420)
            if reply.status_code in (429, 500, 502, 503, 504):
                ask.errors.append(f"HTTP {reply.status_code}")
                time.sleep(6 * (attempt + 1))
                continue
            try:
                texts = (reply.json().get("candidates") or [{}])[0].get("content", {}).get("parts") or []
                text = "".join(p.get("text", "") for p in texts if not p.get("thought"))
                return json.loads(re.sub(r"^```(?:json)?|```$", "", text.strip()).strip())
            except (ValueError, KeyError, AttributeError):
                ask.errors.append(f"HTTP {reply.status_code}: {reply.text[:240]}")
                time.sleep(3)
        return {}

    ask.errors = []          # what went wrong, for the evidence file
    return ask


def decide_speaker(*, english_audio: Any, english_rate: int, draw: Callable[[int, int], tuple[Any, int]], ask: Callable[[list[dict[str, Any]]], Mapping[str, Any]],
                   rungs: Sequence[int] = RUNGS, calls: int = CALLS, draws: int = DRAWS) -> dict[str, Any] | None:
    """One speaker: draw every rung ``draws`` times with ``draw(percent, take) -> (audio, rate)`` (take 0: the voice's own draw, then its retakes), let the listener hear one draw of every rung per call,
    choose.  The result carries the lengths (of each draw) and the counts for the listener to check."""
    clips: list[dict[int, bytes]] = [{} for _ in range(max(1, draws))]
    lengths: dict[str, list[float]] = {}
    for rung in rungs:
        for take in range(max(1, draws)):
            audio, rate = draw(rung, take)
            clips[take][rung] = wav_bytes(audio, rate)
            lengths.setdefault(str(rung), []).append(round(len(audio) / float(rate), 2))
    answers, labels = blind_calls(wav_bytes(english_audio, english_rate), clips, ask, calls=calls)
    chosen = choose(tally(answers, labels), rungs)
    if chosen is None:
        return {"percent": None, "why": "the listener's answers named no rung", "counts": {}, "lengths_s": lengths, "answers": [a if isinstance(a, (dict, list)) else str(a)[:300] for a in answers], "labels": labels}
    chosen["lengths_s"] = lengths
    chosen["answers"] = [dict(a) if isinstance(a, Mapping) else {} for a in answers]
    chosen["labels"] = labels
    return chosen


MAX_WINDOW_S = 30.0          # the most the listener hears: of a longer turn, the sentences around the fastest stretch (part_of)
PART_S = 16.0          # that part before it is grown to whole sentences
MIN_SPEECH_S = 8.0           # a speaker with less English than this has no pace worth hearing


def _segments(job_root: Path) -> list[dict[str, Any]]:
    data = json.loads((Path(job_root) / "native_dub" / "pass1_restored_transcript.json").read_text(encoding="utf-8"))
    return [s for s in data.get("segments") or [] if s.get("speaker_id") and str(s.get("restored_text") or "").strip()]


def part_of(segment: Mapping[str, Any], words: Sequence[Mapping[str, Any]], mid: float) -> dict[str, Any] | None:
    """The sentences of a long turn around the second ``mid``, as a segment of its own, at most MAX_WINDOW_S long; None when no word is there."""
    start, end = int(segment["start_ms"]) / 1000.0, int(segment["end_ms"]) / 1000.0
    inside = [w for w in words if start - 0.05 <= w["start"] and w["end"] <= end + 0.05]
    near = [i for i, w in enumerate(inside) if mid - PART_S / 2.0 <= w["start"] and w["end"] <= mid + PART_S / 2.0]
    if not near:
        return None
    first, last = near[0], near[-1]
    closes = lambda w: str(w["text"]).rstrip().endswith((".", "?", "!"))          # noqa: E731
    while first > 0 and not closes(inside[first - 1]) and inside[last]["end"] - inside[first - 1]["start"] <= MAX_WINDOW_S:
        first -= 1
    while last < len(inside) - 1 and not closes(inside[last]) and inside[last + 1]["end"] - inside[first]["start"] <= MAX_WINDOW_S:
        last += 1
    return {**segment, "start_ms": int(inside[first]["start"] * 1000), "end_ms": int(inside[last]["end"] * 1000), "restored_text": " ".join(str(w["text"]) for w in inside[first:last + 1])}


def spot_for(job_root: Path | str, speaker: str, segments: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """The speaker's fastest 4 s of English and the segment that holds it ({region, segment}; of a turn longer than MAX_WINDOW_S, the part around the stretch), or None: too little speech."""
    from . import pace_audition as pa
    from . import speaker_pacing as sp

    mine = [s for s in segments if str(s.get("speaker_id")) == speaker]
    turns = [(int(s["start_ms"]) / 1000.0, int(s["end_ms"]) / 1000.0) for s in mine]
    if sum(b - a for a, b in turns) < MIN_SPEECH_S:
        return None
    words = [w for w in sp.source_words(job_root) if any(a - 0.05 <= w["start"] and w["end"] <= b + 0.05 for a, b in turns)]
    region = pa.fastest_region(words, turns)
    if region is None:
        return None
    mid = (region["start"] + region["end"]) / 2.0
    holding = [s for s in mine if int(s["start_ms"]) / 1000.0 <= mid <= int(s["end_ms"]) / 1000.0]
    if not holding:
        return None
    segment = holding[0]
    if (int(segment["end_ms"]) - int(segment["start_ms"])) / 1000.0 > MAX_WINDOW_S:
        segment = part_of(segment, words, mid)
        if segment is None:
            return None
    return {"region": region, "segment": segment}


def decide_for_job(settings: Any, job_id: str, client: Any, backend: Any, *, ask: Callable[[list[dict[str, Any]]], Mapping[str, Any]] | None = None, log: Callable[[str], None] = print) -> dict[str, float]:
    """{speaker: percent} for every speaker of the job the listener could hear, and ``native_dub/pace_decision.json`` with the evidence.  Nothing is raised for a speaker that cannot be heard: it keeps the voice's
    own pace, and the reason is in the file."""
    import soundfile as sf

    job_root = Path(settings.work_dir) / "jobs" / job_id
    segments = _segments(job_root)
    ask = ask or make_asker(client)
    corpus = Path(settings.work_dir) / "experience" / "corpus" / job_id[:8]
    try:
        assignments = json.loads((corpus / "voice_resolution.json").read_text(encoding="utf-8")).get("assignments") or {}
    except (OSError, ValueError):
        assignments = {}
    source = next(iter(sorted((job_root / "input").glob("source_audio.wav"))), None) or next(iter(sorted(job_root.glob("**/source_audio.wav"))), None)
    if source is None:
        log("[pace] no source audio: the voice's own pace stays")
        return {}
    heard_audio, heard_rate = sf.read(str(source), dtype="float32")
    heard_audio = heard_audio.mean(axis=1) if heard_audio.ndim > 1 else heard_audio
    result: dict[str, float] = {}
    report: dict[str, Any] = {"rungs": list(RUNGS), "calls": CALLS, "speakers": {}}
    for speaker in sorted({str(s["speaker_id"]) for s in segments}):
        entry: dict[str, Any] = {}
        report["speakers"][speaker] = entry
        try:
            spot = spot_for(job_root, speaker, segments)
            if spot is None:
                entry["skipped"] = "too little English"
                continue
            segment = spot["segment"]
            start_ms, end_ms = int(segment["start_ms"]), int(segment["end_ms"])
            reply = client.complete([{"role": "user", "content": TRANSLATE + str(segment["restored_text"]).strip()}], max_output_tokens=1500)
            zulu = str(reply["choices"][0]["message"].get("content") or "").strip()
            if not zulu:
                entry["skipped"] = "no isiZulu draft"
                continue
            group = {"group_id": "pace", "speaker_id": speaker, "start_ms": start_ms, "source_end_ms": end_ms, "source_span_ms": end_ms - start_ms,
                     "parts": [{"type": "text", "segment_id": "s", "text": zulu}]}
            voice = {"selected_voice": (assignments.get(speaker) or {}).get("selected_voice") or backend.default_voice}
            spans, gaps = backend.plan(group, voice, corpus)
            spans, gaps = list(spans), list(gaps)

            def draw(percent: int, take: int, group: dict[str, Any] = group, spans: list[str] = spans, gaps: list[int] = gaps, speaker: str = speaker) -> tuple[Any, int]:
                backend.speaker_pace = {speaker: float(percent)}
                audio, rate, _answer, _report, _r = backend.speak(group, spans, gaps, corpus, retakes={i: take for i in range(len(spans))}, takes_out=[], all_takes=True, raw_out=[])
                return audio, int(rate)

            english = heard_audio[int(start_ms / 1000.0 * heard_rate): int(end_ms / 1000.0 * heard_rate)]
            chosen = decide_speaker(english_audio=english, english_rate=int(heard_rate), draw=draw, ask=ask)
            entry.update({"region": spot["region"], "segment": segment.get("segment_id"), "zulu_draft": zulu})
            entry.update(chosen or {})
            if chosen is None or chosen.get("percent") is None:
                entry["skipped"] = "the listener gave no answer: " + "; ".join(getattr(ask, "errors", [])[-2:])
                continue
            result[speaker] = float(chosen["percent"])
            log(f"[pace] {speaker}: +{chosen['percent']}% ({chosen['why']}; counts {chosen['counts']})")
        except Exception as exc:        # noqa: BLE001 - a pace the listener could not hear leaves the voice's own pace; the run goes on
            entry["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
            log(f"[pace] {speaker}: not decided ({entry['error']})")
        finally:
            backend.speaker_pace = {}
    try:
        (job_root / "native_dub" / "pace_decision.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass
    return result


def load_decision(job_root: Path | str) -> dict[str, float]:
    """The percentages a finished decision of this job chose ({} when there is none): the same job run again hears the same answer instead of drawing the rungs again."""
    try:
        report = json.loads((Path(job_root) / "native_dub" / "pace_decision.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {str(k): float(v["percent"]) for k, v in (report.get("speakers") or {}).items() if isinstance(v, dict) and v.get("percent") is not None}
