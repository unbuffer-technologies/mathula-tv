"""Gemini listens to the SOURCE speech and says where its complete spoken thoughts are, instead of our rules (a pause over 0.5 s, a full stop in the transcript) guessing at it.

The recogniser's punctuation and word gaps are proxies: a 0.59 s breath inside one thought split a clip in two (job ab323ddc: "Should I exercise better care to satisfy myself that | they are not being rogue"),
while Gemini punctuates every question mark as a sentence.  A person listening knows which stretch is one utterance, one speaker, fluent or stumbling.  So: the source is cut into overlapping windows, each is sent with its
timed words numbered, and the listener answers with word-index ranges (first word, last word) for every utterance, with its own judgment of the delivery.  Ranges, not timestamps: the cuts land on the transcript's
word times exactly, and the listener cannot invent a time.

The result is ``analysis/speech_segments.json`` in the corpus; ``ReferenceBank.set_segments`` makes its fluent, complete utterances the speaker's reference candidates.  Our own source audio only is sent.
"""
from __future__ import annotations

import base64
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

WINDOW_S = 110.0                  # what the listener hears at once
STRIDE_S = 90.0                   # windows start this far apart; an utterance belongs to the window it STARTS in (the 20 s overlap lets it finish)
MAX_UTTERANCE_S = 9.0             # a thought longer than this is cut at its most natural phrase end (the reference clip may not be longer: CLIP_MAX_S)
PROBLEMS = ("stumble", "repetition", "trails_off", "false_start", "other_voice", "noise", "music", "laughter", "shouting", "whisper", "cut_off")          # what the listener may report in an utterance

ASK = ("You are a speech expert who can LISTEN. The audio is {seconds:.0f} seconds of a public hearing or news recording; its words, with times of each line, are numbered below. Listen as a person would and divide "
       "the speech into UTTERANCES: each is one speaker's complete spoken thought, as they delivered it, from the first word to the last, with the breaths and short pauses INSIDE a thought kept in it (a pause "
       "before 'that', a breath between clauses is not a break; a change of speaker, a long silence, another person cutting in, a thought that ends and a new one that begins is). Utterances never overlap and never "
       "include a word that another speaker said over them. An utterance is at most {longest:.0f} seconds: a longer thought is cut where a speaker would naturally pause for breath, at the end of a phrase, "
       "never in the middle of one. Skip stretches that are not usable as speech (a single word, an interjection like 'yes', a stumble that restarts, laughter, someone talking over someone).\n"
       "For EACH utterance say: first and last = the word numbers (inclusive); speaker (as labelled); fluent = true if delivered smoothly without stumbling, restarts or filler; complete = true if it ends on "
       "a finished thought with the voice settling, false if it stops mid-thought or trails off; problems = any of {problems} that you hear in it (empty list if none); delivery = one word for the way it is "
       "said (calm | animated | formal | rushed | slow | emotional | flat); pace = steady | uneven | rushed | slow | hesitant; good_reference = a number 1-5: how good it would be as the ONE clip a voice-cloning "
       "model copies this speaker's voice, pace and phrasing from (5 = clean, fluent, natural, complete, neutral; 1 = poor); why = at most 12 words.\n"
       "Reply with JSON only: {{\"utterances\": [{{\"first\": 0, \"last\": 0, \"speaker\": \"...\", \"fluent\": true, \"complete\": true, \"problems\": [], \"delivery\": \"...\", \"pace\": \"...\", "
       "\"good_reference\": 1, \"why\": \"...\"}}]}}\n\nWords:\n{words}")


def plan_windows(words: Sequence[Mapping[str, Any]], duration_s: float, *, window_s: float = WINDOW_S, stride_s: float = STRIDE_S) -> list[tuple[float, float, int, int]]:
    """(start s, end s, first word index, last word index) of each window; the last window ends where the audio does, and a window with no words is left out."""
    plans: list[tuple[float, float, int, int]] = []
    t0 = 0.0
    while t0 < duration_s - 0.5:
        t1 = min(duration_s, t0 + window_s)
        inside = [i for i, w in enumerate(words) if float(w["start"]) >= t0 - 1e-6 and float(w["end"]) <= t1 + 1e-6]
        if inside:
            plans.append((t0, t1, inside[0], inside[-1]))
        if t1 >= duration_s:
            break
        t0 += stride_s
    return plans


def listing(words: Sequence[Mapping[str, Any]], lo: int, hi: int, label: Callable[[Mapping[str, Any]], str]) -> str:
    """The numbered words, one line per run of one speaker: ``[12.4 s] SPEAKER_00 | 12:But 13:that ...`` (the time is the line's start in the whole recording; the audio sent is the window only, so it starts at the first line's time)."""
    lines: list[str] = []
    current: list[str] = []
    speaker = None
    at = 0.0
    for i in range(lo, hi + 1):
        w = words[i]
        who = label(w)
        if who != speaker or (current and float(w["start"]) - float(words[i - 1]["end"]) > 1.5):
            if current:
                lines.append(f"[{at:.1f} s] {speaker} | " + " ".join(current))
            current, speaker, at = [], who, float(w["start"])
        current.append(f"{i}:{str(w['text']).strip()}")
    if current:
        lines.append(f"[{at:.1f} s] {speaker} | " + " ".join(current))
    return "\n".join(lines)


def parse(reply: Mapping[str, Any], lo: int, hi: int, words: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The utterances of one answer that make sense: integer word numbers inside the window, first <= last, no overlap with an earlier one; each with its times from the transcript."""
    found: list[dict[str, Any]] = []
    previous_last = lo - 1
    items = [u for u in (reply.get("utterances") or []) if isinstance(u, Mapping)] if isinstance(reply, Mapping) else []
    for u in sorted(items, key=lambda u: int(u["first"]) if str(u.get("first", "")).lstrip("-").isdigit() else 10 ** 9):
        try:
            first, last = int(u["first"]), int(u["last"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (lo <= first <= last <= hi) or first <= previous_last:
            continue
        previous_last = last
        problems = [str(p).strip().lower() for p in (u.get("problems") or []) if str(p).strip()]
        try:
            quality = max(1, min(5, int(round(float(u.get("good_reference"))))))
        except (TypeError, ValueError):
            quality = 0
        found.append({"first": first, "last": last, "start": round(float(words[first]["start"]), 3), "end": round(float(words[last]["end"]), 3), "speaker": str(u.get("speaker") or ""),
                      "fluent": bool(u.get("fluent")), "complete": bool(u.get("complete")), "problems": problems, "delivery": str(u.get("delivery") or ""), "pace": str(u.get("pace") or ""),
                      "good_reference": quality, "why": str(u.get("why") or "")[:120]})
    return found


def window_audio(source: Path, start_s: float, end_s: float) -> bytes:
    """The window as 16 kHz mono WAV (what the listener is sent)."""
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "window.wav"
        done = subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{start_s:.3f}", "-t", f"{end_s - start_s:.3f}", "-i", str(source), "-ac", "1", "-ar", "16000", str(out)], capture_output=True, text=True)
        if done.returncode or not out.is_file():
            raise RuntimeError(f"ffmpeg could not cut the window: {done.stderr[-200:]}")
        return out.read_bytes()


def segment(words: Sequence[Mapping[str, Any]], source: Path, duration_s: float, ask: Callable[[list[dict[str, Any]]], Mapping[str, Any]], label: Callable[[Mapping[str, Any]], str],
            *, log: Callable[[str], None] = print) -> dict[str, Any]:
    """The utterances of the whole source: {"windows": n, "utterances": [...]} with each utterance kept from the window it starts in; a window the listener did not answer is reported, not guessed."""
    plans = plan_windows(words, duration_s)
    kept: list[dict[str, Any]] = []
    unanswered: list[int] = []
    for k, (t0, t1, lo, hi) in enumerate(plans):
        wav = window_audio(source, t0, t1)
        parts = [{"text": ASK.format(seconds=t1 - t0, longest=MAX_UTTERANCE_S, problems=", ".join(PROBLEMS), words=listing(words, lo, hi, label))},
                 {"inline_data": {"mime_type": "audio/wav", "data": base64.b64encode(wav).decode()}}]
        got = parse(ask(parts), lo, hi, words)
        if not got:
            unanswered.append(k)
            log(f"[segments] window {k} ({t0:.0f}-{t1:.0f} s): no utterances in the answer")
            continue
        last_window = k == len(plans) - 1
        for u in got:
            if u["start"] >= t0 - 1e-6 and (last_window or u["start"] < t0 + STRIDE_S):          # the window an utterance STARTS in owns it
                kept.append(u)
        log(f"[segments] window {k} ({t0:.0f}-{t1:.0f} s): {len(got)} utterances")
    kept.sort(key=lambda u: (u["first"], u["last"]))
    deduped: list[dict[str, Any]] = []
    for u in kept:
        if deduped and u["first"] <= deduped[-1]["last"]:
            continue                                   # the same utterance from two windows, or an overlap: the earlier stands
        deduped.append(u)
    return {"windows": len(plans), "unanswered_windows": unanswered, "utterances": deduped}


def usable(u: Mapping[str, Any], *, min_quality: int = 3) -> bool:
    """An utterance that can be a reference: fluent, complete, no problem the listener heard, and not rated poor."""
    return bool(u.get("fluent")) and bool(u.get("complete")) and not u.get("problems") and int(u.get("good_reference") or 0) >= min_quality


def save(path: Path | str, data: Mapping[str, Any]) -> None:
    Path(path).write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")


def load(path: Path | str) -> dict[str, Any] | None:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and isinstance(data.get("utterances"), list) else None
