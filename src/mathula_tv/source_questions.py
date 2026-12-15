"""Keep a question a question: the English transcript writes a full stop where the speaker asked something.

Speech recognition punctuates by the words, not by the voice.  In job e323ddc4 a commissioner put to a witness "Should I exercise better care to satisfy myself that they are not being rogue ..." and "that
that does not worry you that here is the same unit ..." in the order of a statement, and asked both with a question's voice; the transcript ended both with a full stop, so the agent translated a
statement ("lokho akukwenzi ukhathazeke ...") and the Zulu lost that the commissioner was questioning.  The Zulu of a question needs a question word or particle (yini, na, kanti, kungabe, ukuthi ...) and a
question mark, which the voice reads as a question: the agent can only write them for a sentence it knows to be a question.

For every sentence of the transcript that ends in a full stop (or in nothing), the audio of its segment is heard once by Gemini (our own source audio, one call per segment, MAX_CALLS at most) with the
sentences numbered, and the question is: which of these does the speaker ASK (a question put to someone, a leading or rhetorical question too, whatever order the words are in)?  A sentence heard as a
question gets its full stop written as a question mark: a correction in the form ``source_suspects`` uses, merged into ``native_dub/source_corrections.json`` so it reaches the frozen transcript the agent,
the meaning check and the renderer read.  Display of what was heard is kept in the file ("questions_heard").  Nothing else about the text changes; a call that fails leaves the transcript as it is.
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import time
import wave
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

FILE = "source_corrections.json"
MAX_CALLS = 40
MAX_SEGMENT_SECONDS = 90.0
MIN_WORDS = 3
PAD_SECONDS = 0.25
_SENTENCES = re.compile(r"(?<=[.!?])\s+")

PROMPT = """You listen to ONE speaker in a recording (a hearing, an interview) and decide which of his sentences are QUESTIONS.
The transcript below was punctuated by software from the words alone, so a question put in the order of a statement ("you accept that as fair?", "that does not worry you?", "should I have taken more care?") may carry a full stop.
Judge by what you HEAR (a question's rising or questioning voice, the way he waits for an answer) and by what the sentence does: he is asking the person he speaks to something, or putting something to them for an answer. A leading or rhetorical question put to someone counts. A statement, an instruction, a thank-you and a sentence he answers himself do not.
Do not mark a sentence you are not sure about. Do not change the words.

Sentences of this recording:
{numbered}

Reply with JSON only: {{"questions": [numbers of the sentences he asks as a question], "unsure": [numbers you could not decide]}}"""


def sentences_of(text: str) -> list[str]:
    return [s for s in _SENTENCES.split(str(text or "").strip()) if s]


def candidates(segment: Mapping[str, Any]) -> list[tuple[int, str]]:
    """(number, sentence) of the sentences of a segment that end in a full stop or in nothing and have enough words to be a question."""
    out = []
    for n, sentence in enumerate(sentences_of(str(segment.get("restored_text") or segment.get("source_text") or "")), 1):
        if sentence.rstrip().endswith(("?", "!")):
            continue
        if len(re.findall(r"[A-Za-z']+", sentence)) >= MIN_WORDS:
            out.append((n, sentence))
    return out


def correction_for(segment_id: str, segment_text: str, sentence: str) -> dict[str, Any] | None:
    """The correction that writes this sentence's ending as a question mark: the last words of the sentence (as many as make them unique in the segment) with the full stop replaced.  None when the sentence has no full stop to replace."""
    body = sentence.rstrip()
    if body.endswith(("?", "!")):
        return None
    tail_words = body.split()
    for size in range(min(3, len(tail_words)), len(tail_words) + 1):
        tail = " ".join(tail_words[-size:])
        if len(re.findall(r"(?<![A-Za-z'])" + re.escape(tail) + r"(?![A-Za-z'])", segment_text)) == 1:
            replacement = tail[:-1] + "?" if tail.endswith(".") else tail + "?"
            return {"segment_id": segment_id, "token": tail, "replacement": replacement,
                    "reason": "the speaker asked this as a question (heard in the audio); the transcript ended it with a full stop", "kind": "question", "sentence": sentence}
    return None


def segment_wav(audio_path: Path, start_ms: int, end_ms: int) -> bytes | None:
    """The 16-bit wav of a segment (a little before and after), or None when the audio is not a 16-bit wav or the window is empty."""
    try:
        with wave.open(str(audio_path), "rb") as source:
            rate, channels, width = source.getframerate(), source.getnchannels(), source.getsampwidth()
            if width != 2:
                return None
            begin = max(0, int((start_ms / 1000.0 - PAD_SECONDS) * rate))
            source.setpos(min(begin, source.getnframes()))
            raw = source.readframes(max(0, int((end_ms / 1000.0 + PAD_SECONDS) * rate) - begin))
    except (OSError, wave.Error):
        return None
    if not raw:
        return None
    out = io.BytesIO()
    with wave.open(out, "wb") as target:
        target.setnchannels(channels)
        target.setsampwidth(2)
        target.setframerate(rate)
        target.writeframes(raw)
    return out.getvalue()


def _client():
    from .gemini_client import GeminiClient, gemini_config_from_environment

    client = GeminiClient(gemini_config_from_environment(os.environ))
    return client, client.config.url()


def hear(client: Any, url: str, wav: bytes, numbered: str, *, post: Callable[..., Any] | None = None) -> dict[str, Any] | None:
    """One call: the numbers of the sentences heard as questions.  Two attempts; None when the answer is not usable."""
    import requests

    post = post or requests.post
    body = {"contents": [{"role": "user", "parts": [{"inline_data": {"mime_type": "audio/wav", "data": base64.b64encode(wav).decode("ascii")}},
                                                    {"text": PROMPT.format(numbered=numbered)}]}],
            "generationConfig": {"maxOutputTokens": 2048, "responseMimeType": "application/json"}}
    for attempt in range(2):
        try:
            response = post(url, headers=client._headers(), json=body, timeout=180)
            if getattr(response, "status_code", 200) in (429, 500, 502, 503, 504):
                time.sleep(4 * (attempt + 1))
                continue
            payload = response.json()
            parts = (payload.get("candidates") or [{}])[0].get("content", {}).get("parts") or []
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            return json.loads(re.sub(r"^```(?:json)?|```$", "", text.strip()).strip())
        except Exception:                                                          # noqa: BLE001 - a call that fails leaves the transcript as it is
            time.sleep(2)
    return None


def run(job_root: Path, *, progress: Callable[[str], None] = print, listen: Callable[[bytes, str], Mapping[str, Any] | None] | None = None) -> Path | None:
    """Hear each segment's sentences once, write the questions into ``native_dub/source_corrections.json`` (merged with what is there).  Never raises."""
    job_root = Path(job_root)
    native = job_root / "native_dub"
    try:
        pass1 = json.loads((native / "pass1_restored_transcript.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    audio_path = next((p for p in (job_root / "audio" / "analysis_mono.wav", job_root / "input" / "source_audio.wav") if p.is_file()), None)
    if audio_path is None:
        progress("[questions] no source audio; transcript left as it is")
        return None
    if listen is None:
        try:
            client, url = _client()
        except Exception as exc:                                                    # noqa: BLE001
            progress(f"[questions] skipped ({type(exc).__name__}): no listener configured")
            return None
        listen = lambda wav, numbered: hear(client, url, wav, numbered)           # noqa: E731
    path = native / FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except ValueError:
        data = {}
    data.setdefault("schema", "mathula-source-corrections-v1")
    kept = [c for c in data.get("corrections") or [] if c.get("kind") != "question"]
    heard: list[dict[str, Any]] = []
    found: list[dict[str, Any]] = []
    calls = 0
    for segment in pass1.get("segments") or []:
        start_ms, end_ms = int(segment.get("start_ms") or 0), int(segment.get("end_ms") or 0)
        todo = candidates(segment)
        if not todo or not 0 < end_ms - start_ms <= MAX_SEGMENT_SECONDS * 1000 or calls >= MAX_CALLS:
            continue
        wav = segment_wav(audio_path, start_ms, end_ms)
        if wav is None:
            continue
        calls += 1
        every = sentences_of(str(segment.get("restored_text") or segment.get("source_text") or ""))
        answer = listen(wav, "\n".join(f"{n}. {s}" for n, s in enumerate(every, 1)))
        if not isinstance(answer, Mapping):
            continue
        asked = {int(n) for n in answer.get("questions") or [] if str(n).isdigit() and 1 <= int(n) <= len(every)}
        for n, sentence in todo:
            heard.append({"segment_id": segment.get("segment_id"), "sentence": sentence, "question": n in asked})
            if n in asked:
                correction = correction_for(str(segment.get("segment_id")), str(segment.get("restored_text") or segment.get("source_text") or ""), sentence)
                if correction:
                    found.append(correction)
                    progress(f"[questions] {segment.get('segment_id')}: asked as a question -> {sentence[:90]!r}")
    data["corrections"] = kept + found
    data["questions_heard"] = heard
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    progress(f"[questions] {calls} segment(s) heard; {len(found)} sentence(s) heard as questions")
    return path
