"""The words of an English recording and where each begins, from Google's gemini-transcribe-1 (Gemini API, Interactions endpoint), in place of Whisper's words.

Whisper's word times come from a model that has never heard silence: it starts a word at the end of the one before and gives a word after a pause the pause as its own length ("But" 14.54 s with the speaker silent from
14.7 to 15.4 s: the word is at 15.52 s; "Now" 32.92 s, said at 31.6 s; job e323ddc4).  gemini-transcribe-1 puts the starts where the sound is: on 13 words it agreed with the MMS forced aligner to within 0.05 s on 12.

* speakers: for a recording of at most DIARIZE_MAX_S (15 minutes, where the model's own speaker labels stop) the same request asks for them (``diarize=True``: spk:0, spk:1 ...) and ``turns_from_words`` makes the
  speaker turns ``stt_merge`` joins the words to, so the Cloud Run service (Whisper + pyannote) is not needed; a longer recording, or a failed or unlabelled answer, goes to the service and keeps pyannote's turns;
* the model's word ends run into the next word's start (a stretch of silence belongs to the word before it), so ``settle_ends`` ends each word where the AUDIO falls silent (mouth_map's silences), never later than
  the next word begins;
* the thinking sounds the model writes down (um, uh, hmm) are dropped, as Whisper never wrote them;
* ``phrases`` (the names and terms the pipeline expects) go as the model's custom vocabulary, the place Whisper's initial prompt held them;
* the key is GEMINI_TRANSCRIBE_API_KEY (a Gemini API key of a project with the Generative Language API enabled; the Vertex login the rest of the pipeline uses does not reach this model).  Without it, or when the call fails,
  the caller keeps Whisper's words.
"""
from __future__ import annotations

import base64
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import requests

ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/interactions"
MODEL = "gemini-transcribe-1"
MAX_UPLOAD_BYTES = 24_000_000          # the audio goes inline (base64) in the request; 16 kHz mono Opus at 24 kbit/s is 10.8 MB an hour
MAX_VOCABULARY = 1000
DIARIZE_MAX_S = 900.0                  # the model's speaker labels stop at 15 minutes of audio
MIN_WORD_S = 0.04
SKIP_START_S = 0.08                  # a silence that begins this soon after a word begins is the gap before the word, not the end of it
TRANSIENT = {408, 409, 425, 429, 500, 502, 503, 504}
FILLERS = frozenset({"um", "umm", "uh", "uhh", "er", "erm", "ah", "eh", "hmm", "hm", "mm", "mmm", "mhm", "uh-huh", "um-hum"})          # the model writes down the sounds a speaker makes while thinking; Whisper leaves them out, and nothing downstream translates them


class GeminiTranscribeError(RuntimeError):
    pass


def _seconds(value: Any) -> float | None:
    """An offset as seconds: a number, "1.250s", or {"seconds": 1, "nanos": 250000000}."""
    if value is None:
        return None
    if isinstance(value, Mapping):
        return float(value.get("seconds") or 0) + float(value.get("nanos") or 0) / 1e9
    try:
        return float(str(value).strip().rstrip("s"))
    except ValueError:
        return None


def _speaker_number(label: Any) -> int | None:
    """The model's speaker label ("spk:0", "spk_1", 2 ...) as a number."""
    digits = "".join(ch for ch in str(label if label is not None else "") if ch.isdigit())
    return int(digits) if digits else None


def turns_from_words(words: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Speaker turns ({"speaker": "SPEAKER_00", "start", "end"}, the shape pyannote's come in) from words that carry a ``speaker``: one turn for each run of words of one speaker.  [] when any word has no label."""
    if not words or any(w.get("speaker") is None for w in words):
        return []
    turns: list[dict[str, Any]] = []
    for word in words:
        label = f"SPEAKER_{int(word['speaker']):02d}"
        if turns and turns[-1]["speaker"] == label:
            turns[-1]["end"] = float(word["end"])
        else:
            turns.append({"speaker": label, "start": float(word["start"]), "end": float(word["end"])})
    return turns


def parse_words(response: Any) -> list[dict[str, Any]]:
    """The word_info annotations of an Interactions response, in order: [{"text", "start", "end"}] (the end as the model gave it)."""
    found: list[Mapping[str, Any]] = []

    def walk(node: Any) -> None:
        if isinstance(node, Mapping):
            if node.get("type") == "word_info" or ("start_offset" in node and "end_offset" in node):
                found.append(node)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(response)
    words: list[dict[str, Any]] = []
    for item in found:
        start, end = _seconds(item.get("start_offset")), _seconds(item.get("end_offset"))
        text = str(item.get("text") or "").strip()
        if text and start is not None:
            word = {"text": text, "start": start, "end": end if end is not None and end >= start else start}
            speaker = _speaker_number(item.get("speaker"))
            if speaker is not None:
                word["speaker"] = speaker
            words.append(word)
    words.sort(key=lambda w: w["start"])
    return words


def settle_ends(words: Sequence[Mapping[str, Any]], quiet: Sequence[tuple[float, float]], *, duration_s: float | None = None) -> list[dict[str, Any]]:
    """Each word ends where the audio falls silent: no later than the next word's start, and at the start of the first stretch of silence (``quiet``: (start, end) seconds, mouth_map.silences) that begins inside it.
    Starts are the model's own.  A word with no silence inside it keeps the model's end (it runs straight into the next word)."""
    out: list[dict[str, Any]] = []
    for index, word in enumerate(words):
        start, end = float(word["start"]), float(word["end"])
        if index + 1 < len(words):
            end = min(end, float(words[index + 1]["start"]))
        if duration_s:
            end = min(end, float(duration_s))
        inside = [q_start for q_start, q_end in quiet if q_start > start + SKIP_START_S and q_start < end and q_end > start + SKIP_START_S]
        if inside:
            end = min(inside)
        out.append({**{k: v for k, v in word.items() if k not in ("start", "end")}, "start": start, "end": max(end, start + MIN_WORD_S), "probability": word.get("probability")})
    return out


def drop_fillers(words: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The words without the thinking sounds (um, uh, hmm ...), so the transcript reads as Whisper's did.  Done AFTER ``settle_ends``: the word before a filler ends where the filler begins."""
    return [dict(w) for w in words if str(w["text"]).strip().lower().strip(".,?!;:-\"'") not in FILLERS]


def opus_24k_mono(source: Path, target: Path) -> Path:
    done = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(source), "-ac", "1", "-ar", "16000", "-c:a", "libopus", "-b:a", "24k", str(target)], capture_output=True, text=True)
    if done.returncode or not target.is_file():
        raise GeminiTranscribeError(f"ffmpeg could not prepare the audio: {done.stderr[-200:]}")
    return target


def transcribe_words(audio: Path, *, api_key: str, phrases: Sequence[str] = (), locale: str = "en-ZA", retries: int = 3, timeout_s: float = 900.0, diarize: bool = False,
                     session: Any = None, sleep: Callable[[float], None] = time.sleep) -> list[dict[str, Any]]:
    """[{"text", "start", "end"}] for every word of ``audio`` (the end as the model gave it: see ``settle_ends``)."""
    if not api_key.strip():
        raise GeminiTranscribeError("GEMINI_TRANSCRIBE_API_KEY is not set")
    session = session or requests.Session()
    with tempfile.TemporaryDirectory() as folder:
        upload = opus_24k_mono(Path(audio), Path(folder) / "audio.ogg")
        data = upload.read_bytes()
    if len(data) > MAX_UPLOAD_BYTES:
        raise GeminiTranscribeError(f"the audio is {len(data) / 1e6:.0f} MB as Opus, over the {MAX_UPLOAD_BYTES / 1e6:.0f} MB the request carries")
    config: dict[str, Any] = {"mode": {"type": "verbatim", "timestamp_granularities": ["word"], **({"diarization_mode": "speaker"} if diarize else {})}, "language_codes": [locale]}
    terms = [str(p).strip() for p in phrases if str(p).strip()][:MAX_VOCABULARY]
    if terms:
        config["custom_vocabulary"] = terms
    body = {"model": MODEL, "input": [{"type": "audio", "data": base64.b64encode(data).decode("ascii"), "mime_type": "audio/ogg"}], "generation_config": {"transcription_config": config}}
    headers = {"x-goog-api-key": api_key.strip(), "Content-Type": "application/json"}
    last: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            response = session.post(ENDPOINT, headers=headers, json=body, timeout=(30, timeout_s))
        except (requests.Timeout, requests.ConnectionError) as exc:
            last = exc
        else:
            if response.status_code == 200:
                words = parse_words(response.json())
                if not words:
                    raise GeminiTranscribeError("the answer held no word times")
                return words
            last = GeminiTranscribeError(f"HTTP {response.status_code}: {response.text[:200]}")
            if response.status_code not in TRANSIENT:
                break
        if attempt < retries:
            sleep(min(2 ** attempt * 5, 60))
    raise GeminiTranscribeError(f"gemini-transcribe-1 failed: {last}")


def words_for(audio: Path, *, api_key: str, phrases: Sequence[str] = (), locale: str = "en-ZA", duration_s: float | None = None, **kwargs: Any) -> list[dict[str, Any]]:
    """The recording's words with the model's starts and ends settled on the audio's own silences."""
    from . import mouth_map

    words = transcribe_words(audio, api_key=api_key, phrases=phrases, locale=locale, **kwargs)
    return drop_fillers(settle_ends(words, mouth_map.silences_of(audio), duration_s=duration_s))
