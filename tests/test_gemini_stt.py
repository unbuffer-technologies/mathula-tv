"""gemini-transcribe-1 words: parsing, ends settled on the audio's silences, the request, and the cloud_stt switch that keeps Whisper's answer when the call cannot be had."""
from __future__ import annotations

from pathlib import Path

import pytest

from mathula_tv import gemini_stt
from mathula_tv.cloud_stt import CloudSTTBackend


def _answer(words):
    return {"steps": [{"content": [{"text": " ".join(w[0] for w in words), "annotations": [{"type": "word_info", "text": t, "start_offset": s, "end_offset": e} for t, s, e in words]}]}]}


def test_the_words_are_read_from_string_and_structured_offsets_in_order():
    words = gemini_stt.parse_words(_answer([("Now", "31.600s", "33.640s"), ("rogue", 30.16, 31.6), ("arresting", {"seconds": 33, "nanos": 640000000}, "34.32s")]))
    assert [w["text"] for w in words] == ["rogue", "Now", "arresting"]
    assert words[1]["start"] == 31.6 and words[2]["start"] == pytest.approx(33.64)


def test_a_word_ends_where_the_audio_falls_silent_and_never_after_the_next_word_begins():
    words = [{"text": "Now", "start": 31.6, "end": 33.64}, {"text": "arresting", "start": 33.64, "end": 34.32}, {"text": "a", "start": 34.32, "end": 34.4}]
    out = gemini_stt.settle_ends(words, [(32.0, 33.5)], duration_s=34.4)
    assert out[0]["start"] == 31.6 and out[0]["end"] == 32.0            # the silence inside it ends it
    assert out[1]["start"] == 33.64 and out[1]["end"] == 34.32          # no silence inside: it runs to the next word
    assert out[2]["end"] == 34.4
    # a silence that began before the word did is the gap before it, not the end of it
    assert gemini_stt.settle_ends([{"text": "But", "start": 15.52, "end": 15.68}], [(14.7, 15.4)])[0]["end"] == 15.68


def test_thinking_sounds_are_dropped_after_the_ends_are_settled():
    words = [{"text": "Indeed,", "start": 60.7, "end": 62.0}, {"text": "um", "start": 62.0, "end": 62.4}, {"text": "as", "start": 62.4, "end": 62.6}, {"text": "Uh-huh.", "start": 62.6, "end": 62.9}, {"text": "Hmm.", "start": 63.0, "end": 63.2}]
    settled = gemini_stt.settle_ends(words, [])
    assert [w["text"] for w in gemini_stt.drop_fillers(settled)] == ["Indeed,", "as"]
    assert settled[0]["end"] == 62.0          # the word before the filler ends where the filler begins


class _Reply:
    def __init__(self, status, body):
        self.status_code, self._body, self.text = status, body, str(body)

    def json(self):
        return self._body


class _Session:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def post(self, url, headers=None, json=None, timeout=None):
        self.calls.append(json)
        return self.replies.pop(0)


def _wav(path: Path) -> Path:
    import wave

    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 16000)
    return path


def test_the_request_asks_for_word_times_with_the_vocabulary_and_retries_a_transient_failure(tmp_path):
    import shutil

    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg is not installed")
    session = _Session(_Reply(503, "busy"), _Reply(200, _answer([("Hello", "0.10s", "0.40s")])))
    words = gemini_stt.transcribe_words(_wav(tmp_path / "a.wav"), api_key="k", phrases=["Madlanga", " "], session=session, sleep=lambda s: None)
    assert [(w["text"], w["start"]) for w in words] == [("Hello", 0.1)] and len(session.calls) == 2
    config = session.calls[0]["generation_config"]["transcription_config"]
    assert config["mode"]["timestamp_granularities"] == ["word"] and config["custom_vocabulary"] == ["Madlanga"]
    with pytest.raises(gemini_stt.GeminiTranscribeError):
        gemini_stt.transcribe_words(_wav(tmp_path / "b.wav"), api_key="k", session=_Session(_Reply(402, "credits")), sleep=lambda s: None)
    with pytest.raises(gemini_stt.GeminiTranscribeError):
        gemini_stt.transcribe_words(_wav(tmp_path / "c.wav"), api_key="")


def _raw():
    return {"durationMilliseconds": 5000, "phrases": [{"text": "whisper words"}], "engine": {"model": "large-v3"},
            "diarization_turns": [{"speaker": "A", "start": 0.0, "end": 2.0}, {"speaker": "B", "start": 2.0, "end": 5.0}]}


def test_the_switch_keeps_whispers_answer_unless_asked_and_when_the_call_fails(tmp_path, monkeypatch):
    backend = CloudSTTBackend(url="http://x")
    monkeypatch.delenv("MATHULA_STT_WORDS", raising=False)
    assert backend._with_gemini_words(_raw(), tmp_path / "a.wav", "en-ZA")["phrases"] == [{"text": "whisper words"}]
    monkeypatch.setenv("MATHULA_STT_WORDS", "gemini")
    monkeypatch.delenv("GEMINI_TRANSCRIBE_API_KEY", raising=False)
    kept = backend._with_gemini_words(_raw(), tmp_path / "a.wav", "en-ZA")
    assert kept["phrases"] == [{"text": "whisper words"}] and kept["words_engine"].startswith("whisper (gemini-transcribe-1 failed")


def test_the_switch_joins_geminis_words_to_the_services_speaker_turns(tmp_path, monkeypatch):
    monkeypatch.setenv("MATHULA_STT_WORDS", "gemini")
    monkeypatch.setenv("GEMINI_TRANSCRIBE_API_KEY", "k")
    monkeypatch.setattr(gemini_stt, "words_for", lambda *a, **k: [{"text": "Good", "start": 0.2, "end": 0.5}, {"text": "morning.", "start": 0.5, "end": 1.0}, {"text": "Yes.", "start": 2.4, "end": 2.8}])
    out = CloudSTTBackend(url="http://x")._with_gemini_words(_raw(), tmp_path / "a.wav", "en-ZA")
    assert out["words_engine"] == "gemini-transcribe-1" and out["whisper_phrases"] == [{"text": "whisper words"}]
    assert [(p["text"], p["speaker"]) for p in out["phrases"]] == [("Good morning.", 1), ("Yes.", 2)]
    assert out["phrases"][0]["offsetMilliseconds"] == 200 and out["engine"]["model"] == "large-v3" and len(out["diarization_turns"]) == 2


def test_the_models_speaker_labels_become_turns_and_a_missing_label_means_no_turns():
    items = [{"type": "word_info", "text": t, "start_offset": a, "end_offset": b, **({"speaker": sp} if sp else {})} for t, a, b, sp in
             (("Good", "0.2s", "0.5s", "spk:0"), ("morning.", "0.5s", "1.0s", "spk:0"), ("Yes.", "1.4s", "1.8s", "spk:1"), ("Right.", "2.0s", "2.4s", "spk:0"))]
    words = gemini_stt.parse_words({"steps": [{"content": [{"annotations": items}]}]})
    assert [w["speaker"] for w in words] == [0, 0, 1, 0]
    assert gemini_stt.turns_from_words(words) == [{"speaker": "SPEAKER_00", "start": 0.2, "end": 1.0}, {"speaker": "SPEAKER_01", "start": 1.4, "end": 1.8}, {"speaker": "SPEAKER_00", "start": 2.0, "end": 2.4}]
    assert gemini_stt.turns_from_words(words[:2] + [{"text": "x", "start": 3.0, "end": 3.2}]) == [] and gemini_stt.turns_from_words([]) == []


def test_a_short_recording_is_transcribed_with_speakers_by_gemini_alone_and_the_service_is_the_fallback(tmp_path, monkeypatch):
    from types import SimpleNamespace

    audio = tmp_path / "a.wav"
    audio.write_bytes(b"RIFF")
    labelled = [{"text": "Good", "start": 0.2, "end": 0.5, "speaker": 0}, {"text": "morning.", "start": 0.5, "end": 1.0, "speaker": 0}, {"text": "Yes.", "start": 1.4, "end": 1.8, "speaker": 1}]
    calls = []
    monkeypatch.setattr(gemini_stt, "words_for", lambda *a, **k: (calls.append(k), labelled)[1])
    monkeypatch.setenv("GEMINI_TRANSCRIBE_API_KEY", "k")
    monkeypatch.delenv("MATHULA_STT_DIARIZER", raising=False)
    monkeypatch.setattr("mathula_tv.cloud_stt.subprocess.run", lambda *a, **k: SimpleNamespace(stdout="60.0\n", returncode=0, stderr=""))
    stt = CloudSTTBackend(url="http://x", phrase_list=("Mkhwanazi",))
    out = stt._gemini_first(audio, "en-ZA")
    assert out["words_engine"] == "gemini-transcribe-1" and [(p["text"], p["speaker"]) for p in out["phrases"]] == [("Good morning.", 1), ("Yes.", 2)]
    assert calls[0]["diarize"] is True and calls[0]["phrases"] == ("Mkhwanazi",) and len(out["diarization_turns"]) == 2
    monkeypatch.setenv("MATHULA_STT_DIARIZER", "pyannote")                          # forced to the service
    assert stt._gemini_first(audio, "en-ZA") is None
    monkeypatch.delenv("MATHULA_STT_DIARIZER")
    monkeypatch.setattr("mathula_tv.cloud_stt.subprocess.run", lambda *a, **k: SimpleNamespace(stdout="1200.0\n", returncode=0, stderr=""))          # over 15 minutes
    assert stt._gemini_first(audio, "en-ZA") is None and "over" in stt.fallback_reason
    monkeypatch.setattr("mathula_tv.cloud_stt.subprocess.run", lambda *a, **k: SimpleNamespace(stdout="60.0\n", returncode=0, stderr=""))
    monkeypatch.setattr(gemini_stt, "words_for", lambda *a, **k: [{"text": "Good", "start": 0.2, "end": 0.5}])          # no labels in the answer
    assert stt._gemini_first(audio, "en-ZA") is None and "speaker labels" in stt.fallback_reason
    def boom(*a, **k):
        raise gemini_stt.GeminiTranscribeError("HTTP 500")
    monkeypatch.setattr(gemini_stt, "words_for", boom)
    assert stt._gemini_first(audio, "en-ZA") is None and "HTTP 500" in stt.fallback_reason
