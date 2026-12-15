import json

from mathula_tv import source_windows as sw


def seg(segment_id, speaker, start, end):
    return {"segment_id": segment_id, "speaker_id": speaker, "start_ms": start, "end_ms": end, "start": start / 1000.0}


def word(text, speaker, start, end):
    return {"text": text, "speaker": speaker, "start": start, "end": end}


def test_a_segment_that_starts_2_seconds_before_its_speaker_speaks_starts_at_his_first_word():
    segments = [seg("seg-1", "SPEAKER_01", 57280, 63060)]
    words = [word("end", "AZURE_1", 55.0, 57.2), word("Yes", "AZURE_2", 59.56, 59.9), word("indeed", "AZURE_2", 60.0, 60.4), word("I", "AZURE_2", 62.0, 63.0)]
    moved = sw.trim(segments, words)
    assert moved == [{"segment_id": "seg-1", "from_ms": 57280, "to_ms": 59560}]
    assert segments[0]["start_ms"] == 59560 and segments[0]["start"] == 59.56 and segments[0]["window_start_trimmed_from_ms"] == 57280


def test_a_word_of_another_voice_at_the_front_is_speech_and_keeps_the_window():
    segments = [seg("seg-1", "SPEAKER_01", 57280, 63060)]
    sw.trim(segments, [word("Yes,", "AZURE_1", 57.3, 57.7), word("Yes", "AZURE_2", 59.56, 59.9)])
    assert segments[0]["start_ms"] == 57300          # the window starts at the other voice's word (20 ms in), not at the second voice's first


def test_a_segment_that_starts_at_its_first_word_a_segment_without_words_and_an_already_trimmed_segment_are_left_alone():
    words = [word("Hello", "SPEAKER_00", 10.0, 10.6)]
    short, silent, done = seg("a", "SPEAKER_00", 10000, 12000), seg("b", "SPEAKER_01", 10000, 12000), seg("c", "SPEAKER_00", 8000, 12000)
    done["window_start_trimmed_from_ms"] = 5000
    assert sw.trim([short, silent, done], words) == []
    assert short["start_ms"] == 10000 and silent["start_ms"] == 10000 and done["start_ms"] == 8000


def test_run_trims_the_job_file_once(tmp_path):
    (tmp_path / "native_dub").mkdir()
    (tmp_path / "analysis").mkdir()
    (tmp_path / "native_dub" / "pass1_restored_transcript.json").write_text(json.dumps({"segments": [seg("seg-1", "SPEAKER_01", 1000, 9000), {**seg("seg-2", "SPEAKER_00", 9000, 12000)}]}), encoding="utf-8")
    (tmp_path / "analysis" / "azure_diarization.json").write_text(json.dumps({"words": [word("Yes", "SPEAKER_01", 3.5, 3.8), word("Ok", "SPEAKER_00", 9.0, 9.3)]}), encoding="utf-8")
    assert [m["segment_id"] for m in sw.run(tmp_path, progress=lambda *_: None)] == ["seg-1"]
    again = sw.run(tmp_path, progress=lambda *_: None)
    saved = json.loads((tmp_path / "native_dub" / "pass1_restored_transcript.json").read_text(encoding="utf-8"))["segments"]
    assert again == [] and [s["start_ms"] for s in saved] == [3500, 9000]
