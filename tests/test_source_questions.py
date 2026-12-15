import json
import wave

from mathula_tv import source_questions as sq


def _segment(text, start_ms=0, end_ms=4000, segment_id="seg-00001"):
    return {"segment_id": segment_id, "restored_text": text, "start_ms": start_ms, "end_ms": end_ms}


def test_a_sentence_with_a_full_stop_is_a_candidate_and_one_with_a_question_mark_is_not():
    found = sq.candidates(_segment("You accept that. Would you accept that as fair? Yes. Thank you very much."))
    assert [n for n, _ in found] == [1, 4]          # "Yes." has too few words; the "?" is already a question


def test_the_correction_writes_the_full_stop_as_a_question_mark_with_enough_words_to_be_unique():
    text = "That does not worry you. Should I exercise better care to satisfy myself. Should I exercise better care."
    correction = sq.correction_for("seg-1", text, "Should I exercise better care.")
    assert correction["replacement"].endswith("care?") and correction["replacement"] != correction["token"]
    assert text.count(correction["token"]) == 1
    assert sq.correction_for("seg-1", "Is it so?", "Is it so?") is None


def test_run_merges_heard_questions_into_the_source_corrections_and_keeps_other_corrections(tmp_path):
    native = tmp_path / "native_dub"
    audio = tmp_path / "audio"
    native.mkdir()
    audio.mkdir()
    with wave.open(str(audio / "analysis_mono.wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(b"\x00\x00" * 16000 * 6)
    text = "The criticism is fair. Would you accept that as a fair criticism."
    (native / "pass1_restored_transcript.json").write_text(json.dumps({"segments": [_segment(text)]}), encoding="utf-8")
    (native / sq.FILE).write_text(json.dumps({"schema": "x", "corrections": [{"segment_id": "seg-00001", "token": "Mutibi", "replacement": "Mothibi", "reason": "name"}]}), encoding="utf-8")
    seen = []

    def listen(wav, numbered):
        seen.append(numbered)
        return {"questions": [2], "unsure": []}

    sq.run(tmp_path, progress=lambda *_: None, listen=listen)
    data = json.loads((native / sq.FILE).read_text(encoding="utf-8"))
    assert seen and seen[0].startswith("1. The criticism is fair.")
    kinds = [c.get("kind") for c in data["corrections"]]
    assert kinds == [None, "question"]                                  # the earlier name correction is kept
    assert data["corrections"][1]["replacement"].endswith("criticism?")
    assert [h["question"] for h in data["questions_heard"]] == [False, True]
    sq.run(tmp_path, progress=lambda *_: None, listen=listen)             # run again: the question is not written twice
    assert [c.get("kind") for c in json.loads((native / sq.FILE).read_text(encoding="utf-8"))["corrections"]] == [None, "question"]
