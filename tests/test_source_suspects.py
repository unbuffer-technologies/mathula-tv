import json
from types import SimpleNamespace

from mathula_tv.source_suspects import (
    apply_corrections, apply_to_frozen, corrections_from, find_suspects, judge,
)

SEGMENTS = [
    {"segment_id": "seg-1", "restored_text": "Julius Malema is in Mpumalanga. They must hire security tenders before we come in. "
                                              "Because when we come in, Masia must know, no more tender. Leopard Creek must pay."},
    {"segment_id": "seg-2", "restored_text": "Masia is not Malema. Rupert owes the Nkomazi municipality."},
]
KNOWN = ["Julius Malema", "Mpumalanga", "Leopard Creek", "Rupert", "Nkomazi municipality"]


def test_only_unfamiliar_capitalised_mid_sentence_words_are_suspects():
    tokens = [s["token"] for s in find_suspects(SEGMENTS, KNOWN)]
    assert tokens == ["Masia"]                               # known names, sentence starters and "Because" are not suspects


def test_a_word_used_many_times_is_not_a_suspect():
    many = [{"segment_id": "s", "restored_text": "We met. Then Zodwa spoke. Zodwa agreed. Later Zodwa left. Zodwa returned."}]
    assert find_suspects(many, []) == []


def test_only_a_clear_misrecognised_verdict_with_a_replacement_becomes_a_correction():
    suspects = [{"id": 0, "segment_id": "seg-1", "token": "Masia", "sentence": "x"}, {"id": 1, "segment_id": "seg-1", "token": "Zodwa", "sentence": "y"}]
    verdicts = [{"id": 0, "verdict": "misrecognised", "replacement": "the municipality", "reason": "masipala"},
                {"id": 1, "verdict": "unsure", "replacement": "", "reason": ""}]
    assert [c["token"] for c in corrections_from(suspects, verdicts)] == ["Masia"]


def test_the_judge_sends_the_youtube_caption_and_context_in_one_call():
    seen = {}

    class Provider:
        def complete_json(self, **kwargs):
            seen.update(kwargs)
            return SimpleNamespace(data={"verdicts": [{"id": 0, "verdict": "misrecognised", "replacement": "the municipality", "reason": "r"}]})

    suspects = [{"id": 0, "segment_id": "seg-1", "token": "Masia", "sentence": "when we come in, Masia must know",
                 "previous_sentence": "", "youtube": "when we come in masipala must know"}]
    verdicts = judge(Provider(), suspects, KNOWN)
    assert verdicts[0]["verdict"] == "misrecognised" and seen["payload"]["tokens"][0]["youtube"] == "when we come in masipala must know"
    assert "audio_phones" not in seen["payload"]["tokens"][0] and "phone recogniser" not in seen["system_prompt"]


def test_the_correction_is_applied_to_the_frozen_copy_only_and_recorded(tmp_path):
    frozen = tmp_path / "frozen.json"
    frozen.write_text(json.dumps({"segments": [dict(s, source_text=s["restored_text"]) for s in SEGMENTS]}))
    corrections = tmp_path / "source_corrections.json"
    corrections.write_text(json.dumps({"corrections": [{"segment_id": "seg-1", "token": "Masia", "replacement": "the municipality",
                                                        "reason": "masipala"}]}))
    changed = apply_to_frozen(frozen, corrections)
    data = json.loads(frozen.read_text())
    assert "when we come in, the municipality must know" in data["segments"][0]["restored_text"]
    assert "Masia is not Malema" in data["segments"][1]["restored_text"]            # other segments are untouched
    assert changed[0]["was"] == "Masia" and data["corrections"][-1]["source"] == "audio source check"
    assert apply_to_frozen(frozen, tmp_path / "missing.json") == []


def test_a_repair_run_is_told_which_units_carry_a_corrected_segment():
    from mathula_tv.dub_agent import _source_correction_note

    workbench = SimpleNamespace(source_corrections=[{"segment_id": "seg-4", "token": "Masia", "replacement": "the municipality"}])
    seed = [{"item_id": "u3", "source_segment_ids": ["seg-3"]}, {"item_id": "u4", "source_segment_ids": ["seg-4"]}]
    note = _source_correction_note(workbench, seed)
    assert "Masia" in note and "the municipality" in note and "units: u4" in note and "u3" not in note
    assert _source_correction_note(SimpleNamespace(source_corrections=[]), seed) == ""


def test_a_clip_is_refrozen_when_its_source_corrections_change(tmp_path):
    from mathula_tv.dub_production import ensure_frozen
    from mathula_tv.experience_store import ExperienceStore, source_corrections_sha

    job = tmp_path / "jobs" / "abc12345"
    native = job / "native_dub"
    native.mkdir(parents=True)
    for name in ("pass1_restored_transcript.json", "context_ledger.json", "zulu_terminology_glossary.json"):
        (native / name).write_text(json.dumps({"segments": [{"segment_id": "seg-1", "restored_text": "when we come in, Masia must know",
                                                             "source_text": "x", "start_ms": 0, "end_ms": 1000}]}))
    store = ExperienceStore(tmp_path / "experience")
    first = ensure_frozen(store, job, "abc12345")
    assert not first.get("already_frozen") and ensure_frozen(store, job, "abc12345").get("already_frozen")
    (native / "source_corrections.json").write_text(json.dumps({"corrections": [
        {"segment_id": "seg-1", "token": "Masia", "replacement": "the municipality", "reason": "masipala"}]}))
    again = ensure_frozen(store, job, "abc12345")
    assert not again.get("already_frozen") and again["source_corrections_sha"] == source_corrections_sha(native)
    frozen = json.loads((store.clip_dir("abc12345") / "native_dub" / "pass1_restored_transcript.json").read_text())
    assert "the municipality must know" in frozen["segments"][0]["restored_text"]
    assert "Masia" in json.loads((native / "pass1_restored_transcript.json").read_text())["segments"][0]["restored_text"]   # the job's own file is untouched


def test_a_changed_glossary_term_is_found_in_the_units_that_use_the_old_word():
    from mathula_tv.dub_agent import _source_correction_note
    from mathula_tv.experience_store import glossary_changes

    old = {"zulu_terminology_glossary": {"terms": [{"english": "social grant / grant", "zulu": "isibonelelo sikahulumeni / isibonelelo"},
                                                   {"english": "municipality", "zulu": "umasipala"}]}}
    new = {"zulu_terminology_glossary": {"terms": [{"english": "social grant / grant", "zulu": "igranti"},
                                                   {"english": "municipality", "zulu": "umasipala"}]}}
    changes = glossary_changes(old, new)
    assert changes == [{"english": "social grant / grant", "was": "isibonelelo sikahulumeni / isibonelelo", "now": "igranti"}]
    workbench = SimpleNamespace(source_corrections=[], glossary_changes=changes)
    seed = [{"item_id": "u14", "zulu_text": "Cha, isibonelelo asihambi neze."}, {"item_id": "u15", "zulu_text": "Igranti yona ayiphumi."}]
    note = _source_correction_note(workbench, seed)
    assert "units u14" in note and "u15" not in note and "'igranti'" in note and "simpler wording" in note
    assert _source_correction_note(SimpleNamespace(source_corrections=[], glossary_changes=[]), seed) == ""


def test_a_clip_is_refrozen_when_its_glossary_changes_and_the_old_glossary_is_kept(tmp_path):
    from mathula_tv.dub_production import ensure_frozen
    from mathula_tv.experience_store import ExperienceStore

    job = tmp_path / "jobs" / "abc12345"
    native = job / "native_dub"
    native.mkdir(parents=True)
    segments = {"segments": [{"segment_id": "seg-1", "restored_text": "the grant", "source_text": "the grant", "start_ms": 0, "end_ms": 1000}]}
    for name in ("pass1_restored_transcript.json", "context_ledger.json"):
        (native / name).write_text(json.dumps(segments))
    glossary = native / "zulu_terminology_glossary.json"
    glossary.write_text(json.dumps({"zulu_terminology_glossary": {"terms": [{"english": "grant", "zulu": "isibonelelo"}]}}))
    store = ExperienceStore(tmp_path / "experience")
    assert not ensure_frozen(store, job, "abc12345").get("already_frozen") and ensure_frozen(store, job, "abc12345").get("already_frozen")
    glossary.write_text(json.dumps({"zulu_terminology_glossary": {"terms": [{"english": "grant", "zulu": "igranti"}]}}))
    assert not ensure_frozen(store, job, "abc12345").get("already_frozen")
    kept = json.loads((store.clip_dir("abc12345") / "native_dub" / "previous_glossary.json").read_text())
    assert kept["zulu_terminology_glossary"]["terms"][0]["zulu"] == "isibonelelo"
    assert ensure_frozen(store, job, "abc12345").get("already_frozen")


def test_the_source_check_reads_the_captions_and_runs_no_recogniser(tmp_path):
    from mathula_tv import source_suspects

    job = tmp_path / "job"
    (job / "native_dub").mkdir(parents=True)
    (job / "native_dub" / "pass1_restored_transcript.json").write_text(json.dumps({"context_ledger": {"entities": []}, "segments": [
        {"segment_id": "seg-1", "start_ms": 10000, "end_ms": 16000,
         "restored_text": "They must hire security tenders before we come in. Because when we come in, Masia must know, no more tender."}]}), encoding="utf-8")
    captions = job / "input" / "youtube_captions"
    captions.mkdir(parents=True)
    (captions / "abc.zu-orig.json3").write_text(json.dumps({"events": [{"tStartMs": 11000, "dDurationMs": 4000, "segs": [{"utf8": "when we come in masipala must know"}]}]}), encoding="utf-8")
    seen = {}

    class Provider:
        def complete_json(self, **kwargs):
            seen.update(kwargs)
            return SimpleNamespace(data={"verdicts": [{"id": 0, "verdict": "misrecognised", "replacement": "the municipality", "reason": "masipala"}]})

    path = source_suspects.run(job, Provider(), progress=lambda _m: None)
    assert seen["payload"]["tokens"][0]["youtube"] == "when we come in masipala must know"
    done = json.loads(path.read_text(encoding="utf-8"))
    assert done["corrections"][0]["token"] == "Masia" and done["corrections"][0]["replacement"] == "the municipality" and "unresolved" not in done
    import inspect

    source = inspect.getsource(source_suspects)
    assert "LocalGop" not in source and "speech_backend" not in source and "heard_word" not in source


def test_a_segment_whose_restored_opening_was_spoken_before_the_first_recognised_word_starts_there(tmp_path):
    import wave

    import numpy as np

    from mathula_tv.source_suspects import extend_start_to_speech, prepends_words

    assert prepends_words("There, giving us the latest.", "Samkele Maseko there, giving us the latest.") and not prepends_words("There, giving us", "There, giving us the latest")
    rate = 16000
    tone = lambda seconds: (3000 * np.sin(2 * np.pi * 200 * np.arange(int(seconds * rate)) / rate)).astype(np.int16)
    quiet = lambda seconds: np.zeros(int(seconds * rate), dtype=np.int16)
    audio = np.concatenate([tone(2.0), quiet(2.0), tone(1.3), tone(3.0)])          # speech to 2 s, silence to 4 s, the skipped name 4.0-5.3, the recognised words from 5.3
    path = tmp_path / "a.wav"
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1), out.setsampwidth(2), out.setframerate(rate), out.writeframes(audio.tobytes())
    segment = {"start_ms": 5300, "end_ms": 8300, "source_text": "There, giving us the latest.", "restored_text": "Samkele Maseko there, giving us the latest."}
    moved = extend_start_to_speech(segment, 2000, path)
    assert moved is not None and 3900 <= moved <= 4100 and segment["start_ms"] == moved
    same = {"start_ms": 5300, "end_ms": 8300, "source_text": "There, giving us", "restored_text": "There, giving us"}
    assert extend_start_to_speech(same, 2000, path) is None and same["start_ms"] == 5300


def test_a_noisy_room_does_not_make_the_silence_before_a_segment_look_like_speech(tmp_path):
    import wave

    import numpy as np

    from mathula_tv.source_suspects import extend_start_to_speech

    rate = 16000
    rng = np.random.default_rng(1)
    noise = lambda seconds: (200 * rng.standard_normal(int(seconds * rate))).astype(np.int16)          # a noise floor above the old fixed level of 150
    tone = lambda seconds: (3000 * np.sin(2 * np.pi * 200 * np.arange(int(seconds * rate)) / rate)).astype(np.int16)
    audio = np.concatenate([tone(2.0), noise(3.3), tone(3.0)])          # speech to 2 s, room noise 2.0-5.3, the recognised words from 5.3
    path = tmp_path / "noisy.wav"
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1), out.setsampwidth(2), out.setframerate(rate), out.writeframes(audio.tobytes())
    segment = {"start_ms": 5300, "end_ms": 8300, "source_text": "There, giving us the latest.", "restored_text": "Samkele Maseko there, giving us the latest."}
    assert extend_start_to_speech(segment, 2000, path) is None and segment["start_ms"] == 5300
