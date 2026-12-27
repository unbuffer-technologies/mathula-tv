import base64
import io
import json
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from mathula_tv import omnivoice_tts as ot


def _words():
    """Two people under two raw labels: A speaks 0-10 s (two sentences), B speaks 12-20 s."""
    words = []
    for i in range(10):                                                   # A: "w0 w1 w2 w3 w4." (0-5 s)  then "w5 ... w9." (5-10 s)
        words.append({"text": f"w{i}" + ("." if i in (4, 9) else ""), "start": i * 1.0, "end": i * 1.0 + 0.9, "raw_speaker": "AZURE_1", "confidence": 0.9, "overlap": False})
    for i in range(8):                                                    # B: 12-20 s, one sentence of 8 words
        words.append({"text": f"b{i}" + ("." if i == 7 else ""), "start": 12.0 + i, "end": 12.0 + i + 0.9, "raw_speaker": "AZURE_2", "confidence": 0.8, "overlap": False})
    return words


def _audio(tmp_path):
    rate = 48000
    t = np.arange(rate * 25) / rate
    left = 0.2 * np.sin(2 * np.pi * 200 * t)
    path = tmp_path / "mix.wav"
    sf.write(str(path), np.stack([left, left], axis=1).astype("float32"), rate, subtype="PCM_16")
    return path


def _bank(tmp_path):
    return ot.ReferenceBank(_words(), {"AZURE_1": "SPEAKER_00", "AZURE_2": "SPEAKER_01"}, _audio(tmp_path), cache_dir=tmp_path / "cache")


def test_reference_clips_are_sentence_bounded_runs_of_one_speaker(tmp_path):
    bank = _bank(tmp_path)
    spans = [(round(c["start"]), round(c["end"]), c["speaker"]) for c in bank._candidates]
    assert (0, 5, "SPEAKER_00") in spans and (5, 10, "SPEAKER_00") in spans and (12, 20, "SPEAKER_01") in spans


def test_the_clip_comes_from_inside_the_units_own_window_so_a_merged_label_cannot_give_the_wrong_voice(tmp_path):
    bank = _bank(tmp_path)
    inside_b = bank.choose("SPEAKER_00", 11500, 21000)            # the unit's label says SPEAKER_00 but the person talking in this window is the other one
    assert inside_b["speaker"] == "SPEAKER_01"
    assert bank.choose("SPEAKER_00", 0, 5200)["start"] == 0.0


def test_a_window_too_short_for_a_clip_gets_the_speakers_one_reference_like_every_other_turn(tmp_path):
    bank = _bank(tmp_path)
    near = bank.choose("SPEAKER_00", 10500, 11800)                # nothing inside 10.5-11.8 s: the speaker's reference, the same clip as in any other window of that speaker
    assert near["speaker"] == "SPEAKER_00" and near == bank.choose("SPEAKER_00", 0, 5200) == bank.choose("SPEAKER_00", 5000, 10000)
    assert bank.choose("SPEAKER_01", 10500, 11800)["start"] == 12.0


def test_every_turn_of_a_speaker_is_cloned_from_the_same_clip_not_the_best_one_inside_its_own_window(tmp_path):
    bank = _bank(tmp_path)
    first, second = bank.choose("SPEAKER_00", 0, 5200), bank.choose("SPEAKER_00", 5000, 10000)
    assert first == second and first["speaker"] == "SPEAKER_00"                      # one voice and one pace for the speaker in every turn
    ranked = bank.ranked("SPEAKER_00", 0, 5200)
    mine = [c for c in ranked if c["speaker"] == "SPEAKER_00"]
    assert ranked[:len(mine)] == mine and [bank._score(c) for c in mine] == sorted((bank._score(c) for c in mine), reverse=True)          # all of the speaker's clips by score, then the others


def test_a_picked_reference_is_a_24k_mono_wav_of_the_clip_and_is_cached(tmp_path):
    bank = _bank(tmp_path)
    ref = bank.pick("SPEAKER_01", 12000, 20000)
    data, rate = sf.read(io.BytesIO(ref.wav))
    assert rate == 24000 and data.ndim == 1 and abs(len(data) / rate - ref.seconds) < 0.05 and ref.text.startswith("b0 b1")
    assert any((tmp_path / "cache").glob("*.wav")) and bank.pick("SPEAKER_01", 12000, 20000).wav == ref.wav


def test_dictionary_parts_become_text_and_silence():
    from mathula_tv.tts_ssml import BreakPart, CharacterPart, EmphasisPart, SubstitutionPart, TextPart

    flat = ot.flatten_parts([TextPart("Sawubona"), BreakPart(400), SubstitutionPart("MK", "emm kay"), EmphasisPart("kakhulu"), CharacterPart("ANC")])
    assert flat == ["Sawubona", 400, "emm kay", "kakhulu", "ANC"]


def test_each_sentence_is_its_own_span_and_a_pause_cuts_as_well():
    spans, gaps = ot.to_spans(["Ngiyabonga kakhulu baba. Sawubona baba wami.", 800, "Siyakwemukela sonke."])
    assert spans == ["Ngiyabonga kakhulu baba.", "Sawubona baba wami.", "Siyakwemukela sonke."] and gaps == [ot.SPAN_GAP_MS, 800]          # spoken apart: the voice speeds up when it says two together
    spans, gaps = ot.to_spans(["Yebo. Siyakwemukela sonke lapha namhlanje."])
    assert spans == ["Yebo. Siyakwemukela sonke lapha namhlanje."] and gaps == []                      # a sentence of a word or two is kept with the next
    long_text = " ".join(f"Isivakashi sesibili {i}." for i in range(40))
    spans, gaps = ot.to_spans([long_text])
    assert len(spans) == 40 and gaps == [ot.SPAN_GAP_MS] * 39
    assert ot.to_spans([500, "Sawubona."]) == (["Sawubona."], [])                        # a silence before any speech is dropped
    assert ot.to_spans([]) == ([], [])


class FakeClient:
    def __init__(self):
        self.calls = []

    def synthesize(self, *, spans, gaps_ms, reference, durations_s=None, speed=1.0, lora=True, **_ignored):
        self.calls.append({"spans": list(spans), "gaps": list(gaps_ms), "ref": reference, "speed": speed})
        wav = io.BytesIO()
        sf.write(wav, np.zeros(int(24000 * (1.5 * len(spans)))), 24000, format="WAV", subtype="PCM_16")
        return {"audio_b64": base64.b64encode(wav.getvalue()).decode(), "span_starts_s": [0.0], "span_ms": [1500], "gpu_s": 0.5}


def _backend(tmp_path):
    backend = ot.OmniVoiceTTSBackend(FakeClient(), speed=0.85, banks={"job": _bank(tmp_path)})
    backend.service_aligns = False          # this fake service gives no word times (the real one does); without it a unit asks for them first and then again without
    return backend


def test_a_group_is_spoken_through_the_service_with_its_own_reference_and_the_result_reads_like_azures(tmp_path):
    backend = _backend(tmp_path)
    group = {"group_id": "measure", "speaker_id": "SPEAKER_00", "start_ms": 0, "source_end_ms": 5200, "source_span_ms": 5200,
             "parts": [{"type": "text", "segment_id": "s", "text": "Sawubona baba. Siyabonga kakhulu."}]}
    out = tmp_path / "out" / "r0_measure_abc.wav"
    result = backend.synthesize_group(group=group, voice_info={"selected_voice": "zu-ZA-ThembaNeural"}, output_path=out, preferred_ms=5000, maximum_ms=5500, force=False, job_root="job")
    call = backend.client.calls[0]
    assert call["ref"].start_s == 0.0 and call["speed"] == 0.85 and call["spans"] == ["Sawubona baba. Siyabonga kakhulu."]
    assert out.is_file() and result.duration_ms == 1500 and result.backend == "omnivoice" and result.voice == "zu-ZA-ThembaNeural" and not result.idempotent_reuse
    again = backend.synthesize_group(group=group, voice_info={"selected_voice": "zu-ZA-ThembaNeural"}, output_path=out, preferred_ms=5000, maximum_ms=5500, force=False, job_root="job")
    assert again.idempotent_reuse and len(backend.client.calls) == 1                 # the audio that was measured is reused, not generated again
    backend.synthesize_group(group={**group, "parts": [{"type": "text", "segment_id": "s", "text": "Kunye."}]}, voice_info={"selected_voice": "zu-ZA-ThembaNeural"}, output_path=out,
                             preferred_ms=5000, maximum_ms=5500, force=False, job_root="job")
    assert len(backend.client.calls) == 2                                            # a changed text at the same path is regenerated


def test_a_held_pause_in_the_text_becomes_silence_between_two_spans_and_the_free_estimate_needs_no_service(tmp_path):
    backend = _backend(tmp_path)
    group = {"group_id": "m", "speaker_id": "SPEAKER_01", "start_ms": 12000, "source_end_ms": 20000, "source_span_ms": 8000,
             "parts": [{"type": "text", "segment_id": "s", "text": "Sawubona. ~pause900 Siyabonga."}]}
    spans, gaps = backend.plan(group, {"selected_voice": "x"}, "job")
    assert gaps == [700] and len(spans) == 2                                         # ~pause900 is 900 ms in all; the model keeps 200 ms of it at the two edges
    assert ot.split_marked_pauses("a ~pause150 b") == ["a", "b"]                      # shorter than the least held pause: left to the model's own phrasing
    capped = ot.split_marked_pauses("Uma ~pause2000 kakhulu ~pause2000 futhi ~pause2000 kanjalo ~pause2000 ngoba")
    assert [p for p in capped if isinstance(p, int)] == [1800, 1800, 700]            # 4500 ms in all: the fourth marker has nothing left
    seconds = backend.estimate_seconds(group, {"selected_voice": "x"}, "job")
    assert seconds > 0.9 and backend.client.calls == []


def test_the_workbench_estimates_with_the_omnivoice_formula_and_keeps_it_out_of_a_real_measurement():
    from types import SimpleNamespace

    from mathula_tv import omnivoice_calibration as cal
    from mathula_tv.dub_workbench import Workbench

    bench = object.__new__(Workbench)
    bench._tts = SimpleNamespace(default_voice="v", estimate_seconds=lambda group, info, root: 4.0)
    bench.voices = {"SPEAKER_00": {"selected_voice": "zu-ZA-ThembaNeural", "base_prosody": {}}}
    bench.segments = []
    bench.pronunciation_root = None
    corrected = cal.PRIOR_SLOPE * 4.0 + cal.PRIOR_OFFSET_S                                      # no ledger yet: the formula's 4.0 s, corrected by the prior line
    out = bench.estimate_fit([{"text": "Sawubona", "start_ms": 0, "end_ms": 3600, "speaker_id": "SPEAKER_00"},
                              {"text": "Sawubona", "start_ms": 0, "end_ms": 6000, "speaker_id": "SPEAKER_00"}])
    near, far = out["results"]
    assert near["estimated_ms"] == round(corrected * 1000) and "worth a measurement" in near["reading"]
    assert near["band_pct"] == round(cal.BAND_SHORT_PRIOR_S * 1000 / 3600 * 100, 1)                # a unit under five seconds: the band is in seconds, as a percent of its window
    assert far["band_pct"] == cal.BAND_LONG_PRIOR_PCT and far["estimated_gap_pct"] < -30 and "short of" in far["reading"]
    measured = {"measured_ms": 4200}
    bench._show_omnivoice_estimate("Sawubona", "SPEAKER_00", 0, 4100, measured)
    assert "estimated_ms" not in measured and "estimate_off_pct" not in measured and "uncorrected_estimate_ms" not in measured          # the agent works the length out itself: the estimate is no longer shown beside a measurement
    assert bench._learn_duration("Sawubona", None, {"measured_ms": 4200}) is None               # the Azure-fitted model is left alone when the voice is OmniVoice


def test_the_estimate_band_is_learned_from_real_pairs_after_the_correction_and_the_constants_are_only_the_prior(tmp_path):
    from mathula_tv import omnivoice_calibration as cal
    from mathula_tv.dub_workbench import Workbench

    bench = object.__new__(Workbench)
    bench.store = SimpleNamespace(root=tmp_path / "experience")
    assert bench._omnivoice_band_pct() == cal.BAND_LONG_PRIOR_PCT                          # no pairs recorded yet
    for i in range(30):                                                                    # raw estimates that the prior line turns into measurements to within 0-4.5%
        measured = 20000 + i * 100
        bench._record_estimate_pair(int((measured * (1 + (i % 10) * 0.005) + 450) / cal.PRIOR_SLOPE), measured)
    bench.__dict__.pop("_calibration_cache", None)
    learned = bench._omnivoice_band_pct()
    assert cal.BAND_LONG_FLOOR_PCT <= learned < 8.0 and learned != cal.BAND_LONG_PRIOR_PCT   # learned from the pairs, not the prior
    assert bench._omnivoice_band_pct(2000) == round(cal.BAND_SHORT_PRIOR_S * 1000 / 2000 * 100, 1)   # no unit under five seconds seen yet: the seconds prior


def test_every_real_omnivoice_measurement_is_recorded_beside_the_raw_estimate_that_was_made_for_it(tmp_path):
    from mathula_tv.dub_workbench import Workbench

    bench = object.__new__(Workbench)
    bench.store = SimpleNamespace(root=tmp_path / "experience")
    bench.episode = {"clip_id": "498abe36"}
    bench._omnivoice_raw_ms = lambda *a: 4000
    result = {"measured_ms": 4200}
    bench._show_omnivoice_estimate("Sawubona", "SPEAKER_00", 0, 4100, result)
    pairs = [json.loads(line) for line in (tmp_path / "omnivoice_estimates.jsonl").read_text(encoding="utf-8").splitlines()]
    assert pairs == [{"estimated_ms": 4000, "measured_ms": 4200, "job": "498abe36", "window_ms": 4100, "chars": 8, "speaker": "SPEAKER_00"}]


def test_the_backend_needs_a_url_and_the_provider_switch_picks_it(monkeypatch):
    with pytest.raises(RuntimeError, match="OMNIVOICE_URL"):
        ot.OmniVoiceTTSBackend.from_environment({})
    backend = ot.OmniVoiceTTSBackend.from_environment({"OMNIVOICE_URL": "https://x.run.app/", "OMNIVOICE_SPEED": "1.0", "OMNIVOICE_LORA": "0"})
    assert backend.client.url == "https://x.run.app" and backend.speed == 1.0 and backend.lora is False
    from mathula_tv import cli

    monkeypatch.setenv("MATHULA_TTS_PROVIDER", "omnivoice")
    monkeypatch.setenv("OMNIVOICE_URL", "https://x.run.app")
    assert isinstance(cli.create_tts_backend(object()), ot.OmniVoiceTTSBackend)


def test_every_request_to_the_voice_carries_64_steps_unless_the_caller_sets_its_own(monkeypatch):
    from mathula_tv import dub_agent
    from mathula_tv import omnivoice_tts as ot

    sent = []
    monkeypatch.setattr(dub_agent, "post_with_retry", lambda url, headers, body, **kw: sent.append(body) or {"audio_b64": ""})
    client = ot.OmniVoiceClient("https://voice.example")
    monkeypatch.setattr(client, "_id_token", lambda: "t")
    client.synthesize(spans=["Sawubona."], gaps_ms=[], reference=None)
    client.synthesize(spans=["Sawubona."], gaps_ms=[], reference=None, generation={"position_temperature": 1.0})
    client.synthesize(spans=["Sawubona."], gaps_ms=[], reference=None, generation={"num_step": 16})
    assert ot.DEFAULT_NUM_STEP == 64
    assert sent[0]["generation"] == {"num_step": 64}                                                         # the first measurement is made as the final audio will be
    assert sent[1]["generation"] == {"num_step": 64, "position_temperature": 1.0}                            # a run's own setting is added to it
    assert sent[2]["generation"] == {"num_step": 16}                                                         # and may replace it
    environment = ot.OmniVoiceTTSBackend.from_environment({"OMNIVOICE_URL": "https://voice.example", "OMNIVOICE_NUM_STEP": "48"})
    assert environment.client.default_generation == {"num_step": 48}


def test_a_clip_gets_one_copy_of_the_voice_for_each_cluster_of_speech_between_one_and_four():
    from mathula_tv import omnivoice_tts as ot

    assert [ot.copies_for(s) for s in (0, 15, 20, 21, 41, 64, 66, 80, 5000)] == [1, 1, 1, 2, 3, 4, 4, 4, 4]


def test_warming_wakes_the_voice_once_and_reports_the_copies_that_answered_and_does_nothing_for_another_voice(monkeypatch):
    from mathula_tv import dub_agent
    from mathula_tv import omnivoice_tts as ot

    asked = []
    monkeypatch.setattr(dub_agent, "post_with_retry", lambda url, headers, body, **kw: asked.append((url, body)) or {"instance": "only"})
    client = ot.OmniVoiceClient("https://voice.example", sleep=lambda s: None)
    monkeypatch.setattr(client, "_id_token", lambda: "t")
    said = []
    assert client.warm(1, progress=said.append) == ["only"] and len(asked) == 1 and asked[0][0].endswith("/v1/warm") and asked[0][1] == {"hold_s": 0.0} and "1 copy of the voice answered" in said[0]
    monkeypatch.setattr(dub_agent, "post_with_retry", lambda url, headers, body, **kw: (_ for _ in ()).throw(RuntimeError("down")))
    assert client.warm(2) == []                                                                       # a service that does not answer is not a reason to stop the job
    assert ot.warm_voice(600, environ={}) is None                                                     # not the OmniVoice voice: nothing to warm


def test_warming_goes_on_without_a_copy_that_never_answers(monkeypatch, tmp_path):
    """Three of four copies answer: the job goes on after a quiet spell, not after the whole patience (job 65015389, 2026-12-23)."""
    import itertools
    import threading
    import time
    from types import SimpleNamespace

    from mathula_tv import config, dub_agent
    from mathula_tv import omnivoice_scale as sc
    from mathula_tv import omnivoice_tts as ot

    number, lock, never = itertools.count(), threading.Lock(), threading.Event()

    def post(url, headers, body, **kw):
        with lock:
            mine = next(number)
        if mine == 3:
            never.wait(10)
        return {"instance": f"copy-{mine % 4}"}

    monkeypatch.setattr(dub_agent, "post_with_retry", post)
    monkeypatch.setattr(ot.OmniVoiceClient, "_id_token", lambda self, *a: "t")
    monkeypatch.setattr(ot, "WARM_QUIET_S", 0.3)
    monkeypatch.setattr(sc, "acquire", lambda *a, **k: 4)          # nothing is scaled and nothing released: no cloud in a test
    monkeypatch.setattr(sc, "release_if_stale", lambda *a, **k: False)
    monkeypatch.setattr(config, "load_settings", lambda: SimpleNamespace(work_dir=tmp_path))
    monkeypatch.setattr(ot, "release_voice", lambda: None)
    monkeypatch.setattr(ot, "copies_for", lambda seconds: 4)
    started = time.time()
    answered = ot.warm_voice(80, environ={"OMNIVOICE_URL": "https://voice.example"}, patience_s=8.0)
    never.set()
    assert answered == ["copy-0", "copy-1", "copy-2"] and time.time() - started < 4

def test_an_acronym_said_as_a_word_is_drawn_in_english_and_never_copied_from_the_speaker():
    from mathula_tv import omnivoice_tts as ot

    assert ot.spoken_acronyms_in("uxhumane ne-Dirco namhlanje, i-EFF ne-Saps.") == ["Dirco", "Saps"]          # EFF is spelled letter by letter: left as it is
    backend = ot.OmniVoiceTTSBackend.__new__(ot.OmniVoiceTTSBackend)
    backend.name_language, backend.name_languages, backend.name_language_default = False, {}, "zu"
    spoken = ("Mashaba", b"wav", 0.5)
    own = {"names": ["dirco", "mashaba"], "snippets": [spoken, ("Dirco", b"wav", 0.4)], "reps": 3, "seconds": 2.7, "pool": [spoken, ("Dirco", b"wav", 0.4)], "pool_names": ["dirco", "mashaba"]}
    primer = backend._with_acronyms(own, "uMashaba uxhumane ne-Dirco.")
    assert primer["snippets"] == [spoken, ("Dirco", None, 0.0)] and ot.has_tagged(primer) and not ot.tagged_only(primer)
    alone = ot.narrow_primer(primer, {"dirco"})
    reference = object()
    assert ot.tagged_only(alone) and backend.name_language_of(alone) == "en" and backend._name_ref(None, reference, alone) is reference
    backend.name_languages = {"dirco": "zu"}
    assert backend.name_language_of(alone) == "zu"          # the job's own tag wins
    assert backend._with_acronyms(None, "Akukho lutho lapha.") is None

def test_background_noise_costs_a_clip_and_a_noisy_one_is_named():
    from mathula_tv import omnivoice_tts as ot

    bank = ot.ReferenceBank.__new__(ot.ReferenceBank)
    clip = {"speaker": "A", "start": 1.0, "end": 9.0, "wps": 3.0, "confidence": 0.9, "gaps": 0, "text": "A whole sentence."}
    other = {**clip, "start": 20.0, "end": 28.0}
    levels = {1.0: 16.0, 20.0: 31.0}
    bank._pace, bank._candidates, bank.external = {}, [clip, other], []
    bank._quality = lambda c: {"snr_db": levels[c["start"]], "fluency": 1.0}
    assert bank._score(other) - bank._score(clip) == pytest.approx(ot.NOISE_WEIGHT * (ot.NOISE_CLEAN_DB - 16.0))          # alike but for the noise
    assert "16 dB" in bank.noise_note(1.0) and bank.noise_note(20.0) is None and bank.noise_note(99.0) is None
    bank._quality = lambda c: None          # nothing to measure with: no cost, no warning
    assert bank._noise_cost(clip) == 0.0 and bank.noise_note(1.0) is None
