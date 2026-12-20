from __future__ import annotations

from mathula_tv import placed_view


def _english(*spans: tuple[float, float]) -> list[dict]:
    return [{"text": f"w{i}", "start": a, "end": b} for i, (a, b) in enumerate(spans)]


def test_a_silence_between_sentences_over_the_speaker_talking_is_dead_air_with_the_syllables_to_add():
    # the Zulu first sentence ends at 2.0 s, the second begins at 3.4 s (the English phrase that it answers): 1.4 s of silence while the speaker is saying words all the way through
    words = [{"span": 0, "start_s": 0.0, "end_s": 2.0}, {"span": 1, "start_s": 3.4, "end_s": 5.0}]
    english = _english((10.0, 10.5), (10.6, 11.2), (11.3, 11.9), (12.0, 12.6), (12.7, 13.3), (13.4, 14.0), (14.1, 14.7), (14.8, 15.0))
    found = placed_view.view(words, ["Sentence one.", "Sentence two."], [1.4], [3.4], english, 15.0, unit_syllables=36)
    assert found is not None
    assert len(found["sentences"]) == 2
    assert found["sentences"][0]["silence_after_s"] == 1.4
    assert found["sentences"][0]["over_speech_s"] > 1.2
    assert found["sentences"][0]["english_says"]
    assert found["dead_air"][0]["after_sentence"] == 1
    assert found["dead_air"][0]["syllables_to_add_to_sentence"]["n"] == 1
    assert found["dead_air"][0]["syllables_to_add_to_sentence"]["about"] >= 5
    assert found["dead_air_total_s"] > 1.2


def test_a_silence_where_the_speaker_is_quiet_too_is_not_dead_air():
    words = [{"span": 0, "start_s": 0.0, "end_s": 2.0}, {"span": 1, "start_s": 3.4, "end_s": 5.0}]
    english = _english((10.0, 11.9), (13.5, 15.0))          # the English speaker stops from 11.9 s to 13.5 s: the Zulu stops with him
    found = placed_view.view(words, ["a.", "b."], [1.4], [3.4], english, 15.0, unit_syllables=30)
    assert found is not None
    assert not found.get("dead_air")
    assert found["dead_air_total_s"] == 0.0


def test_the_tail_of_a_unit_that_ends_early_over_speech_is_reported_to_the_windows_end():
    words = [{"span": 0, "start_s": 0.0, "end_s": 2.0}, {"span": 1, "start_s": 2.5, "end_s": 4.0}]
    english = _english((10.0, 10.9), (11.0, 11.9), (12.0, 12.9), (13.0, 13.9), (14.0, 14.9), (15.0, 15.9))
    found = placed_view.view(words, ["a.", "b."], [0.0], [None], english, 16.0, unit_syllables=24)
    assert found is not None
    last = found["sentences"][-1]
    assert last["silence_to_window_end_s"] > 1.5
    assert found["dead_air"][-1]["after_sentence"].startswith("last")


def test_a_unit_with_too_few_english_words_has_no_view():
    assert placed_view.view([{"span": 0, "start_s": 0.0, "end_s": 1.0}], ["a."], [], [], _english((0.0, 0.5)), 2.0, 5) is None


def test_a_measurement_lays_the_unit_out_as_the_render_does_so_its_length_and_times_follow():
    import numpy as np
    from types import SimpleNamespace

    from mathula_tv.omnivoice_tts import OmniVoiceTTSBackend

    rate = 1000
    audio = np.zeros(int(4.5 * rate), dtype="float32")
    audio[0:2000] = 0.3                      # sentence 1 speaks 0.0-2.0 s
    audio[2500:4500] = 0.3                   # the voice's own 0.5 s gap, then sentence 2 speaks 2.5-4.5 s
    natural = {"words": [{"span": 0, "text": "a", "start_s": 0.0, "end_s": 2.0}, {"span": 1, "text": "b", "start_s": 2.5, "end_s": 4.5}],
               "sentences": [{"text": "a", "start_s": 0.0, "end_s": 2.0}, {"text": "b", "start_s": 2.5, "end_s": 4.5}]}
    stub = SimpleNamespace(anchor_blocks=450, block_targets=lambda group, spans, root: ([3.4], 9.0))          # the English phrase that sentence 2 answers begins 3.4 s after the speaker's first word
    placed, now = OmniVoiceTTSBackend._place_blocks(stub, {}, ["a", "b"], None, audio, rate, natural)
    assert abs(len(placed) / rate - 5.4) < 0.01                      # 0.9 s of silence added at the join
    assert now["words"][1]["start_s"] == 3.4 and now["sentences"][1]["start_s"] == 3.4 and now["sentences"][0]["start_s"] == 0.0
    assert now["placed"] is True
    untouched, same = OmniVoiceTTSBackend._place_blocks(SimpleNamespace(anchor_blocks=450, block_targets=lambda g, s, r: ([None], 9.0)), {}, ["a", "b"], None, audio, rate, natural)
    assert untouched is audio and same is natural
