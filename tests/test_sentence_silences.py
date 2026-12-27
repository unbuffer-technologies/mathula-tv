from mathula_tv import sentence_dub as sd


def test_a_silence_while_the_speaker_talks_is_found_and_one_over_his_pause_is_not():
    english = [(0.0, 2.0), (2.1, 4.0), (4.2, 6.0), (9.0, 10.0)]          # talking 0-6, quiet 6-9, talking 9-10
    dub = [(0.1, 2.0), (4.5, 6.0), (9.0, 10.0)]
    assert [(a, z) for a, z, _ in sd.silences(dub, english)] == [(2.0, 4.5)]          # 6-9 is his own pause


def test_the_stretches_before_the_first_and_after_the_last_dubbed_word_count():
    found = sd.silences([(3.0, 4.0)], [(0.0, 8.0)])
    assert [(a, z, said) for a, z, said in found] == [(0.0, 3.0, 3.0), (4.0, 8.0, 4.0)]


def test_dubbed_words_are_placed_as_the_build_places_them():
    sheet = {"sentences": [{"words": [{"start": 5.0, "end": 6.0}], "choice": {"take": "t1", "shift": -0.5},
                            "takes": [{"id": "t1", "words": [{"start": 0.2, "end": 0.7}, {"start": 0.9, "end": 1.2}]}]},
                           {"words": [{"start": 8.0, "end": 9.0}], "choice": None}]}
    assert [(round(a, 2), round(z, 2), n) for a, z, n in sd.dub_words(sheet)] == [(4.5, 5.0, 1), (5.2, 5.5, 1), (8.0, 9.0, 2)]
