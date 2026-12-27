from mathula_tv import english_speed as es


def _clip(job, pace, words=60):
    """One speaker saying "people" and "go" at ``pace`` times the plain length."""
    out, t = [], 0.0
    for i in range(words):
        word, seconds = ("people", 0.30) if i % 2 else ("go", 0.15)
        out.append({"w": word, "s": t, "e": t + seconds / pace, "c": 0.9, "speaker": "s"})
        t += seconds / pace + 0.05
    return {"job": job, "words": out}


def test_the_middle_speaker_is_100_and_a_faster_one_is_over_it():
    table = es.build_table([_clip("a", 1.0), _clip("b", 1.0), _clip("c", 1.0)], {"people": 2, "go": 1})
    words = lambda pace: [{"text": w["w"], "start": w["s"], "end": w["e"], "score": 0.9} for w in _clip("x", pace, 20)["words"]]          # noqa: E731
    assert abs(es.speed(words(1.0), table, {})[0] - 100.0) < 0.5
    assert abs(es.speed(words(1.1), table, {})[0] - 110.0) < 0.5
    assert es.speed([], table, {}) == (None, 0)


def test_a_job_can_be_left_out_and_an_unsure_word_is_not_measured():
    table = es.build_table([_clip("a", 1.0), _clip("b", 2.0)], {}, exclude=("b",))
    assert table["clips"] == 1
    assert es.speed([{"text": "go", "start": 0.0, "end": 9.0, "score": 0.1}], table, {}) == (None, 0)


def test_words_are_aligned_a_turn_at_a_time_and_placed_in_the_clip():
    asked = []

    def align(text, audio, rate):
        asked.append(text)
        return [{"start": 0.15, "end": 0.4, "score": 0.8} for _ in text.split()]

    words = [{"text": "yes", "start": 1.0, "end": 1.3, "speaker": "a"}, {"text": "no", "start": 1.4, "end": 1.6, "speaker": "a"}, {"text": "why", "start": 1.7, "end": 2.0, "speaker": "b"}]
    timed = es.time_words([0.0] * 40000, 16000, words, align)
    assert asked == ["yes no", "why"] and timed[0]["start"] == 1.0 and timed[2]["speaker"] == "b"
