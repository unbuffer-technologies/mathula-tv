import numpy as np

from mathula_tv import word_response as wr


def rows(*pairs):
    return [{"word": w, "conf": c, "dur": d} for w, c, d in pairs]


def test_a_word_resolved_at_the_natural_draw_is_clear_and_one_that_opens_says_where():
    answer = wr.response([
        {"percent": 30, "words": rows(("ukuthi", 0.99, 0.28), ("buyini", 1.0, 0.5), ("benu", 0.81, 0.22))},
        {"percent": 0, "words": rows(("ukuthi", 0.83, 0.26), ("buyini", 1.0, 0.4), ("benu", 0.80, 0.2))},
        {"percent": 40, "words": rows(("ukuthi", 0.99, 0.26), ("buyini", 1.0, 0.56), ("benu", 0.97, 0.24))},
    ])
    by = {w["word"]: w for w in answer["words"]}
    assert by["buyini"]["verdict"] == "clear" and "only makes it slower" in by["buyini"]["say"]
    assert by["ukuthi"]["verdict"] == "opens" and by["ukuthi"]["opens_at"] == 30
    assert by["benu"]["verdict"] == "opens" and by["benu"]["opens_at"] == 40
    assert answer["opens_by"] == 40 and answer["heard"] == [0, 30, 40]


def test_a_word_that_no_version_resolves_is_said_to_need_time_of_its_own():
    answer = wr.response([
        {"percent": 0, "words": rows(("Umbuza", 0.83, 0.4))},
        {"percent": 30, "words": rows(("Umbuza", 0.85, 0.46))},
    ])
    word = answer["words"][0]
    assert word["verdict"] == "stays_low" and answer["stays_low"] == ["Umbuza"]


def test_with_only_the_natural_draw_heard_an_unclear_word_is_unknown_not_judged():
    answer = wr.response([{"percent": 0, "words": rows(("wami", 0.58, 0.14), ("ngoba", 1.0, 0.18), ("x", None, None))}])
    verdicts = [w["verdict"] for w in answer["words"]]
    assert verdicts == ["unknown", "clear", "unmeasured"]
    assert wr.response([])["words"] == []


def test_word_rows_reads_the_place_length_loudness_and_confidence_of_each_word():
    rate = 16000
    audio = np.zeros(rate, dtype=np.float32)

    def align(text, samples, sample_rate):
        return [{"start": 0.10, "end": 0.30, "score": 0.9712}, None]

    def track(samples, sample_rate):
        return np.zeros(100), np.full(100, -24.0)

    got = wr.word_rows("ukuthi 5", audio, rate, align, track)
    assert got[0] == {"word": "ukuthi", "start": 0.1, "end": 0.3, "dur": 0.2, "conf": 0.97, "loud": -24.0}
    assert got[1] == {"word": "5", "conf": None}
