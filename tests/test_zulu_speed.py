from mathula_tv import zulu_speed as zs


def _recording(speaker, pace, kind="unscripted"):
    words, t = [], 0.0
    for i in range(40):
        word, seconds = ("abantu", 0.36) if i % 2 else ("uma", 0.16)
        words.append({"w": word, "s": t, "e": t + seconds / pace, "c": 0.9})
        t += seconds / pace + 0.05
    return {"speaker": speaker, "type": kind, "words": words}


def test_the_middle_speaker_of_the_kind_is_100():
    table = zs.build_table([_recording("a", 1.0), _recording("b", 1.0), _recording("c", 1.0), _recording("d", 0.8, "scripted")], "unscripted")
    words = lambda pace: [{"text": w["w"], "start": w["s"], "end": w["e"], "score": 0.9} for w in _recording("x", pace)["words"]]          # noqa: E731
    assert table["speakers"] == 3
    assert abs(zs.speed(words(1.0), table) - 100.0) < 0.5
    assert abs(zs.speed(words(1.15), table) - 115.0) < 0.6
    assert zs.speed([], table) is None


def test_the_normal_weight_a_second_leaves_the_pauses_out():
    one = _recording("a", 1.0)
    for w in one["words"][20:]:
        w["s"], w["e"] = w["s"] + 3.0, w["e"] + 3.0          # a three second silence in the middle
    assert abs(zs.weight_per_s([one]) - zs.weight_per_s([_recording("a", 1.0)])) < 0.2
