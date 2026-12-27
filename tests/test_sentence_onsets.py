from mathula_tv import sentence_onsets as so


def _english():
    return [{"text": t, "start": a, "end": a + 0.4} for t, a in [("Now", 1.0), ("the", 1.4), ("debt", 1.8), ("We", 3.0), ("wrote", 3.4), ("again", 9.0)]]


def test_the_answer_becomes_seconds_after_the_first_word_and_is_kept(tmp_path):
    asked = []
    ask = lambda prompt: asked.append(prompt) or [3, 5]
    spans = ["Sikhuluma ngesikweletu.", "Sibhalile.", "Futhi sibhalile."]
    assert so.targets(spans, _english(), tmp_path, ask) == [2.0, 8.0]
    assert so.targets(spans, _english(), tmp_path, ask) == [2.0, 8.0] and len(asked) == 1          # the measurement and the finish get the same answer
    assert "/ [3] We" in asked[0] and "S3: Futhi sibhalile." in asked[0]


def test_an_answer_that_cannot_be_used_leaves_the_aligners_targets(tmp_path):
    spans = ["Sikhuluma ngesikweletu.", "Sibhalile.", "Futhi sibhalile."]
    for bad in ([3], [5, 3], [3, 40], [0, 3], "3,5", None):
        assert so.targets(spans, _english(), tmp_path, lambda prompt, bad=bad: bad) is None

    def broken(prompt):
        raise RuntimeError("no network")

    assert so.targets(spans, _english(), tmp_path, broken) is None
    assert so.targets(spans[:1], _english(), tmp_path, broken) is None
