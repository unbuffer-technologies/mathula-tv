from mathula_tv import omnivoice_tts as ot


def test_a_fill_cluster_ends_at_a_question_when_asked():
    spans = ["Kungani lokhu kwayekwa?", "Siphenya kokubili izikhulu.", "Ukuze siqonde kahle."]
    gaps = [100, 100]
    merged, _ = ot.merge_spans(spans, gaps, 99, break_after_question=True)
    assert merged == ["Kungani lokhu kwayekwa?", "Siphenya kokubili izikhulu. Ukuze siqonde kahle."]
    plain, _ = ot.merge_spans(spans, gaps, 99)
    assert len(plain) == 1


def test_a_sentence_before_a_question_still_joins_it():
    merged, _ = ot.merge_spans(["Nikweletwa malini.", "Kungani kwayekwa?"], [100], 99, break_after_question=True)
    assert merged == ["Nikweletwa malini. Kungani kwayekwa?"]
