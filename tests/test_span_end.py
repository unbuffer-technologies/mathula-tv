from mathula_tv import omnivoice_tts


def test_a_sentence_is_its_own_span_even_when_the_next_one_opens_in_small_letters():
    spans, _ = omnivoice_tts.to_spans(["Lolu daba ludinga ukuxoxwa kabanzi. ngiphinde ngamangala kakhulu kulokhu. lokho kuyaphazamisa impela."])
    assert len(spans) == 3


def test_a_hold_written_as_an_ellipsis_does_not_cut_the_sentence():
    spans, _ = omnivoice_tts.to_spans(["Lolu daba lwethu olukhulu... ludinga ukuxoxwa kabanzi."])
    assert len(spans) == 1


def test_sentences_that_arrive_as_separate_pieces_are_not_glued_and_a_piece_cut_mid_sentence_is():
    spans, gaps = omnivoice_tts.to_spans(["Lolu daba ludinga ukuxoxwa kabanzi.", "Ngiphinde ngamangala kakhulu kulokhu.", "lokho kuyaphazamisa impela."])
    assert len(spans) == 3 and len(gaps) == 2
    spans, _ = omnivoice_tts.to_spans(["Ngiphinde ngamangala ukuthi", "isikhulu singafika lapha singashongo."])
    assert len(spans) == 1
