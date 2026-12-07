from mathula_tv import respelled_english as re_


def test_a_zulu_spelling_of_an_english_word_that_no_text_writes_is_shown_and_the_english_word_after_its_prefix_is_not():
    never = lambda form: False
    found = re_.find("Uwumsebenzi wephrophaganda.", "It is a work of propaganda.", never)
    assert [(f["token"], f["english"]) for f in found] == [("wephrophaganda", "propaganda")]
    assert re_.find("Uwumsebenzi we-propaganda.", "It is a work of propaganda.", never) == []                  # the English word as the speaker says it
    assert re_.find("Uwumsebenzi wephrophaganda.", "It is a work of propaganda.", lambda form: form == "wephrophaganda") == []          # real Zulu text writes it
    assert re_.find("Ngiyabonga kakhulu ngempela.", "It is a work of propaganda.", never) == []                 # nothing like it
    assert re_.find("Uwumsebenzi wephrophaganda.", "It is a work.", never) == []                                # the source does not say it
