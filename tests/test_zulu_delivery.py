from mathula_tv import zulu_delivery as zd, zulu_grammar


def test_the_delivery_module_states_the_measured_pauses_and_is_part_of_the_reference():
    text = zd.render()
    assert "ISIZULU DELIVERY" in text and "comma 0.66 s" in text and "comma 0.34 s" in text and "71%" in text
    assert "kanye 64% of 36" in text and "ISIZULU DELIVERY" in zulu_grammar.reference()


def test_the_delivery_module_gives_no_quota_and_no_respelling_advice():
    text = zd.render().lower()
    assert "quota" not in text and "every " not in text.replace("every stretch", "")
    assert "no respelling" in text
