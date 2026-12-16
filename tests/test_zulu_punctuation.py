from mathula_tv import zulu_grammar, zulu_punctuation as zp


def test_a_comma_straight_after_an_opening_word_is_flagged_and_a_closing_comma_is_not():
    assert [f["flag"] for f in zp.check("Kodwa, lokho akukona okwenzayo.")] == ["comma_after_opening_word"]
    assert zp.check("Kodwa lokho akukona okwenzayo. Uma kunjalo, kubonakala sengathi injongo yodwa.") == []
    assert zp.check("Njengoba ngichazile, i-IDAC, ngaleso sikhathi, yayiphenya izindaba.") == []


def test_a_comma_before_ukuthi_is_flagged_with_its_count():
    flags = zp.check("Umbuza, ukuthi ubudlelwano buyini.")
    assert flags and flags[0]["flag"] == "comma_before_complement" and "144,414" in flags[0]["note"]


def test_the_reference_carries_the_counts_and_is_part_of_the_grammar_reference():
    text = zp.render()
    assert "ISIZULU PUNCTUATION" in text and "5,267" in text and "kodwa 21.8%" in text and "ukuthi 0.7%" in text
    assert "ISIZULU PUNCTUATION" in zulu_grammar.reference()
