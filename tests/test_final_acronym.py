from mathula_tv import final_acronym as fa


def test_a_sentence_that_ends_on_an_acronym_is_pointed_at_and_one_that_has_it_inside_is_not():
    assert fa.find("Phela mina ngikhulumela kuphela i-MK Party, hhayi i-EFF. Kodwa siyavuma.") == ["i-EFF"]
    assert fa.find("Kuzomele kuphendule i-EFF ngalokho, thina ngeke.") == []
    assert fa.find("Hhayi i-EFF, ngikhulumela kuphela i-MK Party.") == []                 # Party is a word
    assert fa.find("Sijabule ne-ANC. Ngiyabonga kakhulu.") == ["ne-ANC"]
    assert fa.find("Siyabonga i-NATO.") == []                                            # said as a word
    check = fa.check("Ngikhulumela i-MK Party, hhayi i-EFF.")
    assert check["flag"] == "sentence_ends_on_an_acronym" and fa.check("Siyabonga kakhulu.") is None
