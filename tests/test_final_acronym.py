from mathula_tv import final_acronym as fa


def test_a_sentence_that_ends_on_an_acronym_is_pointed_at_and_one_that_has_it_inside_is_not():
    assert fa.find("Phela mina ngikhulumela kuphela i-MK Party, hhayi i-EFF. Kodwa siyavuma.") == ["i-EFF"]
    assert fa.find("Kuzomele kuphendule i-EFF ngalokho, thina ngeke.") == []
    assert fa.find("Hhayi i-EFF, ngikhulumela kuphela i-MK Party.") == []                 # Party is a word
    assert fa.find("Sijabule ne-ANC. Ngiyabonga kakhulu.") == ["ne-ANC"]
    assert fa.find("Siyabonga i-NATO.") == []                                            # said as a word
    check = fa.check("Ngikhulumela i-MK Party, hhayi i-EFF.")
    assert check["flag"] == "sentence_ends_on_an_acronym" and fa.check("Siyabonga kakhulu.") is None


def test_a_vowel_initial_party_name_after_a_prefix_not_heard_to_work_is_pointed_at():
    # job 379b79a7 (2026-12-09): "isimo se-EFF" and "ze-EFF" lost their E; ne-, kwe-, kwi-, ku-, yi- were heard to work; ye-EFF was heard to swallow its E (2:28 of the same job)
    assert fa.weak_prefixes("obheka isimo se-EFF esifundazweni, ze-EFF nakuba, i-IFP") == ["se-EFF", "ze-EFF", "i-IFP"]
    assert fa.weak_prefixes("afana ne-EFF, kwi-EFF, ku-EFF, yi-EFF, i-ANC, i-MK Party, kwe-E-F-F") == []
    check = fa.weak_prefix_check("isimo se-EFF")
    assert check["flag"] == "vowel_acronym_after_a_weak_prefix" and check["evidence"] == ["se-EFF"] and fa.weak_prefix_check("Siyabonga kakhulu.") is None
