from mathula_tv import native_dub, settled_words


def test_a_settled_word_wins_over_the_clips_own_choice_where_the_english_says_it():
    glossary = {"terms": [{"english": "Consul General", "kind": "role", "zulu": "uKhisilidi-Jikelele"}, {"english": "residents", "kind": "other", "zulu": "izakhamuzi"}],
                "do_not_translate": ["Eskom"], "register": {"formality": "formal", "address_form": "you", "tense_default": "past"}}
    out = settled_words.apply(glossary, "We met the Consul General about Rand Water and the residents.")
    terms = {t["english"]: t["zulu"] for t in out["terms"]}
    assert terms["Consul General"] == "inxusa elikhulu" and terms["residents"] == "izakhamuzi"
    assert "Rand Water" in out["do_not_translate"] and "Eskom" in out["do_not_translate"] and "DIRCO" not in out["do_not_translate"]
    assert native_dub._normalize_zulu_glossary(out)["terms"][0]["zulu"] == "inxusa elikhulu"


def test_an_invented_word_is_reported_with_what_to_write():
    found = settled_words.never_written("Ikonsulethi yaseNigeria noKhisilidi-Jikelele.")
    assert len(found) == 2 and "ihhovisi lenxusa" in found[0] and "inxusa elikhulu" in found[1]
    assert settled_words.never_written("Inxusa lifikile.") == []
