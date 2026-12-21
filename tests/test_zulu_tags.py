from mathula_tv import abbreviations, zulu_tags


def _flags(result: dict) -> dict:
    return {a["flag"]: a for a in result["alerts"]}


def test_a_relative_clause_with_a_copula_is_shown_with_the_noun_it_will_be_taken_to_describe() -> None:
    analyses = {
        "nemigwaqo": ["na[AdvPre]i[NPrePre][4]mi[BPre][4]gwaqo.3-4[NStem]"],
        "ongunobhala": ["o[RC][1]ngu[CopPre]u[NPrePre][1a]nobhala.1a-2a[NStem]", "o[RC][3]ngu[CopPre]u[NPrePre][1a]nobhala.1a-2a[NStem]"],
        "wesifundazwe": ["wa[PC][3]i[NPrePre][7]si[BPre][7]fundazwe.7-8[NStem]"],
    }
    result = zulu_tags.tag_sentence("nemigwaqo, ongunobhala wesifundazwe", analyses)
    alert = _flags(result)["relative_who_is"]
    assert alert["word"] == "ongunobhala" and alert["describes"] == "nemigwaqo"


def test_three_possessive_or_locative_words_in_a_row_are_a_chain_and_two_are_not() -> None:
    pc = lambda stem: [f"za[PC][8]{stem}[NStem]"]
    chain = zulu_tags.tag_sentence("izinqubo zethu zangaphakathi zenhlangano", {"izinqubo": ["i[NPrePre]nqubo[NStem]"], "zethu": pc("ithu"), "zangaphakathi": pc("phakathi"), "zenhlangano": pc("nhlangano")})
    assert _flags(chain)["stacked_links"]["words"] == ["zethu", "zangaphakathi", "zenhlangano"]
    two = zulu_tags.tag_sentence("izinqubo zethu zangaphakathi", {"izinqubo": ["i[NPrePre]nqubo[NStem]"], "zethu": pc("ithu"), "zangaphakathi": pc("phakathi")})
    assert "stacked_links" not in _flags(two)


def test_words_the_analyser_does_not_read_are_listed_but_names_and_prefixed_forms_never_are() -> None:
    analyses = {"kulezi": ["ku[LocPre]lezi[Dem]"], "ngoba": ["ngoba[Conj]"]}
    result = zulu_tags.tag_sentence("Kulezi zingxoxo uJulius nguMoshe yi-EFF ngoba", analyses)
    assert _flags(result)["no_parse"]["words"] == ["zingxoxo"]
    assert "no_parse" not in _flags(zulu_tags.tag_sentence("Kulezi uJulius", analyses))
    assert zulu_tags.tag_sentence("Kulezi zingxoxo", {})["alerts"] == []                     # no analyser: nothing is claimed about a word


def test_a_capital_locative_is_found_and_eff_eskom_and_ncp_are_not() -> None:
    assert _flags(zulu_tags.tag_sentence("EJohannesburg nino-MMC", {}))["capital_locative"]["words"] == ["EJohannesburg"]
    assert "capital_locative" not in _flags(zulu_tags.tag_sentence("EFF ne-ENCA Eskom English", {}))


def test_the_words_detail_gives_every_word_its_tags_and_marks_names_and_no_parse() -> None:
    result = zulu_tags.tag_sentence("Kulezi zingxoxo uJulius", {"kulezi": ["ku[LocPre]lezi[Dem]"]}, detail="words")
    assert [w["tags"] for w in result["words"]] == ["ku[LocPre]lezi[Dem]", "NO PARSE", "(name)"]


def test_sentences_are_split_where_the_planner_splits_them() -> None:
    assert zulu_tags.sentences_of("Uyini lowo mzabalazo? Kulezi zingxoxo. Liyini isu?") == ["Uyini lowo mzabalazo?", "Kulezi zingxoxo.", "Liyini isu?"]


def test_the_locative_prefix_is_written_in_lower_case_before_the_voice_speaks_it() -> None:
    out, changes = abbreviations.expand("EJohannesburg nino-MMC, ETshwane, EFF, Eskom, ENCA")
    assert out == "eJohannesburg nino-MMC, eTshwane, EFF, Eskom, ENCA" and len(changes) == 2


_AKUSONA = "a[HortPre]ku[SCHort][15]si[OC][7]on[VRoot]a[VT]"
_AKULONA = "a[HortPre]ku[SCHort][15]li[OC][5]on[VRoot]a[VT]"
_IGUNYA = "i[NPrePre][5]li[BPre][5]gunya.5-6[NStem]"
_ADV = "nga[AdvPre]impela[Adv]"


def test_a_negative_copula_whose_class_is_not_the_nouns_is_flagged_and_the_agreeing_one_is_not():
    wrong = zulu_tags.tag_sentence("Akusona ngempela igunya lethu.", {"akusona": [_AKUSONA], "ngempela": [_ADV], "igunya": [_IGUNYA]})
    flagged = [a for a in wrong["alerts"] if a["flag"] == "copula_class_mismatch"]
    assert len(flagged) == 1 and flagged[0]["words"] == ["Akusona", "igunya"] and flagged[0]["copula_class"] == "7" and flagged[0]["noun_class"] == "5"
    right = zulu_tags.tag_sentence("Akulona ngempela igunya lethu.", {"akulona": [_AKULONA], "ngempela": [_ADV], "igunya": [_IGUNYA]})
    assert not [a for a in right["alerts"] if a["flag"] == "copula_class_mismatch"]


def test_the_copula_only_looks_a_few_words_ahead_and_at_the_first_noun():
    far = zulu_tags.tag_sentence("Akusona a b c igunya.", {"akusona": [_AKUSONA], "igunya": [_IGUNYA]})
    assert not [a for a in far["alerts"] if a["flag"] == "copula_class_mismatch"]
    no_analysis = zulu_tags.tag_sentence("Akusona igunya.", {})
    assert not no_analysis["alerts"]
