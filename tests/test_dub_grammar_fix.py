from mathula_tv.dub_grammar_fix import apply_fixes


def _items():
    return [{"item_id": "u1", "zulu_text": "Ngifuna ukuveza ngalokho okwenziwe uMnyango Wezasekhaya. Ngo-2008 bahlukanise."},
            {"item_id": "u2", "zulu_text": "Lokhu kulungile futhi lokhu kulungile."}]


def test_a_grammar_finding_with_one_matching_phrase_is_put_in():
    grammar = {"u1": [{"kind": "grammar", "phrase": "okwenziwe uMnyango", "fix": "okwenziwe nguMnyango", "problem": "agent"}]}
    fixed, applied, left = apply_fixes(_items(), grammar)
    assert "okwenziwe nguMnyango Wezasekhaya" in fixed[0]["zulu_text"] and len(applied) == 1 and not left
    assert fixed[1] == _items()[1]                                                          # a unit with no finding is untouched
    assert _items()[0]["zulu_text"].count("nguMnyango") == 0                                # the input is not changed


def test_what_a_person_should_weigh_is_left_alone_and_says_why():
    grammar = {"u1": [{"kind": "fused", "phrase": "ngalokho", "fix": "x", "problem": ""},
                      {"kind": "grammar", "phrase": "Ngo-2008", "fix": "Ngo-2009", "problem": ""},          # a figure
                      {"kind": "grammar", "phrase": "zzz", "fix": "y", "problem": ""}],                    # not in the text
               "u2": [{"kind": "grammar", "phrase": "lokhu kulungile", "fix": "loko kulungile", "problem": ""}]}          # stands once in its own case... and "Lokhu" capital elsewhere
    fixed, applied, left = apply_fixes(_items(), grammar)
    why = {row["phrase"]: row["why"] for row in left}
    assert "fused" in why["ngalokho"] and "figure" in why["Ngo-2008"] and "0 times" in why["zzz"]
    assert fixed[0]["zulu_text"] == _items()[0]["zulu_text"]
    assert [a["unit"] for a in applied] == ["u2"]
