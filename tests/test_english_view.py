from mathula_tv import english_view


def test_clause_and_aside_commas_go_but_list_and_figure_commas_stay(monkeypatch):
    monkeypatch.delenv("MATHULA_ENGLISH_COMMAS", raising=False)
    plain = english_view.plain
    assert plain("With ActionSA, a six-year-old party, we've now brought in a new discourse.") == "With ActionSA a six-year-old party we've now brought in a new discourse."
    assert plain("all the areas, because as mayor") == "all the areas because as mayor"
    assert plain("honestly, they came, but we stayed") == "honestly they came but we stayed"
    assert plain("in Johannesburg, Tshwane, Ekurhuleni and Cape Town") == "in Johannesburg, Tshwane, Ekurhuleni and Cape Town"          # items of a list of names stay apart
    assert plain("R4,500 and 2,5 million, 40 percent") == "R4,500 and 2,5 million, 40 percent"
    assert plain('"Yes," she said') == '"Yes" she said'
    assert plain("no commas here.") == "no commas here."
    assert plain("") == "" and plain(None) == ""


def test_the_transcribed_english_can_be_shown_for_a_comparison(monkeypatch):
    monkeypatch.setenv("MATHULA_ENGLISH_COMMAS", "1")
    assert english_view.plain("honestly, they came") == "honestly, they came"
