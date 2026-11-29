from __future__ import annotations

from mathula_tv import built_forms as bf

ANALYSES = {
    "useyiphini": ["u[SC][1]se[AuxVStem]e[SCSit][1]yi[CopPre]i[NPrePre][5]li[BPre][5]phini.5-6[NStem]"],
    "uyiphini": ["u[SC][1]yi[CopPre]i[NPrePre][5]li[BPre][5]phini.5-6[NStem]"],
    "ungumuntu": ["u[SC][1]ngu[CopPre]u[NPrePre][1]mu[BPre][1]ntu.1-2[NStem]"],
    "iphini": ["i[NPrePre][5]li[BPre][5]phini.5-6[NStem]"],
    "yiphini": ["yi[CopPre]i[NPrePre][5]li[BPre][5]phini.5-6[NStem]"],
    "ubuyile": ["u[SC][3]be[AuxVStem]u[SC][3]yil[VRoot]e[VTPerf]"],
    "umuntu": ["u[NPrePre][1]mu[BPre][1]ntu.1-2[NStem]"],
}


class Corpora:
    def __init__(self, counts):
        self.counts = counts

    def status(self, form):
        return {"corpus_count": self.counts.get(form, 0), "web_news": 0, "web_other": 0}


def ask(words):
    return {w: ANALYSES[w] for w in words if w in ANALYSES}


def test_an_auxiliary_and_a_copula_on_a_noun_is_built_and_a_short_copula_is_not():
    assert bf.is_built(ANALYSES["useyiphini"][0])
    assert not bf.is_built(ANALYSES["uyiphini"][0]) and not bf.is_built(ANALYSES["ungumuntu"][0])
    assert not bf.is_built(ANALYSES["ubuyile"][0])                                  # an auxiliary with a verb is not a noun with a stack
    assert bf.is_plain_noun(ANALYSES["iphini"][0]) and not bf.is_plain_noun(ANALYSES["yiphini"][0])


def test_the_noun_inside_a_built_word_is_the_longest_plain_noun_at_its_end():
    tails = ask(["iphini", "yiphini", "seyiphini"])
    assert bf.noun_inside("useyiphini", tails) == "iphini"
    assert bf.noun_inside("useyiphini", {}) is None


def test_a_built_word_is_shown_with_its_own_count_and_the_nouns():
    line, = bf.find("u-Omphile Maotwe we-EFF useyiphini lemeya, kanti uyiphini ungumuntu.", Corpora({"useyiphini": 5, "iphini": 1972}), ask)
    assert "“useyiphini” is the noun “iphini” with “usey” in front" in line and "written 5 times" in line and "the noun alone 1972 times" in line


def test_nothing_is_said_when_the_analyser_is_missing_or_no_word_is_built():
    assert bf.find("useyiphini lemeya", Corpora({}), lambda words: {}) == []
    assert bf.find("uyiphini ungumuntu", Corpora({}), ask) == []
    assert bf.find("", Corpora({}), ask) == []


def test_the_words_that_follow_a_noun_in_real_text_are_counted_across_the_corpora():
    from mathula_tv.naturalness import NgramIndex

    index = NgramIndex.build({"news": ["iphini lemeya. iphini lemeya. iphini likamengameli. umuntu omuhle."], "spoken": ["iphini lemeya. iphini lakhe."]})
    assert index.followers("iphini", 5) == [("lemeya", 3), ("likamengameli", 1), ("lakhe", 1)]
    assert index.followers("iphini", 1) == [("lemeya", 3)] and index.followers("nothing", 5) == []
    assert index.followers("iphini", 5, source="spoken") == [("lemeya", 1), ("lakhe", 1)]


def test_the_flag_shows_how_real_text_goes_on_after_the_noun():
    from mathula_tv.naturalness import NgramIndex

    index = NgramIndex.build({"news": ["iphini lemeya. iphini lemeya. iphini likamengameli."]})
    line, = bf.find("we-EFF useyiphini lemeya", Corpora({"useyiphini": 5, "iphini": 1972}), ask, index=index)
    assert "real text goes on after the noun with: iphini lemeya 2, iphini likamengameli 1" in line
    assert "real text goes on" not in bf.find("we-EFF useyiphini lemeya", Corpora({}), ask)[0]            # no index, no phrases: the rest of the line stands


def test_the_words_that_come_before_a_noun_in_real_text_are_counted_across_the_corpora():
    from mathula_tv.naturalness import NgramIndex

    index = NgramIndex.build({"news": ["waba iphini. waba iphini. ube iphini. umuntu omuhle."], "spoken": ["waba iphini. kanye iphini."]})
    assert index.preceders("iphini", 5)[0] == ("waba", 3) and set(index.preceders("iphini", 5)) == {("waba", 3), ("kanye", 1), ("ube", 1)}
    assert index.preceders("iphini", 1) == [("waba", 3)] and index.preceders("nothing", 5) == []
    assert set(index.preceders("iphini", 5, source="spoken")) == {("waba", 1), ("kanye", 1)}


def test_the_flag_shows_how_real_text_leads_into_the_noun_as_well_as_how_it_goes_on():
    from mathula_tv.naturalness import NgramIndex

    index = NgramIndex.build({"news": ["waba iphini lemeya. waba iphini lemeya. ube iphini likamengameli."]})
    line, = bf.find("we-EFF useyiphini lemeya", Corpora({"useyiphini": 5, "iphini": 1972}), ask, index=index)
    assert "real text leads into the noun with: waba iphini 2, ube iphini 1" in line
    assert "real text goes on after the noun with: iphini lemeya 2, iphini likamengameli 1" in line
    assert "leads into" not in bf.find("we-EFF useyiphini lemeya", Corpora({}), ask)[0]                        # no index: the rest of the line stands


def test_find_detailed_carries_the_counts_and_find_is_its_lines():
    details = bf.find_detailed("we-EFF useyiphini lemeya", Corpora({"useyiphini": 7, "iphini": 2033}), ask)
    assert [(d["word"], d["noun"], d["written"], d["noun_written"]) for d in details] == [("useyiphini", "iphini", 7, 2033)]
    assert bf.find("we-EFF useyiphini lemeya", Corpora({"useyiphini": 7, "iphini": 2033}), ask) == [details[0]["line"]]


def test_a_built_word_is_explained_by_a_choice_point_that_names_it_with_a_reason_or_by_the_approach_notes():
    point = {"unit": "u-01", "zulu": "useyiphini lemeya", "why": "the English says he is now the deputy", "evidence": "set aside the built-word flag"}
    assert bf.accounted("useyiphini", [point], "")
    assert not bf.accounted("useyiphini", [{**point, "why": ""}], "")                                 # a record with no reason explains nothing
    assert not bf.accounted("useyiphini", [{**point, "zulu": "iphini lemeya", "why": "short", "evidence": "", "english": ""}], "")
    assert bf.accounted("useyiphini", [], "kept useyiphini in u-01 because the English says now")
    assert not bf.accounted("useyiphini", None, "")


def test_a_built_word_with_se_is_shown_without_it_when_that_is_a_word_real_text_writes():
    line, = bf.find("we-EFF useyiphini lemeya", Corpora({"useyiphini": 7, "iphini": 2033, "uyiphini": 14}), ask)
    assert "without its “se-” (“now”) the same word is “uyiphini”, written 14 times" in line
    details = bf.find_detailed("we-EFF useyiphini lemeya", Corpora({"uyiphini": 14}), ask)
    assert details[0]["without_se"] == "uyiphini" and details[0]["without_se_written"] == 14


def test_no_without_se_form_is_offered_when_the_word_has_no_se_or_the_form_is_not_a_copula():
    only = {"useyiphini": ANALYSES["useyiphini"], "iphini": ANALYSES["iphini"]}                         # uyiphini unknown to the analyser: no form to offer
    assert "without its" not in bf.find("useyiphini lemeya", Corpora({}), lambda words: {w: only[w] for w in words if w in only})[0]
    assert bf._without_se_forms("kwakuwuhulumeni", ["kwa[SCPT][15]be[AuxVStem]ku[SC][15]wu[CopPre]u[NPrePre][1a]hulumeni.1a[NStem]"]) == []     # the past is not removed
    assert bf._without_se_forms("useyiphini", ANALYSES["useyiphini"]) == ["uyiphini"]


def test_the_note_no_longer_lets_the_english_license_a_built_word():
    assert "Keep the built word when it is common or when the English needs it" not in bf.NOTE
    assert "not a reason to keep one" in bf.NOTE
