from __future__ import annotations

from mathula_tv import abbreviations
from mathula_tv.pronunciation import PronunciationDictionary, with_default_organisation_initialisms


def _spoken(text: str) -> str:
    dictionary = with_default_organisation_initialisms(PronunciationDictionary(dictionary_version="test-v1", language="zu-ZA", job_id="job-1", job_overrides=()))
    return dictionary.apply(text).tts_text


def test_a_three_digit_figure_after_a_prefix_is_said_as_english_number_words():
    # prod-w3 u-18: "abangu-119 ... abangu-115" went to the voice as digits (0.3 s each, heard as "95")
    assert _spoken("belinabavoti abangu-119 njalo. Kungazelelwe selinabantu abangu-115.") == "belinabavoti abangu-one-nineteen njalo. Kungazelelwe selinabantu abangu-one-fifteen."
    assert _spoken("angu-270") == "angu-two-seventy"
    assert _spoken("kuka-108") == "kuka-one-oh-eight"
    assert _spoken("angu-300") == "angu-three-hundred"
    assert _spoken("angu-999") == "angu-nine-ninety-nine"


def test_the_words_it_writes_are_a_figure_the_renderer_splits_from_its_prefix():
    figure = abbreviations.figure_split("abangu-one-nineteen")
    assert figure == ("abangu", ["one", "nineteen"])
    assert abbreviations.figure_split("kuka-one-oh-eight") == ("kuka", ["one", "oh", "eight"])
    text, groups = abbreviations.separate_stems("abangu-one-nineteen njalo")
    assert text.startswith("abangu one") and text.endswith("njalo")


def test_what_was_already_handled_is_left_as_it_was():
    assert _spoken("ezingu-19") == "ezingu-naynteen"                      # two digits: unchanged
    assert _spoken("abangu-80") == "abangu-eighty"
    assert _spoken("ngo-2024") == "ngo-twenty-twenty-four"                 # a year is not 202 and 4
    assert _spoken("ngo-1994") == "ngo-nineteen-ninety-four"
    assert _spoken("u-4,500") == "u-izinkulungwane ezine namakhulu amahlanu"          # a grouped amount keeps its own rule
    assert _spoken("ngo-9:30") == "ngo-nayn thethi"                        # a time
    assert _spoken("angu-1000") == "angu-1000"                            # four digits without a separator: as before
    assert _spoken("ku-100%") == "ku-one-hundred wamaphesenti"


def test_an_amount_of_money_of_three_digits_is_said_in_full_english_not_as_a_count():
    # job 66b33a83 0:18: "izigidi ezingama-286 zamarandi" was said "two-eighty-six", the way a count of votes is said; the listener heard the money wrong
    # 2026-12-19: money is said in English whole, "and" included ("omnivoice can pronounce english"); Gemini heard the old reading without its "and" and rated it 2-3 of 5, this one 4-5
    assert _spoken("imali engaphezu kwezigidi ezingama-286 zamarandi emanzini") == "imali engaphezu kwe-two-hundred-and-eighty-six million rand emanzini"
    assert _spoken("imali engaphezu kwe-R286 million emanzini") == "imali engaphezu kwe-two-hundred-and-eighty-six million rand emanzini"
    assert _spoken("izigidi ezingu-300 zamarandi") == "three-hundred million rand"
    assert _spoken("ngezigidi ezingu-28 zamaRandi") == "nge-twenty-eight million rand"
    assert _spoken("izigidi ezi-5 zamarandi") == "five million rand"
    assert _spoken("abangu-119") == "abangu-one-nineteen"                  # a count keeps the short reading


def test_a_figure_after_an_eight_letter_prefix_is_split_from_it_for_the_voice():
    # "ezingama-two-hundred-eighty-six" stayed one glued word: the prefix limit was seven letters
    text, groups = abbreviations.separate_stems("kwezigidi ezingama-two-hundred-eighty-six zamarandi")
    assert "ezingama two hundred eighty-six" in text
    text, groups = abbreviations.separate_stems("engaphezu kwe-two-hundred-and-eighty-six million rand emanzini")
    assert "kwe two hundred and eighty-six million rand" in text
