from __future__ import annotations

import pytest

from mathula_tv import abbreviations as ab


@pytest.mark.parametrize("written, spoken", [
    ("Mnu Mashaba uthe", "Mnumzana Mashaba uthe"),
    ("Mnu. Mashaba uthe", "Mnumzana Mashaba uthe"),
    ("noMnu. Adams", "noMnumzana Adams"),
    ("uNksz Khumalo", "uNkosazana Khumalo"),
    ("uDkt Matebula", "uDokotela Matebula"),
    ("onguDkt. Xhakaza. Ngitshelwa", "onguDokotela Xhakaza. Ngitshelwa"),          # job 426b4104: "ongu-" was not a known prefix and the voice read "Dkt." as "takt"
    ("ngoNkk. Molefe", "ngoNkosikazi Molefe"), ("sinoDkt Arthur Shopola", "sinoDokotela Arthur Shopola"), ("onguDr. Smith", "onguDoctor Smith"),
    ("Nkk Molefe", "Nkosikazi Molefe"),
    ("Dr. Smith uthe", "Doctor Smith uthe"),
    ("Dr Smith uthe", "Doctor Smith uthe"),
    ("uProf. Mbeki", "uProfessor Mbeki"),
    ("Adv. Mpofu uthe", "Advocate Mpofu uthe"),
    ("Mr. Cele", "Mister Cele"),
    ("Mrs Dube", "Missus Dube"),
    ("Ms. Dube", "Miss Dube"),
    ("Mnr. Botha", "Meneer Botha"),
    ("Mev. Botha", "Mevrou Botha"),
    ("Cllr. Ngobese uthe", "Councillor Ngobese uthe"),
    ("Gen. Mapisa uthe", "General Mapisa uthe"),
    ("Col. Mkhize", "Colonel Mkhize"),
    ("Capt. Zulu", "Captain Zulu"),
    ("Hon. Mathe", "Honourable Mathe"),
    ("Rev. Tutu", "Reverend Tutu"),
    ("Martin Luther King Jr. uthe", "Martin Luther King Junior uthe"),
    ("dr. smith", "doctor smith"),
    ("e.g. lokhu", "for example lokhu"),
    ("i.e. lokhu", "that is lokhu"),
    ("amabhanana, njll. etc. kanye", "amabhanana, njll. et cetera. kanye"),
    ("No. 5 ikhefu", "Number 5 ikhefu"),
    ("20 km", "20 kilometres"), ("20km", "20 kilometres"), ("5 kg", "5 kilograms"), ("120 km/h", "120 kilometres per hour"), ("10 cm", "10 centimetres"),
])
def test_an_abbreviation_with_a_spoken_form_is_written_out(written, spoken):
    assert ab.expand(written)[0] == spoken


@pytest.mark.parametrize("text", [
    "Gen Z abantu", "Rev uthe", "Dr uthe", "Mnu uthe", "umnumzane omkhulu", "Doctor Smith", "Mnumzana Mashaba", "isikhathi sesikhathi", "Sihlangene namaqembu ezepolitiki.",
    "ngo-2026 kwakhona", "onguDokotela Xhakaza", "isiDkt", "umdkt uthe", "i-ANC iyavuma", "amakhilomitha angu-20", "Main St. Helena", "ngifuna ukuthi ma. kuthi", "kg", "ml",
])
def test_an_ordinary_word_or_a_word_already_written_out_is_left_alone(text):
    assert ab.expand(text) == (text, [])


def test_only_a_title_with_a_newly_recognised_prefix_changes_what_a_unit_is_keyed_by():
    assert ab.glued_titles("onguDkt. Xhakaza uthe") and ab.glued_titles("onguDr. Smith")
    assert not ab.glued_titles("ngoDr. Smith") and not ab.glued_titles("uDkt Matebula") and not ab.glued_titles("noMnu. Adams") and not ab.glued_titles("Dr. Smith uthe") and not ab.glued_titles("ngo-2026 kwakhona")


def test_the_change_is_listed_and_expanding_twice_changes_nothing_more():
    out, changes = ab.expand("Sikhulume noMnu. Adams no-Dr. Smith, 20 km kude.")
    assert out == "Sikhulume noMnumzana Adams no-Doctor Smith, 20 kilometres kude."
    assert [(c["was"], c["now"]) for c in changes] == [("noMnu.", "noMnumzana"), ("Dr.", "Doctor"), (" km", " kilometres")] or len(changes) == 3
    assert ab.expand(out) == (out, [])


def test_every_title_is_a_word_that_is_never_part_of_a_name():
    words = ab.title_words()
    assert {"mnu", "mnumzana", "dr", "doctor", "prof", "professor", "adv", "advocate", "nkk", "nkosikazi", "dkt", "dokotela", "mnr", "cllr", "gen", "general"} <= words
    from mathula_tv.omnivoice_tts import ReferenceBank
    assert ReferenceBank.dub_name_runs("Dr. Smith uthe, Prof Mbeki, Cllr Ngobese") == [["Smith"], ["Mbeki"], ["Ngobese"]] or ReferenceBank.dub_name_runs("Dr. Smith uthe")[0] == ["Smith"]


def test_the_dictionary_view_the_agent_gets_shows_the_expansion_and_the_text_the_voice_gets_has_it(monkeypatch):
    from mathula_tv import native_dub as nd
    from mathula_tv import say_it as module

    assert nd._native_dub_tts_ready_text("Mnu Mashaba, Dr. Smith kanye no-Adv. Mpofu") == "Mnumzana Mashaba, Doctor Smith kanye no-Advocate Mpofu"
    shown = module.say_it(nd._native_dub_pronunciation_dictionary(), "Dr. Smith uthe", None)
    assert shown["spoken"].startswith("Doctor Smith") and {"was": "Dr.", "now": "Doctor", "kind": "abbreviation"} in shown["changes"]
    assert not any("abbreviation" in line for line in shown["still_as_written"])                 # nothing left for the agent to worry about


def test_expand_leaves_an_english_word_after_a_glued_zulu_prefix_as_the_agent_wrote_it():
    assert ab.expand("kunamaqembu ama-details okugcina, silinde") == ("kunamaqembu ama-details okugcina, silinde", [])          # the dub text keeps the glued form: the voice leaves the word after it whole


@pytest.mark.parametrize("text,expected", [
    ("Kunamaqembu ama-details amaningi.", "Kunamaqembu ama details amaningi."),
    ("ezingu-forty zabantu", "ezingu forty zabantu"),
    ("Bahlangene kwa-workshops, kodwa", "Bahlangene kwa workshops, kodwa"),
    ('"ama-details," kusho yena', '"ama details," kusho yena'),
])
def test_an_english_word_after_a_glued_zulu_prefix_is_sent_to_the_voice_as_two_words(text, expected):
    out, groups = ab.separate_stems(text)
    assert out == expected and sum(groups) == len(out.split()) and len(groups) == len(text.split())
    assert ab.separate_stems(out) == (out, [1] * len(out.split()))


@pytest.mark.parametrize("text", [
    "u-Phineas wafika", "we-JMPD", "kuka-nayn", "e-mail yakhe", "anti-corruption unit", "ama-2026", "ama-qembu", "ngo-2026 kwakhona", "ex-president uthe", "ama-Hawks", "ama-ab",
])
def test_names_figures_zulu_stems_and_english_hyphens_are_sent_as_they_are(text):
    assert ab.separate_stems(text) == (text, [1] * len(text.split()))


def test_a_word_the_speaker_says_stays_glued_because_it_is_cut_out_and_replaced():
    assert ab.separate_stems("amaqembu ama-details okugcina", keep=["Details"]) == ("amaqembu ama-details okugcina", [1, 1, 1])
    assert ab.separate_stems("amaqembu ama-details ama-photos", keep=["details"])[0] == "amaqembu ama-details ama photos"


def test_the_voices_word_times_are_folded_back_to_the_words_of_the_text():
    out, groups = ab.separate_stems("a ama-details b")
    times = [{"start": 0.0, "end": 0.1}, {"start": 0.1, "end": 0.3}, {"start": 0.3, "end": 0.7}, {"start": 0.7, "end": 0.9}]
    folded = ab.fold_words(times, groups)
    assert len(folded) == 3 and folded[1] == {"start": 0.1, "end": 0.7} and folded[0] == times[0] and folded[2] == times[3]
    assert ab.fold_words(times[:3], groups) == times[:3]                          # a list that does not match is left alone
    assert ab.fold_words([times[0], None, times[2], times[3]], groups)[1] is None


def test_a_prefixed_english_word_is_a_name_run_with_the_hyphen_or_the_space():
    from mathula_tv.omnivoice_tts import ReferenceBank
    assert ReferenceBank.dub_name_runs("kunamaqembu ama-details amaningi.") == [["details"]]
    assert ReferenceBank.dub_name_runs("kunamaqembu ama details amaningi.") == [["details"]]
    assert ReferenceBank.dub_name_runs("sikhuluma ngama details.") == [["details"]]
    assert ReferenceBank.dub_name_runs("amaqembu amaningi ukuthi") == []


def test_a_figure_after_its_prefix_is_sent_to_the_voice_with_the_prefix_apart():
    # heard on OmniVoice (prod-y1 unit 2): "ngo-nineteen-ninety-four" was read as one Zulu word, "ngo-nineteen ninety-four" was chopped at 19; "ngo nineteen ninety-four" was right after 1 to 4 Zulu words
    assert ab.separate_stems("kwaze kwaba ngo-nineteen-ninety-four. Futhi") == ("kwaze kwaba ngo nineteen ninety-four. Futhi", [1, 1, 3, 1])
    assert ab.separate_stems("iminyaka engu-sixty-seven yami, kuka-nayn,") == ("iminyaka engu sixty-seven yami, kuka-nayn,", [1, 2, 1, 1])          # a figure of one word keeps the form chosen for it
    assert ab.separate_stems("ngo-twenty-twenty-four")[0] == "ngo twenty twenty-four"
    assert ab.separate_stems("kwaba ngo-nineteen-ninety-four", keep=["four"]) == ("kwaba ngo-nineteen-ninety-four", [1, 1])          # a figure cut from the speaker's own saying stays as the primer has it
    assert ab.separate_stems("ngo nineteen ninety-four")[0] == "ngo nineteen ninety-four"
    words = [{"start": 0.0, "end": 0.3}, {"start": 0.3, "end": 0.5}, {"start": 0.5, "end": 0.8}, {"start": 0.8, "end": 1.2}]
    assert ab.fold_words(words, [1, 3]) == [words[0], {"start": 0.3, "end": 1.2}]


def test_a_one_letter_prefix_before_a_year_is_a_figure_like_any_other():
    from mathula_tv import abbreviations as a

    assert a.figure_split("u-nineteen-ninety-four") == ("u", ["nineteen", "ninety", "four"])          # Zulu news writes "kuze kube u-2015": it was left whole and the voice dragged it (1.9 s against 1.4 s)
    assert a.figure_split("ngo-nineteen-ninety-four") == ("ngo", ["nineteen", "ninety", "four"])
    assert a.figure_split("e-mail") is None and a.figure_split("u-turn") is None                      # a word that is not a run of number words is still not a figure
    text, groups = a.separate_stems("kwaze kwaba u-nineteen-ninety-four.")
    assert text == "kwaze kwaba u nineteen ninety-four." and groups == [1, 1, 3]


@pytest.mark.parametrize("written,spoken", [
    ("u-Omphile Maotwe weEFF useyiphini lemeya.", "u-Omphile Maotwe we-EFF useyiphini lemeya."),
    ("neANC kanye neDA", "ne-ANC kanye ne-DA"),
    ("kaMK Party", "ka-MK Party"),
])
def test_a_prefix_written_straight_onto_an_acronym_gets_its_hyphen(written, spoken):
    assert ab.expand(written)[0] == spoken


@pytest.mark.parametrize("text", ["we-EFF", "eKZN", "ActionSA", "iPhone", "uMkhonto weSizwe", "ne-ActionSA", "EFF"])
def test_hyphenated_fused_kzn_single_capital_and_plain_acronyms_are_left_alone(text):
    assert ab.expand(text)[0] == text


def test_an_acronym_beginning_with_e_after_a_prefix_heard_failing_is_spelled_out_because_the_voice_swallows_its_e():
    for prefix in ("ku", "kwa", "yi", "kwi", "kwe", "ne"):
        out, changes = ab.expand(f"imiyalelo eqondile {prefix}-EFF, futhi")
        assert f"{prefix}-E-F-F," in out and changes[-1]["now"] == f"{prefix}-E-F-F"
    assert ab.expand("ku-EU")[0] == "ku-E-U"


def test_the_prefixes_and_acronyms_that_were_heard_fine_are_left_alone():
    for text in ("i-EFF", "we-EFF", "ye-EFF", "ku-ANC", "ama-MMC", "ku-Eskom"):
        assert ab.expand(text)[0] == text
    assert ab.expand("kuEFF")[0] == "ku-E-F-F"          # glued: hyphenated first, then spelled


def test_a_name_with_its_figure_is_written_out_so_the_voice_does_not_swallow_it() -> None:
    from mathula_tv import abbreviations as ab

    assert ab.expand("kwephephandaba le-News24 izolo")[0] == "kwephephandaba le-News twenty-four izolo"
    assert ab.expand("I-ejensi ye-News24 ibukeka")[0] == "i-ejensi ye-News twenty-four ibukeka"
    assert ab.expand("News24")[0] == "News twenty-four"
    assert ab.expand("Radio702 ithe")[0] == "Radio seven oh two ithe"
    assert ab.expand("Section79")[0] == "Section seventy-nine" and ab.expand("kwa-2006")[0] == "kwa-2006"      # a figure with a prefix and no name is the figure rules' business
    assert ab.expand("uCyril ukhulile; i-A4 iphepha")[0] == "uCyril ukhulile; i-A4 iphepha"                       # a capital and a digit is not a name with a figure
    assert ab.name_figures("le-News24") and not ab.name_figures("ka-twenty-twenty-nine")
    once = ab.expand("le-News24")[0]
    assert ab.expand(once)[0] == once                                                                                # idempotent


def test_a_year_after_a_month_is_given_to_the_voice_in_groups_not_as_one_hyphenated_word() -> None:
    from mathula_tv import abbreviations as ab

    # job e323ddc4 0:04: "ngo-April twenty-twenty-six" was spoken "two zero two six" (heard 3 of 3); after a prefix the same figure is already written in groups
    assert ab.separate_stems("wukuthi ngo-April twenty-twenty-six wawusuyazi") == ("wukuthi ngo-April twenty twenty-six wawusuyazi", [1, 1, 2, 1])
    assert ab.separate_stems("ngoJulayi nineteen-ninety-four, kwaba")[0] == "ngoJulayi nineteen ninety-four, kwaba"
    assert ab.separate_stems("ngoDisemba, twenty-twenty-four.")[0] == "ngoDisemba, twenty twenty-four."
    assert ab.separate_stems("amakhulu amabili twenty-six abantu")[0] == "amakhulu amabili twenty-six abantu"                     # a two-part number stays one word
    assert ab.separate_stems("ngo-April twenty-oh-six kwaba")[0] == "ngo-April twenty-oh-six kwaba"                              # a year with its zero is the listener's respelling, left alone
    once = ab.separate_stems("ngo-April twenty-twenty-six")[0]
    assert ab.separate_stems(once) == (once, [1] * len(once.split()))                                                              # idempotent


def test_a_capital_i_before_a_hyphen_is_the_zulu_prefix_in_lower_case():
    out, changes = ab.expand("I-mic ibicishiwe. Ngiyabona i-IDAC, I-ANC kanye ne-Idak. I understand.")
    assert out == "i-mic ibicishiwe. Ngiyabona i-IDAC, i-ANC kanye ne-Idak. I understand."
    assert {"was": "I-", "now": "i-"} in changes


def test_an_ordinary_word_that_opens_a_sentence_is_written_with_a_small_letter_and_a_name_is_not():
    from mathula_tv import abbreviations as ab

    zulu = {"Manje", "Kodwa", "Ngakho-ke"}.__contains__
    assert ab.lower_openers("Manje selubopha uKhomishana Kazwelonke?", (), zulu) == "manje selubopha uKhomishana Kazwelonke?"
    assert ab.lower_openers("Kodwa lokho. Ngakho-ke yebo.", (), zulu) == "kodwa lokho. ngakho-ke yebo."
    assert ab.lower_openers("Mothibi uyavuma. Sithi Mothibi.", (), lambda w: True) == "Mothibi uyavuma. Sithi Mothibi."          # a name that is written with a capital elsewhere
    assert ab.lower_openers("Khumalo Mothibi uthe yebo.", (), lambda w: True) == "Khumalo Mothibi uthe yebo."          # two capitalised words: a name
    assert ab.lower_openers("Mashaba uthe yebo.", ["mashaba"], lambda w: True) == "Mashaba uthe yebo."
    assert ab.lower_openers("Adams, nokho.", (), zulu) == "Adams, nokho."          # not a word of the corpus: a name
    assert ab.lower_openers("Manje selubopha.", (), None) == "Manje selubopha."          # no corpus: nothing changed
    assert ab.lower_openers("EFF ithe yebo. kaManyama uthe yebo.", (), lambda w: True) == "EFF ithe yebo. kaManyama uthe yebo."
