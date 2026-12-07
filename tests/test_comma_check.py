import pytest

from mathula_tv import comma_check as cc


@pytest.fixture(autouse=True)
def _held_pauses_machinery_on(monkeypatch, request):
    """The production default copies no held pause of the speaker's (COPY_HELD_PAUSES False, user 2026-12-04); these tests exercise the machinery itself."""
    if "default" not in request.node.name:
        monkeypatch.setattr(cc, "COPY_HELD_PAUSES", True)


def _words(*spec):
    """(text, start_s, end_s) -> the recogniser's word rows."""
    return [{"text": t, "start": s, "end": e} for t, s, e in spec]


# "Indeed, Ayanda, hopefully we will ..." as the source speaker said it: no pause on either side of the name; a real pause after "will get answers."
HEARD = _words(("Indeed,", 0.0, 0.4), ("Ayanda,", 0.4, 0.9), ("hopefully", 0.9, 1.4), ("we", 1.4, 1.5), ("will", 1.5, 1.7), ("get", 1.7, 1.9), ("answers.", 1.9, 2.4),
               ("Nokho", 2.9, 3.3), ("it", 3.3, 3.4), ("was", 3.4, 3.5), ("interesting", 3.5, 4.2))


def test_a_comma_beside_a_name_the_speaker_ran_into_the_words_round_it_is_reported():
    found = cc.comma_check("Impela, Ayanda, sethemba sizozithola izimpendulo.", HEARD, 0, 4300)
    assert found and found["commas"] == 2
    said = " ".join(found["commas_where_the_speaker_did_not_pause"])
    assert "Ayanda" in said and "no pause before" in said and "no pause after" in said and "0.00 s" in said


def test_a_name_inside_a_clause_is_not_a_name_of_address_so_its_comma_is_not_reported():
    heard = _words(("so", 0.0, 0.3), ("General", 0.3, 0.7), ("Mkhwanazi", 0.7, 1.2), ("who", 1.2, 1.4))
    assert cc.comma_check("ababesekela uJenene Mkhwanazi, okwakumele nabo babandakanywe", heard, 0, 1400) is None          # a clause comma, not a vocative


def test_a_comma_where_the_speaker_really_paused_is_left_alone_and_a_unit_without_commas_has_nothing_to_report():
    heard = _words(("Mfundo", 0.0, 0.5), ("it", 1.2, 1.3), ("seemed", 1.3, 1.8))              # a real 0.7 s pause after the name
    assert cc.comma_check("Mfundo, kubonakale", heard, 0, 1800) is None
    assert cc.comma_check("Impela Ayanda sethemba", HEARD, 0, 4300) is None


def test_a_stretch_with_far_more_commas_than_the_speaker_had_pauses_is_flagged_as_over_punctuated():
    heard = _words(*[(f"w{i}", i * 0.3, i * 0.3 + 0.28) for i in range(40)])                    # 40 words spoken straight through: no pause
    text = "a, b, c, d, e, f, g, h, i."
    found = cc.comma_check(text, heard, 0, 12000)
    assert found and found["commas"] == 8 and "over_punctuated" in found and "0 pauses" in found["over_punctuated"]


def test_the_prefix_before_a_name_is_grammar_and_a_name_the_recogniser_spelt_its_own_way_still_matches():
    heard = _words(("so", 0.0, 0.3), ("Kenny", 0.3, 0.7), ("Mpanga", 0.7, 1.2), ("has", 1.2, 1.5))
    found = cc.comma_check("Kulungile, noKenny Maphanga, siyabonga", heard, 0, 1500)
    assert found and any("Kenny" in x or "Maphanga" in x for x in found["commas_where_the_speaker_did_not_pause"])


def test_the_english_is_shown_with_the_pauses_the_speaker_really_took():
    english = "Indeed, Ayanda, hopefully we will get answers. Nokho it was interesting"
    assert cc.phrased(english, HEARD, 0, 4300) == "Indeed, Ayanda, hopefully we will get answers. |0.5s| Nokho it was interesting"          # 0.5 s after "answers."; none round Ayanda
    short = _words(("a", 0.0, 0.2), ("b", 0.5, 0.7), ("c", 0.75, 0.9))
    assert cc.phrased("a b c", short, 0, 900) == "a |0.3s| b c"                                  # 0.3 s: a pause worth showing; 0.05 s: none


def test_a_draft_is_checked_while_it_is_a_draft_by_finding_where_its_english_was_said():
    clip = HEARD + _words(("Next", 6.0, 6.4), ("topic", 6.4, 6.9), ("please", 6.9, 7.3))
    assert cc.locate("Indeed Ayanda hopefully we will get answers", clip) == (0, 2400)
    assert cc.locate("something entirely different was said here", clip) is None
    said = cc.draft_check("Impela, Ayanda, sethemba sizozithola izimpendulo.", "Indeed, Ayanda, hopefully we will get answers.", clip)
    assert said and "Ayanda" in said[0]
    assert cc.draft_check("Impela Ayanda sethemba sizozithola izimpendulo.", "Indeed, Ayanda, hopefully we will get answers.", clip) == []


def test_a_clip_of_several_speakers_is_a_conversation_and_one_speaker_is_not():
    talk = cc.conversation([{"speaker_id": "SPEAKER_00"}, {"speaker_id": "SPEAKER_01"}, {"speaker_id": "SPEAKER_02"}, {"speaker_id": "SPEAKER_00"}])
    assert talk["speakers"] == 3 and talk["turn_order"] == ["SPEAKER_00", "SPEAKER_01", "SPEAKER_02", "SPEAKER_00"] and "conversation between 3 people" in talk["note"]
    assert cc.conversation([{"speaker_id": "SPEAKER_00"}, {"speaker_id": "SPEAKER_00"}]) is None


def _held(text, before, after_gap, after_text="Masemola."):
    """One English sentence said straight through, a pause of ``after_gap`` s, then its last word."""
    spec, t = [], 0.0
    for word in before.split():
        spec.append((word, t, t + 0.3))
        t += 0.3
    t += after_gap
    spec.append((after_text, t, t + 0.5))
    return cc.comma_check(text, _words(*spec), 0, int((t + 0.5) * 1000) + 50)


ENGLISH_BEFORE = "we know Dumisani Khumalo and Nhlanhla Mkhwanazi who was the big catch as well as"
ZULU_NO_PAUSE = "Ubale uDumisani Khumalo noNhlanhla Mkhwanazi, okuthiwa nguyena ababefuna kakhulu, kanye noFannie Masemola."


def test_a_pause_the_speaker_held_inside_a_sentence_is_reported_when_the_zulu_runs_straight_on():
    found = _held(ZULU_NO_PAUSE, ENGLISH_BEFORE, 1.4)
    assert found and "pauses_the_speaker_held_that_the_dub_does_not" in found
    said = " ".join(found["pauses_the_speaker_held_that_the_dub_does_not"])
    assert "as well as" in said and "1.4 s" in said and "~pause1400" in said


def test_a_pause_marker_of_that_length_at_the_place_satisfies_the_check_and_a_short_marker_does_not():
    assert _held("Ubale uDumisani Khumalo noNhlanhla Mkhwanazi, okuthiwa nguyena ababefuna kakhulu, kanye ~pause1400 noFannie Masemola.", ENGLISH_BEFORE, 1.4) is None
    short = _held("Ubale uDumisani Khumalo noNhlanhla Mkhwanazi, okuthiwa nguyena ababefuna kakhulu, kanye ~pause400 noFannie Masemola.", ENGLISH_BEFORE, 1.4)
    assert short and "pauses_the_speaker_held_that_the_dub_does_not" in short


def test_a_pause_shorter_than_eight_tenths_of_a_second_is_not_held_against_the_zulu():
    assert _held(ZULU_NO_PAUSE, ENGLISH_BEFORE, 0.6) is None


def test_a_pause_at_a_sentence_end_needs_a_marker_because_omnivoice_leaves_only_0_44_s_after_a_full_stop():
    words = _words(("It", 0.0, 0.3), ("ended.", 0.3, 0.8), ("Then", 2.1, 2.4), ("more", 2.4, 2.8))     # a 1.3 s pause after the full stop
    found = cc.comma_check("Kwaphela. Bese kuqhubeka", words, 0, 2850)
    assert found and "~pause1300" in " ".join(found["pauses_the_speaker_held_that_the_dub_does_not"]) and "0.44 s" in " ".join(found["pauses_the_speaker_held_that_the_dub_does_not"])
    assert cc.comma_check("Kwaphela. ~pause1300 Bese kuqhubeka", words, 0, 2850) is None
    short = _words(("It", 0.0, 0.3), ("ended.", 0.3, 0.8), ("Then", 1.3, 1.6), ("more", 1.6, 2.0))     # a 0.5 s pause: below the 0.8 s that counts as held
    assert cc.comma_check("Kwaphela. Bese kuqhubeka", short, 0, 2050) is None


def test_the_full_stop_that_ends_the_sentence_does_not_stand_in_for_a_pause_the_speaker_held_before_its_last_words():
    found = _held(ZULU_NO_PAUSE, ENGLISH_BEFORE, 1.2)                      # a 1.2 s pause before "Masemola"; the Zulu's stop comes after it
    assert found and "1.2 s" in " ".join(found["pauses_the_speaker_held_that_the_dub_does_not"])



LONG_ZULU = ("Ubale uDumisani Khumalo noNhlanhla Mkhwanazi okuthiwa nguyena ababefuna kakhulu emhlabeni wonke jikelele ngenxa yamacala amaningi abawenzile phambilini nabanye abantu "
             "abaningi abaphethe amabhizinisi amakhulu futhi abaziwayo ezindaweni eziningi zombuso nezinkampani zangasese ezisebenza eduze nemikhakha yezokuphepha yezwe lonke kanye noFannie Masemola.")


def _at(text, fraction, marker):
    """The text with ``marker`` put after the first word that ends past ``fraction`` of its length."""
    i = text.index(" ", int(fraction * len(text)))
    return text[:i] + " " + marker + text[i:]


def test_a_marker_a_little_way_from_the_proportional_place_answers_the_pause_in_a_long_retold_sentence(monkeypatch):
    # the speaker held 1.4 s after "...as well as"; the Zulu puts its ~pause1400 about 15% of the sentence earlier because the word order differs
    near = _at(LONG_ZULU, 0.74, "~pause1400")                                                    # 0.74 of the sentence: the speaker's pause falls near 0.89
    monkeypatch.setattr(cc, "NEAR_FRACTION", 0.0)
    assert _held(near, ENGLISH_BEFORE, 1.4)                                                      # the old window (35 letters) called it missing
    monkeypatch.setattr(cc, "NEAR_FRACTION", 0.2)
    assert _held(near, ENGLISH_BEFORE, 1.4) is None
    assert _held(_at(LONG_ZULU, 0.2, "~pause1400"), ENGLISH_BEFORE, 1.4)                         # a marker far from the place still does not answer it
    assert _held(LONG_ZULU, ENGLISH_BEFORE, 1.4)                                                 # nor does no marker at all


def test_one_silence_cannot_answer_two_pauses_the_speaker_held():
    english = "we know Dumisani Khumalo and Nhlanhla Mkhwanazi who was the big catch as well as"
    spec, t = [], 0.0
    held_after = {english.split().index("catch"), len(english.split()) - 1}                       # after "catch" and after the last word: two held pauses of 1.2 s, three words apart
    for n, word in enumerate(english.split()):
        spec.append((word, t, t + 0.3))
        t += 0.3 + (1.2 if n in held_after else 0.0)
    spec.append(("Masemola.", t, t + 0.5))
    words, end = _words(*spec), int((t + 0.5) * 1000) + 50
    one = _at(LONG_ZULU, 0.83, "~pause1200")                                                     # within reach of both pauses (about 0.77 and 0.89 of the sentence)
    assert cc.comma_check(one, words, 0, end)                                                    # one silence for two pauses: one is still missing
    two = _at(_at(LONG_ZULU, 0.77, "~pause1200"), 0.9, "~pause1200")
    assert cc.comma_check(two, words, 0, end) is None


def test_a_comma_between_a_name_of_address_and_the_next_name_is_never_called_unspoken():
    # job 33294c3d: the anchor ran "Kenny, Vusimuzi Matlala" together, check_text said "no pause", the agent dropped the comma and the dub read "Kenny uVusimuzi" as one person
    words = _words(("Kenny,", 3.5, 3.9), ("Vusimuzi", 3.9, 4.6), ("Matlala", 4.6, 5.2), ("testifying", 5.2, 5.9))
    assert cc.comma_check("Kheni, uVusimuzi Matlala ufakaza", words, 3000, 6000) is None
    assert cc.comma_check("Siyabonga Kenny, ufakaza namuhla", words, 3000, 6000)                 # a comma after a name before a plain word is still checked


# job 105f8a7b, second speaker: "... and so you know until we can have that conversation": the recogniser times a drawn-out "and" as one 1.4 s word with no silence after it
STALL = _words(("I", 0.0, 0.2), ("never", 0.2, 0.5), ("did", 0.5, 0.7), ("and", 0.7, 2.1), ("so", 2.1, 2.4), ("you", 2.4, 2.6), ("know", 2.6, 2.9), ("until", 2.9, 3.4), ("we", 3.4, 3.5),
               ("can", 3.5, 3.6), ("have", 3.6, 3.8), ("that", 3.8, 3.9), ("conversation", 3.9, 4.6))
ZULU_STALL = "Angikwenzanga kodwa ngakho kuze kube yilapho siba naleyo ngxoxo."


def test_a_word_the_speaker_dragged_out_is_detected_but_is_not_a_pause_the_dub_copies():
    assert cc.stretch_hold(STALL[3]) > 0.9                                     # "and" said in 1.4 s: about a second beyond the 0.45 s a syllable needs
    assert cc.hold_after(STALL, 3) == 0.0                                      # a stall is the speaker's struggle to deliver the speech, not phrasing: the dub does not copy it (user, 2026-12-04)
    assert cc.stretch_hold(STALL[4]) == 0.0 and cc.stretch_hold(STALL[12]) == 0.0      # ordinary words, and a slow long one ("conversation", 0.7 s for 4 syllables)
    assert cc.hold_after(STALL, len(STALL) - 1) is None


def test_a_stall_inside_a_word_is_not_reported_as_a_held_pause():
    assert cc.comma_check(ZULU_STALL, STALL, 0, 4700) is None


def test_the_english_is_shown_without_a_mark_after_a_stalled_word():
    shown = cc.phrased("I never did and so you know until we can have that conversation", STALL, 0, 4700)
    assert "and |" not in (shown or "") and "so you know" in (shown or "")


def test_a_fast_run_of_words_has_no_hold():
    quick = _words(*[(w, i * 0.25, i * 0.25 + 0.25) for i, w in enumerate("we can have that conversation now and we will".split())])
    assert all(cc.stretch_hold(w) == 0.0 for w in quick)


def test_a_real_silence_inside_a_sentence_is_still_a_held_pause_but_a_stall_is_not():
    silent = [dict(w) for w in STALL]
    silent[3] = {**silent[3], "end": 0.9}                                                      # "and" said at its own speed ...
    for i in range(4, len(silent)):
        silent[i] = {**silent[i], "start": silent[i]["start"] - 0.5, "end": silent[i]["end"] - 0.5}
    gap = cc.comma_check(ZULU_STALL, [{**w, "start": w["start"] + (1.5 if i >= 4 else 0.0), "end": w["end"] + (1.5 if i >= 4 else 0.0)} for i, w in enumerate(silent)], 0, 6200, lambda e, z: [(1, 0), (12, len(z) - 1)])
    assert gap and "~pause" in " ".join(gap["pauses_the_speaker_held_that_the_dub_does_not"])      # 1.5 s of real silence is phrasing the speaker took: still reported


def test_by_default_the_speakers_held_pauses_are_not_reported_so_the_agent_never_copies_them():
    assert cc.COPY_HELD_PAUSES is False
    two_sentences = "Angikwenzanga lutho nakancane kodwa. Ngakho kuze kube yilapho siba naleyo ngxoxo."
    long_gap = [dict(w) for w in STALL]
    for i in range(4, len(long_gap)):
        long_gap[i] = {**long_gap[i], "start": long_gap[i]["start"] + 1.5, "end": long_gap[i]["end"] + 1.5}
    assert cc.comma_check("Angikwenzanga kodwa ngakho kuze kube yilapho siba naleyo ngxoxo.", long_gap, 0, 6200) is None
    assert cc.comma_check(two_sentences, long_gap, 0, 6200) is None
