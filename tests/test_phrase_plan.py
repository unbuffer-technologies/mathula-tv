from mathula_tv import phrase_plan as pp


def _words(*spec):
    return [{"text": t, "start": a, "end": b} for t, a, b in spec]


# the opening of job 66b33a83 (the reporter): the English speaker's own pauses fall at 1.16-1.64, 3.60-4.20, 5.84-6.52 and 7.00-7.84
OPENING = _words(("Mr.", 0.08, 0.24), ("Mayor,", 0.24, 0.44), ("thank", 0.44, 0.52), ("you", 0.52, 0.64), ("so", 0.64, 0.72), ("much", 0.72, 0.88), ("for", 0.88, 1.0), ("your", 1.0, 1.16), ("time.", 1.16, 1.38),
                 ("Let's", 1.64, 1.88), ("start", 1.88, 2.24), ("with", 2.24, 2.68), ("what", 2.68, 2.84), ("we", 2.84, 2.92), ("are", 2.92, 3.04), ("seeing", 3.04, 3.24), ("here,", 3.24, 3.44), ("Home", 3.44, 3.60), ("Affairs.", 3.60, 3.9),
                 ("A", 4.20, 4.44), ("number", 4.44, 4.68), ("of", 4.68, 4.80), ("people", 4.80, 5.04), ("are", 5.04, 5.32), ("queued", 5.32, 5.64), ("here", 5.64, 5.84), ("outside.", 5.84, 6.1),
                 ("You", 6.52, 6.68), ("have", 6.68, 7.0), ("disconnected.", 7.0, 7.5),
                 ("How", 7.84, 8.04), ("much", 8.04, 8.24), ("are", 8.24, 8.32), ("you", 8.32, 8.44), ("being", 8.44, 8.72), ("owed", 8.72, 9.04), ("and", 9.04, 9.44), ("why", 9.44, 9.84), ("was", 9.84, 10.0), ("it", 10.0, 10.12),
                 ("being", 10.12, 10.4), ("left", 10.4, 10.68), ("for", 11.24, 11.4), ("so", 11.4, 11.6), ("long", 11.6, 12.04), ("for", 12.04, 12.2), ("that", 12.2, 12.36), ("amount", 12.36, 12.64), ("to", 12.64, 12.72), ("accumulate?", 12.72, 13.1))


def test_the_english_is_cut_where_the_speaker_pauses_and_each_block_asks_for_the_syllables_of_its_time():
    found = pp.blocks(OPENING, 6.0, window_end_s=13.18)
    assert [b["n"] for b in found] == list(range(1, len(found) + 1))
    assert found[0]["english"].startswith("Mr. Mayor, thank you") and found[0]["english"].endswith("Affairs.")          # "Mr. Mayor ... time." is under 1.6 s: joined to the next phrase
    assert found[0]["his_pauses_inside"][0]["after"].endswith("your time.") and found[0]["his_pauses_inside"][0]["silence_s"] == 0.26
    queued = next(b for b in found if b["english"].endswith("outside."))
    assert queued["pause_after_s"] == 0.42          # he stops before "You have disconnected."
    assert queued["syllables_about"] == round(queued["speaks_s"] * 6.0) and queued["syllables_low"] < queued["syllables_about"] < queued["syllables_high"]
    middle = found[-2]
    assert middle["english"].startswith("You have disconnected.") and middle["english"].endswith("being left") and middle["his_pauses_inside"][0]["silence_s"] == 0.34          # his 0.34 s after "disconnected." is where a sentence of yours may end
    last = found[-1]
    assert last["english"] == "for so long for that amount to accumulate?" and last["pause_after_s"] == round(13.18 - 13.1, 2)          # what he keeps to the end of the window


def test_a_short_block_joins_the_next_and_a_very_long_one_is_cut_at_its_quietest_place():
    short = _words(("Yes.", 0.0, 0.4), ("We", 1.0, 1.2), ("have", 1.2, 1.5), ("started", 1.5, 2.2), ("work", 2.2, 2.8), ("today.", 2.8, 3.4))
    found = pp.blocks(short, 6.0)
    assert len(found) == 1 and found[0]["english"].startswith("Yes.") and found[0]["speaks_s"] == 3.4
    long_run = _words(*[(f"w{i}", i * 1.0, i * 1.0 + 0.9) for i in range(14)])          # 14 s with 0.1 s breaths: one run
    cut = pp.blocks(long_run, 6.0, gap_s=0.3, min_block_s=1.6, max_block_s=9.0)
    assert len(cut) == 2 and all(b["speaks_s"] <= 9.0 for b in cut)


def test_nothing_is_planned_without_words_or_a_pace():
    assert pp.blocks([], 6.0) == [] and pp.blocks(OPENING, 0.0) == []
