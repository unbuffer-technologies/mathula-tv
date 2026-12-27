import numpy as np

from mathula_tv import sentence_dub as sd

RATE = 8000


def _words(start, count, length=0.4, gap=0.05, text="bantu"):
    return [{"text": text, "start": round(start + i * (length + gap), 3), "end": round(start + i * (length + gap) + length, 3)} for i in range(count)]


def _track(sentences, seconds=12.0):
    """A quiet floor with a tone under every word."""
    rng = np.random.default_rng(1)
    audio = (rng.standard_normal(int(seconds * RATE)) * 0.001).astype(np.float32)
    for s in sentences:
        for w in s["words"]:
            a, z = int(w["start"] * RATE), int(w["end"] * RATE)
            audio[a:z] += 0.2 * np.sin(2 * np.pi * 200 * np.arange(z - a) / RATE).astype(np.float32)
    return audio


def _take(count, length):
    words = _words(0.3, count, length=length)
    seconds = words[-1]["end"] + 0.5
    return {"audio": _track([{"words": words}], seconds) * 2.0, "rate": RATE, "words": words, "shift": 0.0}


SENTENCES = [{"words": _words(0.5, 4)}, {"words": _words(3.0, 5)}, {"words": _words(6.5, 4)}]


def test_figures_leave_pauses_out_and_name_breaks_inside_phrases():
    words = [{"text": "bantu", "start": 0.0, "end": 0.5}, {"text": "bonke,", "start": 0.5, "end": 1.0}, {"text": "bathi", "start": 1.6, "end": 2.0}, {"text": "yebo", "start": 2.5, "end": 3.0}]
    f = sd.figures(words)
    assert f["pauses_s"] == 1.1 and f["seconds"] == 3.0
    assert f["weight_per_s"] > f["weight_per_s_with_pauses"]
    assert f["breaks"] == [["bathi", "yebo", 0.5]]          # the pause after the comma is not a break


def test_cuts_lie_in_the_pauses():
    cuts = sd.cut_points(_track(SENTENCES), RATE, SENTENCES)
    assert len(cuts) == 4
    for i, s in enumerate(SENTENCES):
        assert cuts[i] <= s["words"][0]["start"] and cuts[i + 1] >= s["words"][-1]["end"]


def test_only_the_replaced_sentence_changes_and_the_take_starts_where_the_old_one_did():
    base = _track(SENTENCES)
    cuts = sd.cut_points(base, RATE, SENTENCES)
    out, placed = sd.splice(base, RATE, SENTENCES, cuts, {1: _take(4, 0.4)})
    a, z = int(cuts[1] * RATE), int(cuts[2] * RATE)
    assert np.array_equal(out[:a], base[:a]) and np.array_equal(out[z:], base[z:])
    assert not np.array_equal(out[a:z], base[a:z])
    assert placed[0]["start"] == SENTENCES[1]["words"][0]["start"]
    loud = lambda x: float(np.sqrt(np.mean(x ** 2)))          # noqa: E731
    at = int((placed[0]["start"] + 0.05) * RATE)
    assert abs(loud(out[at:at + 2000]) / loud(base[at:at + 2000]) - 1.0) < 0.15          # at the old sentence's level, though the take was twice as loud
    gap = sd.neighbours(SENTENCES, placed)[0]
    assert gap["gap_after"] > gap["was_after"]          # a shorter take leaves a longer pause, and it is said


def test_a_shift_moves_the_take_and_an_overlap_is_seen():
    base = _track(SENTENCES)
    cuts = sd.cut_points(base, RATE, SENTENCES)
    _, placed = sd.splice(base, RATE, SENTENCES, cuts, {1: {**_take(9, 0.4), "shift": -0.2}})
    assert placed[0]["start"] == 2.8
    assert sd.neighbours(SENTENCES, placed)[0]["gap_after"] < 0


def test_the_master_is_replaced_at_its_own_offset():
    base = _track(SENTENCES)
    late = np.concatenate([np.zeros(int(0.5 * RATE), dtype=np.float32), base])
    cuts = sd.cut_points(base, RATE, SENTENCES)
    out, _ = sd.splice(late, RATE, SENTENCES, cuts, {1: _take(4, 0.4)}, offset_s=0.5)
    plain, _ = sd.splice(base, RATE, SENTENCES, cuts, {1: _take(4, 0.4)})
    np.testing.assert_allclose(out[int(0.5 * RATE):], plain, atol=1e-6)


def test_tagged_words_add_and_take_away():
    entry = {"tagged": {"xenophobia": "en", "sky": "en"}}
    assert sd._tagged(entry, "Johannesburg", "xenophobia") == {"sky": "en", "johannesburg": "en"}


def test_a_length_is_asked_for_every_request_that_holds_the_sentence():
    class Client:
        def __init__(self):
            self.asked = []

        def synthesize(self, **ask):
            self.asked.append(ask.get("durations_s"))

    client = Client()
    backend = type("B", (), {"client": client})()
    restore = sd._pin(backend, ["Bathi yebo."], {0: 2.5})
    client.synthesize(spans=["Kwathiwa. Bathi yebo."])
    restore()
    client.synthesize(spans=["Bathi yebo."])
    assert client.asked == [[2.5], None]


def test_a_pause_over_english_speech_is_counted():
    assert sd.talking_in([[1.0, 2.0], [2.5, 3.0], [6.0, 7.0]], 1.5, 4.0) == 1.0


def test_the_locked_sentence_can_be_moved_without_being_voiced():
    base = _track(SENTENCES)
    cuts = sd.cut_points(base, RATE, SENTENCES)
    out, placed = sd.splice(base, RATE, SENTENCES, cuts, {1: sd.locked_take(base, SENTENCES[1], -0.4, RATE)})
    assert placed[0]["start"] == 2.6 and abs(placed[0]["gain"] - 1.0) < 0.05
    tail = int(cuts[2] * RATE)
    assert np.array_equal(out[tail:], base[tail:])


def test_a_new_voice_sample_takes_the_old_hiss_out_of_its_pauses():
    four = [{"words": _words(0.5, 4)}, {"words": _words(3.0, 5)}, {"words": _words(6.5, 4)}, {"words": _words(9.0, 3)}]
    base = _track(four, 11.0)
    rng = np.random.default_rng(2)
    base[: int(3.0 * RATE)] += (rng.standard_normal(int(3.0 * RATE)) * 0.01).astype(np.float32)          # the first speaker's pauses hiss
    cuts = sd.cut_points(base, RATE, four)
    cuts[1] = 2.45          # the cut before most of the hissing pause: a plain replacement keeps what comes after it
    plain, _ = sd.splice(base, RATE, four, cuts, {0: _take(3, 0.4)})
    clean, _ = sd.splice(base, RATE, four, cuts, {0: {**_take(3, 0.4), "clean": True}})
    pause = slice(int(2.5 * RATE), int(2.85 * RATE))          # behind the new, shorter take and before the second sentence
    loud = lambda x: float(np.sqrt(np.mean(x ** 2)))          # noqa: E731
    assert loud(clean[pause]) < 0.3 * loud(plain[pause])
    second = slice(int(3.0 * RATE), int(5.0 * RATE))
    assert np.array_equal(clean[second], base[second])          # the neighbour's words are untouched


def test_one_tall_peak_does_not_make_the_sentence_quieter():
    base = _track(SENTENCES)
    take = _take(5, 0.4)
    take["audio"] = take["audio"] / 2.0
    take["audio"][int(0.5 * RATE)] = 1.5          # one click, far over the rest
    out, _ = sd.splice(base, RATE, SENTENCES, sd.cut_points(base, RATE, SENTENCES), {1: take})
    said = SENTENCES[1]["words"]
    assert abs(sd.speech_rms(out, RATE, said) / sd.speech_rms(base, RATE, said) - 1.0) < 0.1
    assert float(np.abs(out).max()) <= 0.98


def _voice(paces, breaks=()):
    """A voice whose takes talk at ``paces`` in turn, whatever is asked; it records the asks."""
    asked = []

    def one(number, pins):
        asked.append(dict(pins))
        k = len(asked) - 1
        take = {"id": f"t{number}", "figures": {"syllables_per_s": paces[k], "breaks": [1] if k in breaks else []}, "quietest": ["w", -3.0]}
        return take, {"spans": [{"gen_s": 8.0}]}

    return one, asked


def test_a_fast_take_is_asked_longer_and_the_first_good_one_ends_the_draw():
    one, asked = _voice([7.2, 6.8, 6.2, 9.9])
    made = sd.adjust_until(one, 0, 5, sd.in_range(5.9, 6.4))
    assert [t["id"] for t in made] == ["t0", "t1", "t2"]
    assert asked[0] == {} and asked[1][0] > 8.0 and asked[2][0] > 8.0          # both were too fast: more seconds asked
    assert asked[1][0] > asked[2][0]          # the faster take is corrected further


def test_a_slow_take_is_asked_shorter_and_the_takes_are_capped():
    one, asked = _voice([5.0, 5.1, 5.2, 5.3, 5.4])
    made = sd.adjust_until(one, 3, 4, sd.in_range(5.9, 6.4))
    assert len(made) == 4 and len(asked) == 4 and asked[1][0] < 8.0


def test_a_good_pace_with_a_break_or_a_faded_word_is_not_good():
    one, _ = _voice([6.2, 6.2], breaks={0})
    assert len(sd.adjust_until(one, 0, 5, sd.in_range(5.9, 6.4))) == 2
    faded = {"figures": {"breaks": []}, "quietest": ["ugesi", -9.0]}
    broken = {"figures": {"breaks": [1]}, "quietest": ["ugesi", -3.0]}
    assert sd.faults(broken) < sd.faults(faded)


def test_the_zulu_is_wanted_at_the_english_speed_and_a_fast_take_is_asked_longer():
    """The English was said at 100%: takes at 120% and 112% are too fast; 101% is inside the band."""
    speeds, asked = [120.0, 112.0, 101.0], []

    def one(number, pins):
        asked.append(dict(pins))
        return {"id": f"t{number}", "zulu_speed": speeds[len(asked) - 1], "figures": {"breaks": []}, "quietest": ["w", -3.0]}, {"spans": [{"gen_s": 10.2}]}

    made = sd.adjust_until(one, 0, 5, sd.at_speed(100.0), {0: 9.0})
    assert [t["id"] for t in made] == ["t0", "t1", "t2"] and asked[0] == {0: 9.0}
    assert asked[1][0] == sd.pinned_seconds(10.2, 1.2 ** sd.DURATION_GAIN) and made[0]["off"] > 0 and made[-1]["off"] == 0.0


def test_an_overrun_is_not_a_reason_to_draw_again():
    take = {"figures": {"breaks": []}, "quietest": ["w", -3.0], "over_s": 1.2, "off": 0.0}
    assert sd.faults(take) == (0, 0, 0, 0.0)


def test_the_aim_is_read_from_everything_the_speaker_says_in_the_clip():
    sheet = {"sentences": [{"english_start": 0.0, "english_end": 2.0}, {"english_start": 2.0, "english_end": 4.0}, {"english_start": 4.0, "english_end": 6.0}]}
    words = [{"text": "so", "start": t, "end": t + 0.3, "speaker": who} for t, who in ((0.1, "a"), (0.6, "a"), (1.6, "b"), (2.1, "b"), (4.1, "a"))]
    assert [w["start"] for w in sd.speaker_words(sheet, 1, words)] == [0.1, 0.6, 4.1]          # sentence 1 is mostly a's: all of a's words
    assert len(sd.speaker_words(sheet, 2, words)) == 2 and sd.speaker_words({"sentences": [{}]}, 1, words) == []


def test_a_run_takes_the_words_of_the_named_take_and_writes_dots_as_a_comma():
    entry = {"text": "yebo... bathi", "tagged": {"sky": "en"}, "ref_start": 5.0, "takes": [{"id": "t2", "text": "kunjalo", "tagged": {}, "reference": 9.0}]}
    assert sd.wording(entry, {}) == ("yebo, bathi", {"sky": "en"}, 5.0)
    assert sd.wording(entry, {"take": "t2"}) == ("kunjalo", {}, 9.0)
    assert sd.wording(entry, {"reference": 7})[2] == 7.0


def test_room_is_measured_to_where_the_next_sentence_starts():
    sheet = {"sentences": [{"figures": {"start": 1.0}}, {"figures": {"start": 6.0}}]}
    take = {"words": [{"start": 0.1, "end": 0.5}, {"start": 0.6, "end": 5.6}]}
    assert sd.fits(sheet, 1, take, 0.0) == 0.55 and sd.fits(sheet, 1, take, -1.0) == 0.0 and sd.fits(sheet, 2, take, 0.0) == 0.0


def test_a_take_at_the_wanted_pace_with_breaks_beats_a_clean_one_off_it():
    paced = {"figures": {"breaks": [1, 2]}, "quietest": ["w", -3.0], "off": 0.0}
    fast = {"figures": {"breaks": []}, "quietest": ["w", -3.0], "off": 0.11}
    assert sd.faults(paced) < sd.faults(fast)


def test_a_long_lead_in_is_cut_to_its_last_words():
    long = "kumele siyigqugquzele ngoba lokho kusho ukuthi izosebenzela umhlaba wonke ngeke siphile lapho"
    short = sd.short_lead(long)
    assert long.endswith(short) and sd.od.weight(short) <= sd.LEAD_MAX_WEIGHT and len(short.split()) >= 2
    assert sd.short_lead("ake usichazele.") == "ake usichazele." and sd.short_lead(None) is None


def test_how_much_to_cut_is_known_before_anything_is_voiced():
    sheet = {"sentences": [{"figures": {"start": 0.0}}, {"figures": {"start": 5.0}}]}
    table, voice = {"coef": [0.2, -0.05, 0.1, 0.0], "normal": 1.0}, {"coef": [-0.5, 0.44, 0.48], "overhead": 1.56}
    long = " ".join(["bantu"] * 20)
    b = sd.budget(sheet, 1, long, 100.0, table, voice)
    assert abs(b["cut"] - (1.0 - sd.zp.speech_that_fits(5.0 - sd.ROOM_MARGIN_S, 100.0, voice) / sd.zp.speech_s(long, table))) < 1e-9 and "CUT" in sd.cut_note(b)
    assert sd.budget(sheet, 1, "bantu bonke", 100.0, table, voice)["cut"] == 0.0 and sd.budget(sheet, 2, long, 100.0, table, voice)["room"] is None


def test_of_two_takes_off_the_pace_the_nearer_one_wins_whatever_its_breaks():
    near = {"figures": {"breaks": [1]}, "quietest": ["w", -3.0], "off": 0.06}
    far = {"figures": {"breaks": []}, "quietest": ["w", -3.0], "off": 0.36}
    assert sd.faults(near) < sd.faults(far)


def test_no_lead_in_after_a_full_stop_or_a_question_mark():
    for previous in ("Usukhulumile nabo?", "Bathi yi-xenophobia.", 'Wathi "cha."', "Kanjalo...", None):
        assert sd.lead_after(previous) is None
    assert sd.lead_after("uma ngabe lokho,") == "uma ngabe lokho,"


def test_a_retry_of_a_fast_take_asks_more_than_was_asked_whatever_was_trimmed():
    speeds, asked = [112.0, 100.0], []

    def one(number, pins):
        asked.append(dict(pins))
        take = {"id": f"t{number}", "zulu_speed": speeds[len(asked) - 1], "figures": {"breaks": []}, "quietest": ["w", -3.0], "lead": "", "pin": pins[0], "words": [{"start": 0.0, "end": 4.0}]}
        return take, {"spans": [{"gen_s": 4.3}]}          # much was trimmed off the 5.4 asked

    sd.adjust_until(one, 0, 3, sd.at_speed(100.0), {0: 5.4})
    assert abs(asked[1][0] - (5.4 + 4.0 * (1.12 ** sd.DURATION_GAIN - 1.0))) < 2e-3


def test_a_take_far_from_its_calculated_length_is_never_at_the_wanted_pace():
    take = {"zulu_speed": 100.0, "words": [{"start": 0.0, "end": 8.0}]}
    off, factor = sd.at_speed(100.0, lambda t: 9.9)(take)
    assert abs(off - (9.9 / 8.0 - 1.0)) < 1e-9 and abs(factor - 9.9 / 8.0) < 1e-9          # right by its words, 19% short: off, and asked back to the plan
    assert sd.at_speed(100.0, lambda t: 8.4)(take)[0] == 0.0


def test_a_retry_is_never_asked_further_from_the_plan_than_the_band():
    take = {"zulu_speed": 80.0, "words": [{"start": 0.0, "end": 10.0}]}          # slow by its words, its length as planned
    off, factor = sd.at_speed(100.0, lambda t: 10.0)(take)
    assert off < 0 and abs(factor - (1.0 - sd.LENGTH_BAND)) < 1e-9


def test_the_plan_gives_the_second_of_a_turn_the_room_left_behind_the_first(monkeypatch, capsys):
    from mathula_tv import word_align

    table, voice = {"coef": [0.2, -0.05, 0.1, 0.0], "normal": 1.0}, {"coef": [-0.5, 0.44, 0.48], "overhead": 1.56}
    sheet = {"sentences": [{"speaker": "a", "text": " ".join(["bantu"] * 12), "tagged": {}, "ref_start": 0.0, "figures": {"start": s}} for s in (0.0, 1.0, 20.0)]}
    monkeypatch.setattr(sd.es, "load_table", lambda work: {})
    monkeypatch.setattr(sd, "models", lambda work: (table, voice))
    monkeypatch.setattr(sd, "english_speed_here", lambda *a: (100.0, 1, [1]))
    monkeypatch.setattr(word_align, "load", lambda device: None)
    sd.plan_sheet(None, sheet, [1, 2], {"1": {"opens": True}, "2": {"after": 0.5}})
    first, second = capsys.readouterr().out.strip().splitlines()
    length = sd.zp.length_s(sheet["sentences"][0]["text"], 100.0, table, voice)
    assert "opens the turn" in first and "CUT" not in first
    assert f"in {20.0 - (length + 0.5):.2f} s: fits" in second          # behind the first, not at its own locked start


def test_with_one_background_each_voices_own_noise_is_gone_and_every_pause_sounds_alike():
    base = _track(SENTENCES)
    rng = np.random.default_rng(3)
    words = _words(0.3, 4, gap=0.3)          # pauses long enough to be heard as pauses
    audio = _track([{"words": words}], words[-1]["end"] + 0.5) * 2.0 + (rng.standard_normal(int((words[-1]["end"] + 0.5) * RATE)) * 0.02).astype(np.float32)          # this voice's sample was noisy
    noisy = {"audio": audio, "rate": RATE, "words": words, "shift": 0.0}
    bed = (rng.standard_normal(len(base)) * 0.002).astype(np.float32)
    out, _ = sd.splice(base, RATE, SENTENCES, sd.cut_points(base, RATE, SENTENCES), {1: noisy}, bed=bed)
    loud = lambda x: float(np.sqrt(np.mean(x ** 2)))          # noqa: E731
    a = int((SENTENCES[1]["words"][0]["start"] + 0.5) * RATE)          # the middle of the noisy sentence's first pause: the noise was 5 times the background
    assert loud(out[a:a + int(0.1 * RATE)]) < 2 * loud(bed)
    assert loud(out[int(2.5 * RATE):int(2.8 * RATE)] - bed[int(2.5 * RATE):int(2.8 * RATE)]) < 0.1 * loud(bed)          # between sentences the background and at most a faint tail
    said = SENTENCES[0]["words"]
    assert abs(sd.speech_rms(out, RATE, said) / sd.speech_rms(base, RATE, said) - 1.0) < 0.1          # a sentence that keeps its voice keeps its level
