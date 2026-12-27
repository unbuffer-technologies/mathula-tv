from mathula_tv import zulu_pace as zp

TABLE = {"coef": [0.2, -0.05, 0.1, 0.0], "normal": 1.0}
VOICE = {"coef": [-0.5, 0.44, 0.48], "overhead": 1.56}


def test_a_cluster_written_for_one_sound_is_one_sound():
    assert zp.sounds("ngaphandle") == 6          # ng a ph a ndl e
    assert zp.sounds("Hotel,") == 5 and zp.sounds("123") == 0


def test_a_phrase_takes_longer_with_more_sounds_and_a_stretch_said_in_that_time_is_100():
    one = zp.phrase_s(["bantu", "bonke"], TABLE)
    assert one > zp.phrase_s(["bantu"], TABLE)
    words = [{"text": "bantu", "start": 0.0, "end": one / 2}, {"text": "bonke", "start": one / 2, "end": one}]
    assert zp.speed(words, TABLE) == 100.0 and zp.speed([], TABLE) is None
    slow = [{**w, "start": w["start"] * 2, "end": w["end"] * 2} for w in words]
    assert zp.speed(slow, TABLE) == 50.0


def test_the_length_asked_gives_the_words_their_time_at_the_aim():
    text = "Ngisanda kubeka isibonelo, sithenga amanzi."
    asked = zp.ask_s(text, 110.0, TABLE, VOICE)
    normal = zp.speech_s(text, TABLE)
    assert abs((VOICE["coef"][0] + VOICE["coef"][1] * asked + VOICE["coef"][2] * normal) - normal / 1.1) < 1e-2
    assert zp.ask_s(text, 90.0, TABLE, VOICE) > asked and abs(zp.length_s(text, 110.0, TABLE, VOICE) - (asked - VOICE["overhead"])) < 1e-9


def test_what_fits_a_room_is_known_before_voicing():
    text = "Ngisanda kubeka isibonelo sithenga amanzi futhi kumele sibakhokhele."
    room = zp.length_s(text, 100.0, TABLE, VOICE)
    assert abs(zp.speech_that_fits(room, 100.0, VOICE) - zp.speech_s(text, TABLE)) < 1e-2
    assert zp.speech_that_fits(room - 1.0, 100.0, VOICE) < zp.speech_s(text, TABLE)


def test_both_models_are_recovered_from_their_own_data():
    lengths = lambda names: 0.2 - 0.05 * len(names) + 0.1 * sum(zp.sounds(n) for n in names)          # noqa: E731
    recordings = []
    for k in range(1, 9):
        names = ["bantu"] * k + ["ngaphandle"] * (k % 3)
        step = lengths(names) / len(names)
        recordings.append({"speaker": "s", "type": "unscripted", "words": [{"w": n, "s": i * step, "e": (i + 1) * step, "c": 1.0} for i, n in enumerate(names)]})
    table = zp.fit_phrases(recordings)
    assert abs(zp.phrase_s(["bantu", "bantu"], table) - lengths(["bantu", "bantu"])) < 1e-3

    rows = []
    for k, asked in ((2, 3.0), (3, 5.0), (5, 6.0), (6, 9.0), (8, 10.0)):
        text = " ".join(["bantu"] * k)
        talk = -0.5 + 0.44 * asked + 0.48 * zp.speech_s(text, table)
        rows.append({"text": text, "asked": asked, "words": [{"start": i * talk / k, "end": (i + 1) * talk / k} for i in range(k)]})
    voice = zp.fit_voice(rows, table)
    assert all(abs(a - b) < 1e-2 for a, b in zip(voice["coef"], (-0.5, 0.44, 0.48)))
