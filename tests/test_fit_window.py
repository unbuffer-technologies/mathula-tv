from mathula_tv import fit_window as fw
from mathula_tv import zulu_pace as zp

TABLE = {"coef": [0.168157, -0.09625, 0.107088, -0.006301], "normal": 0.913572}
VOICE = {"coef": [-0.499408, 0.438536, 0.478177], "overhead": 1.555}
TEXT = "Kusho ukuthi yinto enhle okumele yenziwe umhlaba wonke, ngoba nithi akumelwe silandele umthetho."


def natural() -> float:
    return zp.length_s(TEXT, 100.0, TABLE, VOICE)


def test_a_wording_that_is_its_windows_size_fits_at_the_calculated_pin():
    p = fw.plan(TEXT, natural() + 0.3, TABLE, VOICE)
    assert p["fits"] and p["pin"] == p["natural_pin"] and p["chance"] > 0.8 and "FITS" in fw.advice(p)


def test_a_short_wording_gets_words_not_time_and_a_little_long_one_a_shorter_pin():
    short, long = fw.plan(TEXT, natural() + 0.9, TABLE, VOICE), fw.plan(TEXT, natural() - 0.2, TABLE, VOICE)
    assert short["pin"] == short["natural_pin"] and not short["fits"] and short["words_change"] >= 1 and "add" in fw.advice(short)
    assert long["fits"] and long["pin"] < long["natural_pin"]


def test_far_from_the_window_it_says_how_much_to_add_or_cut():
    short, long = fw.plan(TEXT, natural() + 3.0, TABLE, VOICE), fw.plan(TEXT, natural() - 3.0, TABLE, VOICE)
    assert not short["fits"] and short["words_change"] >= 3 and "add" in fw.advice(short)
    assert not long["fits"] and long["words_change"] <= -3 and "cut" in fw.advice(long)
    assert short["pin"] == short["natural_pin"] and long["pin"] >= (1 - fw.STRETCH) * long["natural_pin"] - 0.01


def test_the_chance_falls_as_the_expected_length_leaves_the_window():
    assert fw.chance(9.7, 10.0) > fw.chance(10.3, 10.0) > fw.chance(11.0, 10.0)
    assert fw.chance(9.7, 10.0, takes=8) > fw.chance(9.7, 10.0, takes=1)


def test_the_window_keeps_the_space_before_the_next_sentence():
    assert abs(fw.window_s(2.0, 10.0, "yebo.") - 7.6) < 1e-9 and abs(fw.window_s(2.0, 10.0, "yebo,") - 7.95) < 1e-9
