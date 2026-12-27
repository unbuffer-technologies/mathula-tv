import numpy as np

from mathula_tv import sentence_dub as sd
from mathula_tv import zulu_pace as zp

TABLE = {"coef": [0.2, -0.05, 0.1, 0.0], "normal": 1.0}
VOICE = {"coef": [-0.5, 0.44, 0.48], "overhead": 1.56}


def test_each_full_stop_inside_a_text_adds_its_silence_to_the_length_asked():
    assert zp.stop_s("nabo?") == zp.stop_s('cha."') == zp.STOP_S and zp.stop_s("zwe,") == zp.stop_s("zwe") == 0.0
    with_stops, without = "Sawubona mhlobo. Unjani wena? Ngiyaphila.", "Sawubona mhlobo, Unjani wena, Ngiyaphila."
    assert zp.speech_s(with_stops, TABLE) == zp.speech_s(without, TABLE)
    assert abs(zp.ask_s(with_stops, 100.0, TABLE, VOICE) - zp.ask_s(without, 100.0, TABLE, VOICE) - 2 * zp.STOP_S) < 1e-9          # the last one is not inside


def test_a_take_ends_a_full_stop_after_its_last_word():
    words = [{"text": "yebo.", "start": 0.2, "end": 1.0}]
    short, long = sd.ended(np.ones(1100, dtype=np.float32), 1000, words), sd.ended(np.ones(2500, dtype=np.float32), 1000, words)
    assert len(short) == len(long) == 1700 and short[-1] == 0.0 and long[-1] == 0.0 and long[1680] == 1.0
    assert len(sd.ended(np.ones(1100, dtype=np.float32), 1000, [{"text": "yebo,", "start": 0.2, "end": 1.0}])) == 1100


def test_a_window_may_take_some_of_the_full_stops_silence_but_never_collides():
    sheet = {"sentences": [{"figures": {"start": 0.0}}, {"figures": {"start": 5.0}}]}
    take = lambda text, end: {"words": [{"text": text, "start": 0.0, "end": end}]}          # noqa: E731
    assert sd.fits(sheet, 1, take("yebo.", 4.6), 0.0) == 0.0          # 0.4 s left: the full stop's 0.7 less the 0.3 overflow
    assert sd.fits(sheet, 1, take("yebo.", 4.8), 0.0) == 0.2 and sd.fits(sheet, 1, take("yebo.", 4.8), -0.2) == 0.0
    assert sd.fits(sheet, 1, take("yebo,", 4.9), 0.0) == 0.0 and sd.fits(sheet, 1, take("yebo,", 5.1), 0.0) == 0.15
