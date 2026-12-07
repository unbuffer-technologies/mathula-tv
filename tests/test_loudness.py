from mathula_tv import loudness as ld

REPORT = """
[Parsed_ebur128_0 @ 0x1] t: 61.9  M: -60  S: -60  I: -23.0 LUFS  LRA: 1.0 LU  FTPK: -9 -9 dBFS  TPK: -9 -9 dBFS
[Parsed_ebur128_0 @ 0x1] Summary:

  Integrated loudness:
    I:         -21.3 LUFS
    Threshold: -31.4 LUFS

  Loudness range:
    LRA:         2.2 LU

  Sample peak:
    Peak:       -3.2 dBFS
"""


def test_the_summary_of_an_ebur128_report_is_read_not_its_running_values() -> None:
    assert ld.parse(REPORT) == {"lufs": -21.3, "peak_db": -3.2}
    assert ld.parse("no summary here") is None


def test_the_gain_reaches_the_target_and_a_broken_master_is_left_alone() -> None:
    assert abs(ld.gain_to(-21.3) - 7.3) < 1e-9
    assert ld.gain_to(-80.0) == 0.0                              # more than 18 dB away: silence or a broken track, not something to amplify


def test_the_filter_is_a_gain_then_a_limiter_at_the_ceiling() -> None:
    f = ld.audio_filter(5.3)
    assert f.startswith("volume=5.30dB,alimiter=limit=0.7079") and "level=0" in f
