import numpy as np

from mathula_tv import room_tone as rt


def test_the_room_tone_goes_under_every_stretch_of_exact_silence_and_nothing_else():
    rate = rt.RATE
    rng = np.random.default_rng(2)
    tone = (rng.normal(0, 0.002, rate)).astype(np.float32)
    speech = lambda s: rng.normal(0, 0.1, int(s * rate)).astype(np.float32)
    track = np.concatenate([np.zeros(int(0.5 * rate), np.float32), speech(1.0), np.zeros(int(1.6 * rate), np.float32), speech(1.0), np.zeros(int(0.005 * rate), np.float32), speech(0.5)])
    out, seconds = rt.bed(track, rate, tone, 40.0)
    assert abs(seconds - 2.1) < 0.01                                                        # the 0.5 s before, and the 1.6 s between; the 5 ms hole is left alone
    gap = out[int(1.5 * rate): int(3.1 * rate)]
    assert np.abs(gap).max() > 0 and 20 * np.log10(np.sqrt((gap[int(0.1 * rate): -int(0.1 * rate)] ** 2).mean())) < -45 and 20 * np.log10(np.sqrt((gap[int(0.1 * rate): -int(0.1 * rate)] ** 2).mean())) > -80
    assert np.array_equal(out[int(0.5 * rate): int(1.5 * rate)], track[int(0.5 * rate): int(1.5 * rate)])          # the speech is untouched
    silent, none = rt.bed(np.zeros(1000, np.float32), rate, tone, 40.0)
    assert none == 0.0 and not silent.any()                                                 # nothing to match the level to: left as it was


def test_the_floor_is_steady_noise_of_the_sources_colour_not_a_copy_of_what_was_said_in_it() -> None:
    from mathula_tv import room_tone as rt

    t = np.arange(14400) / rt.RATE
    murmur = (np.sin(2 * np.pi * 220 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 4 * t)) + 0.3 * np.sin(2 * np.pi * 660 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t))).astype(np.float32) * 0.02
    floor = rt.steady_floor(murmur)
    assert len(floor) == int(rt.SYNTH_S * rt.RATE) and np.array_equal(floor, rt.steady_floor(murmur))      # the same tone gives the same floor
    assert abs(float(np.sqrt((floor ** 2).mean())) / float(np.sqrt((murmur ** 2).mean())) - 1.0) < 0.05     # at the level the source had it
    frame = int(0.05 * rt.RATE)
    env = np.sqrt((floor[: len(floor) // frame * frame].reshape(-1, frame) ** 2).mean(axis=1))
    src = np.sqrt((murmur[: len(murmur) // frame * frame].reshape(-1, frame) ** 2).mean(axis=1))
    assert env.std() / env.mean() < 0.5 * (src.std() / src.mean())                                           # the murmur's rises and falls are gone: steady
    power = np.abs(np.fft.rfft(floor)) ** 2
    freqs = np.fft.rfftfreq(len(floor), 1 / rt.RATE)
    assert power[(freqs > 100) & (freqs < 1000)].sum() > 50 * power[freqs > 3000].sum()                      # the colour (low) is the source's
    assert not np.any(rt.steady_floor(np.zeros(14400, dtype=np.float32)))
