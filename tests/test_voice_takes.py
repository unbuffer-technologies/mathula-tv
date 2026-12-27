

def test_a_burst_of_the_next_word_at_the_end_of_a_cut_span_is_taken_off_and_a_real_last_word_is_not():
    import numpy as np
    from mathula_tv import voice_takes as vt

    rate = 24000
    rng = np.random.default_rng(1)
    speech = lambda s: (rng.normal(0, 0.08, int(s * rate))).astype(np.float32)
    quiet = lambda s: (rng.normal(0, 0.0003, int(s * rate))).astype(np.float32)
    leaked = np.concatenate([speech(1.5), quiet(0.5), speech(0.04)])                       # the year, a real silence, and the first 40 ms of "Nge-"
    cut, removed = vt.strip_leaked_onset(leaked, rate, not_before_s=1.0)
    assert removed > int(0.2 * rate) and abs(len(cut) / rate - 1.75) < 0.03 and len(cut) + removed == len(leaked)          # cut in the middle of the quiet
    clean = np.concatenate([speech(1.5), quiet(0.5)])
    assert vt.strip_leaked_onset(clean, rate)[1] == 0                                       # it ends in quiet: nothing to do
    pause_then_word = np.concatenate([speech(1.5), quiet(0.4), speech(0.25)])               # a short last word after a pause is the span's own word
    assert vt.strip_leaked_onset(pause_then_word, rate, not_before_s=1.9)[1] == 0           # the aligner puts its start at 1.9 s: the cut may not fall before 1.9 + 0.15
    assert vt.strip_leaked_onset(np.concatenate([speech(1.5), quiet(0.05), speech(0.04)]), rate)[1] == 0          # too little quiet to be sure
    assert vt.strip_leaked_onset(np.concatenate([speech(1.0), quiet(0.5), speech(0.8)]), rate)[1] == 0            # longer than a fragment


def _tail_fixture():
    import numpy as np

    rate = 24000
    rng = np.random.default_rng(7)
    speech = lambda s, a=0.08: rng.normal(0, a, int(s * rate)).astype(np.float32)
    quiet = lambda s: rng.normal(0, 0.0003, int(s * rate)).astype(np.float32)
    return rate, speech, quiet


def test_the_real_end_of_the_last_word_and_the_next_onset_are_found_in_the_signal_when_the_aligner_puts_them_together():
    import numpy as np
    from mathula_tv import voice_takes as vt

    rate, speech, quiet = _tail_fixture()
    core = np.concatenate([speech(2.0), quiet(0.45), speech(0.4)])                           # the last word ends at 2.0 s; the next word begins at 2.45 s
    found = vt.locate_tail(core, rate, last_word_start_s=1.4, next_word_start_s=2.9)           # the aligner: the word ends where the next begins, 0.45 s late (here its next start is 0.45 s late too)
    assert found and abs(found["speech_end_s"] - 2.0) < 0.03 and abs(found["next_onset_s"] - 2.45) < 0.03 and abs(found["pause_s"] - 0.45) < 0.04
    assert vt.locate_tail(np.concatenate([speech(2.0), quiet(0.04), speech(0.4)]), rate, 1.4, 2.04) is None          # no pause to cut in: continuous speech into the next word
    assert vt.locate_tail(np.concatenate([speech(2.0), quiet(0.45)]), rate, 1.4, 2.45) is None                      # nothing after it: the next word was not said


def test_a_closure_inside_the_last_word_is_not_the_pause_after_it_when_its_syllables_have_not_been_spoken_yet():
    """Job 91448aa3 1:04: "ezidi|ngekayo" has a stop closure 0.3 s into a word of six syllables followed at once by the next word; the cut took it for the pause, so "ngekayo" and the follow word went together."""
    import numpy as np
    from mathula_tv import voice_takes as vt

    rate, speech, quiet = _tail_fixture()
    core = np.concatenate([speech(0.3), quiet(0.09), speech(0.5), speech(0.4)])               # a word of 0.8 s with a closure 0.3 s in, the next word at once
    assert vt.locate_tail(core, rate, 0.0, 0.9) is not None                                     # without the word's syllables the closure is taken for a pause (as before)
    assert vt.locate_tail(core, rate, 0.0, 0.9, last_word_syllables=6) is None                  # six syllables need 0.54 s: no pause before that
    real = np.concatenate([speech(0.3), quiet(0.09), speech(0.5), quiet(0.4), speech(0.4)])      # the same word with a real pause after it
    found = vt.locate_tail(real, rate, 0.0, 1.3, last_word_syllables=6)
    assert found and abs(found["speech_end_s"] - 0.89) < 0.03 and abs(found["pause_s"] - 0.4) < 0.04


def test_the_longest_quiet_is_the_pause_not_a_closure_inside_the_next_word():
    import numpy as np
    from mathula_tv import voice_takes as vt

    rate, speech, quiet = _tail_fixture()
    core = np.concatenate([speech(2.0), quiet(0.5), speech(0.12), quiet(0.09), speech(0.3)])          # the pause, then a word with a closure in it
    found = vt.locate_tail(core, rate, 1.4, 2.62)
    assert abs(found["speech_end_s"] - 2.0) < 0.03 and abs(found["pause_s"] - 0.5) < 0.04


def test_a_cut_checks_its_own_end():
    import numpy as np
    from mathula_tv import voice_takes as vt

    rate, speech, quiet = _tail_fixture()
    assert vt.verify_cut_end(np.concatenate([speech(2.0), quiet(0.2)]), rate) is None                                   # ends in quiet
    assert vt.verify_cut_end(np.concatenate([speech(2.0), quiet(0.5), speech(0.04)]), rate) == "leaked_onset"            # a sliver of the next word
    assert vt.verify_cut_end(speech(2.0), rate) == "cut_in_sound"                                                         # a cut inside a word


def test_a_sound_no_word_accounts_for_is_found_and_replaced_by_the_rooms_quiet_and_a_word_is_not():
    import numpy as np
    from mathula_tv import voice_takes as vt

    rate = 24000
    rng = np.random.default_rng(11)
    speech = lambda s: rng.normal(0, 0.08, int(s * rate)).astype(np.float32)
    quiet = lambda s: rng.normal(0, 0.0004, int(s * rate)).astype(np.float32)
    audio = np.concatenate([speech(2.0), quiet(0.7), speech(0.3), quiet(0.4), speech(2.0)])          # a sentence, a pause, a 0.3 s sound, a pause, the next sentence
    words = [(0.0, 2.0), (3.4, 5.4)]                                                                    # what the aligner says the text is: the sound is no word's
    found = vt.find_stray_sounds(audio, rate, words)
    assert len(found) == 1 and abs(found[0][0] / rate - 2.7) < 0.03 and abs((found[0][1] - found[0][0]) / rate - 0.3) < 0.03
    assert vt.find_stray_sounds(audio, rate, words + [(2.6, 3.1)]) == []                                # a word the aligner places there: it is speech
    assert vt.find_stray_sounds(audio, rate, [(0.0, 2.0), (2.9, 5.4)]) == []                            # within 0.2 s of a word: its onset, not an extra sound
    cleaned = vt.quiet_over(audio, rate, found)
    assert np.sqrt((cleaned[int(2.72 * rate): int(2.98 * rate)] ** 2).mean()) < 0.003 and np.array_equal(cleaned[: int(2.0 * rate)], audio[: int(2.0 * rate)])          # quiet there, the speech untouched
    assert len(cleaned) == len(audio)


def test_a_span_before_a_long_silence_fades_out_and_one_before_a_short_one_does_not():
    import numpy as np
    from mathula_tv import voice_takes as vt

    rate = 24000
    core = np.full(rate, 0.3, dtype="float32")
    tone = np.zeros(rate, dtype="float32")
    long_join, _ = vt.assemble([(core, 0, 0), (core, 0, 0)], [1500], rate, tone, 25.0)
    assert abs(float(long_join[rate - 1])) < 0.01 and abs(float(long_join[rate - int(0.15 * rate) - 5])) > 0.25          # the last 150 ms fade
    short_join, _ = vt.assemble([(core, 0, 0), (core, 0, 0)], [200], rate, tone, 25.0)
    assert abs(abs(float(short_join[rate - 1])) - 0.3) < 1e-6          # a short join is not faded
    assert abs(float(short_join[-1])) < 0.01          # the last span of a unit trails off


def test_a_hard_stop_at_the_end_of_a_word_becomes_a_decay_into_what_follows():
    import numpy as np
    from mathula_tv import voice_takes as vt

    rate = 24000
    rng = np.random.default_rng(3)
    word = (0.2 * np.sin(np.linspace(0, 2000 * np.pi, int(1.0 * rate)))).astype("float32")
    tail = (0.004 * rng.standard_normal(int(0.5 * rate))).astype("float32")
    core = np.concatenate([word, tail])
    out, stop = vt.soften_stop(core, rate)
    assert abs(stop - 1.0) < 0.04
    hop = int(0.02 * rate)

    def level(a):
        return [10 * np.log10(max(float(np.mean(a[k * hop:(k + 1) * hop] ** 2)), 1e-12)) for k in range(len(a) // hop)]

    assert max(abs(x - y) for x, y in zip(level(core), level(core)[1:])) > 25          # the step it had
    assert max(x - y for x, y in zip(level(out), level(out)[1:])) < 9          # a slope now
    assert np.array_equal(out[int(1.05 * rate):], core[int(1.05 * rate):]) and np.array_equal(out[: int(0.8 * rate)], core[: int(0.8 * rate)])
    steady = np.full(rate, 0.2, dtype="float32")
    assert vt.soften_stop(steady, rate)[1] is None          # no stop, no change



def test_weak_bursts_in_a_long_pause_are_one_stray_sound_even_close_to_the_next_word():
    import numpy as np
    from mathula_tv import voice_takes as vt

    rate = 24000
    rng = np.random.default_rng(12)
    noise = lambda s, level: rng.normal(0, level, int(s * rate)).astype(np.float32)
    speech, quiet, weak = (lambda s: noise(s, 0.08)), (lambda s: noise(s, 0.0001)), (lambda s: noise(s, 0.012))          # weak: about 16 dB under the speech
    bursts = [weak(0.14), quiet(0.03), weak(0.06), quiet(0.05), weak(0.12), quiet(0.01), weak(0.03)]                      # job 65015389 0:37: the tail of the reference, in pieces
    audio = np.concatenate([speech(2.0), quiet(0.5), *bursts, quiet(0.09), speech(2.0)])
    words = [(0.0, 2.0), (3.03, 5.03)]
    found = vt.find_stray_sounds(audio, rate, words)
    assert len(found) == 1 and abs(found[0][0] / rate - 2.5) < 0.03 and abs(found[0][1] / rate - 2.94) < 0.03
    loud = np.concatenate([speech(2.0), quiet(0.5), speech(0.14), quiet(0.03), speech(0.06), quiet(0.05), speech(0.12), quiet(0.01), speech(0.03), quiet(0.09), speech(2.0)])
    assert vt.find_stray_sounds(loud, rate, words) == []                                                                   # as loud as speech beside a word: part of the word
    assert vt.find_stray_sounds(audio, rate, [(0.0, 2.0), (2.55, 5.03)]) == []                                            # the pause is short: nothing is judged this way

def test_a_loud_sound_stranded_well_inside_a_pause_of_a_second_is_a_stray():
    import numpy as np
    from mathula_tv import voice_takes as vt

    rate = 24000
    rng = np.random.default_rng(5)
    noise = lambda s, level: rng.normal(0, level, int(s * rate)).astype(np.float32)
    speech, quiet, weak = (lambda s: noise(s, 0.08)), (lambda s: noise(s, 0.0001)), (lambda s: noise(s, 0.012))
    stray = [speech(0.28), quiet(0.05), weak(0.04), quiet(0.11), weak(0.18)]          # job d2aa206e 1:13
    audio = np.concatenate([speech(2.0), quiet(0.6), *stray, quiet(0.13), speech(2.0)])
    found = vt.find_stray_sounds(audio, rate, [(0.0, 2.0), (3.39, 5.39)])
    assert len(found) == 1 and abs(found[0][0] / rate - 2.6) < 0.03 and abs(found[0][1] / rate - 3.26) < 0.03
    near = np.concatenate([speech(2.0), quiet(1.0), speech(0.28), quiet(0.1), speech(2.0)])
    assert vt.find_stray_sounds(near, rate, [(0.0, 2.0), (3.38, 5.38)]) == []          # it stands next to the following word: it may be that word's own beginning
