"""The per-sentence build keeps the join of a mixed-in name beside the name (mix_word_run reach_s)."""
import numpy as np

from mathula_tv import omnivoice_tts as ot
from test_omnivoice_natural import RATE, _dominant, _spoken, _words_at


def test_with_a_reach_the_word_beside_a_name_keeps_its_own_draw_even_where_the_only_quiet_point_is_deep_inside_it():
    rate = RATE
    words = [(0.1, 0.7), (0.72, 1.1), (1.25, 1.65)]                                                     # the word before runs into the name
    host, snippet = _spoken(rate, 1.8, words, 150), _spoken(rate, 1.8, words, 300)
    host[int(0.36 * rate): int(0.40 * rate)] = 0.0                                                      # a stop's closure half way through the word before
    snippet[int(0.36 * rate): int(0.40 * rate)] = 0.0
    far, _ = ot.mix_word_run(host, rate, _words_at(words), 1, 1, snippet, _words_at(words), 1, 1, sync=False)
    near, _ = ot.mix_word_run(host, rate, _words_at(words), 1, 1, snippet, _words_at(words), 1, 1, sync=False, reach_s=0.1)
    assert not np.array_equal(far[: int(0.55 * rate)], host[: int(0.55 * rate)])                        # as before: the join goes back to the closure and the rest of the word is the other draw's
    assert np.array_equal(near[: int(0.55 * rate)], host[: int(0.55 * rate)])                           # with a reach the word is the host's up to the name's side
    assert abs(_dominant(near[int(0.8 * rate): int(1.05 * rate)], rate) - 300) < 20                     # and the name is still the other draw's
