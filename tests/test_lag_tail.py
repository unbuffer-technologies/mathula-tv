"""A unit's audio that runs past the end of the video is still found where it starts."""
import numpy as np

from mathula_tv import sentence_dub as sd


def test_a_piece_running_past_the_end_is_found():
    rate = 8000
    noise = np.random.default_rng(0)
    piece = noise.standard_normal(5 * rate).astype(np.float32)
    start = int(7.5 * rate)
    video = np.zeros(12 * rate, dtype=np.float32)          # the piece's last half second falls off the end
    video[start:] = piece[:len(video) - start]
    at, alike = sd.lag(video, piece, rate)
    assert at == start / rate
    assert alike > 0.9


def test_a_piece_inside_is_found_as_before():
    rate = 8000
    piece = np.random.default_rng(1).standard_normal(2 * rate).astype(np.float32)
    video = np.zeros(10 * rate, dtype=np.float32)
    video[3 * rate:5 * rate] = piece
    at, alike = sd.lag(video, piece, rate)
    assert at == 3.0 and alike > 0.99
