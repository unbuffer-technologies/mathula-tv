import numpy as np

from mathula_tv import voice_pace as vp


def _speech(seconds, rate=24000):
    return (0.2 * np.random.default_rng(1).normal(0, 1, int(seconds * rate))).astype(np.float32)


def test_a_clips_pace_is_its_text_over_its_length_after_the_voices_own_trimming():
    text = "a" * 73          # 73 points and the full stop: 73.5
    speech = np.concatenate([np.zeros(24000, np.float32), _speech(2.5), np.zeros(72000, np.float32), _speech(2.5), np.zeros(24000, np.float32)])
    pace = vp.clip_points_per_s(speech, 24000, text)          # 3 s of silence inside becomes 0.4 s, the edges 0.1 and 0.2 s
    assert abs(pace - 73.5 / (5.0 + 0.4 + 0.3)) < 0.5


def test_the_speed_only_slows_a_clip_faster_than_the_voices_target():
    assert vp.speed_for(14.6, 13.2) == 0.904
    assert vp.speed_for(14.2, 13.2) == 0.93
    assert vp.speed_for(18.3, 13.2) == 0.9          # clamped
    assert vp.speed_for(12.7, 13.2) == 1.0 and vp.speed_for(11.6, 13.2) == 1.0          # never sped up
    assert vp.speed_for(13.3, 13.2) == 1.0          # inside the dead band
    assert vp.speed_for(None, 13.2) == 1.0 and vp.speed_for(14.0, 0) == 1.0
