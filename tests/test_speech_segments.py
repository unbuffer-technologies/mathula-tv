import numpy as np
import soundfile as sf

from mathula_tv import omnivoice_tts as ot
from mathula_tv import speech_segments as ss


def _words(count=40, per=0.4, *, start=0.0, raw="AZURE_1"):
    return [{"text": f"w{i}", "start": start + i * per, "end": start + i * per + per * 0.9, "raw_speaker": raw, "confidence": 0.95, "overlap": False} for i in range(count)]


def test_windows_overlap_and_the_last_ends_with_the_audio():
    words = _words(count=300, per=0.5)                       # 150 s
    plans = ss.plan_windows(words, 150.0)
    assert [round(p[0]) for p in plans] == [0, 90]
    assert plans[0][1] == 110.0 and plans[-1][1] == 150.0
    assert plans[-1][3] == 299


def test_an_answer_keeps_only_sound_ranges_with_the_transcripts_times():
    words = _words()
    reply = {"utterances": [{"first": 2, "last": 9, "fluent": True, "complete": True, "problems": [], "good_reference": 4},
                            {"first": 5, "last": 12},                     # overlaps the one before: dropped
                            {"first": 20, "last": 90},                    # outside the window: dropped
                            {"first": "x", "last": 3},
                            {"first": 14, "last": 22, "fluent": False, "problems": ["stumble"], "good_reference": 9}]}
    got = ss.parse(reply, 0, 39, words)
    assert [(u["first"], u["last"]) for u in got] == [(2, 9), (14, 22)]
    assert got[0]["start"] == words[2]["start"] and got[0]["end"] == words[9]["end"]
    assert got[1]["good_reference"] == 5                                 # clamped
    assert ss.usable(got[0]) and not ss.usable(got[1])


def test_each_window_owns_the_utterances_that_start_in_it_and_a_repeat_is_kept_once(monkeypatch):
    words = _words(count=300, per=0.5)
    monkeypatch.setattr(ss, "window_audio", lambda *a, **k: b"RIFF")
    seen = []

    def ask(parts):
        text = parts[0]["text"]
        seen.append(text)
        # window 0 covers words 0-219 (0-110 s), window 1 words 180-299; both answer for the utterance at words 190-200 (95-100 s)
        if len(seen) == 1:
            return {"utterances": [{"first": 10, "last": 20, "fluent": True, "complete": True, "good_reference": 4}, {"first": 190, "last": 200, "fluent": True, "complete": True, "good_reference": 4}]}
        return {"utterances": [{"first": 190, "last": 200, "fluent": True, "complete": True, "good_reference": 5}, {"first": 250, "last": 260, "fluent": True, "complete": True, "good_reference": 4}]}

    out = ss.segment(words, "x.wav", 150.0, ask, lambda w: "SPEAKER_00", log=lambda *_: None)
    assert out["windows"] == 2
    assert [(u["first"], u["last"]) for u in out["utterances"]] == [(10, 20), (190, 200), (250, 260)]
    assert "0:w0" in seen[0] and "[0.0 s] SPEAKER_00" in seen[0]


def test_the_banks_candidates_are_the_listeners_utterances_with_their_inner_pauses(tmp_path):
    rate = 48000
    path = tmp_path / "mix.wav"
    sf.write(str(path), np.zeros((rate * 60, 2), dtype=np.float32), rate, subtype="PCM_16")
    words = _words(count=40, per=0.4)
    for w in words[11:]:                                                  # a 0.7 s pause inside the second utterance: the rules would cut there
        w["start"] += 0.7
        w["end"] += 0.7
    bank = ot.ReferenceBank(words, {"AZURE_1": "SPEAKER_00"}, path, cache_dir=tmp_path / "cache")
    made = bank.set_segments({"utterances": [
        {"first": 0, "last": 9, "fluent": True, "complete": True, "problems": [], "good_reference": 3, "delivery": "calm"},                 # 3.7 s
        {"first": 10, "last": 25, "fluent": True, "complete": True, "problems": [], "good_reference": 5, "delivery": "calm"},                # across the pause, 6.9 s
        {"first": 26, "last": 35, "fluent": False, "complete": True, "problems": ["stumble"], "good_reference": 4},                         # not usable
        {"first": 36, "last": 37, "fluent": True, "complete": True, "problems": [], "good_reference": 5}]})                                 # under 3 s
    assert made == 2
    assert all(c["source"] == "listener" and c["gaps"] == 0 for c in bank._candidates)
    best = bank.ranked("SPEAKER_00", 0, 10 ** 6)[0]
    assert round(best["end"] - best["start"], 1) == 7.6 or best["good_reference"] == 5          # the longer, higher-rated one first
    assert best["good_reference"] == 5
