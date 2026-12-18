import random
from types import SimpleNamespace

import numpy as np
import pytest

from mathula_tv import draw_listen, draw_tools, draws


class Ref:
    start_s, end_s = 50.16, 56.68


class FakeVoice:
    default_voice = "v"

    def __init__(self):
        self.spoken = []

    def plan(self, group, voice, corpus):
        return ["Ukugxekwa kwakho, Advocate Mothibi.", "Manje sekubanjwa."], [700]

    def reference_for(self, group, corpus):
        return Ref()

    def speak(self, group, spans, gaps, corpus, retakes=None):
        self.spoken.append(dict(retakes or {}))
        return np.zeros(2400, dtype="float32"), 24000, {}, {}, Ref()


def workbench(tmp_path):
    (tmp_path / "episode").mkdir()
    store = SimpleNamespace(root=str(tmp_path / "experience"), load_corpus=lambda: {"clips": {"clip1": {"job_id": "job1"}}})
    return SimpleNamespace(tts=FakeVoice(), last_items=[{"item_id": "u-001", "speaker_id": "SPEAKER_00", "start_ms": 0, "end_ms": 9000, "zulu_text": "Ukugxekwa kwakho, Advocate Mothibi. Manje sekubanjwa."}],
                           pronunciation_root=tmp_path / "corpus", voices={}, segments=[], store=store, _episode=lambda: {"dir": str(tmp_path / "episode"), "clip_id": "clip1"})


def fake_ask(parts):
    """Ranks the dub lettered A best, then B, C, D, whatever retake it is; marks fall with the letter."""
    letters = [p["text"][4:5] for p in parts if p.get("text", "").startswith("DUB ")]
    if not letters:
        return {"phrases": [], "overall_wps": 2.5, "style": "measured", "what_a_good_dub_must_keep": "pauses"}
    return {"per_dub": {l: {"fits_speaker": 9 - i, "drags": i, "hurried": 0, "continuity": 8, "off": "" if i == 0 else "an ending"} for i, l in enumerate(letters)}, "ranking_best_to_worst": letters}


def test_the_listener_report_is_per_retake_with_the_calls_ranking_and_whether_they_agree():
    candidates = [(0, b"w0"), (1, b"w1"), (2, b"w2")]
    report = draw_listen.hear(fake_ask, b"src", candidates, "Ukugxekwa kwakho,", calls=2)
    best_by_call = []
    for seed in (1, 2):
        order = list(candidates)
        random.Random(seed).shuffle(order)
        best_by_call.append(order[0][0])           # the dub lettered A in that call is the best by the fake's ranking
    assert report["best_in_each_call"] == best_by_call
    assert report["calls_agree_on_best"] == (len(set(best_by_call)) == 1)
    assert set(report["per_retake"]) == {0, 1, 2} and all(v["heard_in_calls"] == 2 for v in report["per_retake"].values())
    assert report["speaker"]["style"] == "measured"


def test_hearing_draws_speaks_the_unit_with_each_retake_of_the_sentence_and_keeps_the_files_and_ceilings(tmp_path, monkeypatch):
    wb = workbench(tmp_path)
    monkeypatch.setattr(draw_tools, "_source_wav", lambda *a, **k: b"src")
    out = draw_tools.hear_draws(wb, "u-001", 1, ask=fake_ask)
    assert out["retakes_heard"] == [0, 1, 2, 3] and out["current_retake"] == 0 and out["text"].startswith("Ukugxekwa")
    assert wb.tts.spoken == [{0: 0}, {0: 1}, {0: 2}, {0: 3}] and all(path.endswith(".wav") for path in out["files"].values())
    assert draw_tools.hear_draws(wb, "u-001", 1, ask=fake_ask)["sentences_heard_this_run"] == 1
    again = draw_tools.hear_draws(wb, "u-001", 1, ask=fake_ask)          # a third hearing of the same sentence
    assert again["error"] == "ceiling"
    assert draw_tools.hear_draws(wb, "u-009", 1, ask=fake_ask)["error"] == "bad_request"
    assert draw_tools.hear_draws(wb, "u-001", 7, ask=fake_ask)["error"] == "bad_request"
    for n in range(draw_tools.MAX_SENTENCES):
        wb.__dict__["_draw_state"]["heard"][f"x#{n}"] = {"hearings": 1}
    assert draw_tools.hear_draws(wb, "u-001", 2, ask=fake_ask)["error"] == "ceiling"


def test_choosing_a_draw_writes_the_studios_mark_tagged_as_the_agents(tmp_path):
    wb = workbench(tmp_path)
    out = draw_tools.choose_draw(wb, "u-001", 1, 3, "ends cleanly and joins the next sentence")
    assert out["ok"] and out["retake"] == 3
    store = draws.load(tmp_path / "corpus")
    assert draws.retake_for(store, "Ukugxekwa kwakho, Advocate Mothibi.", 50.16, 56.68) == 3
    assert next(iter(store["marks"].values()))["note"].startswith("agent: ends cleanly")
    assert draw_tools.choose_draw(wb, "u-001", 1, 12)["error"] == "bad_request"
    assert draw_tools.choose_draw(wb, "u-001", 5, 1)["error"] == "bad_request"
