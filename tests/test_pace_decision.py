from mathula_tv import pace_decision as pd


def _answer(best, **verdicts):
    return {"clips": verdicts, "best": best, "also_acceptable": []}


def test_the_lowest_unfaulted_rung_that_any_call_named_best_is_chosen():
    labels = [{"A": 15, "B": 25, "C": 35, "D": 45}] * 3
    base = {"A": {"vs_english": "faster", "rushed": True}, "B": {"vs_english": "matches"}, "C": {"vs_english": "matches"}, "D": {"vs_english": "slower", "sluggish": True}}
    answers = [_answer("C", **base), _answer("C", **base), _answer("B", **base)]
    chosen = pd.choose(pd.tally(answers, labels))
    assert chosen["percent"] == 25 and chosen["counts"]["15"]["rushed"] == 3 and chosen["counts"]["45"]["sluggish"] == 3          # B was named best once, C twice: the lower one


def test_a_faulted_rung_named_best_is_out():
    labels = [{"A": 25, "B": 35, "C": 45}] * 3
    base = {"A": {"vs_english": "matches"}, "B": {"vs_english": "matches"}, "C": {"vs_english": "slower", "sluggish": True}}
    answers = [_answer("C", **base), _answer("C", **base), _answer("B", **base)]
    assert pd.choose(pd.tally(answers, labels), (25, 35, 45))["percent"] == 35          # C was named best twice but heard as sluggish three times; B once


def test_with_no_best_the_lowest_endorsed_rung_wins_and_silence_is_not_endorsement():
    labels = [{"A": 15, "B": 25, "C": 35}] * 3
    answers = [dict(_answer("none", A={"vs_english": "faster"}, B={"vs_english": "matches"}, C={"vs_english": "matches"}), also_acceptable=["B", "C"]) for _ in range(3)]
    assert pd.choose(pd.tally(answers, labels), (15, 25, 35))["percent"] == 25          # +15 had no vote of any kind


def test_when_no_rung_is_endorsed_the_one_with_the_most_votes_net_of_faults_is_chosen():
    labels = [{"A": 15, "B": 25}] * 3
    answers = [_answer("B", A={"rushed": True}, B={"sluggish": True}), _answer("B", A={"rushed": True}, B={}), _answer("A", A={"rushed": True}, B={"sluggish": True})]
    chosen = pd.choose(pd.tally(answers, labels), (15, 25))
    assert chosen["percent"] == 25          # B: two votes and two faults; A: one vote and three faults


def test_the_listener_is_given_every_rung_under_new_letters_each_call():
    seen = []

    def ask(parts):
        seen.append([p["text"] for p in parts if "text" in p and p["text"].startswith("Dub ")])
        return {"clips": {}, "best": "A"}

    answers, labels = pd.blind_calls(b"en", [{15: b"a", 25: b"b", 35: b"c", 45: b"d"}] * 3, ask, calls=3)
    assert len(answers) == 3 and all(sorted(l.values()) == [15, 25, 35, 45] for l in labels) and all(len(s) == 4 for s in seen)
    assert len({tuple(x) for x in seen}) > 1          # the order they are played in differs between calls


def test_decide_speaker_draws_each_rung_once_and_keeps_the_evidence():
    import numpy as np

    drawn = []

    def draw(percent, take):
        drawn.append((percent, take))
        return np.zeros(24000 * (1 + percent // 25), dtype="float32"), 24000

    def ask(parts):
        letters = [p["text"][4] for p in parts if "text" in p and p["text"].startswith("Dub ")]
        return {"clips": {l: {"vs_english": "matches"} for l in letters}, "best": letters[0], "also_acceptable": []}

    result = pd.decide_speaker(english_audio=np.zeros(16000, dtype="float32"), english_rate=16000, draw=draw, ask=ask, rungs=(15, 25, 35), calls=3)
    assert drawn == [(r, 0) for r in (15, 25, 35)] and result["percent"] in (15, 25, 35) and set(result["lengths_s"]) == {"15", "25", "35"} and all(len(v) == 1 for v in result["lengths_s"].values()) and len(result["answers"]) == 3


def test_a_finished_decision_is_reused(tmp_path):
    (tmp_path / "native_dub").mkdir()
    (tmp_path / "native_dub" / "pace_decision.json").write_text('{"speakers": {"SPEAKER_00": {"percent": 30}, "SPEAKER_01": {"skipped": "x"}}}', encoding="utf-8")
    assert pd.load_decision(tmp_path) == {"SPEAKER_00": 30.0} and pd.load_decision(tmp_path / "none") == {}


def test_the_listener_may_write_a_clip_as_dub_c():
    labels = [{"A": 25, "B": 35}] * 2
    reply = {"clips": {"Dub A": {"vs_english": "faster", "rushed": True}, "Dub B": {"vs_english": "matches"}}, "best": "Dub B", "also_acceptable": []}
    chosen = pd.choose(pd.tally([reply, reply], labels), (25, 35))
    assert chosen["percent"] == 35 and chosen["counts"]["25"]["rushed"] == 2
