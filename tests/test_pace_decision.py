from mathula_tv import pace_decision as pd


def _answer(best, **verdicts):
    return {"clips": verdicts, "best": best, "also_acceptable": []}


def test_the_rung_named_best_most_often_among_the_unfaulted_rungs_is_chosen():
    labels = [{"A": 15, "B": 25, "C": 35, "D": 45}] * 3
    answers = [
        _answer("C", A={"vs_english": "faster", "rushed": True}, B={"vs_english": "matches"}, C={"vs_english": "matches"}, D={"vs_english": "slower", "sluggish": True}),
        _answer("C", A={"vs_english": "faster", "rushed": True}, B={"vs_english": "matches"}, C={"vs_english": "matches"}, D={"vs_english": "slower", "sluggish": True}),
        _answer("B", A={"vs_english": "faster", "rushed": True}, B={"vs_english": "matches"}, C={"vs_english": "matches"}, D={"vs_english": "slower", "sluggish": True}),
    ]
    chosen = pd.choose(pd.tally(answers, labels))
    assert chosen["percent"] == 35 and chosen["counts"]["15"]["rushed"] == 3 and chosen["counts"]["45"]["sluggish"] == 3


def test_a_tie_goes_to_the_lower_rung_and_no_answer_gives_no_decision():
    labels = [{"A": 25, "B": 35}, {"A": 35, "B": 25}]
    answers = [_answer("A", A={"vs_english": "matches"}, B={"vs_english": "matches"}), _answer("A", A={"vs_english": "matches"}, B={"vs_english": "matches"})]
    assert pd.choose(pd.tally(answers, labels), (25, 35))["percent"] == 25
    assert pd.choose(pd.tally([{}, {}], labels), (25, 35)) is None


def test_when_every_rung_is_a_fault_the_rung_with_the_fewest_is_chosen():
    labels = [{"A": 15, "B": 25}] * 3
    rushed = {"A": {"rushed": True}, "B": {"sluggish": True}}
    answers = [_answer("A", **rushed), _answer("A", A={"rushed": True}, B={}), _answer("A", **rushed)]
    chosen = pd.choose(pd.tally(answers, labels), (15, 25))
    assert chosen["percent"] == 25          # B was heard as sluggish twice; A as rushed three times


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
    assert drawn == [(r, k) for r in (15, 25, 35) for k in range(3)] and result["percent"] in (15, 25, 35) and set(result["lengths_s"]) == {"15", "25", "35"} and all(len(v) == 3 for v in result["lengths_s"].values()) and len(result["answers"]) == 3


def test_a_finished_decision_is_reused(tmp_path):
    (tmp_path / "native_dub").mkdir()
    (tmp_path / "native_dub" / "pace_decision.json").write_text('{"speakers": {"SPEAKER_00": {"percent": 30}, "SPEAKER_01": {"skipped": "x"}}}', encoding="utf-8")
    assert pd.load_decision(tmp_path) == {"SPEAKER_00": 30.0} and pd.load_decision(tmp_path / "none") == {}


def test_the_listener_may_write_a_clip_as_dub_c():
    labels = [{"A": 25, "B": 35}]
    chosen = pd.choose(pd.tally([{"clips": {"Dub A": {"vs_english": "faster", "rushed": True}, "Dub B": {"vs_english": "matches"}}, "best": "Dub B", "also_acceptable": []}], labels), (25, 35))
    assert chosen["percent"] == 35 and chosen["counts"]["25"]["rushed"] == 1
