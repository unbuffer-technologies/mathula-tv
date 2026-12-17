import json

from mathula_tv import reference_listen as rl


def _c(**kw):
    return {"heard": 3, **kw}


def test_a_clip_most_calls_found_a_fault_in_is_ruled_out_and_the_best_of_the_rest_is_chosen():
    counts = {0: _c(best=0, pace=2), 1: _c(best=2), 2: _c(best=1, ends=2), 3: _c(best=0)}
    chosen = rl.choose(counts, 4)
    assert chosen["index"] == 1 and chosen["ruled_out"] == [0, 2]


def test_a_tie_for_best_goes_to_the_banks_own_order_and_nobody_best_keeps_its_first_clip():
    assert rl.choose({0: _c(best=1), 1: _c(best=1)}, 2)["index"] == 0
    assert rl.choose({0: _c(), 1: _c()}, 2)["index"] == 0
    assert rl.choose({0: _c(pace=3), 1: _c(avoid=2)}, 2) is None and rl.choose({}, 2) is None


def test_the_letters_are_read_as_dub_style_labels_and_faults_counted():
    labels = [{"A": 0, "B": 1}] * 3
    reply = {"clips": {"Clip A": {"pace": "hesitant", "ends_clean": False}, "B": {"pace": "steady", "ends_clean": True}}, "best": "Clip B", "avoid": ["A"]}
    counts = rl.tally([reply] * 3, labels)
    assert counts[0]["pace"] == 3 and counts[0]["ends"] == 3 and counts[0]["avoid"] == 3 and counts[1]["best"] == 3
    assert rl.choose(counts, 2)["index"] == 1


def test_the_listener_hears_every_clip_with_its_transcript_in_a_new_order_each_call():
    seen = []

    def ask(parts):
        seen.append([p["text"] for p in parts if p.get("text", "").startswith("Clip ")])
        return {}

    answers, labels = rl.blind_calls([(b"a", "one"), (b"b", "two"), (b"c", "three"), (b"d", "four")], ask, calls=3)
    assert len(answers) == 3 and all(sorted(l.values()) == [0, 1, 2, 3] for l in labels) and len({tuple(s) for s in seen}) > 1
    assert any('transcript: "three"' in t for t in seen[0])


def test_a_pin_a_person_set_stands(tmp_path):
    (tmp_path / "reference_overrides.json").write_text(json.dumps({"abc12345": {"SPEAKER_00": 41.5}}), encoding="utf-8")
    assert rl.pin_unless_set(tmp_path, "abc12345", "SPEAKER_00", 10.0) is False and rl.pin_unless_set(tmp_path, "abc12345", "SPEAKER_01", 22.25) is True
    assert json.loads((tmp_path / "reference_overrides.json").read_text(encoding="utf-8")) == {"abc12345": {"SPEAKER_00": 41.5, "SPEAKER_01": 22.25}}
