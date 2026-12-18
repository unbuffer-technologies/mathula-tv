from mathula_tv import phrase_pairs as pp


ENGLISH = [{"i": k, "s": float(k)} for k in range(40)]
DUB = [{"i": 0, "w": "Ukugxekwa", "unit": 0, "sent": 0}, {"i": 1, "w": "kwakho,", "unit": 0, "sent": 0}, {"i": 2, "w": "Manje", "unit": 0, "sent": 1}, {"i": 3, "w": "sekubanjwa", "unit": 0, "sent": 1},
       {"i": 4, "w": "Selubopha.", "unit": 0, "sent": 2}, {"i": 5, "w": "Yebo", "unit": 1, "sent": 0}]


def test_a_pair_is_kept_only_if_a_second_listening_made_it_too():
    first = [{"dub": [0, 1], "english": [0, 3]}, {"dub": [2, 3], "english": [10, 12]}, {"dub": [4, 4], "english": [20, 21]}]
    second = [{"dub": [0, 1], "english": [0, 2]}, {"dub": [2, 3], "english": [14, 16]}]          # the second pair's English phrase begins 4 s elsewhere; the third is not made at all
    assert pp.confirmed(first, second, ENGLISH) == [first[0]]


def test_the_pairing_gives_each_sentence_the_second_its_english_phrase_begins_and_none_where_unpaired():
    data = pp.build([{"dub": [0, 1], "english": [3, 5]}, {"dub": [2, 3], "english": [10, 12]}], DUB, ENGLISH, ["u-001", "u-002"])
    assert data["units"]["u-001"] == [{"first": "ukugxekwa", "english_start": 3.0}, {"first": "manje", "english_start": 10.0}, {"first": "selubopha", "english_start": None}]
    assert data["units"]["u-002"] == [{"first": "yebo", "english_start": None}]


def test_a_join_without_an_anchor_is_filled_from_the_pairing_and_the_order_is_kept(tmp_path):
    data = pp.build([{"dub": [2, 3], "english": [10, 12]}, {"dub": [4, 4], "english": [20, 21]}], DUB, ENGLISH, ["u-001", "u-002"])
    pp.save(tmp_path, data)
    spans = ["Ukugxekwa kwakho,", "Manje sekubanjwa", "Selubopha."]
    assert pp.fill_targets([None, None], spans, "u-001", tmp_path, 4.0) == [6.0, 16.0]
    assert pp.fill_targets([8.0, None], spans, "u-001", tmp_path, 4.0) == [8.0, 16.0]          # an anchor of the words stands
    assert pp.fill_targets([None, None], spans, "u-001", tmp_path, 12.0) == [None, 8.0]          # a phrase before the unit's first word is no target
    assert pp.fill_targets([None, 5.0], spans, "u-001", tmp_path, 4.0) == [6.0, None]          # not after the one before it: dropped
    assert pp.english_start(tmp_path, "u-001", 1, "Manje") == 10.0 and pp.english_start(tmp_path, "u-001", 1, "Kodwa") is None
    assert pp.stamp(tmp_path) and pp.stamp(tmp_path / "nowhere") == ""
