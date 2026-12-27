from mathula_tv import meaning_read, script_checks


def _item(n, text, speaker="S0"):
    return {"item_id": f"u{n}", "zulu_text": text, "speaker_id": speaker}


def test_a_full_stop_where_the_speaker_carries_on_is_named_and_a_comma_or_another_speaker_is_not() -> None:
    english = {"u1": "there is sort of a resentment", "u2": "from voters.", "u3": "and during his", "u4": "presidency.", "u5": "so I was", "u6": "Yeah."}
    items = [_item(1, "Kunokunganeliseki."), _item(2, "Kusuka kubavoti."), _item(3, "ngesikhathi sobuholi bakhe,"), _item(4, "baxosha unobhala."), _item(5, "Bengi."), _item(6, "Yebo.", "S1")]
    found = script_checks.cut_sentences(items, lambda i: english[i["item_id"]])
    assert [(f["item_id"], f["next_item_id"]) for f in found] == [("u1", "u2")]


def test_a_phrase_said_three_times_is_named_once_at_its_longest_and_names_are_left_alone() -> None:
    items = [_item(1, "Lokho kukodwa kuhle. UCyril Ramaphosa UMengameli, yena."), _item(2, "Lokho kukodwa futhi. UCyril Ramaphosa UMengameli."), _item(3, "Ngakho lokho kukodwa. UCyril Ramaphosa UMengameli.")]
    found = script_checks.said_often(items)
    assert [(f["phrase"], f["times"], f["units"]) for f in found] == [("lokho kukodwa", 3, ["u1", "u2", "u3"])]
    assert script_checks.said_often(items[:2]) == []


def test_nothing_to_say_adds_no_key() -> None:
    assert script_checks.for_submit([_item(1, "Yebo.")], lambda i: "Yes.") == {}


def test_the_meaning_notes_list_differences_in_video_order_and_say_what_was_not_read() -> None:
    units = [{"id": "u2", "start_s": 62.0, "sentences": ["Waxoshwa.", "Kunjalo."]}, {"id": "u1", "start_s": 4.0, "sentences": ["Yebo."]}]
    answers = {"u2": {"sentences": [{"n": 1, "difference": "recalled became expelled", "weight": 2}]}, "u1": {"sentences": [{"n": 1, "difference": "other words", "weight": 1}]}}
    assert meaning_read.notes(units, answers) == ['u2 (1:02): "Waxoshwa." -> recalled became expelled', "u2 (1:02): 1 of 2 sentences not read"]


def test_the_workbench_hands_the_checks_the_english_of_its_segments() -> None:
    from types import SimpleNamespace

    from mathula_tv.dub_workbench import Workbench

    bench = SimpleNamespace(segments=[{"segment_id": "a", "restored_text": "even if there are glaring"}, {"segment_id": "b", "restored_text": "solutions."}])
    bench._english_of_item = lambda item: Workbench._english_of_item(bench, item)
    items = [{"item_id": "u1", "zulu_text": "yize zikhona.", "source_segment_ids": ["a"], "speaker_id": "S0"}, {"item_id": "u2", "zulu_text": "Yebo.", "source_segment_ids": ["b"], "speaker_id": "S0"}]
    found = Workbench._script_checks(bench, items)
    assert found["sentences_cut_at_a_unit_edge"]["units"][0]["item_id"] == "u1"
    from mathula_tv.dub_agent import slim_submit

    assert slim_submit({"accepted": True, "headline": {}, **found})["sentences_cut_at_a_unit_edge"] == found["sentences_cut_at_a_unit_edge"]          # the agent gets an allow-list of keys
