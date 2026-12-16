from mathula_tv import draw_defects as dd
from mathula_tv import whole_speech as ws


def _row(item, speaker, start, end, measured, early=0, english="It is so.", zulu="Kunjalo.", gap=0):
    return {"item_id": item, "speaker": speaker, "start_ms": start, "end_ms": end, "window_ms": end - start, "measured_ms": measured, "early_ms": early,
            "over_ms": max(0, measured - (end - start)), "english": english, "zulu": zulu, "gap_after_ms": gap}


def test_a_unit_that_runs_over_hands_a_clause_to_the_next_unit_that_ends_early() -> None:
    rows = [_row("u1", "A", 0, 10000, 11500, english="We went to the city and"), _row("u2", "A", 10500, 20000, 7000, early=2500, english="we spoke to everyone.")]
    shown = ws.view(rows)
    run = shown["runs"][0]
    assert run["units"] == ["u1", "u2"] and run["over_s"] == 1.5 and run["early_s"] == 2.5
    move = run["moves"][0]
    assert (move["from"], move["to"], move["about_s"]) == ("u1", "u2", 1.5) and move["english_continues"] is True
    assert run["boundaries"][0]["english_continues"] is True


def test_a_speech_that_is_short_everywhere_has_nothing_to_borrow() -> None:
    rows = [_row("u1", "A", 0, 10000, 8800, early=1200), _row("u2", "A", 10500, 20000, 8200, early=1300), _row("u3", "A", 20500, 30000, 8600, early=900)]
    run = ws.view(rows)["runs"][0]
    assert run["moves"] == [] and run["whole"].startswith("short overall")


def test_runs_stop_at_another_voice_and_neighbours_never_cross_it() -> None:
    rows = [_row("u1", "A", 0, 5000, 5000), _row("u2", "B", 5000, 9000, 9000 - 5000), _row("u3", "A", 9000, 14000, 5000), _row("u4", "A", 14000, 20000, 5000)]
    assert ws.view(rows)["runs"][0]["units"] == ["u3", "u4"]
    around = ws.neighbours(rows, "u3")
    assert around["before"] == [] and [r["item_id"] for r in around["after"]] == ["u4"]
    assert ws.neighbours(rows, "zz")["error"] == "unknown_unit"
    assert ws.view([_row("u1", "A", 0, 5000, 5000), _row("u2", "B", 5000, 9000, 4000)]) is None


def _words(*items):
    return [{"text": t, "start_s": a, "end_s": b, "span": 0} for t, a, b in items]


def test_a_pause_the_text_has_no_punctuation_for_is_found_and_a_comma_pause_is_not() -> None:
    words = _words(("sibhekene", 0.0, 0.5), ("ngqo", 0.55, 0.7), ("nalobu", 0.75, 1.2), ("bugebengu", 1.7, 2.3), ("nobubi.", 2.35, 2.8))
    found = dd.unmarked_pauses(words)
    assert [(d["word"], d["seconds"]) for d in found] == [("nalobu", 0.5)]
    with_comma = _words(("sibhekene", 0.0, 0.5), ("ngqo,", 0.55, 0.7), ("nalobu", 1.1, 1.5), ("bugebengu", 1.55, 2.1))
    assert dd.unmarked_pauses(with_comma) == []                                        # a comma pause is a place the text asked for
    assert "no comma or full stop" in dd.lines(found)[0]


def test_figures_and_other_spans_are_not_unmarked_pauses() -> None:
    figures = _words(("ka-twenty", 0.0, 0.5), ("twenty-nine", 1.2, 1.8))
    assert dd.unmarked_pauses(figures) == []
    across = [{"text": "yena", "start_s": 0.0, "end_s": 0.5, "span": 0}, {"text": "Kodwa", "start_s": 1.5, "end_s": 2.0, "span": 1}]
    assert dd.unmarked_pauses(across) == []
