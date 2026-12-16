from mathula_tv.dub_workbench import dead_air_units, settled_units


def group(group_id, shortfall, tail_pad=0, flags=()):
    return {"group_id": group_id, "shortfall_ms": shortfall, "tail_pad_ms": tail_pad, "flags": list(flags), "gates": {}}


def card(residual, groups):
    return {"headline": {"residual_dead_air_pct": residual}, "groups": groups}


def test_the_units_that_make_up_residual_dead_air_are_named_once_it_is_above_the_bar():
    c = card(5.7, [group("u1", 40), group("u2", 893), group("u3", 608, tail_pad=100), group("u4", 452), group("u5", 225), group("u6", 300)])
    named = dead_air_units(c)
    assert [g["group_id"] for g in named] == ["u2", "u3", "u4", "u6"]          # biggest first, after the render's own padding (u3: 608 - 100 = 508); u5 (225 ms) and u1 are under 250 ms
    assert named[0]["_early_ms"] == 893 and named[1]["_early_ms"] == 508


def test_nothing_is_named_while_the_residual_is_at_or_under_the_bar():
    assert dead_air_units(card(3.9, [group("u2", 893)])) == []
    assert dead_air_units({"headline": {}, "groups": [group("u2", 893)]}) == []


def test_a_unit_the_score_already_flags_is_not_named_twice():
    c = card(6.0, [group("u2", 893, flags=["dead_air"]), group("u3", 600)])
    assert [g["group_id"] for g in dead_air_units(c, {"u2"})] == ["u3"]


def test_a_named_unit_is_not_among_the_settled_ones_the_agent_is_told_to_leave_alone():
    c = card(6.0, [group("u2", 893), group("u3", 100)])
    assert settled_units(c) == ["u2", "u3"]                                     # no flag: the score alone reads both as settled
    named = {str(g["group_id"]) for g in dead_air_units(c)}
    assert [u for u in settled_units(c) if u not in named] == ["u3"]
