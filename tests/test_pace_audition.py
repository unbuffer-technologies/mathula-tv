from mathula_tv import pace_audition as pa


def _words(spec):
    out, t = [], 0.0
    for text, dur, gap in spec:
        out.append({"text": text, "start": t, "end": t + dur})
        t += dur + gap
    return out


def test_the_fastest_four_seconds_of_a_speaker_is_found_inside_one_turn():
    slow = [("the", 0.4, 0.1)] * 12                                               # 12 one-syllable words over 6 s
    fast = [("remarkable", 0.3, 0.05)] * 12                                       # 12 five-syllable words over 4.2 s
    words = _words(slow + fast)
    found = pa.fastest_region(words, [(0.0, words[-1]["end"])])
    assert found["start"] >= 5.5 and found["rate"] > 10 and found["syllables"] >= 8 * 4
    assert pa.fastest_region(words, [(0.0, 3.0)]) is None                         # a turn shorter than the stretch holds none


def test_the_zulu_sentence_that_covers_a_place_in_the_unit_is_chosen_by_syllables():
    spans = ["ababab ababab", "ab", "abababab abababab abababab"]                 # about 6, 1, 12 syllables
    assert pa.choose_span(spans, 0.0) == 0 and pa.choose_span(spans, 0.2) == 0
    assert pa.choose_span(spans, 0.9) == 2 and pa.choose_span(spans, 1.0) == 2


def test_a_kept_rung_is_the_rate_it_comes_to_and_a_faster_job_makes_it_stale(tmp_path):
    english = {"start": 10.0, "end": 14.0, "text": "x", "rate": 6.5}
    kept = pa.record(person="Heidi Giokos", job="0afa30e8", speaker="AZURE_1", english=english, zulu_text="z", natural_rate=7.2, percent=20)
    assert kept["zulu_rate_ok"] == 6.0 and kept["ratio_to_english"] == round(6.0 / 6.5, 2)
    path = tmp_path / "pace_auditions.json"
    pa.commit(path, kept)
    assert pa.kept_for(path, "Heidi Giokos")["percent"] == 20
    assert pa.needs_reaudition(kept, {"rate": 6.6}) is None
    assert "faster" not in (pa.needs_reaudition(kept, {"rate": 7.5}) or "") and "7.5" in pa.needs_reaudition(kept, {"rate": 7.5})
    assert pa.needs_reaudition(None, None) == "this speaker has not been auditioned"
    pa.commit(path, pa.record(person="Heidi Giokos", job="x", speaker="A", english=english, zulu_text="z", natural_rate=7.0, percent=10))
    assert len(pa.kept_for(path, "Heidi Giokos")["history"]) == 1


def test_a_role_in_the_context_ledger_finds_the_person_by_a_name(tmp_path):
    path = tmp_path / "pace_auditions.json"
    english = {"start": 1.0, "end": 5.0, "text": "x", "rate": 6.0}
    pa.commit(path, pa.record(person="Heidi Giokos", job="j", speaker="S", english=english, zulu_text="z", natural_rate=7.0, percent=10))
    assert pa.match_person(path, "SABC News anchor (Heidi)")["person"] == "Heidi Giokos"
    assert pa.match_person(path, "Adv Shamila Batohi") is None
