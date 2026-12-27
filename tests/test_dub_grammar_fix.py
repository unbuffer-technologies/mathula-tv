from mathula_tv.dub_grammar_fix import apply_fixes


def _items():
    return [{"item_id": "u1", "zulu_text": "Ngifuna ukuveza ngalokho okwenziwe uMnyango Wezasekhaya. Ngo-2008 bahlukanise."},
            {"item_id": "u2", "zulu_text": "Lokhu kulungile futhi lokhu kulungile."}]


def test_a_grammar_finding_with_one_matching_phrase_is_put_in():
    grammar = {"u1": [{"kind": "grammar", "phrase": "okwenziwe uMnyango", "fix": "okwenziwe nguMnyango", "problem": "agent"}]}
    fixed, applied, left = apply_fixes(_items(), grammar)
    assert "okwenziwe nguMnyango Wezasekhaya" in fixed[0]["zulu_text"] and len(applied) == 1 and not left
    assert fixed[1] == _items()[1]                                                          # a unit with no finding is untouched
    assert _items()[0]["zulu_text"].count("nguMnyango") == 0                                # the input is not changed


def test_what_a_person_should_weigh_is_left_alone_and_says_why():
    grammar = {"u1": [{"kind": "fused", "phrase": "ngalokho", "fix": "x", "problem": ""},
                      {"kind": "grammar", "phrase": "Ngo-2008", "fix": "Ngo-2009", "problem": ""},          # a figure
                      {"kind": "grammar", "phrase": "zzz", "fix": "y", "problem": ""}],                    # not in the text
               "u2": [{"kind": "grammar", "phrase": "lokhu kulungile", "fix": "loko kulungile", "problem": ""}]}          # stands once in its own case... and "Lokhu" capital elsewhere
    fixed, applied, left = apply_fixes(_items(), grammar)
    why = {row["phrase"]: row["why"] for row in left}
    assert "fused" in why["ngalokho"] and "figure" in why["Ngo-2008"] and "0 times" in why["zzz"]
    assert fixed[0]["zulu_text"] == _items()[0]["zulu_text"]
    assert [a["unit"] for a in applied] == ["u2"]


def test_a_fix_that_moves_the_length_a_second_is_a_new_fit_not_a_grammar_repair():
    grammar = {"u1": [{"kind": "grammar", "phrase": "okwenziwe uMnyango", "fix": "okwenziwe nguMnyango osebenza kanzima ngokuzinikela okukhulu", "problem": ""}]}
    fixed, applied, left = apply_fixes(_items(), grammar)
    assert not applied and "length" in left[0]["why"] and fixed[0] == _items()[0]


def test_the_repair_writes_a_copy_with_the_fixes_and_names_it_for_the_finish(tmp_path):
    import json
    from types import SimpleNamespace

    from mathula_tv import dub_grammar_fix as fx

    run = tmp_path / "experience" / "runs" / "r-1" / "abcdef12" / "r1"
    run.mkdir(parents=True)
    (run / "submission.json").write_text(json.dumps({"run_id": "r-1", "items": _items()}), encoding="utf-8")
    (tmp_path / "jobs" / "abcdef12xyz").mkdir(parents=True)
    settings = SimpleNamespace(work_dir=tmp_path)
    reader = lambda items, root: {"u1": [{"kind": "grammar", "phrase": "okwenziwe uMnyango", "fix": "okwenziwe nguMnyango", "problem": ""}]}
    said: list = []
    out = fx.repair(settings, job_id="abcdef12xyz", run_id="r-1", progress=said.append, grammar_reader=reader)
    assert out["run"] == "r-1-g" and (tmp_path / "jobs" / "abcdef12xyz" / "output" / "repaired_run.txt").read_text() == "r-1-g"
    copy = json.loads((tmp_path / "experience" / "runs" / "r-1-g" / "abcdef12" / "r1" / "submission.json").read_text(encoding="utf-8"))
    assert "nguMnyango" in copy["items"][0]["zulu_text"] and copy["run_id"] == "r-1-g"
    none = fx.repair(settings, job_id="abcdef12xyz", run_id="r-1", progress=said.append, grammar_reader=lambda items, root: {})
    assert none["fixed"] == [] and (tmp_path / "jobs" / "abcdef12xyz" / "output" / "repaired_run.txt").read_text() == "r-1"
