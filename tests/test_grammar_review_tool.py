import json

from mathula_tv import dub_agent, dub_judge, zulu_grammar
from mathula_tv.dub_workbench import GRAMMAR_REVIEW_CEILING, Workbench


class _Reviewer:
    def __init__(self):
        self.calls = 0

    def grammar(self, units):
        self.calls += 1
        return {u["id"]: [{"phrase": "ikomiti yesigungu", "kind": "grammar", "problem": "class 5", "fix": "ikomiti lesigungu"}] for u in units}


def _workbench(tmp_path, *, judge=None, reviewer=None):
    wb = Workbench(store=None, tts_factory=lambda: object(), measure_root=tmp_path, judge=judge)
    wb.grammar_reviewer = reviewer
    run = tmp_path / "run"
    run.mkdir()
    (run / "submission.json").write_text(json.dumps({"items": [{"item_id": "u1", "source_segment_ids": ["s1"], "zulu_text": "ikomiti yesigungu ilindele"}]}), encoding="utf-8")
    wb.episode = {"dir": str(run)}
    wb.segments = [{"segment_id": "s1", "source_text": "The committee is waiting."}]
    return wb


def _rewrite(wb, zulu, item_id="u1"):
    path = __import__("pathlib").Path(wb.episode["dir"]) / "submission.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for item in data["items"]:
        if item["item_id"] == item_id:
            item["zulu_text"] = zulu
    path.write_text(json.dumps(data), encoding="utf-8")


def test_the_grammar_reader_works_with_the_meaning_judge_switched_off(tmp_path):
    reviewer = _Reviewer()
    wb = _workbench(tmp_path, judge=None, reviewer=reviewer)
    out = wb.grammar_review()
    assert out["units"][0]["issues"][0]["fix"] == "ikomiti lesigungu" and reviewer.calls == 1


def test_without_any_reviewer_the_tool_says_so_instead_of_failing(tmp_path):
    assert "no reviewer" in _workbench(tmp_path).grammar_review()["error"]


def test_the_grammar_reader_answers_at_most_the_ceiling_in_a_run(tmp_path):
    reviewer = _Reviewer()
    wb = _workbench(tmp_path, reviewer=reviewer)
    answers = []
    for n in range(GRAMMAR_REVIEW_CEILING + 1):          # the wording changes between the calls: identical wording is not read twice
        _rewrite(wb, f"ikomiti yesigungu ilindele {n}")
        answers.append(wb.grammar_review())
    assert "units" in answers[GRAMMAR_REVIEW_CEILING - 1] and "error" in answers[GRAMMAR_REVIEW_CEILING]
    assert GRAMMAR_REVIEW_CEILING == 2 and reviewer.calls == GRAMMAR_REVIEW_CEILING


def test_the_agent_is_told_to_call_the_reader_once_and_only_when_the_grammar_is_on():
    assert "grammar_review" in dub_agent.build_system_prompt(grammar=True).split("ISIZULU GRAMMAR REFERENCE")[0]
    assert "grammar_review" not in dub_agent.build_system_prompt(grammar=False).split("Length by grammar")[1].split("\n")[0]


def test_the_reference_carries_the_slips_found_in_finished_dubs():
    ref = zulu_grammar.reference()
    assert "ikomiti lesigungu sesifundazwe lilindele" in ref      # a class 5 loanword
    assert "amasaka esitambu" in ref                              # a mass noun after a measure noun
    assert "kungekho emthethweni" in ref                          # the participial after ukuthi


def test_the_reviewer_prompt_keeps_the_hyphenated_english_names():
    assert "i-ANC" in dub_judge.GRAMMAR_PROMPT and "deliberate" in dub_judge.GRAMMAR_PROMPT


def test_the_bar_message_sends_the_agent_to_grammar_review_before_it_finishes_when_it_has_not_used_it():
    """Job 14fdd727 was told 'this is the end of the work' at its first submission and finished without ever calling grammar_review."""
    from mathula_tv.dub_agent import free_bar_message

    pending = free_bar_message(0.0, [], first=True, grammar_pending=True)
    assert "grammar_review" in pending and "This is the end of the work" not in pending
    done = free_bar_message(0.0, [], first=True, grammar_pending=False)
    assert "grammar_review" not in done and "This is the end of the work" in done


class _ReviewerWithRegister(_Reviewer):
    def register(self, units):
        return {u["id"]: [{"english": "And that's all you get.", "zulu": "", "shift": "punch", "fix": "Yilokho kuphela."}] for u in units}


def test_the_review_carries_where_the_zulu_is_softer_than_the_english(tmp_path):
    wb = _workbench(tmp_path, reviewer=_ReviewerWithRegister())
    out = wb.grammar_review()
    assert out["units"][0]["register"][0]["shift"] == "punch" and "SOFTER" in out["note"]


def test_the_register_reader_keeps_only_well_formed_shifts():
    class Client:
        def complete(self, messages, **kwargs):
            body = {"items": [{"id": "u1", "issues": [
                {"english": "You ask her, 'What is it?'", "zulu": "Umbuza ukuthi", "shift": "quote", "fix": "Umbuza uthi, 'Buyini?'"},
                {"english": "x", "zulu": "y", "shift": "style", "fix": "z"},
                {"english": "", "zulu": "y", "shift": "punch", "fix": "z"}]}]}
            return {"choices": [{"message": {"content": json.dumps(body)}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}

    usage = {}
    found = dub_judge.register_issues(Client(), [{"id": "u1", "english": "You ask her, 'What is it?'", "zulu": "Umbuza ukuthi buyini"}], usage)
    assert [i["shift"] for i in found["u1"]] == ["quote"] and usage["prompt_tokens"] == 1


def test_wording_already_read_is_not_read_again_and_a_rewritten_unit_is_named_stale(tmp_path):
    reviewer = _Reviewer()
    wb = _workbench(tmp_path, reviewer=reviewer)
    items = [{"item_id": "u1", "zulu_text": "ikomiti yesigungu ilindele"}]
    assert wb.grammar_stale(items) == []                                          # before the first reading nobody is behind
    first = wb.grammar_review()
    assert first["reviewed"] == ["u1"] and reviewer.calls == 1 and wb.grammar_stale(items) == []
    again = wb.grammar_review()                                                   # same wording: no model call, no count used
    assert again["units"] == [] and again["unchanged_since_reading"] == ["u1"] and reviewer.calls == 1 and wb.grammar_reviews == 1
    _rewrite(wb, "ikomiti yesigungu lilindele kakhulu")
    assert wb.grammar_stale([{"item_id": "u1", "zulu_text": "ikomiti yesigungu lilindele kakhulu"}]) == ["u1"]
    third = wb.grammar_review()
    assert third["reviewed"] == ["u1"] and reviewer.calls == 2 and wb.grammar_stale([{"item_id": "u1", "zulu_text": "ikomiti yesigungu lilindele kakhulu"}]) == []


def test_nothing_is_called_stale_once_the_reviewer_has_answered_as_often_as_it_will(tmp_path):
    wb = _workbench(tmp_path, reviewer=_Reviewer())
    for n in range(GRAMMAR_REVIEW_CEILING):
        _rewrite(wb, f"ikomiti yesigungu ilindele {n}")
        wb.grammar_review()
    changed = [{"item_id": "u1", "zulu_text": "ikomiti yesigungu ilindele kakhulu"}]
    assert wb.grammar_reviews == GRAMMAR_REVIEW_CEILING and wb.grammar_stale(changed) == []
