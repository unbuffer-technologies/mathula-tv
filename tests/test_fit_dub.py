import json
from pathlib import Path

from mathula_tv import fit_dub, fit_lessons


class Store:
    def __init__(self, root: Path) -> None:
        self.root = root

    def repeat_dir(self, run_id, clip_id, repeat):
        path = self.root / run_id / clip_id / f"r{repeat}"
        path.mkdir(parents=True, exist_ok=True)
        return path


def result_for(items, *, miss=None, residual=1.0, collisions=0):
    flagged = [{"item_id": miss, "flags": ["dead_air"], "to_fit": {"to_window_ms": 900, "syllables_to_change": 5, "at_budget": False}, "ends_early_ms": 900,
                "zulu_text": next(i["zulu_text"] for i in items if i["item_id"] == miss)}] if miss else []
    return {"accepted": True, "flagged_units": flagged, "headline": {"gate_failures": 0, "cross_speaker_collisions": 0, "collisions": collisions, "groups_rushed": 0,
                                                                     "meaning_loss_units": 0, "residual_dead_air_pct": 9.0 if miss else residual}}


class Workbench:
    """Misses u2 until its text holds 'impela'; keeps the submitted units like the real one."""

    def __init__(self, root: Path) -> None:
        self.store = Store(root)
        self.segments = [{"segment_id": "s1", "restored_text": "One."}, {"segment_id": "s2", "restored_text": "Two."}]
        self.last_items: list[dict] = []
        self.episode = {"tts_used": 0, "submissions": 0}
        self.submits: list[dict] = []

    def open_clip(self, *args, **kwargs):
        return {"clip_id": "c", "segments": self.segments}

    def submit_dub(self, items, approach_notes="", partial=False, remove=None, decisions=None, **kw):
        self.submits.append({"partial": partial, "ids": [i["item_id"] for i in items], "notes": approach_notes})
        if partial:
            by = {i["item_id"]: i for i in self.last_items}
            by.update({i["item_id"]: i for i in items})
            items = list(by.values())
        self.last_items = [dict(i) for i in items]
        self.episode["submissions"] += 1
        miss = "u2" if "impela" not in next(i["zulu_text"] for i in self.last_items if i["item_id"] == "u2") else None
        return result_for(self.last_items, miss=miss)


class Client:
    def __init__(self, answers):
        self.answers = list(answers)
        self.messages: list[list[dict]] = []
        self.config = type("C", (), {"deployment": "stub"})()

    def complete(self, messages, **kw):
        self.messages.append(messages)
        return {"choices": [{"message": {"content": json.dumps(self.answers.pop(0))}}], "usage": {"prompt_tokens": 100, "completion_tokens": 10}}


DRAFT = {"items": [{"item_id": "u1", "start_ms": 0, "end_ms": 1000, "zulu_text": "Kunye.", "source_segment_ids": ["s1"]},
                   {"item_id": "u2", "start_ms": 1000, "end_ms": 3000, "zulu_text": "Kubili.", "source_segment_ids": ["s2"]}],
         "report": {"units": [], "constraints": ["keep i-EFF"]}}
FIX = {"items": [{"item_id": "u2", "zulu_text": "Kubili impela."}],          # the model sends the id and the text only: the service keeps the window and the segments
       "report": {"units": [{"item_id": "u2", "change": "added impela", "reason": "5 syllables of room", "syllables_moved": 2}], "unfixable": []}}


def run(tmp_path, answers, **kw):
    from mathula_tv import dub_agent

    bench = Workbench(tmp_path)
    client = Client(answers)
    kw.setdefault("dispatch", {})
    kw.setdefault("specs", [])
    summary = fit_dub.run_fit(client, bench, clip_id="c", run_id="r", system_prompt="WRITE ZULU", max_dead_air_pct=2.0, progress=lambda _m: None, **kw)
    return bench, client, summary, dub_agent


def test_a_missed_unit_is_rewritten_in_one_fresh_call_and_the_run_ends_on_the_bar(tmp_path):
    bench, client, summary, _ = run(tmp_path, [DRAFT, FIX])
    assert summary["fit_stop"] == "bar_met" and summary["turns"] == 2 and summary["unmet_at_end"] == []
    assert bench.submits[1] == {"partial": True, "ids": ["u2"], "notes": bench.submits[1]["notes"]}
    # no history: every call is the system prompt and one user message, whatever the round
    assert [len(m) for m in client.messages] == [2, 2]
    assert client.messages[1][0]["content"].startswith("FIT MODE") and "WRITE ZULU" in client.messages[1][0]["content"]
    second = json.loads(client.messages[1][1]["content"].split("\n\n", 1)[1])
    assert [u["item_id"] for u in second["units_to_fit" if "units_to_fit" in second else "units_to_fix"]] == ["u2"]
    assert second["units_to_fix"][0]["english"] == "Two." and second["units_to_fix"][0]["previous_unit"] == "Kunye."
    assert second["constraints_so_far"] == ["keep i-EFF"]


def test_the_report_records_the_trigger_and_the_measured_outcome(tmp_path):
    bench, client, summary, _ = run(tmp_path, [DRAFT, FIX])
    report = json.loads((tmp_path / "r" / "c" / "r1" / "fit_report.json").read_text(encoding="utf-8"))
    last = report["rounds"][-1]
    assert last["triggers"] == {"u2": "short_with_room"} and last["outcomes"] == {"u2": True}
    assert last["units"][0]["change"] == "added impela"
    assert json.loads((tmp_path / "r" / "c" / "r1" / "agent_summary.json").read_text(encoding="utf-8"))["mode"] == "fit"


def test_a_round_that_makes_it_worse_ends_on_the_best_submission(tmp_path):
    class Worse(Workbench):
        def submit_dub(self, items, approach_notes="", partial=False, **kw):
            result = super().submit_dub(items, approach_notes, partial, **kw)
            if partial:
                result = result_for(self.last_items, miss="u2", collisions=2)
            return result

    bench = Worse(tmp_path)
    client = Client([DRAFT, FIX, FIX, FIX])
    summary = fit_dub.run_fit(client, bench, clip_id="c", run_id="r", system_prompt="S", max_dead_air_pct=2.0, rounds=2, progress=lambda _m: None, dispatch={}, specs=[])
    assert summary["fit_stop"] == "rounds_used"
    assert bench.submits[-1]["partial"] is False and "best submission" in bench.submits[-1]["notes"]          # the draft goes back in as the run's end


def test_lessons_count_only_what_the_score_confirmed_and_are_read_back(tmp_path):
    report = {"rounds": [{"triggers": {"u2": "short_with_room", "u3": "short_at_budget"}, "outcomes": {"u2": True, "u3": False},
                          "units": [{"item_id": "u2", "change": "added impela", "reason": "room"}, {"item_id": "u3", "change": "added pause", "reason": "x"}],
                          "unfixable": [{"item_id": "u3", "why": "at the syllable budget: the time left is the speaker's pause"}]}]}
    records = fit_lessons.fold([], report, job_id="j1")
    records = fit_lessons.fold(records, report, job_id="j2")
    by = {(r["kind"], r["text"]): r for r in records}
    assert by[("changed", "added impela")]["fixed"] == 2 and by[("changed", "added pause")]["fixed"] == 0
    (tmp_path / "fit_lessons.json").write_text(json.dumps({"records": records}), encoding="utf-8")
    lines = fit_lessons.for_prompt(tmp_path)
    assert any("added impela" in line and "2 of 2" in line for line in lines)
    assert not any("added pause" in line for line in lines)                          # a change the score never confirmed is not offered
    assert any("left alone" in line and "syllable budget" in line for line in lines)


def test_the_json_answer_may_be_fenced():
    assert fit_dub.parse_json('```json\n{"items": []}\n```') == {"items": []}


def test_a_changed_unit_keeps_its_window_and_segments_whatever_the_model_sent(tmp_path):
    current = [{"item_id": "u2", "start_ms": 1000, "end_ms": 3000, "speaker_id": "S", "source_segment_ids": ["s2"], "zulu_text": "Kubili."}]
    changed, unknown = fit_dub.complete_partial([{"item_id": "u2", "start_ms": 0, "end_ms": 0, "source_segment_ids": [], "zulu_text": "Kubili impela."}, {"item_id": "nope", "zulu_text": "x"}], current)
    assert changed == [{"item_id": "u2", "start_ms": 1000, "end_ms": 3000, "speaker_id": "S", "source_segment_ids": ["s2"], "zulu_text": "Kubili impela."}]
    assert unknown == ["nope"]


def test_a_round_the_model_got_wrong_is_told_why_in_the_next_round(tmp_path):
    bench, client, summary, _ = run(tmp_path, [DRAFT, {"items": [{"item_id": "item-9", "zulu_text": "x"}]}, FIX])
    assert summary["fit_stop"] == "bar_met" and summary["turns"] == 3
    third = json.loads(client.messages[2][1]["content"].split("\n\n", 1)[1])
    assert "item-9" in json.dumps(third["your_last_round_was_refused"]) and "u1" in json.dumps(third["your_last_round_was_refused"])


class ToolClient(Client):
    """Answers with a tool call first when it has tools to call, then with the JSON; records what it was given."""

    def __init__(self, answers, tool_name="say_it"):
        super().__init__(answers)
        self.tool_name = tool_name
        self.given: list[list[str]] = []
        self.asked = 0

    def complete(self, messages, tools=None, json_mode=False, **kw):
        self.messages.append([dict(m) for m in messages])
        self.given.append([t["function"]["name"] for t in tools or []])
        wants_tool = tools and not any(m.get("role") == "tool" for m in messages)
        if wants_tool:
            self.asked += 1
            call = {"id": f"c{self.asked}", "function": {"name": self.tool_name, "arguments": json.dumps({"text": "Kubili."})}}
            return {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [call]}}], "usage": {"prompt_tokens": 50, "completion_tokens": 5}}
        return {"choices": [{"message": {"content": json.dumps(self.answers.pop(0))}}], "usage": {"prompt_tokens": 100, "completion_tokens": 10}}


SPECS = [{"type": "function", "function": {"name": n, "description": "", "parameters": {"type": "object", "properties": {}}}} for n in ("say_it", "measure_units", "submit_dub", "check_text")]


def test_a_call_may_use_the_lookup_tools_and_its_history_ends_with_the_call(tmp_path):
    said: list[str] = []
    bench = Workbench(tmp_path)
    client = ToolClient([DRAFT, FIX])
    summary = fit_dub.run_fit(client, bench, clip_id="c", run_id="r", system_prompt="S", max_dead_air_pct=2.0, progress=lambda _m: None,
                              dispatch={"say_it": lambda text: said.append(text) or {"spoken": text}, "measure_units": lambda edits: {"ok": True}, "submit_dub": lambda **k: {}},
                              specs=SPECS)
    assert said == ["Kubili.", "Kubili."]                                       # one tool turn in round 0 and one in round 1
    assert summary["fit_stop"] == "bar_met" and summary["turns"] == 4
    starts = [m for m in client.messages if len(m) == 2]
    assert len(starts) == 2                                                    # each call starts as system + one message: nothing is carried over from the round before
    # round 0 may not measure (there is no submission yet), a rewrite round may; submit_dub is never offered
    assert "measure_units" not in client.given[0] and "say_it" in client.given[0]
    assert "measure_units" in client.given[2] and all("submit_dub" not in names for names in client.given)


def test_the_tool_turns_are_capped_and_the_last_one_asks_for_the_json(tmp_path):
    class Endless(ToolClient):
        def complete(self, messages, tools=None, json_mode=False, **kw):
            if tools:
                self.messages.append([dict(m) for m in messages])
                self.given.append([t["function"]["name"] for t in tools])
                call = {"id": f"c{len(self.messages)}", "function": {"name": "say_it", "arguments": "{}"}}
                return {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [call]}}], "usage": {}}
            return super().complete(messages, tools=None, json_mode=json_mode)

    bench = Workbench(tmp_path)
    client = Endless([DRAFT, FIX])
    fit_dub.run_fit(client, bench, clip_id="c", run_id="r", system_prompt="S", max_dead_air_pct=2.0, progress=lambda _m: None, tool_turns=2,
                    dispatch={"say_it": lambda **k: {}}, specs=SPECS)
    first_call = [m for m in client.messages if m[-1].get("content") and "last tool turn" in str(m[-1]["content"])]
    assert first_call, "the model is told when it is on its last tool turn"
    assert max(len(m) for m in client.messages) <= 2 + 2 * 2 + 1                # system, message, two tool turns (call + result each), the note


def test_units_that_make_up_the_residual_dead_air_are_targets_when_none_is_flagged(tmp_path):
    bench = Workbench(tmp_path)
    folder = tmp_path / "ep"
    folder.mkdir()
    bench.episode["dir"] = str(folder)
    bench.last_items = [{"item_id": "u1", "zulu_text": "Kunye."}, {"item_id": "u2", "zulu_text": "Kubili."}]
    (folder / "scorecard.json").write_text(json.dumps({"groups": [
        {"group_id": "u1", "window_ms": 4000, "measured_ms": 3900, "shortfall_ms": 100, "tail_pad_ms": 0},
        {"group_id": "u2", "window_ms": 4000, "measured_ms": 3100, "shortfall_ms": 900, "tail_pad_ms": 100}]}), encoding="utf-8")
    widened = fit_dub.with_dead_air_targets(bench, {"flagged_units": [], "headline": {}})
    assert [e["item_id"] for e in widened["flagged_units"]] == ["u2"]            # u1 is 100 ms short: not a target; u2 ends 800 ms early after the render's own padding
    assert widened["flagged_units"][0]["ends_early_ms"] == 800 and "to_fit" in widened["flagged_units"][0]
    assert fit_dub.targets(widened) == ["u2"]
