from __future__ import annotations

import json
from pathlib import Path

from mathula_tv import english_remaster as er

SEGMENTS = [
    {"segment_id": "seg-00001", "speaker_id": "SPEAKER_00", "restored_text": "All right, let's take you to the breaking news. ActionSA's Nasiphi Moya has returned, and she is joined by 67 supporters."},
    {"segment_id": "seg-00002", "speaker_id": "SPEAKER_02", "restored_text": "And Dr. Nasiphi Moya, I told you when we put her forward that, uh, we're going to give her another"},
    {"segment_id": "seg-00003", "speaker_id": "SPEAKER_02", "restored_text": "five years, and it's no longer a dream."},
    {"segment_id": "seg-00004", "speaker_id": "SPEAKER_02", "restored_text": "Yes"},
]


class FakeClient:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def complete(self, messages, *, json_mode=False, max_output_tokens=0):
        self.calls.append(messages)
        return {"choices": [{"message": {"content": self.replies.pop(0)}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}


def test_turns_are_runs_of_one_speaker():
    assert [[s["segment_id"] for s in t] for t in er.turns(SEGMENTS)] == [["seg-00001"], ["seg-00002", "seg-00003", "seg-00004"]]


def test_the_names_and_numbers_of_a_turn_must_survive():
    assert er.lost_literals("ActionSA's Nasiphi Moya has 67 supporters in Tshwane", "Nasiphi Moya has 67 supporters in Tshwane") == []
    assert er.lost_literals("Nasiphi Moya has 67 supporters", "Nasiphi Moya has 76 supporters") == ["67"]
    assert er.lost_literals("so we saw Mashaba and Moya", "so we saw Moya") == ["mashaba"]


def test_a_turn_that_passes_both_checks_is_remastered_segment_by_segment():
    good = json.dumps({"segments": {"seg-00002": "And Dr. Nasiphi Moya, when we put her forward I told you that we were going to give her another", "seg-00003": "five years, and it is no longer a dream.", "seg-00004": "Yes"},
                       "changed": "clause order"})
    checks = json.dumps({"checks": [{"key": "seg-00002", "same_facts": True, "problem": ""}]})
    client = FakeClient([good, checks])
    out = er.remaster(SEGMENTS[1:], client)
    seg = out["segments"]
    assert seg["seg-00002"]["status"] == "remastered" and seg["seg-00002"]["text"].startswith("And Dr. Nasiphi Moya, when we put her forward")
    assert seg["seg-00003"]["text"].startswith("five years, and it is no longer a dream") and seg["seg-00004"]["status"] == "unchanged"
    assert out["usage"]["calls"] == 2
    assert "whole clip" in client.calls[0][1]["content"].lower() and "seg-00002: And Dr. Nasiphi Moya" in client.calls[0][1]["content"]


def test_a_lost_number_missing_segments_or_a_failed_second_reader_keep_the_original():
    lost = json.dumps({"segments": {"seg-00001": "Nasiphi Moya has returned with supporters."}, "changed": "x"})
    out = er.remaster(SEGMENTS[:1], FakeClient([lost]))
    assert out["segments"]["seg-00001"]["status"] == "as_said" and "lost a name or number" in out["segments"]["seg-00001"]["note"] and out["segments"]["seg-00001"]["text"].startswith("All right")
    missing = json.dumps({"segments": {"seg-00002": "x"}, "changed": "x"})
    assert "one for one" in er.remaster(SEGMENTS[:1], FakeClient([missing]))["segments"]["seg-00001"]["note"]
    fine = json.dumps({"segments": {"seg-00001": "All right, let's take you to the breaking news. ActionSA's Nasiphi Moya has returned with 67 supporters."}, "changed": "x"})
    bad = json.dumps({"checks": [{"key": "seg-00001", "same_facts": False, "problem": "'joined by' became 'with'"}]})
    out = er.remaster(SEGMENTS[:1], FakeClient([fine, bad]))
    assert out["segments"]["seg-00001"]["status"] == "as_said" and "changes facts" in out["segments"]["seg-00001"]["note"]


def test_the_agent_view_uses_remastered_words_only_when_the_checks_passed(tmp_path: Path):
    assert er.view("as said", {"status": "remastered", "text": "finished"}) == "finished"
    assert er.view("as said", {"status": "as_said", "text": "as said"}) == "as said"
    assert er.view("as said", None) == "as said"
    (tmp_path / er.FILE).write_text(json.dumps({"segments": {"seg-00001": {"status": "remastered", "text": "x"}}}), encoding="utf-8")
    assert er.load(tmp_path)["seg-00001"]["text"] == "x" and er.load(tmp_path / "missing") == {}


def test_ensure_remasters_once_for_a_transcript_and_again_when_the_transcript_changes(tmp_path: Path):
    (tmp_path / "pass1_restored_transcript.json").write_text(json.dumps({"segments": SEGMENTS[:1]}), encoding="utf-8")
    reply = json.dumps({"segments": {"seg-00001": "All right, let's take you to the breaking news. ActionSA's Nasiphi Moya has returned with 67 supporters."}, "changed": "x"})
    ok = json.dumps({"checks": [{"key": "seg-00001", "same_facts": True, "problem": ""}]})
    calls = []

    def factory():
        calls.append(1)
        return FakeClient([reply, ok])

    messages = []
    assert er.ensure(tmp_path, factory, messages.append)["segments"]["seg-00001"]["status"] == "remastered"
    assert er.ensure(tmp_path, factory, messages.append) is None and len(calls) == 1                  # the same transcript: nothing is made again
    changed = [{**SEGMENTS[0], "restored_text": SEGMENTS[0]["restored_text"] + " Thank you."}]
    (tmp_path / "pass1_restored_transcript.json").write_text(json.dumps({"segments": changed}), encoding="utf-8")
    er.ensure(tmp_path, lambda: FakeClient([reply, ok]), messages.append)
    assert any("already remastered" in m for m in messages) and any("after the name search" in m for m in messages)
    assert er.ensure(tmp_path / "nothing", lambda: FakeClient([]), messages.append) is None and any("skipped" in m for m in messages)          # a missing transcript is reported, not raised
