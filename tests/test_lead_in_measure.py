"""A measurement is drawn as the finish draws the unit: the sentence the unit before ends in goes in front of its first sentence (dub_fit.lead_in_after)."""
from mathula_tv.dub_fit import lead_in_after


class _Planner:
    def plan(self, group, voice_info, job_root):
        text = group["parts"][0]["text"]
        return [s.strip() for s in text.replace("? ", "?|").replace(". ", ".|").split("|")], []


def test_the_lead_in_is_the_last_sentence_of_the_unit_before():
    before = {"item_id": "unit_1", "speaker_id": "SPEAKER_00", "start_ms": 0, "end_ms": 5000, "zulu_text": "Sinengxaki enkulu. Kufanele sibone ukuthi kwenzekani."}
    assert lead_in_after(_Planner(), before, voice_info={}, pronunciation_root=None) == "Kufanele sibone ukuthi kwenzekani."


def test_the_first_unit_and_a_voice_that_does_not_plan_have_none():
    assert lead_in_after(_Planner(), None, voice_info={}, pronunciation_root=None) is None
    assert lead_in_after(object(), {"item_id": "u", "start_ms": 0, "end_ms": 1, "zulu_text": "Yebo."}, voice_info={}, pronunciation_root=None) is None
