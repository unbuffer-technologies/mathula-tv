"""The sentence fitting loop: targets from the speaker's timing, exact weights, tries with reasons, meaning reading, saved trails."""
from __future__ import annotations

from types import SimpleNamespace

from mathula_tv import fit_loop


class Judge:
    def judge(self, units):
        return [{"id": u["id"], "meaning_preserved": 1 if "lahla" in u["dub"] else 3, "issues": [{"detail": "a fact is gone"}] if "lahla" in u["dub"] else []} for u in units]


def words(text, start, step=0.4):
    return [{"text": w, "start": start + i * step, "end": start + i * step + step} for i, w in enumerate(text.split())]


def workbench(tmp_path):
    spoken = words("We were there today. Nobody came.", 0.0)          # 4 words to 1.6 s, then 2 words 1.6 - 2.4 s
    bank = SimpleNamespace(refined_words=lambda: spoken)
    return SimpleNamespace(
        segments=[{"segment_id": "seg-1", "speaker_id": "SPEAKER_00", "start_ms": 0, "end_ms": 2500}],
        tts=SimpleNamespace(bank_for=lambda root: bank), pronunciation_root=None, judge=Judge(),
        store=SimpleNamespace(root=tmp_path / "work" / "experience"), episode={"clip_id": "c1", "run_id": "r1"},
        _speech_seconds_from_weight=lambda w, speaker, start, end: float(w) * 0.1, _spoken_zulu=lambda: None)


def loop(tmp_path, generate=lambda w: {}):
    found = fit_loop.FitLoop(workbench(tmp_path), generate=generate)
    found._resources = None
    return found


def test_targets_follow_the_speakers_sentences(tmp_path):
    first, second = loop(tmp_path).targets()
    assert (first["id"], first["english"], first["window_weight"]) == ("s01", "We were there today.", 16.0)
    assert (second["english"], second["window_weight"]) == ("Nobody came.", 9.0)          # 0.8 s: under what the voice can say


def test_a_sentence_cut_by_a_segment_is_one_and_short_ones_keep_the_steady_rate(tmp_path):
    f = loop(tmp_path)
    spoken = words("So part of it is", 0.0) + words("to go.", 2.6)          # 5 words to 2.0 s, the rest 2.6 - 3.4 s
    f.wb.tts = SimpleNamespace(bank_for=lambda root: SimpleNamespace(refined_words=lambda: spoken))
    f.wb.segments = [{"segment_id": "seg-1", "speaker_id": "SPEAKER_00", "start_ms": 0, "end_ms": 2200}, {"segment_id": "seg-2", "speaker_id": "SPEAKER_00", "start_ms": 2600, "end_ms": 3500}]
    f.wb._speech_seconds_from_weight = lambda w, speaker, start, end: max(float(w) * 0.1, 1.5)          # a short generation is lifted; a sentence target must not follow that
    (only,) = f.targets()
    assert (only["english"], only["segment_ids"], only["window_weight"]) == ("So part of it is to go.", ["seg-1", "seg-2"], 28.0)


USED = [{"source": "own_knowledge", "detail": "a shorter way to say today"}]


def test_exact_weight_reasons_evidence_and_meaning(tmp_path):
    f = loop(tmp_path)
    long = "abcdefghij abcdefghij abcd"                       # 24 letters + 2 spaces = 24.4 against a window of 16
    row = f.fit([{"id": "s01", "zulu": long}])["sentences"][0]
    assert row["weight"] == 24.4 and row["over_by"] == 8.4 and not row["fits"] and row["try"] == 1
    assert f.fit([{"id": "s01", "zulu": long}])["sentences"][0]["already_tried"]
    assert "evidence" in f.fit([{"id": "s01", "zulu": "abcdefghij abcd", "reason": "shorter"}])["sentences"][0]["error"]          # a second try names its data
    result = f.fit([{"id": "s01", "zulu": "abcdefghij abcde", "reason": "cut the repeated phrase", "evidence": USED}], note="drafts run long")
    assert result["sentences"][0]["fits"] and result["your_notes"] == ["drafts run long"]
    assert result["progress"] == {"fit": 1, "of": 2, "open": ["s02"]}
    lost = f.fit([{"id": "s02", "zulu": "lahla ab"}])["sentences"][0]          # within the window, not in meaning
    assert not lost["fits"] and lost["meaning_lost"] == ["a fact is gone"] and lost["meaning"] == 1


def test_short_of_the_window_is_not_wrong(tmp_path):
    f = loop(tmp_path)
    row = f.fit([{"id": "s01", "zulu": "abcd"}])["sentences"][0]          # 4 against 16: nothing missing, so it is finished
    assert row["fits"] and row["room_left"] == 12.0 and "over_by" not in row
    assert f.data_use() == {"sources": {}, "needed_and_not_given": []}


def test_a_fragment_gets_the_time_the_voice_needs_and_an_unread_meaning_is_said(tmp_path):
    f = loop(tmp_path)
    spoken = words("And what", 0.0, step=0.1)          # 0.2 s
    f.wb.tts = SimpleNamespace(bank_for=lambda root: SimpleNamespace(refined_words=lambda: spoken))
    f.wb.judge = SimpleNamespace(judge=lambda units: [{"id": u["id"], "meaning_preserved": None} for u in units])
    (only,) = f.targets()
    assert only["window_weight"] == 9.0
    assert f.fit([{"id": "s01", "zulu": "Futhi yini"}])["sentences"][0]["meaning_unread"]


def test_evidence_is_checked_against_what_was_given(tmp_path):
    f = loop(tmp_path)
    f.wb.check_text = lambda zulu, english: {"problems": [{"flag": "long_run_without_breath", "evidence": []}]}
    f.fit([{"id": "s01", "zulu": "a" * 30}])
    cited = [{"source": "grammar", "detail": "long_run_without_breath: split it"}, {"source": "word_forms", "detail": "zoku"}, {"source": "own_knowledge", "detail": "no short word for coalition"}]
    row = f.fit([{"id": "s01", "zulu": "a" * 15, "reason": "split", "evidence": cited}])["sentences"][0]
    assert row["evidence_not_found"] == ["word_forms"]          # no such form was ever shown
    use = f.data_use()
    assert use["sources"]["grammar"] == {"cited": 1, "not_found": 0, "in_a_wording_that_passed": 1}
    assert use["needed_and_not_given"] == ["no short word for coalition"]


def test_a_miss_shows_earlier_tries_and_ends_after_the_limit(tmp_path):
    f = loop(tmp_path)
    for n in range(fit_loop.MAX_TRIES):
        row = f.fit([{"id": "s02", "zulu": "a" * (30 + n), "reason": f"try {n}", "evidence": USED}])["sentences"][0]
    assert row["out_of_tries"] and row["keep"] == "a" * 30 and len(row["earlier_tries"]) == fit_loop.MAX_TRIES - 1
    assert f.fit([{"id": "s02", "zulu": "a" * 9, "reason": "one more", "evidence": USED}])["sentences"][0]["out_of_tries"]


def test_trails_become_lessons_for_the_next_run(tmp_path):
    f = loop(tmp_path)
    f.fit([{"id": "s01", "zulu": "a" * 30}])
    f.fit([{"id": "s01", "zulu": "a" * 16, "reason": "dropped the speaker's repeat", "evidence": USED}], note="cut repeats first")
    found = fit_loop.lessons(tmp_path / "work", exclude="c1__r2")
    assert found["notes"] == ["cut repeats first"]
    assert found["changes_that_worked"][0]["used"] == ["own_knowledge"]
    assert fit_loop.lessons(tmp_path / "work", exclude="c1__r1") == {}


def test_word_forms_are_only_those_real_text_writes(tmp_path):
    f = loop(tmp_path, generate=lambda ws: {"ngiyabonga": {"ngibonga": "drop_long_present", "ngibabonga": "drop_long_present"}})
    f._resources = SimpleNamespace(status=lambda form: {"corpus_count": 40 if form == "ngibonga" else 0}, equivalents=lambda w: {"forms": [], "sentences": 0, "kept_in_english": 0})
    forms = f.fit([{"id": "s01", "zulu": "Ngiyabonga kakhulu"}])["word_forms"]
    assert [r["form"] for r in forms["ngiyabonga"]] == ["ngibonga"]
    assert forms["ngiyabonga"][0]["weight_change"] == -2.0


def test_the_draft_is_checked_before_the_agent_gets_it(tmp_path):
    reply = {"choices": [{"message": {"content": '{"items": [{"id": "s01", "zulu": "abcdefghij abcde"}, {"id": "s02", "zulu": "lahla ab"}]}'}}]}
    f = loop(tmp_path)
    f.client_factory = lambda: SimpleNamespace(complete=lambda messages, **kw: reply)
    f.wb.check_text = lambda zulu, english: {"problems": [{"gate": "fabricated_entity", "evidence": ["x"]}] if "abcde" in zulu else []}
    f.wb.tag_text = lambda sentences: {"sentences": [{"alerts": [{"flag": "chain", "words": ["a", "b"]}]}]}
    found = f.discover([{"english": "We were there today. Nobody came."}])
    first, second = found["drafts"]["s01"], found["drafts"]["s02"]
    assert not first["fits"] and [g.get("gate") or g.get("flag") for g in first["grammar"]] == ["fabricated_entity", "chain"]          # a gate keeps a wording from passing on weight
    assert not second["fits"] and second["meaning_lost"] and found["open"] == ["s01", "s02"]
    assert "evidence" in f.fit([{"id": "s01", "zulu": "abcdefghij abcd"}])["sentences"][0]["error"]          # the draft was try one


def test_a_word_real_text_writes_is_not_flagged_because_the_analyser_lacks_it(tmp_path, monkeypatch):
    from mathula_tv import zulu_stems

    monkeypatch.setattr(zulu_stems, "analyse", lambda ws: {w: ([] if w in ("imali", "zzzz") else ["a"]) for w in ws})
    f = loop(tmp_path)
    f._resources = SimpleNamespace(status=lambda w: {"corpus_count": 500 if w == "imali" else 0}, equivalents=lambda w: {})
    f.wb.tag_text = lambda sentences: {"sentences": [{"alerts": [{"flag": "no_parse", "words": ["imali"]}]}]}
    assert f.grammar_findings("imali yabo zzzz", "") == [{"flag": "words_the_analyser_cannot_read", "evidence": "zzzz"}]


def test_off_unless_switched_on(monkeypatch):
    from mathula_tv.dub_agent import tool_specs

    monkeypatch.delenv("MATHULA_FIT_LOOP", raising=False)
    assert "fit_sentences" not in {s["function"]["name"] for s in tool_specs()}
    monkeypatch.setenv("MATHULA_FIT_LOOP", "1")
    assert "fit_sentences" in {s["function"]["name"] for s in tool_specs()}
    monkeypatch.setenv("MATHULA_FIT_STEP", "0")          # the checked draft without the tool
    assert "fit_sentences" not in {s["function"]["name"] for s in tool_specs()}
    assert fit_loop.enabled() and fit_loop.prompt() == fit_loop.DRAFT_ONLY_PROMPT


def test_a_draft_well_under_its_time_is_written_again_before_it_is_checked(tmp_path):
    """One call lengthens the short sentences; a fuller wording that loses the meaning gives way to the draft, which is then flagged (2026-12-23)."""
    import json

    asked = []

    def complete(messages, **kw):
        asked.append(json.loads(messages[1]["content"]))
        items = [{"id": "s01", "zulu": "abcd"}, {"id": "s02", "zulu": "ab"}] if len(asked) == 1 else [{"id": "s01", "zulu": "abcdefghij abcd"}, {"id": "s02", "zulu": "lahla ab"}]
        return {"choices": [{"message": {"content": json.dumps({"items": items})}}]}

    f = loop(tmp_path)
    f.client_factory = lambda: SimpleNamespace(complete=complete)
    found = f.discover([{"english": "We were there today. Nobody came."}])
    assert [s["id"] for s in asked[1]["sentences"]] == ["s01", "s02"] and asked[1]["sentences"][0]["weight"] == 4.0
    first, second = found["drafts"]["s01"], found["drafts"]["s02"]
    assert first["zulu"] == "abcdefghij abcd" and first["other_wording"]["zulu"] == "abcd" and "room_left" not in first
    assert second["zulu"] == "ab" and second["room_left"] == 7.0 and "other_wording" not in second          # the fuller one lost the meaning


def test_outside_the_loop_open_clip_still_lists_every_sentence_with_its_room(tmp_path, monkeypatch):
    from mathula_tv.dub_workbench import Workbench

    monkeypatch.delenv("MATHULA_FIT_LOOP", raising=False)
    bench = object.__new__(Workbench)
    bench._fit_loop_state = loop(tmp_path)
    bench.scope = None
    bench._is_omnivoice = lambda: True
    opened = {"segments": [{"segment_id": "seg-1", "weight_budget_about": 30}]}
    bench._add_fit_targets(opened)
    assert [(s["english"], s["at_s"], s["window_weight"]) for s in opened["sentences"]] == [("We were there today.", [0.0, 1.6], 16), ("Nobody came.", [1.6, 2.4], 9)]
    assert opened["segments"][0]["weight_budget_about"] == 30 and "window_weight" in opened["sentences_note"]          # the segment's own figure stays
