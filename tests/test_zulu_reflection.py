from __future__ import annotations

import json
from pathlib import Path

from mathula_tv import ear_lessons, zulu_reflection as zr


class FakeAttestation:
    """Counts by word; ``news`` holds the words the news sites write."""

    def __init__(self, counts: dict[str, int], news: set[str] = frozenset(), lexicon: set[str] = frozenset()) -> None:
        self.counts, self.news, self.lexicon = counts, set(news), set(lexicon)

    def status(self, form: str) -> dict:
        return {"corpus_count": self.counts.get(form, 0), "in_lexicon": form in self.lexicon, "web_news": 5 if form in self.news else 0, "web_other": 0}


class FakeIndex:
    pass


class FakePairs:
    def lookup(self, phrase: str, limit: int = 5) -> dict:
        if phrase == "political party":
            return {"phrase": phrase, "pairs_in_all": 40, "usually_written": [{"isizulu": "iqembu lezepolitiki", "in_pairs": 22, "of": 40}],
                    "pairs": [{"english": "The political party won.", "isizulu": "Iqembu lezepolitiki liwine.", "source": "umsuka"}]}
        return {"phrase": phrase, "pairs_in_all": 1, "pairs": [{"english": "x", "isizulu": "y", "source": "z"}]}


def evidence(**kw) -> zr.Evidence:
    return zr.Evidence(attestation=FakeAttestation({"iqembu": 90, "silethe": 12, "inkulumo": 50, "lukasotswebhu": 0}, news={"iqembu", "inkulumo", "entsha"}, lexicon={"entsha"}),
                       pairs=FakePairs(), **kw)


def test_sentences_drop_pause_markers_and_split():
    assert zr.zulu_sentences("Sawubona ~pause300 madoda. Siyaphila! Nina?") == ["Sawubona madoda.", "Siyaphila!", "Nina?"]


def test_names_figures_and_particles_are_not_judged():
    assert zr.is_name_or_figure("uNasiphi") and zr.is_name_or_figure("eTshwane") and zr.is_name_or_figure("we-ActionSA") and zr.is_name_or_figure("ngo-2006") and zr.is_name_or_figure("ku")
    assert not zr.is_name_or_figure("inkulumo")


def test_english_phrases_are_content_runs_without_stop_words():
    phrases = zr.english_phrases("The political party won a new term, and the leader spoke.")
    assert phrases[0] == "political party" and "new term" in phrases and all("the" not in p.split() for p in phrases)


def test_a_sentence_reports_unattested_and_not_in_news_words_only():
    found = zr.audit_sentence("Iqembu silethe lukasotswebhu entsha uNasiphi.", evidence())
    assert found["unattested_words"] == ["lukasotswebhu"]            # no corpus holds it; a lexicon entry (entsha) and a name are not reported
    assert found["not_in_news"] == ["silethe"]                        # attested, never in the news
    assert found["unseen_pairs"] == [] and found["bookish_words"] == [] and found["unparsed_words"] == []


def test_a_missing_corpus_is_a_missing_section_not_a_finding():
    found = zr.audit_sentence("Iqembu silethe lukasotswebhu.", zr.Evidence())
    assert not zr.has_findings(found)


def test_naturalness_and_morphology_evidence_flow_through(monkeypatch):
    from mathula_tv import naturalness

    monkeypatch.setattr(naturalness, "check", lambda index, text: {"unseen_pairs": ["a b"], "bookish_words": ["c"]})
    ev = zr.Evidence(attestation=None, index=FakeIndex(), morphology=lambda text: ["xyzabc", "uNomsa"])
    found = zr.audit_sentence("Xyzabc nomsa.", ev)
    assert found["unseen_pairs"] == ["a b"] and found["bookish_words"] == ["c"] and found["unparsed_words"] == ["xyzabc"]


def test_a_unit_carries_how_translators_wrote_its_english_phrases():
    item = {"item_id": "u-03", "speaker_id": "SPEAKER_01", "zulu_text": "Iqembu lezepolitiki liwine. Siyajabula."}
    unit = zr.audit_unit(item, "The political party won a lot.", evidence())
    assert [s["text"] for s in unit["sentences"]] == ["Iqembu lezepolitiki liwine.", "Siyajabula."]
    assert [m["phrase"] for m in unit["models"]] == ["political party"]             # one pair is not a model
    assert unit["models"][0]["usually_written"][0]["isizulu"] == "iqembu lezepolitiki"


def test_audit_items_scopes_to_the_units_asked_for_and_reports_resources():
    items = [{"item_id": "u-01", "zulu_text": "Sawubona."}, {"item_id": "u-02", "zulu_text": "Iqembu lukasotswebhu."}]
    audit = zr.audit_items(items, lambda item: "", evidence(), ["u-02"])
    assert [u["item_id"] for u in audit["units"]] == ["u-02"]
    assert audit["resources"] == {"attestation": True, "naturalness_index": False, "professional_pairs": True, "zulmorph": False}
    report = zr.render_report(audit)
    assert "no corpus attests: lukasotswebhu" in report and "naturalness_index MISSING" in report and "nothing here is a score" in report


class FakeClient:
    def __init__(self, replies: list[str]) -> None:
        self.replies, self.calls = list(replies), []

    def complete(self, messages, *, json_mode=False, max_output_tokens=0):
        self.calls.append(messages)
        return {"choices": [{"message": {"content": self.replies.pop(0)}}], "usage": {"prompt_tokens": 100, "completion_tokens": 20}}


def _audit(n_units: int) -> dict:
    items = [{"item_id": f"u-{i:02d}", "zulu_text": "Iqembu lukasotswebhu."} for i in range(n_units)]
    return zr.audit_items(items, lambda item: "The political party won.", evidence())


def test_proposals_are_bounded_numbered_and_only_for_known_units():
    def reply(unit: str) -> str:
        return json.dumps({"lessons": [{"unit": unit, "written": "lukasotswebhu", "problem": "no corpus attests it", "better": "", "evidence": "audit", "pattern": "p", "confidence": "low"},
                                       {"unit": "u-99", "written": "x", "problem": "y"},                     # not a unit that was read
                                       {"unit": unit, "written": "", "problem": "y"}]})                      # nothing written
    client = FakeClient([reply("u-00"), reply("u-06"), reply("u-12"), reply("u-18"), reply("u-24")])
    result = zr.propose_lessons(_audit(30), client, max_calls=2, batch_units=6)
    assert len(client.calls) == 2 and result["usage"]["calls"] == 2 and result["usage"]["prompt_tokens"] == 200      # the ceiling holds however many units there are
    assert [p["id"] for p in result["proposals"]] == ["L1", "L2"] and [p["unit"] for p in result["proposals"]] == ["u-00", "u-06"]


def test_a_reply_that_is_not_json_costs_a_call_and_yields_nothing():
    result = zr.propose_lessons(_audit(2), FakeClient(["no json here"]))
    assert result["proposals"] == [] and result["usage"]["calls"] == 1


def test_units_with_nothing_to_learn_from_are_not_sent():
    audit = zr.audit_items([{"item_id": "u-01", "zulu_text": "Iqembu inkulumo."}], lambda item: "Hello there.", evidence())
    client = FakeClient([])
    assert zr.propose_lessons(audit, client)["usage"]["calls"] == 0 and client.calls == []


def test_accepting_stores_only_the_chosen_lessons_as_inferred(tmp_path: Path):
    proposals = {"proposals": [{"id": "L1", "unit": "u-00", "written": "lukasotswebhu", "problem": "no corpus attests it", "better": "iwebhusayithi", "pattern": "use the attested word"},
                               {"id": "L2", "unit": "u-01", "written": "other", "problem": "p2", "better": "", "pattern": ""}]}
    stored = zr.accept(tmp_path, proposals, ["L1"], "667cc6a1")
    assert len(stored) == 1 and stored[0]["source"] == "inferred" and stored[0]["written"] == "lukasotswebhu" and "iwebhusayithi" in stored[0]["fix"]
    kept = json.loads((tmp_path / ear_lessons.FILE).read_text(encoding="utf-8"))["lessons"]
    assert [lesson["written"] for lesson in kept] == ["lukasotswebhu"]
    assert zr.accept(tmp_path, proposals, ["L1"], "667cc6a1")[0]["id"] == stored[0]["id"]      # idempotent


def test_the_blind_reader_never_sees_the_english_and_its_trouble_is_carried():
    audit = zr.audit_items([{"item_id": "u-03", "zulu_text": "Nge-ActionSA, iqembu elineminyaka eyisithupha, silethe inkulumo entsha. Siyajabula."}],
                           lambda item: "With ActionSA, a six-year-old party, we bring a new conversation.", evidence())
    blind = json.dumps({"units": [{"unit": "u-03", "sentences": [{"i": 1, "understood": "Through ActionSA, a party of six years, brings a new talk", "hard_to_follow": "subject far from its verb"},
                                                                 {"i": 2, "understood": "We are happy", "hard_to_follow": ""}]}]})
    compared = json.dumps({"units": [{"unit": "u-03", "differences": [{"kind": "changed", "english": "we bring", "understood": "it brings", "note": "who brings is unclear"}]}]})
    client = FakeClient([blind, compared])
    zr.comprehend(audit, client)
    assert "six-year-old" not in client.calls[0][1]["content"] and "ActionSA, iqembu" in client.calls[0][1]["content"]       # the first call has the Zulu only
    assert "six-year-old" in client.calls[1][1]["content"]                                                                   # the comparison has the English
    unit = audit["units"][0]
    assert unit["sentences"][0]["hard_to_follow"] == "subject far from its verb" and unit["sentences"][1]["hard_to_follow"] == ""
    assert unit["differences"][0]["kind"] == "changed" and zr.unit_has_findings(unit) and audit["comprehension_usage"]["calls"] == 2
    assert "HARD TO FOLLOW: subject far from its verb" in zr.render_report(audit)
    assert "who brings" in zr._digest(unit)                                                  # and the proposer reads it


def test_the_comprehension_read_is_bounded_by_its_call_ceiling():
    audit = _audit(30)
    client = FakeClient(["{}"] * 20)
    zr.comprehend(audit, client, batch_units=6, max_calls=4)
    assert audit["comprehension_usage"]["calls"] == 4 and len(client.calls) == 4


def test_a_titles_full_stop_does_not_end_a_sentence():
    parts = zr.zulu_sentences("Kanti uDr. Nasiphi Moya, siyabonga. Siyaphila.")
    assert len(parts) == 2 and parts[0].endswith("siyabonga.") and "Nasiphi Moya" in parts[0]


def test_rework_looks_up_each_proposed_arrangement_and_turns_a_changed_choice_into_a_proposal():
    audit = zr.audit_items([{"item_id": "u-03", "zulu_text": "Nge-ActionSA, iqembu elineminyaka eyisithupha, silethe inkulumo entsha yezepolitiki eNingizimu Afrika. Siyabonga."}],
                           lambda item: "With ActionSA, a six-year-old party, we bring a new political conversation.", evidence())
    proposed = json.dumps({"sentences": [{"unit": "u-03", "i": 1, "alternatives": ["Nge-ActionSA silethe inkulumo entsha. Siyiqembu elineminyaka eyisithupha."], "look_for": ["minyaka", "qembu"]},
                                         {"unit": "u-03", "i": 2, "alternatives": ["Siyabonga kakhulu."], "look_for": []},                 # too short to rework
                                         {"unit": "u-99", "i": 1, "alternatives": ["x"], "look_for": []}]})
    decided = json.dumps({"decisions": [{"unit": "u-03", "i": 1, "choice": "alt1", "why": "real news writes 'leli qembu elineminyaka eyisithupha' after the subject, not inside the clause",
                                         "pattern": "give an age or description in its own short sentence", "confidence": "medium"}]})
    checked = json.dumps({"checks": [{"key": "u-03.1", "same_facts": True, "changed": ""}]})
    client = FakeClient([proposed, decided, checked])
    asked = {}

    def compare(variants):
        asked["variants"] = list(variants)
        return {"variants": [{"text": v, "pairs": ["a b: 3 news, 0 spoken, 0 gov (alone in news: 5 and 5; about 0.1 expected together if unrelated)"], "pairs_no_real_text_holds": [], "commas": [],
                              "three_word_stretches_real_text_holds": "1 of 2"} for v in variants]}

    def find(parts, limit):
        asked["parts"] = list(parts)
        return {"news": ["leli qembu elineminyaka eyisithupha labunjwa"], "spoken": []}

    result = zr.rework(audit, client, compare, find)
    assert asked["variants"][0].startswith("Nge-ActionSA, iqembu") and len(asked["variants"]) == 2 and asked["parts"] == ["minyaka", "qembu"]
    assert result["sentences_reworked"] == 1 and result["usage"]["calls"] == 3 and result["records"][0]["fact_check"] == "kept"
    [proposal] = result["proposals"]
    assert proposal["id"] == "R1" and proposal["better"].startswith("Nge-ActionSA silethe") and proposal["pattern"].startswith("give an age")
    assert "leli qembu elineminyaka" in client.calls[1][1]["content"] and "leli qembu elineminyaka" in zr.render_rework(result)           # the decider read the real sentence


def test_a_keep_decision_proposes_nothing_and_calls_are_bounded():
    audit = zr.audit_items([{"item_id": f"u-{i:02d}", "zulu_text": "Iqembu elineminyaka eyisithupha lisebenza kahle impela."} for i in range(20)], lambda item: "x", evidence())
    proposed = json.dumps({"sentences": [{"unit": "u-00", "i": 1, "alternatives": ["Iqembu lisebenza kahle impela elineminyaka eyisithupha."], "look_for": []}]})
    decided = json.dumps({"decisions": [{"unit": "u-00", "i": 1, "choice": "keep", "why": "as good", "pattern": "", "confidence": "high"}]})
    client = FakeClient([proposed, decided] * 5)
    result = zr.rework(audit, client, lambda v: {"variants": [{"text": t, "pairs": []} for t in v]}, lambda p, n: {}, max_calls=4)
    assert result["proposals"] == [] and result["usage"]["calls"] <= 4 and result["records"][0]["choice"] == "keep"


def test_a_rewrite_that_changes_a_fact_is_shown_but_never_proposed_and_an_unanswered_sentence_is_kept_visible():
    audit = zr.audit_items([{"item_id": "u-03", "zulu_text": "Iqembu elineminyaka eyisithupha lisebenza kahle impela. Abantu bathi iqembu lisebenza kahle kakhulu."}], lambda item: "The six year old party works well.", evidence())
    proposed = json.dumps({"sentences": [{"unit": "u-03", "i": 1, "alternatives": ["Iqembu lisebenza kahle."], "look_for": []},
                                         {"unit": "u-03", "i": 2, "alternatives": ["Bathi iqembu lisebenza kahle."], "look_for": []}]})
    decided = json.dumps({"decisions": [{"unit": "u-03", "i": 1, "choice": "alt1", "why": "shorter", "pattern": "p", "confidence": "high"}]})          # nothing for sentence 2
    checked = json.dumps({"checks": [{"key": "u-03.1", "same_facts": False, "changed": "the age is lost"}]})
    result = zr.rework(audit, FakeClient([proposed, decided, checked]), lambda v: {"variants": [{"text": t, "pairs": []} for t in v]}, lambda p, n: {})
    assert result["proposals"] == []
    first, second = result["records"]
    assert first["rejected"] == "alt1" and first["choice"] == "keep" and "age is lost" in first["fact_check"]
    assert second["undecided"] is True and "rejected for changing a fact" in zr.render_rework(result)
