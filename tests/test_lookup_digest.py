import json

from mathula_tv import dub_agent
from mathula_tv.draft_ledger import LOOKUP_NOTE_PREFIX, DraftLedger


def _seen(ledger, tool, args, out):
    ledger.observe(tool, json.dumps(args), json.dumps(out))


def test_the_ledger_remembers_the_free_lookups_and_the_checks_so_a_compaction_does_not_make_the_agent_ask_again():
    ledger = DraftLedger()
    _seen(ledger, "say_it", {"text": "ukusuka ku-R6 billion kuya ku-R2 billion"}, {"spoken": "ukusuka ku-six billion", "still_as_written": ["R2"]})
    _seen(ledger, "attested_zulu", {"word": "billion"}, {"forms": [{"form": "zamarandi"}, {"form": "ibhiliyoni"}]})
    _seen(ledger, "human_translations", {"phrase": "billion rand"}, {"usually_written": [{"isizulu": "zamarandi"}]})
    _seen(ledger, "source_readings", {"segment_id": "seg-00016"}, {"segments": []})
    _seen(ledger, "check_texts", {"units": [{"item_id": "unit-01", "zulu_text": "Sawubona futhi, Michelle."}, {"item_id": "unit-02", "zulu_text": "usebenzisana"}]},
          {"results": [{"item_id": "unit-01", "ok": True, "problems": [{"flag": "long_run_without_breath"}]}, {"item_id": "unit-02", "ok": True, "problems": []}]})
    text = ledger.render_lookups()
    assert text.startswith(LOOKUP_NOTE_PREFIX)
    assert "say_it('ukusuka ku-R6 billion kuya ku-R2 billion'): spoken as 'ukusuka ku-six billion'" in text and "1 left as written" in text
    assert "attested_zulu('billion'): forms zamarandi, ibhiliyoni" in text and "human_translations('billion rand'): usually written zamarandi" in text
    assert "source_readings('seg-00016')" in text
    assert "unit-01: 'Sawubona futhi, Michelle.'...: long_run_without_breath" in text and "unit-02: 'usebenzisana'...: no problem" in text


def test_a_failed_lookup_and_a_ledger_with_nothing_to_say_leave_no_note():
    ledger = DraftLedger()
    assert ledger.render_lookups() == ""
    _seen(ledger, "say_it", {"text": "x"}, {"error": "budget"})
    _seen(ledger, "measure_tts", {"text": "x", "start_ms": 0, "end_ms": 1000}, {"measured_ms": 900, "window_ms": 1000})
    assert ledger.render_lookups() == ""


def test_the_digest_survives_a_checkpoint_and_stays_short():
    ledger = DraftLedger()
    for number in range(80):
        _seen(ledger, "attested_zulu", {"word": f"word{number}"}, {"forms": [{"form": "x"}]})
    other = DraftLedger()
    other.load(json.loads(json.dumps(ledger.to_dict())))
    shown = other.render_lookups().splitlines()
    assert len(shown) == 1 + 40 and "word79" in shown[-1] and "word39" not in other.render_lookups()


def test_the_free_budget_compacts_far_less_often_than_the_head_of_a_request_is_large():
    free = dub_agent.BUDGET_LIMITS["free"]
    assert free["compact_after_tokens"] >= 80_000 and free["focus_growth_tokens"] >= 25_000          # the head alone is 40-50k tokens: 60k / 10k compacted 15 times in 51 turns
