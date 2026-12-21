"""role_holders: the offices the speaker names without a name, found by a grounded Gemini question each; kept only with pages the search returned."""
import json
from types import SimpleNamespace

from mathula_tv import role_holders


class _Client:
    def __init__(self, grounded=True, confidence="high"):
        self.calls = []
        self.grounded, self.confidence = grounded, confidence

    def complete_raw(self, messages, **kw):
        self.calls.append(kw)
        if kw.get("web_search"):
            chunks = [{"web": {"uri": "https://iol.co.za/a", "title": "iol.co.za"}}] if self.grounded else []
            return {"text": "The current MMC is Councillor Marcel Coutriers (newest page 18 December 2026).", "candidates": [{"groundingMetadata": {"groundingChunks": chunks}}]}
        user = messages[-1]["content"]
        if "transcript" in user:
            return {"text": json.dumps({"roles": [{"role": "MMC for Public Safety, City of Johannesburg", "said_in_transcript": "the MMC quarters"}]})}
        return {"text": json.dumps({"name": "Marcel Coutriers", "confidence": self.confidence, "newest_page_date": "2026-12-18", "note": "replaced Moses Koma"})}


class _Provider:
    session = None

    def __init__(self, **kw):
        self.client = _Client(**kw)

    def _text_and_usage(self, raw):
        return str(raw.get("text") or ""), {}


SEGMENTS = [{"speaker_id": "SPEAKER_00", "start_ms": 0, "source_text": "I am joined by our MMC of Public Safety, the MMC quarters."}]


def test_an_office_is_asked_one_plain_grounded_question_and_kept_with_the_pages_the_search_returned(monkeypatch):
    monkeypatch.setattr("mathula_tv.gemini_web_research.grounding_evidence", lambda raw, session=None: tuple({"url": c["web"]["uri"], "title": c["web"]["title"]} for c in (raw["candidates"][0]["groundingMetadata"]["groundingChunks"])))
    provider = _Provider()
    found = role_holders.search(SEGMENTS, provider, today="2026-12-21")
    assert [h["name"] for h in found["holders"]] == ["Marcel Coutriers"] and found["holders"][0]["evidence_urls"] == ["https://iol.co.za/a"]
    assert [c.get("web_search", False) for c in provider.client.calls] == [False, True, False]          # list the offices, ask the search, read the answer: the search question is the only grounded call


def test_an_answer_the_search_did_not_ground_or_that_is_low_confidence_is_dropped(monkeypatch):
    monkeypatch.setattr("mathula_tv.gemini_web_research.grounding_evidence", lambda raw, session=None: tuple({"url": c["web"]["uri"]} for c in (raw["candidates"][0]["groundingMetadata"]["groundingChunks"])))
    assert role_holders.search(SEGMENTS, _Provider(grounded=False), today="2026-12-21")["holders"] == []
    low = role_holders.search(SEGMENTS, _Provider(confidence="low"), today="2026-12-21")
    assert low["holders"] == [] and low["dropped"] == 1


def test_the_answer_is_cached_beside_the_clip_and_goes_into_the_ledger_once(tmp_path, monkeypatch):
    monkeypatch.setattr("mathula_tv.gemini_web_research.grounding_evidence", lambda raw, session=None: tuple({"url": c["web"]["uri"]} for c in (raw["candidates"][0]["groundingMetadata"]["groundingChunks"])))
    made = []
    first = role_holders.load_or_search(tmp_path, SEGMENTS, lambda: made.append(1) or _Provider(), today="2026-12-21")
    again = role_holders.load_or_search(tmp_path, SEGMENTS, lambda: made.append(1) or _Provider(), today="2026-12-21")
    assert first == again and len(made) == 1 and (tmp_path / "role_holders.json").is_file()
    ledger = {"context_ledger": {"entities": [{"name": "Herman Mashaba"}]}}
    role_holders.add_to_ledger(ledger, first)
    role_holders.add_to_ledger(ledger, first)
    names = [e["name"] for e in ledger["context_ledger"]["entities"]]
    assert names == ["Herman Mashaba", "Marcel Coutriers"]
    assert role_holders.view(first)[0]["name"] == "Marcel Coutriers"


def test_a_search_that_fails_leaves_the_clip_as_it_was(tmp_path):
    def broken():
        raise RuntimeError("no key")

    assert role_holders.load_or_search(tmp_path, SEGMENTS, broken) == {} and not (tmp_path / "role_holders.json").exists()
