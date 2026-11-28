from __future__ import annotations

from pathlib import Path

from mathula_tv import arrangement


def _resources(tmp_path: Path) -> Path:
    web = tmp_path / "resources" / "attestation" / "web"
    web.mkdir(parents=True)
    news = ("Igqugquzela ibhungu elineminyaka eyisithupha, lisitshela abantu. Webandla elineminyaka engu-400 lisabambe. "
            "Iqembu elineminyaka eyisithupha lethula inkulumo entsha. Iminyaka eyisithupha edlule, kwaqala iqembu. "
            "Abantu bathi iqembu elineminyaka eyisithupha, lisebenza kahle. Abantu bathi iqembu elineminyaka eyisithupha lisebenza kahle.\n")
    (web / "web_news.txt").write_text(news, encoding="utf-8")
    spoken = tmp_path / "resources" / "spoken"
    spoken.mkdir()
    (spoken / "anv.jsonl").write_text('{"domain": "x", "transcript": "iqembu elineminyaka eyisithupha lithi ngiyabonga kakhulu", "duration": 3}\n', encoding="utf-8")
    (tmp_path / "resources" / "attestation" / "autshumato.zu.txt").write_text("Iqembu lethu lisebenza.\n", encoding="utf-8")
    arrangement._cache.clear()
    return tmp_path


def test_compare_wordings_counts_what_real_text_holds_and_names_the_unwritten_pairs(tmp_path):
    out = arrangement.compare_wordings(_resources(tmp_path), [
        "Iqembu elineminyaka eyisithupha, lisebenza kahle.",
        "Iqembu eline eyisithupha ye-minyaka, lisebenza kahle."])
    a, b = out["variants"]
    assert any(x.startswith("Iqembu elineminyaka: 3 news, 1 spoken, 0 gov") for x in a["pairs"]) and a["pairs_no_real_text_holds"] == []
    assert any(x.startswith("eline eyisithupha") for x in b["pairs_no_real_text_holds"]) and any(x.startswith("ye-minyaka lisebenza") for x in b["pairs_no_real_text_holds"])
    assert "expected together if unrelated" in a["pairs"][0]
    assert a["three_word_stretches_real_text_holds"].split()[0] != "0"
    assert "score" not in str(out).lower().replace("not a score", "")                      # facts only


def test_the_comma_between_two_words_is_counted_with_and_without(tmp_path):
    out = arrangement.compare_wordings(_resources(tmp_path), ["Iqembu elineminyaka eyisithupha, lisebenza kahle."])
    comma = out["variants"][0]["commas"][0]
    assert comma["between"] == "eyisithupha, lisebenza" and comma["news_with_comma"] == 1 and comma["news_without_comma"] == 1


def test_names_figures_are_left_out_and_a_stretch_never_crosses_a_full_stop(tmp_path):
    out = arrangement.compare_wordings(_resources(tmp_path), ["Nge-ActionSA silethe inkulumo entsha. Iqembu elineminyaka engu-6."])
    v = out["variants"][0]
    assert v["sentences"] == 2 and not any("actionsa" in p.lower() or "engu-6" in p for p in v["pairs"])
    assert not any("entsha iqembu" in p for p in v["pairs"])


def test_real_sentences_finds_the_idea_in_its_writers_order(tmp_path):
    root = _resources(tmp_path)
    out = arrangement.real_sentences(root, ["minyaka", "iqembu"], 4)
    assert out["news_sentences_found"] >= 2 and any("elineminyaka eyisithupha" in s for s in out["news"])
    assert out["spoken_sentences_found"] == 1
    assert "error" in arrangement.real_sentences(root, ["ab"])


def test_missing_corpus_is_an_error_the_agent_can_read(tmp_path):
    arrangement._cache.clear()
    assert "error" in arrangement.compare_wordings(tmp_path, ["Sawubona."])
