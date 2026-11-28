from __future__ import annotations

from pathlib import Path

import pytest

from mathula_tv import constructions

SENTENCES = [
    ("Iqembu elineminyaka eyisithupha lethula inkulumo .", "N05 REL N07 V N09 PUNC"),
    ("Ibhungu oneminyaka engu-20 lihlala eThekwini .", "N05 REL REL V NLOC PUNC"),
    ("Abantu abaneminyaka engu-30 bathe yebo .", "N02 REL REL V ADV PUNC"),
    ("Iqembu lethu lisebenza kahle .", "N05 POSS05 V ADV PUNC"),
    ("Uthe ukuthi iqembu lizohlangana kusasa .", "V CONJ N05 V ADV PUNC"),
]


def _corpus() -> constructions.Constructions:
    return constructions.Constructions([s for s, _ in SENTENCES], [t for _, t in SENTENCES])


def test_a_construction_finds_every_class_and_inflection_together():
    found = _corpus().search("N REL:.*minyaka")
    assert found["sentences_found"] == 3                          # iqembu / ibhungu / abantu: three classes, one construction
    assert {s["tags"] for s in found["shapes"]} == {"N05 REL", "N02 REL"}
    assert any("[[Iqembu elineminyaka]]" in e for e in found["examples"])


def test_a_class_number_narrows_and_a_bare_tag_does_not():
    corpus = _corpus()
    assert corpus.search("N05 REL")["sentences_found"] == 2
    assert corpus.search("N02 REL")["sentences_found"] == 1
    assert corpus.search("N REL")["sentences_found"] == 3


def test_gaps_and_any_tag_and_a_form_alone():
    corpus = _corpus()
    assert corpus.search("N05 ~1 REL")["sentences_found"] == 2
    assert corpus.search(":ukuthi")["sentences_found"] == 1
    assert corpus.search("V:u.* ~2 N05")["sentences_found"] == 1


def test_a_pattern_that_cannot_be_read_says_so():
    for bad in ("", "N-05 REL", "N REL:(unclosed", "~x N"):
        with pytest.raises(constructions.PatternError):
            _corpus().search(bad)


def test_the_tool_returns_errors_and_tags_the_agents_text(tmp_path: Path):
    assert "error" in constructions.construction_search(tmp_path, "N REL")
    corpus = _corpus()

    class FakeTagger:
        def tag_text(self, text):
            return [("Iqembu", "N05"), ("lethu", "POSS05")]

    corpus.tagger = FakeTagger()
    constructions._cache[str(tmp_path)] = corpus
    out = constructions.construction_search(tmp_path, "N POSS", "Iqembu lethu")
    assert out["sentences_found"] == 1 and out["tags_of_your_text"] == [{"word": "Iqembu", "tag": "N05"}, {"word": "lethu", "tag": "POSS05"}]
    assert "error" in constructions.construction_search(tmp_path)
    constructions._cache.clear()


def test_a_form_never_runs_across_a_word_boundary():
    corpus = constructions.Constructions(["Iqembu lethu lisebenza kahle minyaka ."], ["N05 POSS05 V ADV N04 PUNC"])
    assert corpus.search("N REL:.*minyaka")["sentences_found"] == 0              # '.*' once matched "lethu lisebenza kahle minyaka" as one word
    found = corpus.search("POSS:.*")
    assert found["sentences_found"] == 1 and found["examples"][0].startswith("Iqembu [[lethu]]")
    assert corpus.search("N:[^x]*")["examples"][0].startswith("[[Iqembu]]")


def test_speech_is_a_second_corpus_the_tool_can_search(tmp_path: Path):
    folder = tmp_path / "grammar" / "tagged_speech"
    folder.mkdir(parents=True)
    (folder / "tokens.txt").write_text("Iqembu lethu lisebenza kahle .\nSiyabonga kakhulu , baba .\n", encoding="utf-8")
    (folder / "tags.txt").write_text("N05 POSS05 V ADV PUNC\nV ADV PUNC N01a PUNC\n", encoding="utf-8")
    constructions._cache.clear()
    out = constructions.construction_search(tmp_path, "ADV PUNC:,", corpus="speech")
    assert out["sentences_found"] == 1 and out["of"] == 2
    assert "error" in constructions.construction_search(tmp_path, "ADV PUNC:,")                   # no news installed here
    constructions._cache.clear()
