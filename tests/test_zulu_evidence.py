"""The real-text counts given to the stages that judge or write Zulu (zulu_evidence), without the server's corpora."""
from __future__ import annotations

from mathula_tv import dub_judge, zulu_evidence


class _Attested:
    counts = {"womathathu": (75, 10, 77), "omathathu": (5, 2, 9), "abantu": (90000, 5, 5)}

    def status(self, form):
        news, corpus, other = self.counts.get(form, (0, 0, 0))
        return {"web_news": news, "corpus_count": corpus, "web_other": other}


def _evidence(tmp_path, path=None):
    found = zulu_evidence.Evidence(tmp_path, path)
    found._sources = (_Attested(), None, None)
    return found


def test_only_zulu_words_are_looked_up():
    assert zulu_evidence.words_of("Futhi uBrink we-DA eTshwane ne-ANC: bathi abantu.") == ["futhi", "bathi", "abantu"]


def test_counts_are_kept_with_the_job_and_common_words_left_out(tmp_path):
    path = tmp_path / "evidence.json"
    found = _evidence(tmp_path, path).of(["abantu womathathu"])
    assert found == {"womathathu": {"news": 75, "other": 87, "spoken": 0}}
    again = zulu_evidence.Evidence(tmp_path, path)          # the next stage reads the job's copy
    again._sources = (None, None, None)
    assert again.of(["womathathu"])["womathathu"]["news"] == 75


def test_the_analyser_is_not_quoted_against_a_word_real_text_writes(tmp_path, monkeypatch):
    from mathula_tv import zulu_stems

    monkeypatch.setattr(zulu_stems, "analyse", lambda words: {w: ["read"] if w == "abantu" else [] for w in words})
    found = _evidence(tmp_path)
    found.of(["abantu womathathu zzqqa"])
    assert "analyser_reads_it" not in found.words["womathathu"] and found.words["zzqqa"]["analyser_reads_it"] is False


def test_no_counts_on_the_machine_says_nothing(tmp_path):
    found = zulu_evidence.Evidence(tmp_path)
    found._sources = (None, None, None)
    assert found.of(["womathathu"]) == {}


def test_the_grammar_reader_is_shown_the_counts_and_told_what_they_are(tmp_path, monkeypatch):
    monkeypatch.setattr(zulu_evidence, "shared", lambda: _evidence(tmp_path))
    system, payload = dub_judge._with_real_text(dub_judge.GRAMMAR_PROMPT, [{"id": "a", "zulu": "womathathu"}])
    assert zulu_evidence.NOTE in system and payload[0][zulu_evidence.KEY]["womathathu"]["news"] == 75
    assert dub_judge._with_real_text(dub_judge.COMPARE_PROMPT, [{"id": "a", "zulu": "womathathu"}])[0] == dub_judge.COMPARE_PROMPT


class _Reader:
    """A reader that complains about the second sentence's two words, then on the second look keeps one complaint and drops the other."""

    def __init__(self):
        self.asked = []

    def complete(self, messages, **_):
        import json

        system, items = messages[0]["content"], json.loads(messages[1]["content"])
        self.asked.append((system, items))
        if system.startswith(dub_judge.GRAMMAR_CONFIRM_PROMPT):
            out = [{"id": i["id"], "verdict": "drop" if "thathu" in i["phrase"] else "keep"} for i in items]
        else:
            issues = [{"phrase": "womathathu", "kind": "grammar", "problem": "p", "fix": "omathathu"}, {"phrase": "kudalwa imi", "kind": "grammar", "problem": "p", "fix": "kudalwa yimi"}]
            out = [{"id": items[0]["id"], "issues": issues if "kudalwa" in items[0]["zulu"] else []}]
        return {"choices": [{"message": {"content": json.dumps({"items": out})}}]}


def test_each_sentence_is_read_alone_and_a_complaint_is_looked_at_again(monkeypatch):
    monkeypatch.setattr(zulu_evidence, "shared", lambda: None)
    reader = _Reader()
    found = dub_judge.grammar_issues(reader, [{"id": "u", "english": "e", "zulu": "Abantu bathi. ~pause200 Womathathu kudalwa imi.", "glossary": {"do_not_translate": ["DA"]}}], {})
    first = [items for system, items in reader.asked if system.startswith(dub_judge.GRAMMAR_PROMPT)]
    assert sorted(i[0]["zulu"] for i in first) == ["Abantu bathi.", "Womathathu kudalwa imi."] and "DA" in first[0][0]["glossary"]
    assert [i["phrase"] for i in found["u"]] == ["kudalwa imi"]          # the other says the same thing: not passed on


def test_a_fix_carries_the_counts_of_what_it_takes_out_and_puts_in(tmp_path, monkeypatch):
    monkeypatch.setattr(zulu_evidence, "shared", lambda: _evidence(tmp_path))
    changed = dub_judge._counts_for_fix("emadolobheni womathathu", "emadolobheni omathathu")[zulu_evidence.KEY]
    assert changed["womathathu"]["news"] == 75 and changed["omathathu"]["news"] == 5 and "emadolobheni" not in changed
