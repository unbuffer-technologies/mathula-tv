from mathula_tv import language_repair as lr


def test_a_replacement_stands_once_and_a_sentence_keeps_its_figures_names_and_length():
    text = "Abantu abangu-41 be-ANC bathi yebo. Bathi cha."
    assert lr.apply_edits(text, [{"old": "bathi yebo", "new": "bathe yebo"}]) == ("Abantu abangu-41 be-ANC bathe yebo. Bathi cha.", [])
    assert lr.apply_edits(text, [{"old": "athi", "new": "athe"}]) == (text, ['"athi" stands 2 times'])
    assert lr.guard("abangu-41", "abangu-40", 0) == "a figure changes"
    assert lr.guard("be-ANC bathi", "beqembu bathi", 0) == "a name behind a hyphen changes"
    assert lr.guard("Bathi cha.", "Bathi cha, " + "kodwa abanye abantu abaningi kakhulu " * 3, 0).startswith("the length would change by +")
    assert lr.guard("Bathi cha.", "Bathi cha nje.", lr.ROOM).startswith("the length would change")          # what the unit grew before counts
    assert lr.guard("Bathi cha.", "Bathi chha.", 0) == ""


def test_only_a_swapped_word_or_a_not_counts_as_the_restoration_changing_what_was_heard():
    rows = [{"segment_id": "s1", "source_text": "they are trying to leave the country", "restored_text": "They were trying to enter the country."},
            {"segment_id": "s2", "source_text": "we do deny there are debts", "restored_text": "We do not deny there are debts."},
            {"segment_id": "s3", "source_text": "um the mayor of joburg came", "restored_text": "The Mayor of Joburg came."}]
    found = lr.restoration_changes(rows)
    assert found == {"s1": ['heard "leave", restored "enter"'], "s2": ['heard "", restored "not"']}


class _Reader:
    """Faults are the words still marked bad; the repair answers with the edits it is given for each round."""

    def __init__(self, edits):
        self.edits, self.round, self.told = edits, 0, []

    def faults(self, items, wanted):
        return {i["item_id"]: [{"kind": "agreement", "where": w, "what": w} for w in i["zulu_text"].split() if w.startswith("bad")]
                for i in items if i["item_id"] in wanted and "bad" in i["zulu_text"]}

    def mend(self, items, faults, refused=None):
        self.told.append(dict(refused or {}))
        self.round += 1
        return {unit: self.edits[self.round - 1] for unit in faults}


def test_a_repair_is_kept_only_when_it_reads_better_and_a_refused_one_is_told_why_in_the_second_round():
    reader = _Reader([[{"old": "badxx", "new": "badyy"}], [{"old": "badxx", "new": "good"}]])
    out, report = lr.repair_items([{"item_id": "u1", "zulu_text": "Sawubona badxx baba."}], reader, progress=lambda m: None)
    assert out[0]["zulu_text"] == "Sawubona good baba." and report["left"] == {} and len(report["applied"]) == 1
    assert reader.told[0] == {} and "is no better" in reader.told[1]["u1"]


def test_at_most_the_bounded_rounds_and_what_is_left_is_said():
    reader = _Reader([[{"old": "badxx", "new": "badzz"}]] * 2)
    out, report = lr.repair_items([{"item_id": "u1", "zulu_text": "Sawubona badxx baba."}], reader, progress=lambda m: None)
    assert reader.round == lr.ROUNDS and out[0]["zulu_text"] == "Sawubona badxx baba." and list(report["left"]) == ["u1"]


def test_one_bad_sentence_does_not_lose_the_good_one():
    reader = _Reader([[{"old": "badaa", "new": "good"}, {"old": "badbb", "new": "badcc"}]] * 2)
    out, report = lr.repair_items([{"item_id": "u1", "zulu_text": "Yebo badaa baba. Cha badbb mama."}], reader, progress=lambda m: None)
    assert out[0]["zulu_text"] == "Yebo good baba. Cha badbb mama." and len(report["applied"]) == 1 and [f["where"] for f in report["left"]["u1"]] == ["badbb"]


def test_a_fix_of_named_words_leaves_the_rest_of_the_sentence_alone():
    fault = [{"kind": "agreement", "where": "sikubonile uhulumeni", "what": "x"}]
    assert lr.only_named("abangatholi kuqeqeshwa, kanti sikubonile uhulumeni.", "abangatholi ukuqeqeshwa, kanti simbonile uhulumeni.", fault) == "abangatholi kuqeqeshwa, kanti simbonile uhulumeni."
    assert lr.only_named("Yebo baba.", "Yebo mama.", [{"kind": "meaning", "where": "Yebo baba.", "what": "x"}]) == "Yebo mama."
    assert lr.only_named("kunokunganeliseki.", "kunokunganeliseki,", [{"kind": "cut sentence", "where": "ukuthi kunokunganeliseki.", "what": "x"}]) == "kunokunganeliseki,"


def test_a_day_without_its_month_is_made_one_word_and_a_day_with_its_month_is_left():
    assert lr.one_word_dates("ngesonto elizayo, mhla zingama-31, uzohlanganisa") == "ngesonto elizayo, mhlaka-31, uzohlanganisa"
    assert lr.one_word_dates("Ngomhla ka-31 nangomhla ziyi-9.") == "Ngomhlaka-31 nangomhlaka-9."
    assert lr.one_word_dates("ngomhlaka-31 mhla zi-5 kuNdasa, ngoNovemba 4") == "ngomhlaka-31 mhla zi-5 kuNdasa, ngoNovemba 4"
    out, report = lr.repair_items([{"item_id": "u1", "zulu_text": "Uzobuya ngomhla ka-30."}], _Reader([[]]), progress=lambda m: None)
    assert out[0]["zulu_text"] == "Uzobuya ngomhlaka-30." and report["applied"][0]["round"] == 0


def test_a_report_the_examiner_throws_out_is_no_fault(monkeypatch):
    def call(client, prompt, payload, usage):
        row = payload[0]
        if prompt == lr.PAIR_PROMPT:
            return {row["id"]: {"issues": [{"phrase": row["zulu"].split()[0], "problem": "x", "fix": "y"}]}}
        return {"1": {"wrong": row["reported"] == "Badaa"}}

    monkeypatch.setattr(lr, "_call", call)
    reader = lr.Reader({"s": "Hello."}, object(), object())
    found = reader._pairs({"zulu_text": "Badaa baba. Yebo mama.", "source_segment_ids": ["s"]})
    assert [f["where"] for f in found] == ["Badaa"]

