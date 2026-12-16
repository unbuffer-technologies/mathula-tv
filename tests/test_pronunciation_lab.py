import pytest

from mathula_tv import pronunciation_lab as lab
from mathula_tv.pronunciation_lab import PronunciationBudgetExhausted, PronunciationLab, align, candidate_words
from mathula_tv.pronunciation_search import looks_isizulu


def test_identical_sounds_are_fully_close():
    out = align(["f", "aɪ", "t", "ə", "z"], ["f", "aɪ", "t", "ə", "z"])
    assert out["closeness"] == 1.0 and out["differences"] == []


def test_a_wrong_vowel_and_a_dropped_consonant_are_named_in_plain_words():
    out = align(["f", "l", "ɔɪ", "d"], ["f", "l", "o", "i", "d"])
    assert any("ɔ" in d and "vowel" in d for d in out["differences"]) and out["closeness"] < 1.0       # a diphthong is compared as its two vowels
    dropped = align(["m", "ɛ", "d", "ɪ", "k", "l"], ["m", "ɛ", "ɪ", "k", "l"])
    assert any("leaves out d" in d for d in dropped["differences"])


def test_a_closer_reading_scores_closer_than_a_worse_one():
    source = ["f", "aɪ", "t", "ə", "z"]
    close = align(source, ["f", "ai", "t", "e", "z"])                 # near vowels
    far = align(source, ["m", "a", "f", "e", "k", "t", "o", "r"])     # the "mafector" reading
    assert close["closeness"] > far["closeness"] + 0.3 and far["closeness"] < 0.5
    assert any("adds" in d for d in far["differences"]) and len(far["differences"]) >= 3


def test_noisy_edges_of_the_speakers_window_barely_count():
    plain = align(["f", "aɪ", "t", "ə", "z"], ["f", "aɪ", "t", "ə", "z"])
    edges = align(["d", "f", "aɪ", "t", "ə", "z", "b"], ["f", "aɪ", "t", "ə", "z"])
    assert edges["closeness"] >= 0.85 and plain["closeness"] == 1.0


WORDS = [{"text": "Fighters,", "start": 313.8}, {"text": "medical", "start": 180.0}, {"text": "aid", "start": 180.6}, {"text": "the", "start": 1.0}]


def test_english_words_the_speaker_says_are_found_even_with_a_zulu_prefix_glued_on():
    found = candidate_words(["MaFighter, sifuna ukuthi ogogo", "Kufanele ibe ne-medical aid. Kunamathenda."], WORDS, looks_isizulu=looks_isizulu)
    names = {f["word"] for f in found}
    assert "MaFighter" in names and "medical" in names and "aid" not in names          # "aid" is under 4 letters
    fighter = next(f for f in found if f["word"] == "MaFighter")
    assert fighter["speaker_says"].startswith("Fighters") and "prefix" in fighter["note"]
    assert candidate_words(["MaFighter"], WORDS, looks_isizulu=looks_isizulu, exclude={"mafighter"}) == []


def test_a_prefix_glued_on_without_a_hyphen_is_still_found():
    words = [{"text": "science"}, {"text": "technology"}, {"text": "Fighters"}]
    texts = ["Kungani sidinga ungqongqoshe weScience and Technology? Phela iScience iyisifundo.", "NeTechnology iyisifundo."]
    found = candidate_words(texts, words, looks_isizulu=looks_isizulu)
    assert len(found) == 2                                                                # one entry per English word
    science = next(f for f in found if f["speaker_says"] == "science")
    technology = next(f for f in found if f["speaker_says"] == "technology")
    assert {science["word"], *science["also_written"]} == {"weScience", "iScience"} and science["occurrences_in_dub"] == 2
    assert {technology["word"], *technology["also_written"]} == {"Technology", "NeTechnology"}
    assert "prefix" in science["note"] and "prefix" in technology["note"]
    # a Zulu-shaped word with no glued prefix stays filtered out, even if the English transcript happens to contain it
    assert candidate_words(["Sinemali eningi"], [{"text": "emali"}, {"text": "malis"}], looks_isizulu=looks_isizulu) == []
    assert candidate_words(["imali"], [{"text": "imali"}], looks_isizulu=looks_isizulu) == []


class FakeLab(PronunciationLab):
    """The lab with the audio parts replaced: the speaker's sounds and the voice's sounds are fixed lists."""

    def __init__(self, voice_sounds):
        super().__init__("/nonexistent", voice="zu-ZA-ThembaNeural", key="k", region="r", work_dir="/tmp/none")
        self._voice = voice_sounds

    def source(self, word):
        return {"found": word == "Fighters", "phones": ["f", "aɪ", "t", "ə", "z"], "occurrences": 2, "each_occurrence": []}

    def voice_reading(self, spelling):
        return self._voice[spelling]


def test_trying_spellings_reports_sounds_differences_and_the_closest_so_far():
    fake = FakeLab({"MaFighter": ["m", "a", "f", "e", "k", "t", "o", "r"], "Fayitas": ["f", "a", "i", "t", "a", "s"]})
    out = fake.try_spellings("Fighters", ["MaFighter", "Fayitas"])
    assert out["speaker_sounds"] == "f aɪ t ə z" and out["closest_so_far"]["spelling"] == "Fayitas"
    assert [r["spelling"] for r in out["results"]] == ["MaFighter", "Fayitas"] and out["tries_left_for_word"] == lab.MAX_TRIES_PER_WORD - 2
    assert fake.tried["Fighters"]["Fayitas"]["closeness"] > fake.tried["Fighters"]["MaFighter"]["closeness"]
    assert "never says" in fake.try_spellings("Unspoken", ["x"])["error"]


def test_the_number_of_tries_is_capped_per_word_and_per_clip():
    fake = FakeLab({f"s{i}": ["f", "aɪ", "t", "ə", "z"] for i in range(10)})
    fake.try_spellings("Fighters", ["s0", "s1", "s2"])
    fake.try_spellings("Fighters", ["s3", "s4"])
    with pytest.raises(PronunciationBudgetExhausted):
        fake.try_spellings("Fighters", ["s5"])
    assert fake.total_tries == lab.MAX_TRIES_PER_WORD


def test_every_word_keeps_its_guaranteed_tries_so_one_busy_word_cannot_starve_the_others():
    fake = FakeLab({})
    guaranteed, cap, pool = lab.GUARANTEED_TRIES_PER_WORD, lab.MAX_TRIES_PER_WORD, lab.SHARED_EXTRA_TRIES
    assert fake.tries_left_for_word("anything") == cap and fake.shared_extra_tries_left == pool
    busy = pool // (cap - guaranteed)                           # words that take both of their extras
    for number in range(busy):
        fake.tries_per_word[f"busy{number}"] = cap
    assert fake.shared_extra_tries_left == pool - busy * (cap - guaranteed) == 1
    assert fake.tries_left_for_word("late") == guaranteed + 1   # its 3, and the last extra
    fake.tries_per_word["another"] = guaranteed + 1
    assert fake.shared_extra_tries_left == 0 and fake.tries_left_for_word("late") == guaranteed      # the pool is empty, the word still has its 3
    fake.tries_per_word["late"] = guaranteed
    with pytest.raises(PronunciationBudgetExhausted, match="shared pool"):
        fake._require_try("late")


# ---- the tools on a real workbench (the audio parts of the lab are faked) -------------------------------------------------

def make_workbench(tmp_path, voice_sounds):
    import json

    from mathula_tv.dub_workbench import Workbench
    from mathula_tv.experience_store import ExperienceStore

    store = ExperienceStore(tmp_path)               # as in production: the work dir; the store makes its own experience folder
    store.corpus_path.parent.mkdir(parents=True, exist_ok=True)
    store.corpus_path.write_text(json.dumps({"schema_version": "x", "clips": {"clipa": {"job_id": "job-1", "duration_s": 1, "segment_count": 1}}}))
    (store.clip_dir("clipa") / "native_dub").mkdir(parents=True)
    run_dir = store.repeat_dir("run-1", "clipa", 1)
    run_dir.mkdir(parents=True)
    (run_dir / "submission.json").write_text(json.dumps({"items": [{"item_id": "u1", "zulu_text": "MaFighter, sifuna ukuthi ogogo bangakhokhi."}]}))
    workbench = Workbench(store, lambda: None, voices={"SPEAKER_00": {"selected_voice": "zu-ZA-ThembaNeural"}})
    workbench.episode = {"clip_id": "clipa", "dir": str(run_dir), "tts_budget": 10, "tts_used": 0, "submissions": 1}
    fake = FakeLab(voice_sounds)
    fake._transcript = WORDS
    workbench._pronunciation_lab = fake
    return workbench, store


def test_the_agent_is_not_given_the_pronunciation_tools_even_when_the_workbench_has_them():
    from types import SimpleNamespace

    from mathula_tv import dub_agent

    names = {t["function"]["name"] for t in dub_agent.TOOL_SPECS}
    assert not {"list_foreign_words", "try_pronunciation", "use_pronunciation"} & names
    workbench = SimpleNamespace(**{n: (lambda *a, **k: None) for n in ("open_clip", "recall_lessons", "measure_tts", "measure_tts_batch", "check_text",
                                                                      "preview_turn_padding", "submit_dub", "get_submission", "list_foreign_words",
                                                                      "try_pronunciation", "use_pronunciation")})
    dispatch = dub_agent.build_dispatch(workbench, clip_id="clipa", run_id="r", tts_budget=5)
    assert not {"list_foreign_words", "try_pronunciation", "use_pronunciation"} & set(dispatch)
    assert "Never glue a Zulu prefix" in dub_agent.SYSTEM_PROMPT


def test_the_agent_is_pointed_at_the_english_words_its_dub_keeps(tmp_path):
    workbench, _ = make_workbench(tmp_path, {})
    found = workbench.list_foreign_words()
    assert [w["word"] for w in found["words"]] == ["MaFighter"] and found["shared_extra_tries_left"] == lab.SHARED_EXTRA_TRIES


def test_a_spelling_must_be_tried_before_it_is_used_and_using_it_reaches_the_lexicon_and_the_shared_memory(tmp_path):
    import json

    from mathula_tv.pronunciation_memory import entries_for, memory_path

    workbench, store = make_workbench(tmp_path, {"Fighters": ["f", "aɪ", "t", "ə", "z"]})
    with pytest.raises(ValueError):
        workbench.use_pronunciation("Fighters", "Fighters")                  # never tried
    workbench.try_pronunciation("Fighters", ["Fighters"])
    result = workbench.use_pronunciation("Fighters", "Fighters")
    assert result["ok"] and result["closeness"] == 1.0
    lexicon = json.loads((store.clip_dir("clipa") / "native_dub" / "pronunciation_names.json").read_text())
    assert [(e["display_text"], e["tts_text"], e["source"]) for e in lexicon["entries"]] == [("Fighters", "Fighters", "agent-pronunciation")]
    remembered = entries_for(memory_path(tmp_path), "zu-ZA-ThembaNeural")
    assert [(e["display_text"], e["source"]) for e in remembered] == [("Fighters", "agent")]
    assert workbench.pronunciation_choices[0]["spelling"] == "Fighters"


def test_a_verified_repair_is_not_replaced_by_the_agents_choice(tmp_path):
    from mathula_tv.pronunciation_memory import entries_for, memory_path, remember

    workbench, _ = make_workbench(tmp_path, {"Fayitas": ["f", "aɪ", "t", "ə", "z"]})
    remember(memory_path(tmp_path), "Fighters", "Fayitha", source="repair", voice="zu-ZA-ThembaNeural", job_id="job-a")
    workbench.try_pronunciation("Fighters", ["Fayitas"])
    workbench.use_pronunciation("Fighters", "Fayitas")
    assert entries_for(memory_path(tmp_path), "zu-ZA-ThembaNeural")[0]["tts_text"] == "Fayitha"


def test_the_models_reading_of_the_zulu_finds_what_the_rules_cannot():
    words = [{"text": "science"}, {"text": "Fighters"}]
    named = [{"written": "iScience", "english": "science"}, {"written": "iSayansi", "english": "sayansi"}]    # the second is not said by the speaker
    found = candidate_words(["Phela iScience iyisifundo. iSayansi."], words, looks_isizulu=looks_isizulu, named=named)
    assert [f["word"] for f in found] == ["iScience"]
    assert found[0]["speaker_says"] == "science" and "prefix" in found[0]["note"] and found[0]["occurrences_in_dub"] == 1
    # a word already given a reading, or that the rules found, is not listed twice
    assert candidate_words(["iScience"], words, looks_isizulu=looks_isizulu, named=named, exclude={"science"}) == []
    # a name the model marks as a name is offered too, flagged as one: the speaker's sounds are the reference for a name as for a word
    names = candidate_words(["eNkomazi", "iScience"], [{"text": "Nkomazi"}, {"text": "science"}], looks_isizulu=looks_isizulu,
                            named=[{"written": "eNkomazi", "english": "Nkomazi", "kind": "name"}, {"written": "iScience", "english": "science", "kind": "word"}])
    assert {f["word"]: bool(f.get("is_name")) for f in names} == {"eNkomazi": True, "iScience": False}
    both = candidate_words(["weScience", "iScience"], words, looks_isizulu=looks_isizulu, named=named)
    assert len(both) == 1 and both[0]["occurrences_in_dub"] == 2 and both[0]["speaker_says"] == "science"


def test_try_spellings_flags_same_sounds_and_says_what_to_change_next():
    lab_ = FakeLab({"correctional": ["k", "o", "r", "i", "tʃ", "i", "n", "a", "l"], "koreshinal": ["k", "o", "r", "i", "tʃ", "i", "n", "a", "l"],
                    "koreksinal": ["k", "o", "r", "e", "k", "s", "i", "n", "a", "l"]})
    lab_.source = lambda word: {"found": True, "phones": ["k", "o", "r", "e", "k", "s", "n", "a", "l"], "occurrences": 3, "each_occurrence": []}
    first = lab_.try_spellings("correctional", ["correctional", "koreshinal"])
    assert "same_sounds_as" not in first["results"][0] and first["results"][1]["same_sounds_as"] == "correctional"
    assert "gave only 1 different sound" in first["advice"] and "tries left" in first["advice"] and "Still different" in first["advice"]
    second = lab_.try_spellings("correctional", ["koreksinal"])
    assert second["closest_so_far"]["spelling"] == "koreksinal"
    assert second["closest_so_far"]["closeness"] > first["closest_so_far"]["closeness"] and second["advice"].endswith("use it.")      # now close enough


def test_advice_is_short_when_the_closest_spelling_is_close_enough():
    lab_ = FakeLab({"Fighters": ["f", "aɪ", "t", "ə", "z"]})
    out = lab_.try_spellings("Fighters", ["Fighters"])
    assert out["advice"].endswith("use it.")


class ListenerLab(FakeLab):
    """FakeLab where an English listener's answers are fixed."""

    def __init__(self, voice_sounds, heard):
        super().__init__(voice_sounds)
        self._heard = heard

    def source(self, word):
        return {"found": True, "phones": ["s", "aɪ", "ə", "n", "s"], "occurrences": 2, "spoken_form": "science", "each_occurrence": []}

    def english_hears(self, spelling):
        return self._heard.get(spelling)


def test_the_english_listener_and_the_sounds_agree_and_the_advice_says_so():
    lab_ = ListenerLab({"Sains": ["s", "aɪ", "n", "s"], "Sayinsi": ["s", "aɪ", "iː", "n", "s"]}, {"Sains": "Scenes.", "Sayinsi": "Science."})
    out = lab_.try_spellings("science", ["Sains", "Sayinsi"])
    by_spelling = {r["spelling"]: r for r in out["results"]}
    assert by_spelling["Sains"]["english_hears"] == "Scenes." and by_spelling["Sains"]["english_listener_understands"] is False
    assert by_spelling["Sayinsi"]["english_listener_understands"] is True
    assert out["closest_so_far"]["spelling"] == "Sayinsi"
    assert "writes the word for 'Sayinsi'" in out["advice"] and "Scenes" in out["advice"]


def test_nobody_understood_says_what_was_heard_and_a_listener_outage_changes_nothing():
    none = ListenerLab({"Science": ["s", "k", "iː", "n", "ts"]}, {"Science": "Skins."}).try_spellings("science", ["Science"])
    assert "No spelling is understood yet" in none["advice"] and "Skins" in none["advice"]
    down = ListenerLab({"Sains": ["s", "aɪ", "n", "s"]}, {}).try_spellings("science", ["Sains"])          # english_hears -> None: could not ask
    assert "english_hears" not in down["results"][0] and "closeness" in down["results"][0]


def test_understood_as_ignores_spacing_case_punctuation_and_a_plural_s():
    from mathula_tv.pronunciation_lab import understood_as

    assert understood_as("Correctional.", "correctional") and understood_as("Fighter", "Fighters") and understood_as("Science", "science")
    assert not understood_as("Scenes.", "science") and not understood_as("", "science")


def test_saved_agent_readings_an_english_listener_rejects_go_back_on_the_list():
    from mathula_tv.pronunciation_lab import failing_readings

    class Checker:
        def reading_understood(self, word, spelling):
            return {("sick", "sick"): False, ("fund", "fund"): True, ("deputy", "dephuthi"): None, ("Fighters", "Fayitas"): False}[(word, spelling)]

    entries = [
        {"display_text": "sick", "tts_text": "sick", "source": "agent", "kind": "english_code_switch"},
        {"display_text": "fund", "tts_text": "fund", "source": "agent", "kind": "english_code_switch"},
        {"display_text": "deputy", "tts_text": "dephuthi", "source": "agent", "kind": "english_code_switch"},          # could not be asked: fine
        {"display_text": "Fighters", "tts_text": "Fayitas", "source": "repair", "kind": "english_code_switch"},        # whoever chose it: checked like any other
        {"display_text": "hlu", "tts_text": "hluuu", "source": "repair", "kind": "other"},                              # not an English word
        {"display_text": "old", "tts_text": "old", "source": "agent", "kind": "english_code_switch", "disabled": True},
    ]
    assert failing_readings(Checker(), entries) == {"sick", "fighters"}


def test_reading_understood_asks_once_and_spends_no_try():
    class Lab(ListenerLab):
        asked = 0

        def _audio_for(self, spelling):
            return None

        def english_hears(self, spelling):
            Lab.asked += 1
            return "Sick."

    lab_ = Lab({}, {})
    assert lab_.reading_understood("sick", "sik") is True and lab_.reading_understood("sick", "sik") is True
    assert Lab.asked == 1 and lab_.total_tries == 0


def test_measured_sound_differences_are_shown_with_each_try_and_in_the_advice():
    class Measured(ListenerLab):
        def sound_differences(self, source, spelling):
            return ["the voice's stop number 1 (b), against 2 of the speaker's occurrence(s): voicing starts 52 ms after the release against the speaker's 26"]                 if spelling == "Sains" else []

    out = Measured({"Sains": ["s", "aɪ", "n", "s"]}, {"Sains": "Scenes."}).try_spellings("science", ["Sains"])
    assert out["results"][0]["how_the_sounds_are_made_differently"][0].startswith("the voice's stop number 1")
    assert "Measured in the closest ('Sains')" in out["advice"]
    quiet = Measured({"Sayinsi": ["s", "aɪ", "iː", "n", "s"]}, {"Sayinsi": "Science."}).try_spellings("science", ["Sayinsi"])
    assert "how_the_sounds_are_made_differently" not in quiet["results"][0]


def test_a_sound_the_voice_makes_alone_and_loses_in_its_sentence_is_named():
    from mathula_tv.pronunciation_lab import lost_in_the_sentence

    speaker = ["t", "e", "k", "n", "o", "l", "o", "dʒ"]
    alone = ["t", "e", "k", "n", "o", "l", "o", "dʒ", "i"]
    assert lost_in_the_sentence(speaker, alone, ["t", "e", "k", "n", "o", "l", "o"]) == ["dʒ"]             # the ending is gone
    assert lost_in_the_sentence(speaker, alone, ["t", "e", "k", "n", "o", "l", "o", "ɡ"]) == ["dʒ"]        # a hard g instead of j
    assert lost_in_the_sentence(speaker, alone, ["a", "t", "e", "k", "n", "o", "l", "o", "dʒ", "i", "p", "e"]) == []     # neighbours' sounds do not count
    # a sound the voice never makes for the spelling is not blamed on the sentence; nor one the speaker does not make
    assert lost_in_the_sentence(["f", "a", "n", "d"], ["f", "a", "n", "t"], ["f", "a", "n", "t"]) == []
    assert lost_in_the_sentence(["s", "a"], ["s", "a", "k"], ["s", "a"]) == []


def test_a_word_is_found_in_its_sentence_with_the_other_readings_applied():
    fake = FakeLab({})
    fake.sentences = ["Asibadingi abaningi. Kungani udinga ungqongqoshe weScience and Technology? Phela isayensi iyisifundo kwezemfundo, ifundiswa khona."]
    fake.readings = {"Science": "Sayense", "Technology": "Technology"}
    context = fake._context("Technology")
    assert context.before == "Kungani udinga ungqongqoshe weSayense and " and context.after.startswith("? Phela isayensi")
    glued = fake._context("weScience")                                            # the prefix stays on, only the English word is respelled
    assert glued.before == "Kungani udinga ungqongqoshe we" and "and Technology?" in glued.after
    assert fake._context("Gauteng") is None and fake.sentence_shown("Gauteng") is None
    assert fake.sentence_shown("Technology").startswith("Kungani udinga ungqongqoshe weSayense and [the spelling]? Phela")
    assert PronunciationLab("/x", voice="v", key="k", region="r", work_dir="/tmp/none").sounds_in_sentence("Technology", "Technology") is None


def test_a_spelling_that_loses_a_sound_in_its_sentence_is_not_the_answer():
    class Heard(FakeLab):
        def source(self, word):
            return {"found": True, "phones": ["t", "e", "k", "n", "o", "l", "o", "dʒ"], "occurrences": 2, "each_occurrence": []}

        def readings_in_sentence(self, word, spelling):
            return [{"Technology": ["t", "e", "k", "n", "o", "l", "o", "ɡ"], "Technolodgy": ["t", "e", "k", "n", "o", "l", "o", "dʒ", "i"]}[spelling]]

    heard = Heard({"Technology": ["t", "e", "k", "n", "o", "l", "o", "dʒ", "i"], "Technolodgy": ["t", "e", "k", "n", "o", "l", "o", "dʒ", "i"]})
    heard.sentences = ["Kungani udinga weScience and Technology? Phela."]
    out = heard.try_spellings("Technology", ["Technology", "Technolodgy"])
    plain, respelled = out["results"]
    assert plain["lost_in_its_sentence"] == ["dʒ"] and "lost_in_its_sentence" not in respelled and plain["said_in_its_sentence"].endswith("ɡ")
    assert out["closest_so_far"]["spelling"] == "Technolodgy" and "'Technology' loses dʒ" in out["advice"]
    assert out["also_heard_in_this_sentence"].endswith("[the spelling]? Phela.")


def test_a_saved_reading_that_loses_a_sound_in_its_sentence_goes_back_on_the_list():
    from mathula_tv.pronunciation_lab import failing_readings

    class Heard(FakeLab):
        def source(self, word):
            return {"found": True, "phones": ["t", "e", "k", "n", "o", "l", "o", "dʒ"], "occurrences": 2, "each_occurrence": []}

        def reading_understood(self, word, spelling):
            return True

        def voice_reading(self, spelling):
            return ["t", "e", "k", "n", "o", "l", "o", "dʒ", "i"]

        def readings_in_sentence(self, word, spelling):
            return [["t", "e", "k", "n", "o", "l", "o", "ɡ"] if spelling == "Technology" else ["t", "e", "k", "n", "o", "l", "o", "dʒ", "i"]]

    heard = Heard({})
    heard.sentences = ["Kungani udinga weScience and Technology? Phela."]
    entries = [{"display_text": "Technology", "tts_text": "Technology", "source": "agent", "kind": "english_code_switch"}]
    assert failing_readings(heard, entries) == {"technology"}                           # understood, but said with a g where the speaker said j
    entries[0]["tts_text"] = "Technolodgy"
    assert failing_readings(heard, entries) == set()
    heard.sentences = []                                                                # in no sentence: nothing to hear it in, so no complaint
    entries[0]["tts_text"] = "Technology"
    assert failing_readings(heard, entries) == set()


def test_the_lab_shows_which_spelling_keeps_each_sound_so_the_letters_can_be_put_together():
    class Heard(FakeLab):
        def source(self, word):
            return {"found": True, "phones": ["t", "e", "k", "n", "o", "l", "o", "dʒ"], "occurrences": 2, "each_occurrence": []}

        def readings_in_sentence(self, word, spelling):
            return [{"Technology": ["t", "e", "k", "n", "o", "l", "o"], "Teknolodji": ["t", "e", "n", "o", "l", "o", "dʒ"]}[spelling]]

    heard = Heard({"Technology": ["t", "e", "k", "n", "o", "l", "o", "dʒ", "i"], "Teknolodji": ["t", "e", "k", "n", "o", "l", "o", "tʃ", "i"]})
    heard.sentences = ["Kungani udinga weScience and Technology? Phela."]
    advice = heard.try_spellings("Technology", ["Technology", "Teknolodji"])["advice"]
    assert "k: kept by 'Technology'; lost by 'Teknolodji'" in advice and "dʒ: kept by 'Teknolodji'; lost by 'Technology'" in advice
    assert "Put the letters that keep each sound together" in advice


def test_choosing_a_spelling_that_loses_a_sound_in_its_sentence_is_answered_once_before_it_is_accepted(tmp_path):
    class Heard(FakeLab):
        def source(self, word):
            return {"found": True, "phones": ["f", "aɪ", "t", "ə", "z"], "occurrences": 2, "each_occurrence": []}

        def readings_in_sentence(self, word, spelling):
            return [["f", "aɪ"]]

    workbench, _ = make_workbench(tmp_path, {})
    heard = Heard({"Fayitas": ["f", "aɪ", "t", "ə", "z"]})
    heard.sentences = ["MaFighter, sifuna ukuthi ogogo bangakhokhi."]
    workbench._pronunciation_lab = heard
    heard.tried["Fighters"] = {"Fayitas": {"spelling": "Fayitas", "closeness": 0.9, "voice_sounds": "f aɪ t ə z", "lost_in_its_sentence": ["t", "z"],
                                           "said_in_its_sentence": "f aɪ"}}
    with pytest.raises(ValueError, match="loses t z"):
        workbench.use_pronunciation("Fighters", "Fayitas")
    assert workbench.use_pronunciation("Fighters", "Fayitas")["ok"] is True                 # asked again: the agent's decision


def test_a_sound_the_recogniser_labels_differently_from_one_cut_to_the_next_is_not_called_lost():
    from mathula_tv.pronunciation_lab import kept_in_the_sentence, lost_in_the_sentence

    speaker = ["t", "e", "k", "n", "o", "l", "o", "dʒ"]
    alone = ["t", "e", "k", "n", "o", "l", "o", "dʒ", "i"]
    half_voiced = [["t", "e", "k", "n", "o", "l", "o", "dʒ"], ["t", "e", "k", "n", "o", "l", "o", "tʃ"], ["t", "e", "k", "n", "o", "l", "o", "dʒ"], ["t", "e", "k", "n", "o", "l", "o", "dʒ", "p", "e"], ["t", "e", "k", "n", "o", "l", "o", "dʒ"]]
    hard_g = [["t", "e", "k", "n", "o", "l", "o"], ["t", "e", "k", "n", "o", "l", "o", "ɡ"], ["t", "e", "k", "n", "o", "l", "o", "ɡ"], ["t", "e", "k", "n", "o", "l", "o", "dʒ", "p", "e"], ["t", "e", "k", "n", "o", "l", "o", "k"]]
    assert lost_in_the_sentence(speaker, alone, half_voiced) == [] and "dʒ" in kept_in_the_sentence(speaker, half_voiced)       # 4 of 5 have it
    assert lost_in_the_sentence(speaker, alone, hard_g) == ["dʒ"] and "dʒ" not in kept_in_the_sentence(speaker, hard_g)         # 1 of 5 has it
    assert lost_in_the_sentence(speaker, alone, hard_g[0]) == ["dʒ"]                                                            # one decode still works as before


def test_the_same_synthesised_sentence_is_cut_with_several_margins(tmp_path):
    import json
    import wave

    from mathula_tv import pronunciation_search as ps

    def synthesize(marked, pitch, wav):
        with wave.open(str(wav), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(1000)
            w.writeframes(b"\x00\x00" * 5000)                                                 # 5 s at 1 kHz: one sample per millisecond
        return {"n0": 2000.0, "n1": 2500.0}

    windows = ps.NameWindows(synthesize, lambda wav: (), tmp_path)
    cuts = windows.audio_with_margins(ps.Context(before="a ", after=".", pitch="+0%"), ps.Candidate("word"), ((40, 120), (1000, 1000)))
    sizes = []
    for cut in cuts:
        with wave.open(str(cut), "rb") as w:
            sizes.append(w.getnframes())
    assert sizes == [500 + 40 + 120, 500 + 2000] and windows.syntheses == 1                          # one synthesis, two cuts


def test_voiced_and_voiceless_partners_count_as_one_sound_when_the_recogniser_labels_are_voted_on():
    from mathula_tv.pronunciation_lab import kept_in_the_sentence, lost_in_the_sentence

    speaker = ["m", "e", "d", "i", "k", "a", "l"]
    alone = ["m", "e", "d", "i", "k", "a", "l"]
    flips = [["m", "e", "t", "i", "k", "a", "l"], ["m", "e", "t", "i", "ɡ", "a", "l"], ["m", "e", "d", "i", "k", "a", "l"]]
    assert lost_in_the_sentence(speaker, alone, flips) == [] and {"d", "k"} <= set(kept_in_the_sentence(speaker, flips))        # d/t and k/ɡ are voicing only
    assert lost_in_the_sentence(speaker, alone, [["m", "e", "i", "a", "l"]]) == ["d", "k"]                                        # a sound that is gone is gone


def test_the_zulu_prefix_glued_on_an_english_word_is_not_what_is_judged():
    from mathula_tv.pronunciation_lab import without_prefix, written_prefix

    assert written_prefix("MaFighter") == "Ma" and written_prefix("weScience") == "we" and written_prefix("ITechnology") == "I"
    assert written_prefix("Technology") == "" and written_prefix("ne-medical") == ""
    assert without_prefix("maFayitha", "Ma") == "Fayitha" and without_prefix("Fayitas", "Ma") == "Fayitas"       # a spelling without it is judged as it is
    assert without_prefix("weSayensi", "we") == "Sayensi" and without_prefix("Ma", "Ma") == "Ma"

    class Heard(FakeLab):
        def source(self, word):
            return {"found": True, "phones": ["f", "aɪ", "t", "a", "s"], "occurrences": 2, "each_occurrence": []}

        def english_hears(self, spelling):
            return {"Fayitas": "Fighters.", "maFayitas": "My fighters."}[spelling]

    heard = Heard({"Fayitas": ["f", "aɪ", "t", "a", "s"]})
    out = heard.try_spellings("MaFighter", ["maFayitas"])
    record = out["results"][0]
    assert record["spelling"] == "maFayitas" and record["voice_sounds"] == "f aɪ t a s" and record["english_hears"] == "Fighters."
    assert record["closeness"] == 1.0                                              # the "ma" is not counted as a sound the voice adds


def test_the_speakers_word_is_found_under_any_glued_prefix_and_pause_markers_are_not_spoken():
    fake = FakeLab({})
    fake._transcript = [{"text": "science"}, {"text": "Fighters,"}]
    fake._source_cache.clear()
    assert fake._apply_readings("~pause800 Ma", "x") == "Ma" and fake._apply_readings("Leta ~en 5 amadoda", "x") == "Leta 5 amadoda"


def test_matching_sounds_with_a_listener_that_wrote_another_word_are_put_to_the_agent_as_two_kinds_of_evidence():
    class Listener(FakeLab):
        def source(self, word):
            return {"found": True, "phones": ["f", "aɪ", "t", "a", "s"], "occurrences": 2, "each_occurrence": []}

        def english_hears(self, spelling):
            return "Fight us."

    out = Listener({"Fayitas": ["f", "aɪ", "t", "a", "s"]}).try_spellings("Fighters", ["Fayitas"])
    assert "match the speaker's (closeness 1.0)" in out["advice"] and "weigh the two" in out["advice"] and "Change the sounds" not in out["advice"]
    far = Listener({"Fayitas": ["m", "a", "f", "e", "k", "t", "o", "r"]}).try_spellings("Fighters", ["Fayitas"])
    assert "No spelling is understood yet" in far["advice"]


def test_the_word_as_the_zulu_writes_it_is_measured_without_spending_a_try():
    class Heard(FakeLab):
        def source(self, word):
            return {"found": True, "phones": ["f", "aɪ", "t", "a", "s"], "occurrences": 2, "each_occurrence": [], "spoken_form": "Fighters"}

        def english_hears(self, spelling):
            return {"Fighter": "Theta."}[spelling]

    heard = Heard({"Fighter": ["f", "eɪ", "t", "ə"]})
    row = heard.as_written("MaFighter")                                              # the prefix "Ma" is not judged
    assert row["voice_sounds"] == "f eɪ t ə" and row["speaker_sounds"] == "f aɪ t a s" and row["english_hears"] == "Theta."
    assert row["closeness"] < 0.8 and any("vowel" in d for d in row["differences"]) and heard.total_tries == 0
    assert FakeLab({}).as_written("Unspoken") is None


def test_the_acoustic_differences_in_the_sentence_are_shown_with_each_try_and_in_the_advice():
    class Measured(FakeLab):
        def source(self, word):
            return {"found": True, "phones": ["f", "aɪ", "t", "a", "s"], "occurrences": 2, "each_occurrence": []}

        def acoustics_in_sentence(self, word, spelling, source):
            return ["the voice's stop number 7 (tʃ), against 2 of the speaker's occurrence(s): the vocal folds vibrate through 0% of the closure against the speaker's 100%"]

        def readings_in_sentence(self, word, spelling):
            return [["f", "aɪ", "t", "a", "s"]]

    out = Measured({"Fayitas": ["f", "aɪ", "t", "a", "s"]}).try_spellings("Fighters", ["Fayitas"])
    assert out["results"][0]["how_the_sounds_are_made_in_its_sentence"][0].startswith("the voice's stop number 7 (tʃ)")
    assert "Measured in its sentence ('Fayitas'; the median over several cuts of the same audio)" in out["advice"]


def test_a_saved_reading_is_measured_in_its_sentence_without_spending_a_try(tmp_path):
    from mathula_tv.pronunciation_memory import memory_path, remember

    class Saved(FakeLab):
        def source(self, word):
            return {"found": True, "phones": ["s", "aɪ", "n", "ts", "ə"], "occurrences": 2, "each_occurrence": []}

        def readings_in_sentence(self, word, spelling):
            return None

        def english_hears(self, spelling):
            return "Science."

    workbench, _ = make_workbench(tmp_path, {})
    saved = Saved({"Sayensi": ["s", "aɪ", "j", "ɪ", "n"]})
    workbench._pronunciation_lab = saved
    run_dir = tmp_path / "x"
    import json
    from pathlib import Path

    Path(workbench._episode()["dir"], "submission.json").write_text(json.dumps({"items": [{"item_id": "u1", "zulu_text": "Phela weScience iyisifundo kakhulu."}]}))
    remember(memory_path(tmp_path), "Science", "Sayensi", source="agent", voice="zu-ZA-ThembaNeural", job_id="j", kind="english_code_switch")
    remember(memory_path(tmp_path), "Gauteng", "Gautheng", source="agent", voice="zu-ZA-ThembaNeural", job_id="j", kind="english_code_switch")    # not in this text
    remember(memory_path(tmp_path), "hlu", "hluuu", source="repair", voice="zu-ZA-ThembaNeural", job_id="j", kind="other")                        # not an English word
    rows = workbench.saved_readings_evidence()
    assert [(r["word"], r["spelling"]) for r in rows] == [("Science", "Sayensi")]
    assert rows[0]["voice_sounds"] == "s aɪ j ɪ n" and rows[0]["closeness"] < 0.8 and saved.total_tries == 0


def test_an_ordinary_zulu_word_is_neither_respelled_by_the_agent_nor_by_a_saved_reading(tmp_path):
    from mathula_tv.pronunciation_memory import memory_path, remember

    workbench, _ = make_workbench(tmp_path, {"eNggangla": ["e", "ŋ", "ɡ", "a"]})
    workbench._zulu_guard = lambda token: token == "eNkandla"            # what real Zulu text and the English dictionary say about it
    voice = "zu-ZA-ThembaNeural"
    remember(memory_path(tmp_path), "eNkandla", "eNggangla", source="agent", voice=voice, job_id="j", kind="english_code_switch")
    remember(memory_path(tmp_path), "Heidi", "Haidi", source="agent", voice=voice, job_id="j", kind="english_code_switch")
    assert [e["display_text"] for e in workbench._memory_entries(voice)] == ["Heidi"]                 # its entry is not applied or shown
    with pytest.raises(ValueError, match="ordinary isiZulu"):
        workbench.use_pronunciation("eNkandla", "eNggangla")


def test_when_the_listener_and_the_sounds_point_at_different_spellings_both_are_shown_and_neither_leads():
    class Disagree(ListenerLab):
        def source(self, word):
            return {"found": True, "phones": ["f", "aɪ", "t", "a", "s"], "occurrences": 2, "spoken_form": "Fighters", "each_occurrence": []}

    lab_ = Disagree({"Fayitas": ["f", "aɪ", "t", "a", "s"], "Fayithaz": ["f", "a", "j", "iː", "t", "a", "z", "z"]},
                    {"Fayitas": "Fight us.", "Fayithaz": "Fighters."})
    out = lab_.try_spellings("Fighters", ["Fayitas", "Fayithaz"])
    assert out["closest_so_far"]["spelling"] == "Fayitas" and out["understood_by_the_listener"] == ["Fayithaz"]          # the listener does not outrank the sounds
    advice = out["advice"]
    assert "point at different spellings" in advice and "'Fight us.'" in advice and "Each check is blind somewhere" in advice
    assert "Use one of those" not in advice


def test_the_lab_says_which_units_speak_a_word():
    fake = FakeLab({})
    fake.sentences = ["Phela weScience iyisifundo.", "Sifuna ukwazi.", "Ngithi iScience nayo."]
    assert fake.units_with("Science", ["u1", "u2", "u3"]) == ["u1", "u3"] and fake.units_with("Gauteng", ["u1", "u2", "u3"]) == []


def test_a_changed_reading_starts_a_new_folder_for_measured_speech(tmp_path):
    workbench, _ = make_workbench(tmp_path, {"Fayitas": ["f", "aɪ", "t", "ə", "z"], "Fayitha": ["f", "aɪ", "t", "ə", "z"]})
    first = workbench._measure_dir()
    workbench.try_pronunciation("Fighters", ["Fayitas", "Fayitha"])
    workbench.use_pronunciation("Fighters", "Fayitas")
    second = workbench._measure_dir()
    workbench.use_pronunciation("Fighters", "Fayitha")
    third = workbench._measure_dir()
    assert first.name == "measure" and second == first / "readings-1" and third == first / "readings-2"


def test_suggested_spellings_are_spoken_measured_and_ready_to_use_and_cost_one_try():
    from mathula_tv.pronunciation_lab import MAX_TRIES_PER_WORD

    table = {"graphemes": {"f": ["f"], "ai": ["aɪ"], "ay": ["aɪ"], "t": ["t"], "a": ["a"], "s": ["s"], "z": ["z"], "i": ["i"]}}

    class Suggest(FakeLab):
        def source(self, word):
            return {"found": True, "phones": ["f", "aɪ", "t", "a", "s"], "occurrences": 2, "spoken_form": "Fighters", "each_occurrence": []}

        def _letter_table(self):
            return table

        def voice_reading(self, spelling):                      # a toy voice: aɪ for ai/ay, one sound per other letter
            sounds, text = [], spelling.lower()
            while text:
                for letters in ("ai", "ay"):
                    if text.startswith(letters):
                        sounds.append("aɪ")
                        text = text[2:]
                        break
                else:
                    sounds.append(text[0])
                    text = text[1:]
            return sounds

        def english_hears(self, spelling):
            return "Fighters."

    lab_ = Suggest({})
    out = lab_.suggest_spellings("MaFighter")
    assert out["results"] and len(out["results"]) <= 5 and "different sound sequences" in out["how_these_were_found"] and "varied by small edits" in out["how_these_were_found"]
    first = out["results"][0]
    assert first["spelling"].startswith("Ma") and first["closeness"] == 1.0 and first["english_hears"] == "Fighters."          # the Zulu prefix is kept on the spelling
    assert len({r["voice_sounds"] for r in out["results"]}) == len(out["results"])                                        # different sounds, not the same idea twice
    assert lab_.tries_per_word["MaFighter"] == 1 and out["tries_left_for_word"] == MAX_TRIES_PER_WORD - 1
    assert first["spelling"] in lab_.tried["MaFighter"]                                                                   # so use_pronunciation accepts it


def test_the_interpreters_spellings_are_spoken_and_one_an_english_listener_writes_back_comes_first(tmp_path):
    from mathula_tv.english_sounds import EnglishSounds
    from mathula_tv.interpreter import Interpreter

    (tmp_path / "cmudict.dict").write_text("heidi HH AY1 D IY0\n", encoding="utf-8")
    table = {"graphemes": {"h": ["h"], "ai": ["aɪ"], "d": ["d"], "i": ["i"], "ii": ["iː"], "y": ["j"], "e": ["e"]}}

    class Interpreted(FakeLab):
        def source(self, word):
            return {"found": True, "phones": ["h", "aɪ", "d", "iː"], "occurrences": 1, "spoken_form": "Heidi", "each_occurrence": []}

        def _letter_table(self):
            return table

        def _interpreter(self):
            return Interpreter(EnglishSounds.load(tmp_path / "cmudict.dict"), table, None)

        def voice_reading(self, spelling):
            text, sounds = spelling.lower(), []
            while text:
                for letters, sound in (("ai", "aɪ"), ("ii", "iː")):
                    if text.startswith(letters):
                        sounds.append(sound)
                        text = text[2:]
                        break
                else:
                    sounds.append(text[0])
                    text = text[1:]
            return sounds

        def english_hears(self, spelling):                     # the listener writes Heidi for "haidi" (a little further from the sounds), not for "haidii"
            return "Heidi." if spelling.lower() == "haidi" else "Hate to."

    lab_ = Interpreted({})
    out = lab_.suggest_spellings("Heidi")
    spelled = [r["spelling"].lower() for r in out["results"]]
    assert "haidii" in spelled                                                                                        # the interpreter's spelling was spoken and is shown
    assert spelled[0] == "haidi" and out["results"][0]["english_listener_understands"] is True                      # the one the listener writes back comes first
    assert next(r for r in out["results"] if r["spelling"].lower() == "haidii")["closeness"] > out["results"][0]["closeness"]     # although another is closer in sounds
    assert "English listener" in out["how_these_were_found"]


def test_suggestions_include_the_spellings_that_open_the_mouth_like_the_speaker_not_only_the_closest_in_sounds():
    table = {"graphemes": {"s": ["s"], "n": ["n"], "ts": ["ts"], "a": ["a"], "ai": ["aɪ"], "ei": ["eɪ"], "ay": ["aɪ"]}}

    class Opening(FakeLab):
        openings = {"ay": 960.0, "ai": 560.0, "ei": 380.0}

        def source(self, word):
            return {"found": True, "phones": ["s", "aɪ", "n", "ts", "a"], "occurrences": 1, "spoken_form": "science", "each_occurrence": []}

        def _letter_table(self):
            return table

        def voice_reading(self, spelling):
            text, out = spelling.lower(), []
            for letters, sound in (("ts", "ts"), ("ai", "aɪ"), ("ay", "aɪ"), ("ei", "eɪ"), ("aa", "a")):
                text = text.replace(letters, "|" + sound + "|")
            for part in text.split("|"):
                out += [part] if part in ("ts", "aɪ", "eɪ", "a") else list(part)
            return out

        def _speaker_opening(self, source):
            return 950.0

        def first_vowel_opening(self, spelling):
            return next((value for letters, value in self.openings.items() if letters in spelling.lower()), 700.0)

    lab_ = Opening({})
    shown = [r["spelling"] for r in lab_.suggest_spellings("science")["results"]]
    assert len(shown) <= 5 and any("ay" in spelling.lower() for spelling in shown)                    # a spelling that opens the mouth like the speaker is measured


def test_a_spelling_is_heard_followed_by_a_word_and_the_following_words_sounds_are_cut_off():
    from pathlib import Path

    class Fake(PronunciationLab):
        gop = type("Gop", (), {"decode_timed": staticmethod(lambda wav: [("s", 0.0, 0.02), ("aɪ", 0.08, 0.1), ("n", 0.2, 0.22), ("ts", 0.3, 0.32),
                                                                         ("a", 0.4, 0.42), ("k", 0.62, 0.64), ("a", 0.7, 0.72)])})()

        def _audio_for(self, spelling):
            self._word_end["x.wav"] = 0.5                    # the spelling's text ends 0.5 s into the clip
            return "x.wav"

    lab_ = Fake("/nonexistent", voice="v", key="k", region="r", work_dir="/tmp/none")
    assert lab_.voice_reading("Saensa") == ["s", "aɪ", "n", "ts", "a"]                  # the final vowel is kept, the next word's k and a are not
    from mathula_tv import pronunciation_lab as module

    assert module.STANDALONE_AFTER.startswith(" ") and module.STANDALONE_AFTER.strip(". ") != ""     # a word follows: the utterance does not end on the spelling


def test_a_word_listed_for_checking_carries_the_everyday_zulu_word_for_it():
    words = [{"text": "science"}, {"text": "technology"}]
    named = [{"written": "weScience", "english": "science", "kind": "word", "zulu": "isayensi"},
             {"written": "Technology", "english": "technology", "kind": "word", "zulu": "ubuchwepheshe"}]
    found = candidate_words(["Kungani udinga weScience and Technology?"], words, looks_isizulu=looks_isizulu, named=named)
    assert {f["speaker_says"]: f.get("zulu_word") for f in found} == {"science": "isayensi", "technology": "ubuchwepheshe"}
    none = candidate_words(["weScience"], words, looks_isizulu=looks_isizulu, named=[{"written": "weScience", "english": "science", "kind": "word", "zulu": ""}])
    assert "zulu_word" not in none[0]

def test_loanwords_listed_are_only_english_nouns_the_speaker_says_one_per_word(tmp_path):
    import json
    from pathlib import Path

    workbench, _ = make_workbench(tmp_path, {})
    Path(workbench._episode()["dir"], "submission.json").write_text(json.dumps({"items": [{"item_id": "u1", "zulu_text": "weScience ne-medical ama-benefit ma-benefit aid and Malema"}]}))

    class Judge:
        def foreign_words(self, texts):
            return [{"written": "weScience", "english": "Science", "kind": "word", "zulu": "isayensi"},
                    {"written": "ne-medical", "english": "medical", "kind": "word", "zulu": ""},
                    {"written": "ama-benefit", "english": "benefit", "kind": "word", "zulu": "inzuzo"},
                    {"written": "ma-benefit", "english": "benefit", "kind": "word", "zulu": "inzuzo"},
                    {"written": "aid", "english": "aid", "kind": "word", "zulu": "usizo"},
                    {"written": "Malema", "english": "Malema", "kind": "name", "zulu": ""}]

    workbench.judge = Judge()
    workbench._pronunciation_lab._transcript = [{"text": "science"}, {"text": "medical"}, {"text": "benefits"}, {"text": "aid"}, {"text": "Malema"}]
    found = workbench.loanwords()
    assert [(item["english"], item["zulu"]) for item in found] == [("Science", "isayensi"), ("medical", ""), ("benefit", "inzuzo")]       # "medical" has no Zulu word: listed so one can be created; not "aid" (too short)
    workbench.judge = None
    assert workbench.loanwords() == []


def test_a_final_vowel_the_recogniser_missed_is_put_back_in_the_voices_sounds_and_a_mismatched_ending_is_named():
    class Ends(FakeLab):
        def source(self, word):
            return {"found": True, "phones": ["f", "aɪ", "t", "a", "s"], "occurrences": 2, "each_occurrence": []}

        def voice_reading(self, spelling):
            heard = ["f", "aɪ", "t", "a", "s"]
            ending = self._ending.get(spelling)
            return heard + ["ə"] if ending and ending["present"] and not heard[-1] in ("a", "ə") else heard

    lab_ = Ends({})
    lab_._ending["Faitasi"] = {"present": True, "ms": 70}
    lab_._ending["Faitas"] = {"present": False, "ms": 0}
    record = lab_._measure("Fighters", "Faitasi", lab_.source("Fighters"))
    assert record["voice_sounds"].endswith("s ə") and "ends the word with a vowel of about 70 ms" in record["ending"] and "consonant s" in record["ending"]
    assert "ending" not in lab_._measure("Fighters", "Faitas", lab_.source("Fighters"))                 # the same ending as the speaker's: nothing to say

    class Science(FakeLab):
        def source(self, word):
            return {"found": True, "phones": ["s", "aɪ", "n", "ts", "ə"], "occurrences": 2, "each_occurrence": []}

    s_ = Science({})
    s_._ending["Seins"] = {"present": False, "ms": 0}
    assert "ends at the last s with no vowel after it" in s_.ending_note("Science", "Seins", s_.source("Science"))
    s_._ending["Seins"] = None
    assert s_.ending_note("Science", "Seins", s_.source("Science")) is None                              # a word with no hiss to anchor on: no claim


def test_a_reading_chosen_for_a_word_with_a_zulu_prefix_keeps_the_prefix(tmp_path):
    from mathula_tv.pronunciation_memory import entries_for, memory_path

    class Heard(FakeLab):
        def source(self, word):
            return {"found": True, "phones": ["s", "aɪ", "n", "ts", "ə"], "occurrences": 2, "each_occurrence": []}

    workbench, _ = make_workbench(tmp_path, {})
    workbench._pronunciation_lab = Heard({"saynsi": ["s", "aɪ", "n", "ts", "ɪ"], "Saynsi": ["s", "aɪ", "n", "ts", "ɪ"]})
    workbench.try_pronunciation("weScience", ["saynsi", "weSaynsi"])
    out = workbench.use_pronunciation("weScience", "saynsi")
    assert out["spelling"] == "wesaynsi" and "prefix 'we' stays" in out["note"]                                      # only the English part was tried: "we" is kept
    assert [e["tts_text"] for e in entries_for(memory_path(tmp_path), "zu-ZA-ThembaNeural") if e["display_text"] == "weScience"] == ["wesaynsi"]
    assert workbench.use_pronunciation("weScience", "weSaynsi")["spelling"] == "weSaynsi"                         # it already carries the prefix: as chosen


def test_a_zulu_word_is_created_for_an_english_word_from_the_speakers_sounds_spoken_and_remembered(tmp_path):
    from mathula_tv.pronunciation_lab import MAX_TRIES_PER_WORD

    class Loan(FakeLab):
        def source(self, word):
            return {"found": True, "phones": ["b", "ʌ", "s"], "occurrences": 2, "each_occurrence": []}

        def voice_reading(self, spelling):
            return ["b", "a", "s", "i"] if "bh" in spelling else ["p", "a", "s", "i"]

        def zulu_hears(self, spelling):
            return "Bhasi." if spelling == "bhasi" else ""

    lab_ = Loan({})
    out = lab_.create_loanword("bus")
    first = out["zulu_words"][0]
    assert first["zulu_word"] == "bhasi" and first["with_i"] == "ibhasi"
    assert first["a_zulu_listener_writes"] == "Bhasi." and first["zulu_listener_similarity"] == 1.0 and out["zulu_words"][1]["zulu_listener_similarity"] == 0.0
    assert len({row["voice_sounds"] for row in out["zulu_words"]}) == len(out["zulu_words"])         # different sounds, not the same idea twice
    assert lab_.tries_per_word["bus"] == 1 and out["tries_left_for_word"] == MAX_TRIES_PER_WORD - 1 and "use_loanword" in out["next"]
    assert "bhasi" in lab_._created["bus"]
    assert "never says" in FakeLab({}).create_loanword("Unspoken")["error"]


def test_a_chosen_loanword_is_remembered_for_later_clips_but_only_if_it_was_created(tmp_path):
    from mathula_tv.created_loanwords import path_for, zulu_for

    workbench, _ = make_workbench(tmp_path, {})

    (tmp_path / "resources" / "cmudict").mkdir(parents=True)
    (tmp_path / "resources" / "cmudict" / "cmudict.dict").write_text("bus B AH1 S\n", encoding="utf-8")
    with pytest.raises(ValueError, match="create 'bhasi'"):
        workbench.use_loanword("bus", "bhasi")
    made = workbench.create_loanword("bus")
    assert made["dictionary_sounds"] and made["zulu_words"][0]["zulu_word"] == "bhasi" and made["zulu_words"][0]["with_i"] == "ibhasi"
    assert all(set(row) == {"zulu_word", "with_i", "syllables", "changes_from_the_most_typical"} for row in made["zulu_words"])          # no voice, no listener, no score
    assert "dictionary has no sounds" in workbench.create_loanword("Xqzvk")["error"]
    prefixed = workbench.use_loanword("bus", "ibhasi")                                   # the form with its noun prefix is the word made
    assert prefixed["zulu_word"] == "bhasi"
    out = workbench.use_loanword("bus", "bhasi")
    assert out["ok"] and "needs no respelling" in out["note"]
    assert zulu_for(path_for(tmp_path), "Bus") == "bhasi" and zulu_for(path_for(tmp_path), "train") is None


def test_the_recognisers_words_take_the_restorers_word_for_word_corrections_and_keep_the_timing():
    heard = [{"text": t, "start": float(i)} for i, t in enumerate(
        ["Must", "have", "provident", "fund", "Must", "have", "patient", "fund.", "near", "the", "Leopard", "creed", "today"])]
    out = lab.restore_words(heard, [
        {"original_text": "Must have patient fund.", "corrected_text": "Must have pension fund."},
        {"original_text": "near the Leopard creed today", "corrected_text": "near the Leopard Creek today"},
        {"original_text": "Must have provident", "corrected_text": "Must really have provident"}])           # a different number of words: left as heard
    assert [w["text"] for w in out] == ["Must", "have", "provident", "fund", "Must", "have", "pension", "fund.", "near", "the", "Leopard", "Creek", "today"]
    assert out[6]["heard_as"] == "patient" and out[6]["start"] == 6.0 and "heard_as" not in out[0]
    assert lab.restore_words(heard, [{"original_text": "never said this", "corrected_text": "x"}]) == heard


def test_the_length_guide_gives_each_segment_the_zulu_length_that_fills_its_window_for_a_voice_it_knows():
    from mathula_tv.dub_workbench import length_guide

    segments = [{"segment_id": "s1", "speaker_id": "A", "start_ms": 0, "end_ms": 10000},
                {"segment_id": "s2", "speaker_id": "B", "start_ms": 10000, "end_ms": 12000},
                {"segment_id": "s3", "speaker_id": "A", "start_ms": 12000, "end_ms": 12000}]
    voices = {"A": {"selected_voice": "zu-ZA-ThembaNeural"}, "B": {"selected_voice": "zu-ZA-SomeOtherNeural"}}
    assert length_guide(segments, voices) == {"s1": 125}                         # 10 s x 12.4 = 124 -> 125; unknown voice and empty window: no guide


def test_a_zulu_shaped_name_the_transcript_spells_the_same_is_offered_but_a_zulu_word_is_not():
    # the speaker says "Tshela Thupa" in Sesotho; the voice reads Tshela with a Zulu tsh (dʒ), not the speaker's ts.  The restorer corrected the
    # transcript to the name (heard_as), and the model read Thupa as a name; "Imali" is plain Zulu that the speaker code-switches into.
    transcript = [{"text": "Tshela", "heard_as": "Tela"}, {"text": "Thupa", "heard_as": "Tupa"}, {"text": "rally"}, {"text": "Imali"}]
    shaped = lambda w: w.casefold() in {"tshela", "thupa", "sifuna", "imali"}                      # noqa: E731
    named = [{"written": "Mpumalanga", "english": "Mpumalanga", "kind": "name"}]
    found = {f["word"]: f for f in candidate_words(["ye-EFF i-Tshela Thupa sifuna ukuthi. Imali yethu."], transcript, looks_isizulu=shaped, named=named)}
    assert set(found) == {"Tshela", "Thupa"}
    assert "same in the speaker's transcript" in found["Tshela"]["note"] and "Sesotho" in found["Thupa"]["note"]
    assert candidate_words(["i-Tshela Thupa"], transcript, looks_isizulu=shaped, named=named, exclude={"tshela", "thupa"}) == []        # a reading already chosen



def test_using_a_spelling_that_measures_less_close_than_the_saved_reading_is_stopped_with_the_way_forward(tmp_path):
    from mathula_tv.pronunciation_memory import entries_for, memory_path, remember

    workbench, _ = make_workbench(tmp_path, {"Fayitas": ["f", "aɪ", "t", "ə", "z"], "MaFighters": ["f", "aɪ", "t", "ə", "z", "s"]})
    remember(memory_path(tmp_path), "Fighters", "MaFighters", source="agent", voice="zu-ZA-ThembaNeural", job_id="job-a", closeness=1.0)
    workbench.try_pronunciation("Fighters", ["Fayitas"])
    workbench._pronunciation_lab.tried["Fighters"]["Fayitas"]["closeness"] = 0.9
    with pytest.raises(ValueError, match="already holds 'MaFighters'.*closeness 1.0.*try_pronunciation"):
        workbench.use_pronunciation("Fighters", "Fayitas")
    assert [e["tts_text"] for e in entries_for(memory_path(tmp_path), "zu-ZA-ThembaNeural")] == ["MaFighters"]


def test_a_final_consonant_every_decode_of_the_speaker_has_and_the_voice_drops_is_named():
    from mathula_tv.pronunciation_lab import final_consonant_lost

    speaker = ["f aɪ t a s", "f aɪ t t a s"]
    assert "ends without the final s that all 2" in final_consonant_lost(speaker, ["f", "aɪ", "t", "a"])
    assert final_consonant_lost(speaker, ["f", "aɪ", "t", "a", "s"]) is None                          # the voice has it
    assert final_consonant_lost(speaker, ["f", "aɪ", "t", "a", "z"]) is None                          # z and s count as one sound here
    assert final_consonant_lost(["f aɪ t a s"], ["f", "aɪ", "t", "a"]) is None                         # one decode is too noisy to believe
    assert final_consonant_lost(["f aɪ t a s", "f aɪ t a t"], ["f", "aɪ", "t", "a"]) is None           # the decodes disagree
    assert final_consonant_lost(["ts e l a", "ts e l a"], ["ts", "e", "l"]) is None                    # the speaker's word ends in a vowel: another check


def test_the_workbench_records_what_the_agent_was_shown_and_did_in_the_ledger_and_writes_it(tmp_path):
    import json

    workbench, _ = make_workbench(tmp_path, {"Fayitas": ["f", "aɪ", "t", "ə", "z"]})
    workbench.list_foreign_words()
    workbench.try_pronunciation("Fighters", ["Fayitas"])
    workbench.use_pronunciation("Fighters", "Fayitas")
    assert workbench.note_pronunciation("Fighters", "changed", "Fayitas matched the speaker's sounds")["ok"] is True
    entry = workbench.ledger.to_dict()["words"][0]
    assert entry["tried"] == [["Fayitas"]] and entry["used"]["spelling"] == "Fayitas" and entry["note"]["decision"] == "changed"
    assert any(row["where"] == "listed by list_foreign_words" for row in entry["shown"]) or entry["shown"] == []
    path = workbench.write_pronunciation_ledger(tmp_path)
    assert json.loads(path.read_text(encoding="utf-8"))["words"][0]["word"] == "Fighters"
    assert workbench.ledger_summary()["used"] == 1 and workbench.ledger_unexamined() == []


def test_a_reading_that_drops_the_speakers_final_consonant_falls_below_the_good_enough_line():
    class Ends(FakeLab):
        def source(self, word):
            return {"found": True, "phones": ["f", "aɪ", "t", "a", "s"], "occurrences": 2, "each_occurrence": ["f aɪ t a s", "f aɪ t t a s"]}

    fake = Ends({"MaFighter": ["f", "aɪ", "t", "a"], "Fighters": ["f", "aɪ", "t", "a", "s"]})
    dropped = fake.try_spellings("Fighters", ["MaFighter"])["results"][0]
    kept = fake.try_spellings("Fighters", ["Fighters"])["results"][0]
    assert dropped["closeness"] < lab.GOOD_ENOUGH and "ends without the final s" in dropped["differences"][0]
    assert kept["closeness"] == 1.0 and kept["differences"] == []


def test_noun_prefixed_english_words_are_found_in_the_text_but_not_particles_personal_names_or_words_with_a_zulu_word(tmp_path):
    import json
    from pathlib import Path

    workbench, _ = make_workbench(tmp_path, {})
    Path(workbench._episode()["dir"], "submission.json").write_text(json.dumps({"items": [
        {"item_id": "u1", "zulu_text": "MaFighter, ne-medical aid, eLeopard weScience uMalema iSkhokho amaBenefit."}]}), encoding="utf-8")
    workbench._pronunciation_lab._transcript = WORDS + [{"text": "Leopard"}, {"text": "science"}, {"text": "Malema"}, {"text": "Skhokho"}, {"text": "benefits"}]
    workbench.loanwords = lambda: [{"written": "amaBenefit", "english": "benefit", "zulu": "inzuzo"}]
    found = workbench.glued_class_prefix_words()
    assert [(w["written"], w["speaker_says"]) for w in found] == [("MaFighter", "Fighters"), ("iSkhokho", "Skhokho")]


def test_a_word_that_real_zulu_text_writes_as_ordinary_zulu_is_not_offered_to_the_lab():
    transcript = [{"text": "Mpumalanga", "heard_as": "Mbumalanga"}, {"text": "Tshela", "heard_as": "Tela"}, {"text": "rally"}]
    shaped = lambda w: True                                                                           # noqa: E731
    texts = ["Sinabantu eMpumalanga futhi i-Tshela Thupa ifikile"]
    both = {f["word"] for f in candidate_words(texts, transcript, looks_isizulu=shaped)}
    assert "Tshela" in both and "eMpumalanga" in both
    only_tshela = {f["word"] for f in candidate_words(texts, transcript, looks_isizulu=shaped, ordinary_zulu=lambda w: w == "eMpumalanga")}
    assert "Tshela" in only_tshela and "eMpumalanga" not in only_tshela


def test_a_created_loanword_nobody_writes_is_not_remembered_and_not_offered_again(tmp_path):
    import json
    from pathlib import Path

    from mathula_tv import attestation
    from mathula_tv.created_loanwords import path_for, remember, zulu_for

    attestation._cache.clear()
    workbench, _ = make_workbench(tmp_path, {})
    directory = attestation.resources_dir(tmp_path)
    (directory / "lexicon").mkdir(parents=True)
    (directory / "autshumato.zu.txt").write_text("Ibhasi sekwephuzile .\n", encoding="utf-8")
    (directory / "autshumato.en.txt").write_text("The bus is late .\n", encoding="utf-8")
    workbench._loans = {"bus": {"ibhasi"}, "provident": {"phurovideni"}}
    assert workbench.use_loanword("bus", "ibhasi").get("remembered", True) is True and zulu_for(path_for(tmp_path), "bus") == "ibhasi"
    answer = workbench.use_loanword("provident", "phurovideni")
    assert answer["remembered"] is False and "not written anywhere" in answer["note"] and zulu_for(path_for(tmp_path), "provident") is None
    remember(path_for(tmp_path), "pension", "impesheni", job_id="j")                                       # a form saved earlier that real text never writes
    Path(workbench._episode()["dir"], "submission.json").write_text(json.dumps({"items": [{"item_id": "u1", "zulu_text": "ne-provident fund, ama-pension"}]}), encoding="utf-8")
    workbench._pronunciation_lab._transcript = [{"text": "provident"}, {"text": "pension"}]

    class Judge:
        def foreign_words(self, texts):
            return [{"written": "ne-provident", "english": "provident", "kind": "word", "zulu": "umlwi"},
                    {"written": "ama-pension", "english": "pension", "kind": "word", "zulu": "impesheni"}]

    workbench.judge = Judge()
    assert {(w["english"], w["zulu"]) for w in workbench.loanwords()} == {("provident", ""), ("pension", "")}        # neither form is written in the (tiny) corpus
    attestation._cache.clear()


def test_a_measurement_says_how_many_syllables_to_cut_or_add_at_the_rate_that_text_measured_and_keeps_the_units_breath():
    from mathula_tv.dub_workbench import ADD_NOTE, length_gap, spoken_chars

    assert spoken_chars("Sawubona ~ baba [pause]") == len("Sawubona  baba ")
    text = "ba " * 25                                                    # 75 characters spoken, 25 syllables
    short = length_gap(text, {"measured_ms": 7300, "window_ms": 10000})   # 2.7 s short, a breath of 1.0 s: room for 1.7 s at 292 ms a syllable = 6 syllables
    assert short["syllables"] == 25 and short["add_about_syllables"] == 6 and short["add_note"] == ADD_NOTE and "cut_about_syllables" not in short
    cut = length_gap(text, {"measured_ms": 12000, "window_ms": 10000})   # 2 s past the window at 480 ms a syllable: about 4, to the nearest 2
    assert cut["cut_about_syllables"] == 4 and "add_about_syllables" not in cut
    inside = length_gap(text, {"measured_ms": 9700, "window_ms": 10000})  # 300 ms short: inside the breath
    assert inside["shortfall_ms"] == 300 and "leave_short" in inside and "add_about_syllables" not in inside and "cut_about_syllables" not in inside
    assert length_gap("", {"measured_ms": 1, "window_ms": 1}) == {} and length_gap(text, {}) == {}
    assert short["syllable_budget"]["budget_about"] == 35 and short["syllables_per_s"] == 3.4


def test_a_short_stock_line_inside_its_breath_is_told_to_stay_short_and_a_unit_at_its_budget_is_given_nothing_to_add():
    from mathula_tv.dub_workbench import AT_BUDGET_NOTE, LEAVE_SHORT_NOTE, length_gap

    # prod-74 u02: "Sanibonani." measured 825 of 1120 ms (26% short) and was told "add_about_chars: 5"; it became "Sanibonani ntambama."
    gap = length_gap("Sanibonani.", {"measured_ms": 825, "window_ms": 1120})
    assert gap["shortfall_ms"] == 295 and gap["leave_short"] == LEAVE_SHORT_NOTE
    assert "add_about_syllables" not in gap
    # a unit more than its breath short, with room in the budget, is still given a number to add
    assert "add_about_syllables" in length_gap("uku " * 20, {"measured_ms": 12000, "window_ms": 20000})      # 40 syllables, 6.5 s of room beyond the breath, a budget of 70
    # the breath is a tenth of the window, 0.3 to 1.5 s; half a second short is left, a second short is closed with words (a courteous closer when the English is all said)
    assert "leave_short" in length_gap("ba " * 20, {"measured_ms": 9500, "window_ms": 10000})
    closing = length_gap("ba " * 20, {"measured_ms": 9000, "window_ms": 10000})                     # 1.0 s short of 10 s: its breath, but the lips move over silence
    assert "leave_short" not in closing and closing["close_about_syllables"] == 2 and "Closing the window" in closing["close_note"]       # (1000 - 300) ms at 450 ms a syllable
    # a unit already holding its budget gets nothing to add however short it is
    full = length_gap("ba " * 50, {"measured_ms": 9000, "window_ms": 20000})                            # 50 syllables against a budget of 70: room for 20
    assert "add_about_syllables" in full
    dense = length_gap("ba " * 110, {"measured_ms": 9000, "window_ms": 20000})
    assert "add_about_syllables" not in dense and dense["leave_short"] == AT_BUDGET_NOTE and dense["syllable_budget"]["reading"].startswith("packed")
    # a cut is never affected by the breath
    assert length_gap("ba " * 20, {"measured_ms": 1500, "window_ms": 1000})["cut_about_syllables"] == 8      # 20 syllables, 500 ms past at 75 ms a syllable: 7, to the nearest 2

def test_the_agent_prompt_forbids_padding_to_fill_a_window_and_asks_for_comprehension_and_fluidity():
    from mathula_tv import dub_agent

    prompt = dub_agent._SYSTEM_PROMPT_TEMPLATE
    assert "Closing the window" in prompt and "DISCOURSE" in prompt and "close_about_syllables" in prompt and "leave_short" in prompt and "syllable_budget_about" in prompt and "Broadcast brevity" in prompt and "Syllable density" in prompt
    assert "Comprehension and fluidity" in prompt
    assert "ntambama" not in prompt        # a rule for the failure (padding), not for one word it showed up in
    assert "Length by grammar" in prompt and "measure_tts_batch" in prompt
    built = dub_agent.build_system_prompt(grammar=True)
    assert "ISIZULU GRAMMAR REFERENCE" in built and built.index("Length by grammar") < built.index("ISIZULU GRAMMAR REFERENCE")
    assert "ISIZULU GRAMMATICAL FOUNDATION" not in built        # the unchecked pass-2 block is replaced by the six checked modules


def test_a_name_and_an_initialism_the_speaker_says_are_offered_so_heidi_and_sg_reach_the_lab():
    # the Nonvalo interview: the names stage covered only what the web research accepted, so "Heidi" (an English first name that looks isiZulu)
    # and "SG" (letters said one by one) were never examined, and the voice read both by Zulu letter rules
    transcript = [{"text": "Heidi,"}, {"text": "SG"}, {"text": "Nonvalo"}, {"text": "rally"}]
    shaped = lambda w: w.casefold() in {"heidi", "nonvalo", "sawubona"}                       # noqa: E731
    named = [{"written": "Heidi", "english": "Heidi", "kind": "name"}, {"written": "Nonvalo", "english": "Nonvalo", "kind": "name"}]
    texts = ["Sawubona kusihlwa, Heidi.", "njenge-SG eqenjini", "uNonvalo uthi"]
    found = {f["word"]: f for f in candidate_words(texts, transcript, looks_isizulu=shaped, named=named)}
    assert found["Heidi"]["is_name"] and found["SG"]["is_name"] and "letters one by one" in found["SG"]["note"] and found["SG"]["occurrences_in_dub"] == 1
    assert candidate_words(texts, transcript, looks_isizulu=shaped, named=named, exclude={"heidi", "sg", "nonvalo"}) == []      # a reading already chosen
    assert "SG" not in {f["word"] for f in candidate_words(["Sawubona SGX"], transcript, looks_isizulu=shaped)}                  # only an initialism the transcript writes the same way


def test_every_listed_word_is_measured_against_the_speaker_and_the_weakest_come_first(tmp_path):
    workbench, _ = make_workbench(tmp_path, {})

    class Lab:
        def as_written(self, word):
            return {"Heidi": {"closeness": 0.31}, "SG": {"closeness": 0.5}, "Nonvalo": {"closeness": 0.9}, "Western": {"closeness": 0.42}}.get(word)

    workbench._pronunciation_lab = Lab()
    found = [{"word": "Nonvalo", "is_name": True}, {"word": "Western"}, {"word": "SG", "is_name": True}, {"word": "Heidi", "is_name": True}, {"word": "Zuma", "is_name": True}]
    ordered = workbench._measured_weakest_first(found)
    assert [e["word"] for e in ordered] == ["Heidi", "Western", "SG", "Nonvalo", "Zuma"]       # names and words alike; one that cannot be measured goes last, not missing
    assert ordered[0]["as_written"]["closeness"] == 0.31 and "as_written" not in ordered[-1]



def test_a_capitalised_isizulu_looking_name_the_transcript_spells_the_same_is_offered_even_when_the_model_left_it_out():
    # prod-50: the model call that reads names out of the Zulu text did not return "Heidi" that time, and she was never offered
    transcript = [{"text": "Heidi,"}, {"text": "Imali"}]
    shaped = lambda w: w.casefold() in {"heidi", "imali", "sawubona"}                       # noqa: E731
    texts = ["Sawubona kusihlwa, Heidi. Imali yethu."]
    ordinary = lambda w: w.casefold() == "imali"                                          # noqa: E731
    assert [f["word"] for f in candidate_words(texts, transcript, looks_isizulu=shaped, named=[], ordinary_zulu=ordinary)] == ["Heidi"]
    assert candidate_words(texts, transcript, looks_isizulu=shaped, named=[]) == []        # without the attestation check there is nothing to tell Heidi from Imali


# ---- the English-voice reference -----------------------------------------------------------------------------------

def test_a_word_is_weak_when_the_speaker_says_it_too_fast_or_the_sounds_are_not_the_word():
    from mathula_tv import reference_tts

    assert reference_tts.weakness([(601.40, 601.64)], None) is not None                                                                                # 0.24 s
    assert reference_tts.weakness([(1.0, 1.4), (5.0, 5.5)], None) is None                                                                                # 0.4 and 0.5 s
    assert "letters" in reference_tts.weakness([(1.0, 1.9)], "do not fit its letters")
    assert reference_tts.weakness([], None) is None


def test_the_phrase_around_the_longest_occurrence_is_what_the_english_voice_says():
    from mathula_tv import reference_tts

    transcript = [{"text": t, "start": float(i), "end": float(i) + (0.5 if t == "High" else 0.2)} for i, t in enumerate(["the", "Western", "Cape", "High", "Court,", "did", "it"])]
    assert reference_tts.phrase_around(transcript, "High") == (["Western", "Cape", "High", "Court,", "did"], 2)
    assert reference_tts.phrase_around(transcript, "Mabhida") is None


def test_the_target_words_sounds_are_cut_out_of_the_english_voices_phrase_without_its_neighbours(tmp_path):
    from mathula_tv import reference_tts

    transcript = [{"text": t, "start": float(i), "end": float(i) + 0.2} for i, t in enumerate(["Cape", "High", "SG"])]
    said = {}

    class Listener:
        def align(self, wav, words, start, end):
            said["words"] = list(words)
            spans = {"Cape": (0.0, 0.3), "High": (0.35, 0.6), "SG": (0.7, 0.95)}
            return [{"word": w, "start": spans[w][0], "end": spans[w][1], "confidence": -0.1} for w in words]

    class Gop:
        def decode_timed(self, wav):
            return [("k", 0.0, 0.1), ("eɪ", 0.1, 0.2), ("p", 0.2, 0.3), ("h", 0.36, 0.42), ("aɪ", 0.44, 0.58), ("e", 0.7, 0.75), ("s", 0.76, 0.8)]

    ref = reference_tts.tts_reference("High", transcript, work=tmp_path, gop=Gop(), listener=Listener(), synthesize=lambda ssml, path: path)
    assert said["words"] == ["Cape", "High", "SG"]                           # the phrase is aligned as written; an initialism is said by say-as, by its letters' names
    assert ref["phones"] == ["h", "aɪ"] and ref["voice"] == reference_tts.EN_VOICE        # Cape's p (0.2-0.3) and the SG sounds are not High's
    assert reference_tts.tts_reference("Mabhida", transcript, work=tmp_path, gop=Gop(), listener=Listener(), synthesize=lambda ssml, path: path) is None


def test_a_result_says_which_reference_it_shows():
    from mathula_tv.pronunciation_lab import _reference_fields

    assert _reference_fields({"reference_warning": "w", "reference_note": "n"}) == {"reference_warning": "w", "reference_note": "n"}
    assert _reference_fields({"phones": ["a"]}) == {}


def test_an_initialism_with_fewer_sounds_than_letters_and_a_one_sound_word_fall_back_to_the_english_voice():
    from mathula_tv import reference_tts

    assert "letter by letter" in reference_tts.weakness([(1.0, 1.6)], None, "AI", ["ɛ"])                  # prod-54 saved AI -> "E" against this
    assert reference_tts.weakness([(1.0, 1.6)], None, "SG", ["ɪ", "s", "tʃ", "iː", "ɪ"]) is None
    assert "one sound" in reference_tts.weakness([(1.0, 1.6)], None, "Heidi", ["d"])
    assert reference_tts.weakness([(1.0, 1.6)], None, "Hi", ["h"]) is None                                 # too short a word to say so


def test_a_reading_that_loses_sounds_or_is_no_closer_than_the_written_word_is_refused(tmp_path):
    workbench, _ = make_workbench(tmp_path, {})

    class Lab:
        def source(self, word):
            return {"phones": ["n", "uː", "z"]}

        def as_written(self, word):
            return {"closeness": 0.7}

    lab = Lab()
    with pytest.raises(ValueError, match="loses sounds"):
        workbench._refuse_unsound_choice(lab, "News", "Nyuz", {"voice_sounds": "n", "closeness": 0.76})              # prod-56: the voice says only "n"
    with pytest.raises(ValueError, match="no closer"):
        workbench._refuse_unsound_choice(lab, "News", "Nyooz", {"voice_sounds": "n uː z", "closeness": 0.683})
    workbench._refuse_unsound_choice(lab, "News", "Nyooz", {"voice_sounds": "n uː z", "closeness": 0.85})            # closer and whole: allowed
    workbench._refuse_unsound_choice(lab, "News", "news", {"voice_sounds": "n uː z", "closeness": 0.7})              # the word as written: nothing to compare


def test_an_initialism_is_said_by_the_names_of_its_letters_and_cut_out_between_its_neighbours(tmp_path):
    from mathula_tv import reference_tts

    transcript = [{"text": t, "start": float(i), "end": float(i) + 0.2} for i, t in enumerate(["pictures,", "AI", "pictures"])]
    sent = {}

    class Listener:
        def align(self, wav, words, start, end):
            spans = [(0.0, 0.5), (0.6, 0.7), (1.2, 1.7)]                                     # the aligner's span for the letters A, I is short and late
            return [{"word": w, "start": a, "end": b, "confidence": -0.1} for w, (a, b) in zip(words, spans)]

    class Gop:
        def decode_timed(self, wav):
            return [("p", 0.3, 0.4), ("eː", 0.62, 0.8), ("aɪ", 0.9, 1.1), ("p", 1.25, 1.3)]

    def synth(ssml, path):
        sent["ssml"] = ssml
        return path

    ref = reference_tts.tts_reference("AI", transcript, work=tmp_path, gop=Gop(), listener=Listener(), synthesize=synth)
    assert 'interpret-as="characters">AI</say-as>' in sent["ssml"]
    assert ref["phones"] == ["eː", "aɪ"]                                                      # both letter names, from the previous word's end to the next one's start


def test_two_recognisers_that_hear_different_sounds_make_a_reference_unreliable():
    from mathula_tv.phone_compare import agreement, coarse

    assert coarse(["▁", "p", "ʰ", "aː", "k"]) == coarse(["p", "a", "k"])                                 # modifiers, length and the word marker do not count
    assert agreement(["h", "aɪ", "d", "iː"], ["h", "a", "ɪ", "d", "i"]) > 0.8                           # the same word, spelled differently by the two recognisers
    assert agreement(["p", "aː", "k"], ["w", "e", "s", "u", "n"]) < 0.5                                 # different sounds altogether
    assert agreement([], ["a"]) is None


def test_the_target_is_cut_out_of_another_recognisers_reading_of_the_same_phrase():
    from mathula_tv.reference_tts import cut_target

    english = ["k", "eɪ", "p", "h", "aɪ", "k", "ɔ", "t"]                       # the English voice's phrase: Cape High Court; High is [3, 5)
    powsm = ["kʰ", "e", "ɪ", "p", "h", "a", "ɪ", "kʰ", "w", "ɔ", "ɹ", "t"]       # POWSM's reading of the speaker, with vowels spelled differently
    assert cut_target(powsm, english, (3, 5)) == ["h", "a", "ɪ"]
    assert cut_target([], english, (3, 5)) == [] and cut_target(powsm, english, (8, 9)) == []


def test_the_powsm_worker_is_asked_once_per_stretch_and_answers_are_kept_on_disk(tmp_path):
    import sys
    import textwrap

    from mathula_tv.powsm_listener import PowsmListener

    worker = tmp_path / "worker.py"
    worker.write_text(textwrap.dedent("""
        import json, sys
        print("some log line on stdout", flush=True)
        print("@@" + json.dumps({"ready": True}), flush=True)
        for line in sys.stdin:
            request = json.loads(line)
            if request["end"] > 100:
                print("@@" + json.dumps({"error": "too long"}), flush=True)
            else:
                print("@@" + json.dumps({"phones": ["h", "a", "ɪ"]}), flush=True)
    """), encoding="utf-8")
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"RIFF")
    cache = tmp_path / "cache.json"
    listener = PowsmListener(cache_path=cache, command=[sys.executable, "-u", str(worker)])
    assert listener.phones(wav, 1.0, 2.0) == ["h", "a", "ɪ"]
    assert listener.phones(wav, 1.0, 2.0) == ["h", "a", "ɪ"]                               # from the kept answer
    assert listener.phones(wav, 150.0, 151.0) is None                                      # the worker's error is None, not an exception
    listener.close()
    again = PowsmListener(cache_path=cache, command=[sys.executable, "-c", "raise SystemExit(1)"])
    assert again.phones(wav, 1.0, 2.0) == ["h", "a", "ɪ"]                                  # a new session needs no worker for a word it already read


def test_the_phrase_span_covers_the_words_the_english_voice_says():
    from mathula_tv import reference_tts

    transcript = [{"text": t, "start": float(i), "end": float(i) + 0.5} for i, t in enumerate(["a", "b", "High", "c", "d", "e"])]
    assert reference_tts.phrase_span(transcript, "High") == (0.0, 4.5)               # two words either side
    assert reference_tts.phrase_span(transcript, "Mabhida") is None


def test_a_cut_that_is_another_word_than_the_english_voices_is_not_taken():
    from mathula_tv import reference_tts
    from mathula_tv.phone_compare import agreement

    english = ["oː", "k", "eɪ"]
    assert agreement(["f", "a", "ɪ̃"], english) < reference_tts.CUT_LIKENESS_FLOOR                    # prod-57's probe: OK cut as "fine"
    assert agreement(["h", "a", "ɪ"], ["h", "aɪ"]) >= reference_tts.CUT_LIKENESS_FLOOR
    assert agreement(["w", "ɪ", "s", "ə", "n"], ["w", "ɛ", "s", "t", "ə", "n"]) >= reference_tts.CUT_LIKENESS_FLOOR


def test_the_listener_writing_a_word_that_sounds_the_same_is_understanding_the_word(monkeypatch):
    from mathula_tv import pronunciation_lab as lab

    fake = {"high": [["HH", "AY1"]], "hi": [["HH", "AY1"]], "ok": [["OW2", "K", "EY1"]], "okay": [["OW2", "K", "EY1"]], "hate": [["HH", "EY1", "T"]], "to": [["T", "UW1"]],
            "keep": [["K", "IY1", "P"]], "cape": [["K", "EY1", "P"]]}
    monkeypatch.setattr(lab, "_CMU", fake)
    assert lab.understood_as("Hi.", "High") and lab.understood_as("Okay.", "OK")                # prod-57's test: both were marked as not understood
    assert not lab.understood_as("Hate to.", "Heidi") and not lab.understood_as("Keep.", "Cape") and not lab.understood_as("", "High")
    assert lab.understood_as("Fighter", "Fighters")                                            # the letter rules still apply
    monkeypatch.setattr(lab, "_CMU", {})                                                       # no dictionary installed: letters only, as before
    assert not lab.understood_as("Hi.", "High") and lab.understood_as("High.", "high")


def test_a_word_said_letter_by_letter_is_accepted_when_the_phone_recogniser_decodes_its_letters_even_if_the_speech_to_text_misses(tmp_path):
    from mathula_tv.pronunciation_lab import _accepted

    class Letters(FakeLab):
        sounds = {"eyi-aayi": ["eɪ", "aɪ"], "Eyai": ["e", "j", "a"], "Eeiai": ["eː", "j", "aɪ"]}

        def source(self, word):
            return {"found": True, "phones": ["e", "ɪ", "a", "ɪ"], "occurrences": 1, "spoken_form": "AI", "each_occurrence": []}

        def voice_reading(self, spelling):
            return list(self.sounds.get(spelling, ["a"]))

        def _audio_for(self, spelling):
            return "no-audio.wav"

        def english_hears(self, spelling):                      # the strict listener: it writes A. for everything except what it is sure of
            return "A I." if spelling == "Eeiai" else "A."

    lab_ = Letters({})
    assert lab_._letters_heard("AI", ["eɪ", "aɪ"]) is True and lab_._letters_heard("AI", ["e", "j", "a"]) is False
    assert lab_._letters_heard("AI", ["aɪ"]) is False and lab_._letters_heard("AI", ["eː"]) is False        # the plain word decodes as one sound: a letter is missing
    assert lab_._letters_heard("AI", ["eː", "aɪ"]) is True                                                  # a near sound for eɪ still carries the A
    assert lab_._letters_heard("AI", ["aɪ", "aɪ"]) is False                                                 # an A decoded as "eye" is not an A: a conservative second opinion, the speech-to-text still votes
    assert lab_._letters_heard("ne-ANC", ["eɪ", "ɛ", "n", "s", "iː"]) is True and lab_._letters_heard("Heidi", ["h", "aɪ", "d", "i"]) is None
    assert lab_.reading_understood("AI", "eyi-aayi") is True                                   # the speech-to-text wrote "A.", the decoder heard both letters
    assert lab_.reading_understood("AI", "Eyai") is False                                      # neither heard it
    assert lab_.reading_understood("AI", "Eeiai") is True                                      # the speech-to-text wrote it
    assert _accepted({"letters_heard": True}) and _accepted({"english_listener_understands": True}) and not _accepted({"letters_heard": False})


def test_a_listener_who_writes_i_for_ai_has_missed_the_a(monkeypatch):
    from mathula_tv import pronunciation_lab as lab

    fake = {"ai": [["AY1"]], "i": [["AY1"]], "eye": [["AY1"]], "a": [["AH0"], ["EY1"]], "a.": [["EY1"]], "ok": [["OW2", "K", "EY1"]], "okay": [["OW2", "K", "EY1"]]}
    monkeypatch.setattr(lab, "_CMU", fake)
    assert not lab.understood_as("I.", "AI") and not lab.understood_as("A.", "AI")             # "ai" the word sounds like "eye", but the speaker said A then I
    assert lab.understood_as("A I", "AI") and lab.understood_as("A.I.", "AI")                  # the letters, however the listener spaces them
    assert lab.understood_as("I.", "eye") and lab.understood_as("Okay.", "OK")                 # a plain word, and an initialism said as the word "okay", still count


def test_the_dictionary_reading_is_the_reference_chosen_by_rule_and_the_audio_does_not_decide():
    class Interpreter:
        def readings(self, word):
            return ([{"how": "word", "accent": "rhotic", "phones": ["k", "ɔː", "ɹ", "t"], "stress": [None, 1, None, None]},
                     {"how": "word", "accent": "non_rhotic", "phones": ["k", "ɔː", "t"], "stress": [None, 1, None]}] if word.lower() == "court" else [])

    decode = {"phones": ["k", "o", "t", "m", "ɪ"]}                                 # the decode of "Court" cut from running speech picked up the next word's sounds
    found = PronunciationLab._dictionary_by_rule(Interpreter(), "Court", decode)
    assert found["fields"]["phones"] == ["k", "ɔː", "t"] and found["fields"]["speaker_decode"] == decode["phones"]       # South African English: no r; the decode is only shown
    assert found["fields"]["reference_source"] == "dictionary" and found["dictionary_fit"] == {"reads_as": "word", "accent": "non_rhotic", "accepted": True, "chosen_by": "rule"}
    assert "not by listening" in found["fields"]["reference_note"]
    assert PronunciationLab._dictionary_by_rule(Interpreter(), "Nkandla", decode) is None          # a Zulu name has no dictionary reading: read as written


def test_a_vowel_the_zulu_spelling_added_after_a_consonant_costs_little_when_the_voice_is_compared_with_a_dictionary_reading():
    voice = ["k", "oː", "t", "i"]                    # kooti: the final i opens the syllable on purpose
    reading = ["k", "ɔː", "t"]
    plain = align(voice, reading)["closeness"]
    lenient = align(voice, reading, epenthetic_source=True)["closeness"]
    assert lenient > plain and lenient > 0.85
    cluster = align(["w", "e", "s", "i", "t", "a", "n", "i"], ["w", "ɛ", "s", "t", "ə", "n"], epenthetic_source=True)["closeness"]
    assert cluster > align(["w", "e", "s", "i", "t", "a", "n", "i"], ["w", "ɛ", "s", "t", "ə", "n"])["closeness"]
    # a vowel straight after a vowel, or one that is not an opening vowel, is a real difference
    assert align(["k", "o", "a", "t"], ["k", "ɔː", "t"], epenthetic_source=True)["closeness"] == align(["k", "o", "a", "t"], ["k", "ɔː", "t"])["closeness"]
    assert align(["k", "a", "o", "t"], ["k", "a", "t"], epenthetic_source=True)["closeness"] == align(["k", "a", "o", "t"], ["k", "a", "t"])["closeness"]
