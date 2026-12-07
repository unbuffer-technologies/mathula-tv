from mathula_tv.transcript_merge import reconcile
from mathula_tv.diarization import select_authoritative


def test_overlap_unknown_and_pause_boundaries():
    words = [{"text":"hello","start":0,"end":.5,"confidence":.9},{"text":"both","start":1,"end":1.2,"confidence":.8},{"text":"lost","start":3,"end":3.2,"confidence":.7}]
    turns = [{"speaker":"A","start":0,"end":1.2},{"speaker":"B","start":.9,"end":1.4}]
    result = reconcile(words, turns, tolerance=.1)
    assert result["words"][1]["overlap"] is True
    assert result["words"][2]["speaker"] == "UNKNOWN"
    assert len(result["segments"]) == 3


def test_pyannote_fallback_is_truthful():
    turns, source, warnings = select_authoritative(None, {"turns":[{"speaker":"AZURE_1","start":0,"end":1}]}, "GPU disconnected")
    assert source == "azure" and "GPU disconnected" in warnings[0]



def _said(text_times):
    return [{"text": t, "start": s, "end": e, "confidence": .6, "word_id": f"word_{i:06d}", "source_phrase_id": f"phrase_{i // 5:05d}"} for i, (t, s, e) in enumerate(text_times)]


NAMES = [("namely", 1.0, 1.3), ("Dr.", 1.3, 1.5), ("Ivan", 1.5, 1.8), ("Khoza", 1.8, 2.2), ("and", 2.2, 2.4), ("Kaiza", 2.4, 2.8), ("Motaung.", 2.8, 3.3)]
LOOP = [(w, 3.4 + .2 * i, 3.6 + .2 * i) for i, w in enumerate(["Ralphs,", "Ralphs,", "and", "Ralphs.", "Ralphs,", "Ralphs,", "and", "Ralphs.", "Ralphs,"])]


def test_a_word_the_recogniser_repeats_over_nothing_is_not_speech_and_is_dropped_by_shape_alone():
    from mathula_tv.transcript_merge import drop_recogniser_loops, recogniser_loops

    words = _said(NAMES + LOOP + [("Later", 30.0, 30.4)])
    kept, loops = drop_recogniser_loops(words)
    assert [w["text"] for w in kept] == [w[0] for w in NAMES] + ["Later"]
    assert len(loops) == 1 and loops[0]["words"] == len(LOOP) and loops[0]["text"].startswith("Ralphs, Ralphs, and Ralphs.") and (loops[0]["start"], loops[0]["end"]) == (3.4, 5.2)
    five = _said([("no,", 0, .2), ("no,", .2, .4), ("no,", .4, .6), ("no,", .6, .8), ("no.", .8, 1.0), ("Sir", 1.1, 1.3)])
    assert recogniser_loops(five) == [] and drop_recogniser_loops(five)[1] == []          # five is a person insisting; six is a loop
    assert recogniser_loops(_said([("and", 0, 1), ("and", 1, 2), ("and", 2, 3), ("and", 3, 4), ("and", 4, 5), ("and", 5, 6), ("and", 6, 7)])) == []          # "and" alone is never the loop
    mixed = _said([("Ralphs", 0, 1)] * 3 + [("Hello", 1, 2)] + [("Ralphs", 2, 3)] * 3)
    assert recogniser_loops(mixed) == []          # a different word between breaks it


def test_reconcile_keeps_the_loop_out_of_the_transcript_and_says_so():
    words = [{"text": w, "start": s, "end": e, "confidence": .6} for w, s, e in NAMES + LOOP + [("Later", 30.0, 30.4)]]
    result = reconcile(words, [{"speaker": "A", "start": 0, "end": 40}])
    assert "Ralphs" not in result["segments"][0]["source_text"] and not any("Ralphs" in w["text"] for w in result["words"])
    assert result["recogniser_loops_dropped"][0]["words"] == len(LOOP) and any("recogniser loop" in w for w in result["warnings"])
    clean = reconcile(words[:len(NAMES)], [{"speaker": "A", "start": 0, "end": 40}])
    assert "recogniser_loops_dropped" not in clean


def test_a_transcript_already_built_is_repaired_segment_by_segment(tmp_path):
    import json

    from mathula_tv.transcript_merge import drop_loops_from_transcript, drop_loops_in_job

    words = _said(NAMES + LOOP + [("Later", 30.0, 30.4)])
    first = words[:len(NAMES) + 4]          # the loop begins inside the real segment (as in job 1abf3388) and goes on into a segment of its own
    rest = words[len(NAMES) + 4:len(NAMES) + len(LOOP)]
    last = words[-1:]
    def seg(i, run):
        return {"segment_id": f"seg-{i:05d}", "speaker": "SPEAKER_00", "start": run[0]["start"], "end": run[-1]["end"], "source_text": " ".join(w["text"] for w in run),
                "source_word_ids": [w["word_id"] for w in run], "source_phrase_ids": list(dict.fromkeys(w["source_phrase_id"] for w in run)), "recognition_confidence": .6}
    transcript = {"words": words, "segments": [seg(1, first), seg(2, rest), seg(3, last)], "warnings": [], "complete_text": " ".join(w["text"] for w in words)}
    job = tmp_path / "job"
    (job / "analysis").mkdir(parents=True)
    for name in ("transcript_en_raw.json", "transcript_en.json"):
        (job / "analysis" / name).write_text(json.dumps(transcript), encoding="utf-8")
    report = drop_loops_in_job(job)
    assert set(report) == {"transcript_en_raw.json", "transcript_en.json"} and report["transcript_en_raw.json"][0]["words"] == len(LOOP)
    fixed = json.loads((job / "analysis" / "transcript_en_raw.json").read_text(encoding="utf-8"))
    assert [s["segment_id"] for s in fixed["segments"]] == ["seg-00001", "seg-00003"]          # the segment that was all loop is gone
    head = fixed["segments"][0]
    assert head["source_text"] == "namely Dr. Ivan Khoza and Kaiza Motaung." and head["end"] == 3.3 and head["source_word_ids"] == [w["word_id"] for w in NAMES_WITH_IDS(words)]
    assert "Ralphs" not in fixed["complete_text"] and fixed["complete_text"].endswith("Later") and any("recogniser loop" in w for w in fixed["warnings"])
    assert (job / "analysis" / "transcript_en_raw.before_loop_drop.json").is_file()
    assert drop_loops_in_job(job) == {}          # nothing left to drop the second time, and the backup is not overwritten
    assert json.loads((job / "analysis" / "transcript_en_raw.before_loop_drop.json").read_text(encoding="utf-8"))["words"][len(NAMES)]["text"] == "Ralphs,"


def NAMES_WITH_IDS(words):
    return words[:len(NAMES)]


def _phrase_words(phrase_id, speaker_turn_start, texts, start, step=0.4):
    return [{"text": t, "start": start + i * step, "end": start + (i + 1) * step, "source_phrase_id": phrase_id} for i, t in enumerate(texts)]


def _flicker_case(middle_text="your viewers", before_text="good evening, and let me also greet", after_text="at home."):
    first = _phrase_words("p7", 0, before_text.split(), 33.6)
    second = _phrase_words("p8", 0, middle_text.split(), first[-1]["end"])
    third = _phrase_words("p9", 0, after_text.split(), second[-1]["end"])
    words = first + second + third
    turns = [
        {"speaker": "AZURE_2", "start": first[0]["start"], "end": first[-1]["end"]},
        {"speaker": "AZURE_1", "start": second[0]["start"], "end": second[-1]["end"]},
        {"speaker": "AZURE_2", "start": third[0]["start"], "end": third[-1]["end"] + 1.0},
    ]
    return words, turns


def _speakers(result, texts):
    return {w["text"]: w["speaker"] for w in result["words"] if w["text"] in texts}


def test_a_short_phrase_inside_one_unbroken_sentence_goes_back_to_the_speaker_around_it():
    words, turns = _flicker_case()
    result = reconcile(words, turns)
    speakers = _speakers(result, {"greet", "your", "viewers", "at", "home."})
    assert len(set(speakers.values())) == 1
    assert len(result["segments"]) == 1


def test_a_real_interjection_after_a_finished_sentence_keeps_its_speaker():
    words, turns = _flicker_case(before_text="good evening and welcome.", middle_text="Thank you.", after_text="Now to the news.")
    result = reconcile(words, turns)
    speakers = _speakers(result, {"welcome.", "Thank", "you.", "Now"})
    assert speakers["Thank"] != speakers["welcome."]


def _spoken(items):
    """(text, start, end, speaker) -> word dicts as the reconcile step has them."""
    return [{"text": t, "start": a, "end": z, "speaker": s, "overlap": False, "word_id": f"w{i}"} for i, (t, a, z, s) in enumerate(items)]


def test_the_end_of_a_question_goes_back_to_the_speaker_who_began_it_when_the_diarizer_gave_it_to_the_one_who_cut_in():
    from mathula_tv.transcript_merge import repair_contextual_speaker_turns

    words = _spoken([
        ("the", 169.7, 169.9, "H"), ("EFF", 170.0, 170.3, "H"), ("in", 170.4, 170.6, "H"), ("Tswane,", 171.8, 172.1, "H"), ("that", 172.2, 172.3, "H"),
        ("is?", 172.34, 172.44, "G"), ("Well,", 172.46, 172.6, "G"), ("the", 172.7, 172.8, "G"), ("EFF", 172.9, 173.2, "G"), ("will", 174.0, 174.2, "G"), ("answer", 174.6, 174.8, "G"),
        ("to", 190.46, 190.6, "G"), ("you", 190.66, 190.74, "H"), ("is...", 190.76, 190.9, "H"), ("Do", 190.78, 190.9, "H"), ("you", 190.9, 191.0, "H"), ("think", 191.0, 191.1, "H"),
        ("strong", 192.0, 192.4, "H"), ("in", 192.6, 192.8, "H"), ("Swane?", 192.96, 193.3, "G"), ("The", 194.2, 194.4, "G"), ("coalition", 194.7, 195.1, "G"),
    ])
    repairs = repair_contextual_speaker_turns(words)
    who = [w["speaker"] for w in words]
    assert who[5] == "H" and who[6] == "G"                                # "is?": the question's last word is the host's; "Well," the answer is still the guest's
    assert who[12] == "G" and who[13] == "G" and who[14] == "H"           # "you is...": the guest's sentence ends there; the host's question begins at "Do"
    assert who[19] == "H" and who[20] == "G"                              # "Swane?" is the host's; "The" the guest's
    assert {r["reason"] for r in repairs} == {"sentence_finished_by_the_speaker_who_began_it"}


def test_a_short_answer_after_a_sentence_that_ended_is_not_moved():
    from mathula_tv.transcript_merge import repair_contextual_speaker_turns

    words = _spoken([("Do", 1.0, 1.1, "H"), ("you", 1.1, 1.2, "H"), ("agree?", 1.2, 1.6, "H"), ("Yes.", 1.7, 2.0, "G"), ("We", 2.1, 2.2, "G"), ("do", 2.2, 2.3, "G")])
    assert repair_contextual_speaker_turns(words) == [] and words[3]["speaker"] == "G"


def test_a_caption_turn_mark_moves_the_first_word_of_an_answer_to_the_speaker_who_gives_it():
    from mathula_tv.transcript_merge import repair_contextual_speaker_turns

    words = _spoken([("now", 126.0, 126.2, "H"), ("anymore?", 127.5, 128.5, "H"), ("it's", 128.68, 129.9, "H"), ("going", 130.04, 130.3, "G"), ("to", 130.3, 130.4, "G"), ("be", 130.4, 130.5, "G"),
                     ("very", 130.5, 130.7, "G"), ("difficult", 130.7, 131.1, "G")])
    marks = [{"time": 130.0, "text": "it s going to be very difficult"}]
    repairs = repair_contextual_speaker_turns(words, marks)
    assert [w["speaker"] for w in words] == ["H", "H", "G", "G", "G", "G", "G", "G"]
    assert repairs[0]["reason"] == "youtube_caption_marks_the_turn_here" and words[2]["speaker_assignment_method"] == "contextual_caption_turn_mark_repair"


def test_a_caption_turn_mark_moves_a_word_that_opens_the_next_turn_back_from_the_speaker_before():
    from mathula_tv.transcript_merge import repair_contextual_speaker_turns

    words = _spoken([("seats", 306.0, 306.4, "G"), ("they", 306.5, 306.7, "G"), ("got.", 307.0, 307.4, "G"), ("yes", 309.9, 310.1, "G"), ("Samkele", 310.28, 310.9, "H"), ("I'll", 311.0, 311.2, "H"),
                     ("try", 311.2, 311.5, "H"), ("and", 311.5, 311.6, "H")])
    repair_contextual_speaker_turns(words, [{"time": 310.16, "text": "yes s i ll try and stay"}])
    assert [w["speaker"] for w in words] == ["G", "G", "G", "H", "H", "H", "H", "H"]


def test_a_caption_turn_mark_changes_nothing_where_the_diarizer_already_has_the_turn_or_finds_no_change():
    from mathula_tv.transcript_merge import repair_contextual_speaker_turns

    already = _spoken([("end.", 98.0, 98.4, "H"), ("just", 99.3, 99.5, "G"), ("speak", 99.5, 99.8, "G"), ("to", 99.8, 99.9, "G"), ("me", 99.9, 100.0, "G")])
    assert repair_contextual_speaker_turns(already, [{"time": 100.48, "text": "skella just speak to me"}]) == [] and [w["speaker"] for w in already] == ["H", "G", "G", "G", "G"]
    none = _spoken([("so", 50.0, 50.2, "G"), ("it's", 50.5, 50.7, "G"), ("going", 50.8, 51.0, "G"), ("to", 51.0, 51.1, "G"), ("be", 51.1, 51.2, "G")])
    notes: list[str] = []
    assert repair_contextual_speaker_turns(none, [{"time": 51.0, "text": "it s going to be"}], notes) == [] and len(notes) == 1 and "where the diarizer finds none" in notes[0]


def test_the_caption_marks_are_read_with_the_words_that_follow_them(tmp_path):
    import json

    from mathula_tv import youtube_captions

    folder = tmp_path / "input" / "youtube_captions"
    folder.mkdir(parents=True)
    events = [{"tStartMs": 98240, "dDurationMs": 2000, "segs": [{"utf8": "over the next few days."}]},
              {"tStartMs": 100479, "dDurationMs": 2000, "segs": [{"utf8": ">> Skella, just speak to me about what"}]},
              {"tStartMs": 130000, "dDurationMs": 2000, "segs": [{"utf8": "Anymore?"}, {"utf8": " >> It's going", "tOffsetMs": 500}]}]
    (folder / "x.en-orig.json3").write_text(json.dumps({"events": events}), encoding="utf-8")
    assert youtube_captions.turn_marks(tmp_path) == [{"time": 100.479, "text": "skella just speak to me about"}, {"time": 130.5, "text": "it s going"}]
    assert youtube_captions.turn_marks(tmp_path / "nowhere") == []
