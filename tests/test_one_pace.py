"""One pace per speaker (one_pace) and the words said the English way (spoken_english), user 2026-12-24, job cdcb5e0f."""
import numpy as np

from mathula_tv import omnivoice_duration as od
from mathula_tv import one_pace, spoken_english
from mathula_tv.omnivoice_tts import OmniVoiceTTSBackend, pick_take


def words(*times):
    return [{"text": text, "start": start, "end": end} for text, start, end in times]


def test_the_goal_is_the_clip_held_between_sluggish_and_newsreader():
    assert one_pace.goal(16.4) == one_pace.GOAL_MAX
    assert one_pace.goal(12.65, 1.2) == one_pace.GOAL_MIN          # 10.5 would be heard as sluggish
    assert one_pace.goal(14.0) == 14.0
    assert one_pace.goal(None) is None


def test_a_pause_is_not_counted_as_slow_speech():
    text = "Ngiqeda ukunikeza isibonelo sokuthi"
    close = words(("Ngiqeda", 0.0, 0.6), ("ukunikeza", 0.6, 1.4), ("isibonelo", 1.4, 2.2), ("sokuthi", 2.2, 2.6))
    paused = words(("Ngiqeda", 0.0, 0.6), ("ukunikeza", 1.6, 2.4), ("isibonelo", 2.4, 3.2), ("sokuthi", 3.2, 3.6))
    goal = od.weight(text) / 2.6
    assert one_pace.ratio(close, text, goal) == one_pace.ratio(paused, text, goal) == 1.0
    assert one_pace.ratio(close, "Yebo cha.", goal) is None          # too short to say


def test_a_pin_brings_a_draw_to_the_goal_and_is_bounded():
    assert one_pace.pinned_seconds(5.0 + od.EDGE_PAD_S, 1.2) == round(6.0 + od.EDGE_PAD_S, 3)          # 20% too fast: 20% longer
    assert one_pace.pinned_seconds(5.0 + od.EDGE_PAD_S, 3.0) == round(5.0 * one_pace.PIN_MAX + od.EDGE_PAD_S, 3)


def test_a_word_or_phrase_far_off_the_pace_is_taken_from_a_draw_that_says_it_well():
    goal = 14.0
    fast = words(("Bakugxekile", 0.0, 0.8), ("kakhulu", 0.8, 1.0), ("ezinye", 1.0, 1.43), ("izindlela", 1.43, 2.1))
    better = words(("Bakugxekile", 0.0, 0.8), ("kakhulu", 0.8, 1.3), ("ezinye", 1.3, 1.73), ("izindlela", 1.73, 2.4))
    assert one_pace.off_runs(fast, goal) == [(1, 1)]
    phrase = words(("Uma", 0.0, 0.2), ("ngoba", 0.2, 0.47), ("lokho", 0.47, 0.73), ("kusho", 0.73, 0.99), ("umthetho", 0.99, 1.6))
    assert one_pace.off_runs(phrase, goal) == [(1, 3)]          # each word a little fast, together a rushed phrase
    calls = []

    def mix(part, rate, times, first, last, snippet, theirs, s_first, s_last):
        calls.append((first, last, s_first, s_last))
        moved = [dict(t) for t in times]
        moved[first:last + 1] = theirs[s_first:s_last + 1]
        return snippet, moved

    part, times, changed = one_pace.fix_words(np.zeros(10), 100, fast, [(np.ones(10), better, 0)], goal, mix)
    assert calls == [(1, 1, 1, 1)] and changed[0]["words"] == "kakhulu" and changed[0]["now_s"] == 0.5 and part.sum() == 10
    assert one_pace.fix_words(np.zeros(10), 100, fast, [(np.ones(10), fast, 0)], goal, mix)[2] == []          # no draw says it better: it stays
    asked = []

    def redraw(first, last, factor, attempt):          # a new draw with one word of the sentence before in front of it
        asked.append((first, last, round(factor, 2), attempt))
        return np.ones(10), [{"text": "Phela", "start": 0.0, "end": 0.0}, *better], 1

    calls.clear()
    assert one_pace.fix_words(np.zeros(10), 100, fast, [], goal, mix, redraw=redraw)[2][0]["now_s"] == 0.5
    assert asked == [(1, 1, 2.5, 0)] and calls == [(1, 1, 2, 2)]


def test_the_draw_at_the_speakers_pace_is_picked():
    scores = [{"score": 0.1, "pace": 1.3}, {"score": 0.9, "pace": 1.02}, {"score": 0.2, "pace": 0.7}]
    assert pick_take(scores) == 1
    named = [{"score": 0.1, "pace": 1.3, "name_s": 0.9, "clarity": 0.9}, {"score": 0.9, "pace": 1.0, "name_s": 0.6, "clarity": 0.7}]
    assert pick_take(named) == 1


def test_english_words_are_listed_from_the_transcript_and_taken_without_their_prefix():
    found = spoken_english.classify("the Radisson hotel and xenophobia in Johannesburg with the MMC", lambda parts: {"words": ["Radisson", "xenophobia", "Hilton", "MMC"]})
    assert found == ["Radisson", "xenophobia"]          # not in the transcript, and a spelled acronym: left out
    assert spoken_english.in_text("lokhu kubizwa nge-xenophobia... i-Radisson futhi", {"xenophobia": "en", "radisson": "en"}) == ["xenophobia", "Radisson"]


def test_a_listed_word_is_drawn_in_english_even_when_the_speaker_says_it():
    backend = OmniVoiceTTSBackend(object())
    backend.tagged_words = {"radisson": "en"}
    said = {"names": ["radisson", "hotel"], "snippets": [("Radisson Hotel", b"x", 1.0)], "reps": 1, "seconds": 1.0}
    primer = backend._with_tagged(said, "kuthiwani nge-Radisson Hotel?")
    assert all(snippet[1] is None for snippet in primer["snippets"])
    assert backend.name_language_of({"snippets": [("Radisson", None, 0.0)], "names": ["radisson"]}) == "en"
    assert backend.name_language_of({"snippets": [("Hotel", None, 0.0)], "names": ["hotel"]}) == "en"          # cut together with it
    assert backend._with_tagged(None, "Sawubona nonke") is None


def test_an_interjection_is_dubbed_when_no_unit_of_its_speaker_covers_it():
    from mathula_tv import cut_ins

    said = [{"speaker": "A", "start": 0.0, "end": 1.0, "text": "hello"}, {"speaker": "B", "start": 1.1, "end": 2.0, "text": "we"}, {"speaker": "B", "start": 30.0, "end": 31.0, "text": "pay"}, {"speaker": "A", "start": 31.2, "end": 32.0, "text": "million"}]
    assert cut_ins.spots(said) == [(0.0, 8.1), (24.0, 38.2)]
    items = [{"speaker_id": "SPEAKER_00", "start_ms": 0, "end_ms": 15000}, {"speaker_id": "SPEAKER_01", "start_ms": 15000, "end_ms": 100000}]
    found = [{"speaker_id": "SPEAKER_00", "start_s": 94.9, "end_s": 96.1, "english": "8.1 million?", "zulu": "Yi-R8.1 million?"},
             {"speaker_id": "SPEAKER_00", "start_s": 40.0, "end_s": 40.4, "english": "yes, okay", "zulu": "Yebo."},
             {"speaker_id": "SPEAKER_00", "start_s": 3.0, "end_s": 4.0, "english": "have you spoken", "zulu": "Usukhulumile?"}]
    assert [x["english"] for x in cut_ins.lost(found, items)] == ["8.1 million?"]
    track = np.full((100, 2), 0.5, dtype=np.float32)
    out = cut_ins.over(track, 100, [(0.3, np.full(20, 0.1, dtype=np.float32))])
    assert out.shape == (100, 2) and abs(out[40, 0] - (0.5 * 10 ** (cut_ins.DUCK_DB / 20) + 0.1)) < 1e-5 and out[0, 0] == 0.5 and out[90, 0] == 0.5
