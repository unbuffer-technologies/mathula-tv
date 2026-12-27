from mathula_tv import pace_decision as pd


def test_a_long_turn_is_heard_on_the_sentences_around_its_fastest_stretch():
    words = [{"start": i * 0.5, "end": i * 0.5 + 0.4, "text": "word." if i % 10 == 9 else "word"} for i in range(200)]          # a 100 s turn, a sentence every 5 s
    segment = {"segment_id": "s1", "speaker_id": "SPEAKER_01", "start_ms": 0, "end_ms": 100000, "restored_text": "..."}
    part = pd.part_of(segment, words, 50.0)
    seconds = (part["end_ms"] - part["start_ms"]) / 1000.0
    assert 15.0 < seconds <= pd.MAX_WINDOW_S and part["start_ms"] <= 50000 <= part["end_ms"]
    assert part["restored_text"].endswith("word.") and part["start_ms"] % 5000 == 0
    assert pd.part_of(segment, [], 50.0) is None
