from mathula_tv import original_audio as oa


def _words(text: str, step: float = 0.4) -> list[dict]:
    return [{"text": w, "start": i * step, "end": i * step + 0.3} for i, w in enumerate(text.split())]


def test_the_left_out_english_is_found_by_its_words_not_by_a_number() -> None:
    words = _words("We continue with the program here. Thank you. You wanted to respond on the GNU. Oh, on the GNU. Well, I noted the statement")
    (start, end), = oa.stretches(words, "We continue with the program here. Thank you. You wanted to respond on the GNU.")
    assert start == 0.0 and abs(end - (14 * 0.4 + 0.3)) < 1e-6          # the 15 words of the reporters, and not the president's "on the GNU"


def test_the_original_is_played_only_where_no_unit_speaks() -> None:
    assert oa.outside([(0.0, 4.5)], [(4.5, 40.0)]) == [(0.0, 4.5)]
    assert oa.outside([(0.0, 6.0)], [(4.5, 40.0)]) == [(0.0, 4.5)]          # a stretch that runs into the unit stops where the unit starts
    assert oa.outside([(10.0, 12.0)], [(4.5, 40.0)]) == []                  # inside a unit the dub speaks
    assert oa.outside([(0.0, 0.2)], []) == []                                # too short to be worth a change of sound


def test_no_leaves_out_means_no_original_audio() -> None:
    assert oa.left_to_others(_words("one two three"), [{"zulu_text": "x"}], [{"start_s": 0.0, "end_s": 1.0}]) == []
