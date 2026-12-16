from mathula_tv import azure_stt


def _phrase(text, speaker, start_ms, duration_ms):
    return {"text": text, "speaker": speaker, "offsetMilliseconds": start_ms, "durationMilliseconds": duration_ms,
            "words": [{"text": w, "offsetMilliseconds": start_ms, "durationMilliseconds": 100} for w in text.split()]}


def _raw(phrases):
    return {"durationMilliseconds": 600000, "combinedPhrases": [{"text": " ".join(p["text"] for p in phrases)}], "phrases": phrases}


def test_a_word_in_the_other_speakers_voice_in_the_middle_of_a_sentence_goes_back_to_the_speaker():
    # job 3eccd6b4 at 6:23 and 6:31: "You" and "And so" were the guest's own words, labelled as the host
    phrases = [_phrase("Six of those now have GPU formations in 2024.", 2, 335500, 40000),
               _phrase("You", 3, 383300, 600),
               _phrase("have now put them in government in four or five of the largest municipalities.", 2, 383900, 6000),
               _phrase("And so", 1, 390500, 800),
               _phrase("our analysis suggests that the longer MK are out of government, the more other parties benefit.", 2, 391300, 20000)]
    assert azure_stt.fragment_speakers(phrases) == {1: 2, 3: 2}
    normalized = azure_stt.normalize(_raw(phrases))
    assert [p["azure_speaker"] for p in normalized["phrases"]] == [2, 2, 2, 2, 2]
    assert {w["azure_speaker"] for w in normalized["words"]} == {2}


def test_a_real_interjection_stays_with_its_speaker():
    phrases = [_phrase("We said that the budget would pass", 2, 1000, 5000),
               _phrase("Yes", 1, 6100, 500),
               _phrase("and it did.", 2, 6700, 1000),
               _phrase("Sorry, what was that", 1, 8000, 1000),                 # ends the sentence / a question: not a fragment
               _phrase("the second budget", 2, 9200, 1000)]
    assert azure_stt.fragment_speakers(phrases) == {}


def test_a_long_run_or_a_closed_sentence_is_not_a_fragment():
    phrases = [_phrase("It was a long day.", 2, 0, 3000),
               _phrase("Thank you very much indeed", 1, 3100, 3000),            # too long and too many words
               _phrase("and welcome.", 2, 6200, 1000),
               _phrase("Okay.", 1, 7300, 500),                                  # closed sentence
               _phrase("so we begin", 2, 7900, 1000)]
    assert azure_stt.fragment_speakers(phrases) == {}
