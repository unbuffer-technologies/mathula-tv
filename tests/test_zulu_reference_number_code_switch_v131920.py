from __future__ import annotations

from mathula_tv.pronunciation import (
    PronunciationDictionary,
    ZU_ENGLISH_REFERENCE_NUMBER_CODE_SWITCH_VERSION,
    with_default_organisation_initialisms,
)


def _zulu_dictionary() -> PronunciationDictionary:
    return with_default_organisation_initialisms(
        PronunciationDictionary("v1", language="zu-ZA", job_id="job-123")
    )


def test_bare_reference_number_keeps_protected_digits_but_uses_english_code_switch() -> None:
    # Confirmed real defect: "3978." transcribed as bare digits measured 4930ms of
    # synthesized audio against a 1120ms source window because Azure's zu-ZA voice
    # reads bare numerals as a full isiZulu cardinal-number expansion.
    result = _zulu_dictionary().apply("3978. 3978.")

    assert result.spoken_text == "3978. 3978."
    assert result.tts_text == "triiy nayn seven eyt. triiy nayn seven eyt."
    assert len(result.substitutions) == 2
    assert all(item.kind == "english_code_switch" for item in result.substitutions)
    assert all(item.before == "3978" for item in result.substitutions)


def test_reference_number_code_switch_generalizes_to_other_digit_combinations() -> None:
    dictionary = _zulu_dictionary()
    cases = {
        "2015": "tuu zeeroh wan fayiv",
        "60614": "seeks zeeroh seeks wan four",
    }
    for digits, expected_alias in cases.items():
        result = dictionary.apply(f"Idokethi {digits} yagcwaliswa.")
        assert expected_alias in result.tts_text
        assert digits in result.spoken_text


def test_two_digit_number_is_not_read_as_a_reference_number() -> None:
    # A bare 1-2 digit number is an ordinary quantity, not a reference/identifier number: the digit-by-digit reading is scoped to 3+ digits (the confirmed docket-number case).
    # It is said as an English number word like every other figure (human decision 2026-11-10/11), never digit by digit.
    result = _zulu_dictionary().apply("Wafika ngo 17.")
    assert result.tts_text == "Wafika ngo seventeen."
    assert "wan" not in result.tts_text and "seven " not in result.tts_text


def test_isizulu_prefixed_cardinal_is_not_overridden_by_english_code_switch() -> None:
    # A figure after an isiZulu prefix is code-switched to English number words with the prefix kept (human decision 2026-11-10: native numerals take too much room).
    # It must not be read digit by digit like a reference number ("tuu fooo").
    result = _zulu_dictionary().apply("emahoreni angaphansi ezingu-24.")
    assert "triiy" not in result.tts_text
    assert "tuu" not in result.tts_text
    assert "ezingu-twenty-four" in result.tts_text


def test_rand_million_amount_is_code_switched_the_way_isolezwe_writes_it() -> None:
    # 2026-12-09: the corpus convention (u-R28 million: 169 in Isolezwe against 2 for izigidi ezingama-28 zamarandi) replaces the Azure-era native reading.
    dictionary = _zulu_dictionary()
    result = dictionary.apply("u-R31 million.")
    assert "izigidi" not in result.tts_text and "million rand" in result.tts_text
    assert result.tts_text.startswith("u-") and "R31" not in result.tts_text
    assert "wan" not in result.tts_text and "triiy" not in result.tts_text
    other = dictionary.apply("Ngakho ngo-R250 million, ku-R14.6 million nobhiliyoni engu-R2 billion.").tts_text
    assert "million rand" in other and "billion rand" in other and "R250" not in other and "R14" not in other and "izigidi" not in other
    for written in ("izigidi ezingu-28 zamaRandi", "izigidi ezingama-28 zamarandi", "izigidi ezi-28 zamaRandi"):          # 2026-12-19: the native written form is said in English too; money is English whichever way it is written
        said = dictionary.apply(f"Ngakho {written} ezongiwe.").tts_text
        assert "twenty-eight million rand" in said and "izigidi" not in said and "amabili" not in said


def test_space_grouped_thousand_reads_as_a_magnitude_not_digit_spelled() -> None:
    # Superseded 2026-10-25: the earlier direction was the English "10 thousand"; the user then asked for ordinary numbers and
    # money to be read natively and only dates to stay code-switched, so this is now the native isiZulu numeral.
    # Real, confirmed defect, job b15075e7268049b491ee9e2222e5811f, user-
    # reported live: "bad pronunciation of 10000". The real SSML sent to
    # Azure read "amaRandi ayi-10 zeeroh zeeroh zeeroh ..." -- the space
    # between "10" and "000" meant the trailing group independently matched
    # the bare-reference-number pattern and got digit-spelled literally,
    # instead of the whole amount reading as a magnitude. Fixed per direct
    # user direction ("we should code switch '10 thousand'", "the model
    # should be able to pronounce money like a normal person").
    result = _zulu_dictionary().apply("Uphumile ngebheyili yamaRandi ayi-10 000 ngemibandela.")

    assert result.spoken_text == "Uphumile ngebheyili yamaRandi ayi-10 000 ngemibandela."
    assert "ayizinkulungwane eziyishumi" in result.tts_text
    assert "zeeroh" not in result.tts_text


def test_space_grouped_thousand_generalizes_to_other_round_amounts() -> None:
    # Matches the real confirmed shape (a hyphen/space separator between any
    # preceding concord/word and the number, e.g. "ayi-10 000") -- this
    # mechanism is currency-word-agnostic by design (see the regex's own
    # docstring), not tied to "R" glued directly onto the digits the way
    # _ZU_CODE_SWITCH_RAND_MILLION's compact-form convention is.
    dictionary = _zulu_dictionary()
    for amount in ("5 000", "100 000", "999 000"):
        result = dictionary.apply(f"Kukhokhwe ayi-{amount} ngenyanga.")
        assert "zeeroh" not in result.tts_text
        if amount == "5 000":
            assert "ayizinkulungwane eziyisihlanu" in result.tts_text            # native isiZulu
        else:
            assert "thousand" in result.tts_text                                  # six figures keep the English magnitude


def test_non_thousand_three_digit_group_is_still_digit_spelled() -> None:
    # A trailing 3-digit group that is NOT exactly "000" is not a thousands
    # separator -- e.g. "10 123" is not a real-world magnitude shape this
    # mechanism should claim; the existing reference-number fallback should
    # still own it (unaffected by this change).
    result = _zulu_dictionary().apply("Idokethi 10 123 yagcwaliswa.")
    assert "wan zeeroh" not in result.tts_text  # "10" itself untouched
    assert "wan tuu triiy" in result.tts_text  # "123" still digit-spelled


def test_reference_number_version_note_is_attached() -> None:
    # Notes live on the underlying PronunciationEntry, not the lightweight
    # PronunciationSubstitution record returned by apply().
    from mathula_tv.pronunciation import _zulu_dynamic_reference_number_candidates

    candidates = _zulu_dynamic_reference_number_candidates("3978.", language="zu-ZA")
    assert len(candidates) == 1
    _, _, entry = candidates[0]
    assert ZU_ENGLISH_REFERENCE_NUMBER_CODE_SWITCH_VERSION in entry.notes


def test_english_code_switch_default_does_not_leak_into_other_locales() -> None:
    xhosa = PronunciationDictionary("v1", language="xh-ZA", job_id="job-123")
    augmented = with_default_organisation_initialisms(xhosa)
    assert augmented.apply("3978.").tts_text == "3978."
