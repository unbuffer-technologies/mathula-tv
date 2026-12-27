"""The words a dub says the English way: names that are not from a South African Bantu language, and loanwords such as xenophobia (user, 2026-12-24: "Xenophobia needs to be spoken with a english tag.  A lot of non
english names need to spoken with english tag").  Each is drawn with the voice's English tag and mixed into the Zulu sentence (omnivoice_tts), in place of the speaker's saying of it.

The words come from config/spoken_english.json (chosen by ear, all jobs) and from one question per job to Gemini (``classify``), saved in the run's voice.json as "tagged_words"."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable, Mapping

_GLOBAL: dict[str, str] | None = None

QUESTION = ("This is the English transcript of a South African news clip that is being dubbed into isiZulu. List the single words in it that a South African isiZulu newsreader would pronounce the ENGLISH way inside a Zulu "
            "sentence: names of people, places, organisations and brands that do not come from a South African Bantu language (isiZulu, isiXhosa, Sesotho, Setswana, Sepedi, Xitsonga, Tshivenda, siSwati, isiNdebele), "
            "and English or international terms the dub is likely to keep as loanwords (xenophobia, ambassador). Never list a name of Bantu-language origin, a common English word the dub would translate, a number, or "
            'an acronym spelled letter by letter. Reply with JSON only: {"words": ["Radisson", "xenophobia"]}.\n\nTranscript: ')


def global_words() -> dict[str, str]:
    """{word in lower case: "en"} from config/spoken_english.json."""
    global _GLOBAL
    if _GLOBAL is None:
        try:
            data = json.loads((Path(__file__).resolve().parents[2] / "config" / "spoken_english.json").read_text(encoding="utf-8"))
            _GLOBAL = {str(w).casefold(): str(v or "en") for w, v in (data.get("words") or {}).items()}
        except (OSError, ValueError, AttributeError):
            _GLOBAL = {}
    return _GLOBAL


def classify(transcript: str, ask: Callable[[list[dict[str, Any]]], Mapping[str, Any]]) -> list[str]:
    """The words of this transcript to say the English way; only words the transcript holds are kept.  [] when Gemini gave none."""
    answer = ask([{"text": QUESTION + transcript[:24000]}])
    held = {w.casefold() for w in re.findall(r"[^\W\d_]{2,}", transcript)}
    found: list[str] = []
    for word in (answer or {}).get("words") or []:
        for part in str(word).split():
            bare = re.sub(r"^\W+|\W+$", "", part)
            if len(bare) >= 3 and bare.casefold() in held and not (bare.isupper() and len(bare) <= 5) and bare.casefold() not in (f.casefold() for f in found):
                found.append(bare)
    return found


def in_text(text: str, table: Mapping[str, str]) -> list[str]:
    """The words of a span that are in the table, without their Zulu prefix ("nge-xenophobia..." -> "xenophobia"), as written."""
    found: list[str] = []
    for word in str(text).split():
        bare = re.sub(r"^\W+|\W+$", "", word).split("-")[-1]
        if bare and bare.casefold() in table and bare.casefold() not in (f.casefold() for f in found):
            found.append(bare)
    return found
