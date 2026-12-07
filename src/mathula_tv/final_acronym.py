"""A sentence that ends on a spelled acronym ("...hhayi i-EFF."): a reminder for the agent, never a gate.

Heard on job 498abe36 live-9 (1:55): "Phela ngingakhulumela kuphela i-MK Party, hhayi i-EFF." lost the last F in all five takes, while the same word inside a sentence was said whole: "Hhayi i-EFF, ngingakhulumela..."
(the listener preferred it) and "kwe-E-F-F kuleli dolobha" (letters spelled by the abbreviation rule).  The voice trims the weak end of a sentence, and the last letter of an acronym is a short fricative or a bare consonant.  Not every
acronym is heard to fail (ANC at a sentence end was fine), so this only points at the place; the agent decides.
"""
from __future__ import annotations

import re
from typing import Any

_SENTENCE = re.compile(r"[^.?!]+[.?!]")
_LAST_WORD = re.compile(r"(?P<word>(?:[A-Za-z]{1,4}-)?[A-Z]{2,6})\W*$")
_NOT_SAID_AS_LETTERS = frozenset({"NATO", "UNICEF", "SASSA", "FIFA", "ESKOM"})          # acronyms said as a word, not letter by letter


def find(spoken_zulu: str) -> list[str]:
    """The acronym words (with their prefix) that end a sentence of the Zulu text."""
    out: list[str] = []
    for sentence in _SENTENCE.findall(str(spoken_zulu or "")):
        match = _LAST_WORD.search(sentence.strip())
        if match:
            word = match.group("word")
            if word.split("-")[-1] not in _NOT_SAID_AS_LETTERS:
                out.append(word)
    return out


def check(spoken_zulu: str) -> dict[str, Any] | None:
    found = find(spoken_zulu)
    if not found:
        return None
    return {"flag": "sentence_ends_on_an_acronym", "evidence": found,
            "note": "A sentence that ends on a spelled acronym risks losing its last letter: five takes of '...hhayi i-EFF.' all dropped the final F, while the same word inside a sentence was said whole. "
                    "Where you can, end the sentence on another word (put the acronym earlier, or follow it with the word that completes the thought). Not every acronym fails (ANC at a sentence end was fine): "
                    "a place to look, not a gate. Heard to work (job 0afa30e8 live-3, by ear): the particle forms that make the harness spell the letters out ('afana ne-EFF', 'kwi-EFF', 'ngisho ne-EFF', 'i-MK Party ne-EFF'), and 'lapho i-EFF ne-MK Party' "
                    "(a consonant-final or 'o'-final word before it); also the acronym inside the clause with its verb after it ('Ngiyaxolisa, mina i-EFF angiyikhulumeli, ngikhulumela kuphela i-MK Party'). "
                    "Heard to fail: as the last word; right after a word ending in 'i' with no pause ('hhayi i-EFF'; the two i's may have run together); and a bare 'i-EFF' set off between commas right after a place or a noun "
                    "('eTshwane, i-EFF, ibifuna', 'leli qembu, i-EFF, lithi': both swallowed), so commas around a bare 'i-EFF' are not a cure. Prefer a form with ne-, kwi-, ye-, ku- or yi-, or a pronoun for the second mention. A sentence that opens "
                    "on a bare apology and goes straight to a new clause ('Ngiyaxolisa, i-EFF angiyikhulumeli') sounded unfinished: carry the opening on with its subject ('Ngiyaxolisa, mina ...')."}
