"""The footer hook is written in isiZulu by a separate editorial call, and it can spell a word of the dub another way (the dub said "isithangami sabezindaba", the hook "isithangazi sabezindaba").
The approved dub is immutable and is the authority on how its words are spelled, so a hook word that is not a word of the dub, but is a near miss of one that is, is written the way the dub writes it.

A near miss is deliberately narrow: the same first four letters, a length within one letter and a close match (a Zulu word changes at its front when its concord changes: "izobiza" and "sizobiza" are two
different words, and must never be turned into each other).  Every correction is returned, so the publication manifest says what was changed and why.
"""
from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher
from typing import Any, Callable, Iterable, Mapping, Sequence

MIN_LETTERS = 6          # shorter words are too easy to confuse with another word
MIN_RATIO = 0.88         # "isithangazi" / "isithangami" is 0.91
SAME_START = 4           # the front of a Zulu word carries its concords: a word that differs there is another word, not a spelling


def _words(text: str) -> list[str]:
    return [w for w in re.findall(r"[A-Za-z][A-Za-z'’-]*", str(text or "")) if w]


def vocabulary(dub_texts: Iterable[str], settled_terms: Sequence[Mapping[str, Any]] = ()) -> set[str]:
    """The words the dub says, lower case, with the words of the terms the agent settled."""
    words: set[str] = set()
    for text in dub_texts:
        words.update(w.lower() for w in _words(text))
    for term in settled_terms:
        words.update(w.lower() for w in _words(str(term.get("zulu") or "")))
    return words


def _near(word: str, known: set[str]) -> tuple[str, float] | None:
    best: tuple[str, float] | None = None
    for candidate in known:
        if len(candidate) < MIN_LETTERS or candidate[:SAME_START] != word[:SAME_START] or abs(len(candidate) - len(word)) > 1:
            continue
        ratio = SequenceMatcher(None, word, candidate).ratio()
        if ratio >= MIN_RATIO and (best is None or ratio > best[1]):
            best = (candidate, ratio)
    return best


def unseen_words(hook_text: str, dub_texts: Iterable[str], attested: Callable[[str], bool], reads: Callable[[list[str]], set[str]] = lambda words: set(),
                 settled_terms: Sequence[Mapping[str, Any]] = ()) -> list[str]:
    """Words of the hook that look made up or broken: neither the dub says them nor real text writes them (``attested``: attestation's rule) and ZulMorph cannot read them (``reads``: the
    words it has a reading for; a long verb form is often new to the corpora and still well formed), and any word holding a letter of another script (a title had a Chinese character inside
    a word).  Names and code-switched words (a hyphen, or a capital inside: i-MK, NSFAS, eGoli) and words under four letters are left alone.  A report for a person; nothing is changed."""
    known = vocabulary(dub_texts, settled_terms)
    foreign: list[str] = []
    unwritten: list[str] = []
    for token in re.findall(r"[^\s\d.,;:!?\"“”()\[\]…—–]+", str(hook_text or "")):
        token = token.strip("'’‘-")
        if any(c.isalpha() and not unicodedata.name(c, "").startswith("LATIN") for c in token):
            foreign.append(token)
            continue
        word = token.lower()
        if not re.fullmatch(r"[a-z][a-z'’]{3,}", word) or any(c.isupper() for c in token[1:]) or word in known or token in unwritten:
            continue
        if not attested(word):
            unwritten.append(token)
    readable = reads([w.lower() for w in unwritten]) if unwritten else set()
    return foreign + [w for w in unwritten if w.lower() not in readable]


def correct(hook_text: str, dub_texts: Iterable[str], settled_terms: Sequence[Mapping[str, Any]] = ()) -> tuple[str, list[dict[str, Any]]]:
    """(the hook with its near-miss words written as the dub writes them, the corrections made as [{hook, dub, ratio}])."""
    known = vocabulary(dub_texts, settled_terms)
    fixes: list[dict[str, Any]] = []

    def swap(match: re.Match[str]) -> str:
        token = match.group(0)
        word = token.lower()
        if "-" in word or len(word) < MIN_LETTERS or word in known:
            return token
        near = _near(word, known)
        if near is None:
            return token
        replacement = near[0].capitalize() if token[:1].isupper() else near[0]
        fixes.append({"hook": token, "dub": replacement, "ratio": round(near[1], 2)})
        return replacement

    return re.sub(r"[A-Za-z][A-Za-z'’-]*", swap, str(hook_text or "")), fixes
