"""What the ZulMorph tags of a Zulu sentence show about its structure, read the way a person reads them while fixing a unit by hand.

A rewritten sentence can parse word by word and still say the wrong thing: in job 379b79a7 u3 "...nemigwaqo, ongunobhala wesifundazwe, uMoshe Mphahlele" made the transport MMC the provincial secretary,
because ``o[RC]ngu[CopPre]unobhala`` is a relative clause ("who is the secretary") and it describes the noun in front of it.  The tags show that at once; the letters do not.  This module turns the tags of a
sentence into short, mechanical evidence for the writer:

* ``relative_who_is``: a relative clause with a copula ("ongunobhala"), and the noun it will be taken to describe (the nearest noun before it);
* ``stacked_links``: three or more possessive/locative words in a row (the chain of "ezinqubweni zethu zangaphakathi zenhlangano" that made a sentence dense and hard to say);
* ``no_parse``: words the analyser does not read (names and their prefixes are left out: they never parse), with the reminder that this is a flag and not proof, because the analyser has known gaps;
* ``capital_locative``: "EJohannesburg" for "eJohannesburg" (the voice reads a capital E as English).

It is evidence, never a gate, and it makes no judgement of its own about meaning: the writer reads the tags against the English.  ZulMorph is optional (zulu_stems reaches it in this process or through
its helper); with no analyser the words come back untagged and the alerts that do not need tags (capital_locative) still run.
"""
from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from . import zulu_stems

_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9'-]*")
_SENTENCE = re.compile(r"(?<=[.?!])\s+")
_CAPITAL_LOCATIVE = re.compile(r"\bE[A-Z][a-z]+")          # EJohannesburg, ETshwane: not EFF, ENCA, Eskom
LINK_RUN = 3                                                   # this many possessive/locative words in a row is a chain
_COPULA = re.compile(r"\[SC(?:Hort)?\]\[15\][a-z]+\[OC\]\[(\w+)\]on\[VRoot\]a\[VT\]$")          # aku-sona / aku-lona / aku-yona: the impersonal "it is not (it)", ending in the absolute pronoun of a class
_NOUN_CLASS = re.compile(r"^[iua]\[NPrePre\]\[(\w+)\]")          # a noun reading that STARTS with its pre-prefix (igunya, umsebenzi): not an adverb or a locative that has a noun inside it (ngempela, kuphela, esomsebenzi)
_NUMBERED_CLASS = re.compile(r"^\d+a?$")
COPULA_NOUN_WINDOW = 3                                         # the noun the copula is about stands within this many words after it ("Akulona ngempela igunya lethu")
READING_NOTE = ("NO PARSE is a flag, not proof of an error: the analyser does not know names, loanwords or the voice-made forms (yi-EFF, kwi-EFF, ne-EFF), and misses real words too (yinhlangano, "
                "zingxoxo, lemeya, izimpilo, locatives in e-...-ni, -ebesi- verbs); it also parses a name as a verb (Mphahlele) and takes the first reading of an ambiguous word. Look at the word and the "
                "English; change it only when the Zulu says something the English does not. The tags are for structure: who a relative clause describes, what a concord agrees with, what a chain of "
                "possessives hangs on.")


def sentences_of(text: str) -> list[str]:
    return [s for s in _SENTENCE.split(str(text or "").strip()) if s]


def _is_name_like(word: str, position: int) -> bool:
    """A name or a prefixed name (uJulius, nguMoshe, eJohannesburg, yi-EFF): the analyser never parses these, and that says nothing about them."""
    if "-" in word or any(c.isdigit() for c in word):
        return True
    if word[0].isupper() and position > 0:
        return True
    return any(c.isupper() for c in word[1:])


def tag_sentence(sentence: str, analyses: Mapping[str, Sequence[str]] | None = None, *, detail: str = "alerts") -> dict[str, Any]:
    """The tags and structural alerts of one sentence; ``analyses`` maps a lower-case word to ZulMorph's readings (as ``zulu_stems.analyse``).  ``detail="words"`` adds every word's first reading."""
    analyses = analyses or {}
    words = _TOKEN.findall(sentence)
    rows: list[dict[str, Any]] = []
    for i, word in enumerate(words):
        reading = list(analyses.get(word.lower()) or [])
        rows.append({"word": word, "tags": reading[0] if reading else None, "readings": len(reading), "all": reading, "name_like": _is_name_like(word, i), "parsed": bool(reading)})
    alerts: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        tags = row["tags"] or ""
        if "[RC]" in tags and "[CopPre]" in tags:
            before = next((r["word"] for r in reversed(rows[:i]) if r["tags"] and "NStem" in r["tags"]), None)
            alerts.append({"flag": "relative_who_is", "word": row["word"], "tags": tags,
                           "describes": before, "note": f"'{row['word']}' is a relative clause with a copula ('who is ...'); it will be taken to describe the noun before it ('{before}'). Check that noun is the one the English means."})
    for i, row in enumerate(rows):          # akusona igunya: no class the copula can be (-sona is 7, but -wona is 2, 3 or 6: every reading counts) is the noun's class (a real news corpus keeps them together: akulona iqiniso 18, akusona isikhathi 11, akuyona into 67)
        copula_classes = {c for reading in row["all"] for c in _COPULA.findall(reading) if _NUMBERED_CLASS.match(c)}          # not the person pronouns (1pp, 2ps)
        if not copula_classes:
            continue
        for later in rows[i + 1:i + 1 + COPULA_NOUN_WINDOW]:
            if later["tags"] and ("[AdvPre]" in later["tags"] or "[Adv]" in later["tags"]):          # ngempela, nje, neze: skipped; the next word is the one the copula is about
                continue
            noun_classes = {c for reading in later["all"] if "NStem" in reading for c in _NOUN_CLASS.findall(reading)}
            if noun_classes:
                if not (copula_classes & noun_classes):
                    alerts.append({"flag": "copula_class_mismatch", "words": [row["word"], later["word"]], "copula_class": "/".join(sorted(copula_classes)), "noun_class": "/".join(sorted(noun_classes)),
                                   "note": f"'{row['word']}' is the copula of class {'/'.join(sorted(copula_classes))} but '{later['word']}' (the noun it is about) reads as class {'/'.join(sorted(noun_classes))}: the copula takes the noun's class (akulona igunya, akusona isikhathi, akuyona into). "
                                           "A flag, not proof: the analyser's class for a noun can be wrong, so check the noun's class before you change it."})
            break          # the first word that is not an adverb: if it is not a noun (wonke, zonke, ukuthi, a relative) there is nothing to compare
    run: list[str] = []
    for row in rows + [{"word": "", "tags": None, "parsed": True}]:
        tags = row["tags"] or ""
        word = str(row["word"])
        linked = "[PC]" in tags or "[LocPre]" in tags or (not row["parsed"] and not row.get("name_like") and bool(re.search(r"[a-z]{3,}ni$", word.lower())))          # a locative the analyser does not read (ezinhlelweni, nasezinqubweni)
        if linked:
            run.append(word)
            continue
        if len(run) >= LINK_RUN:
            alerts.append({"flag": "stacked_links", "words": list(run), "note": "a chain of possessive or locative words: each hangs on the one before, and the voice says it as one dense stretch. Say it with a verb or split it."})
        run = []
    unparsed = [r["word"] for r in rows if not r["parsed"] and not r["name_like"]]
    if unparsed and analyses:
        alerts.append({"flag": "no_parse", "words": unparsed, "note": "words the analyser does not read (a flag, not proof; see reading_note)"})
    capital = _CAPITAL_LOCATIVE.findall(sentence)
    if capital:
        alerts.append({"flag": "capital_locative", "words": capital, "note": "a locative prefix is written in lower case before a name (eJohannesburg, not EJohannesburg): the voice reads a capital E as an English word"})
    out: dict[str, Any] = {"sentence": sentence, "alerts": alerts}
    if detail == "words":
        out["words"] = [{"word": r["word"], "tags": r["tags"] if r["tags"] else ("(name)" if r["name_like"] else "NO PARSE"), **({"other_readings": r["readings"] - 1} if r["readings"] > 1 else {})} for r in rows]
    return out


def tag_text(text: str, *, detail: str = "alerts") -> list[dict[str, Any]]:
    """Every sentence of ``text`` tagged (ZulMorph asked once for all its words)."""
    sentences = sentences_of(text)
    wanted = sorted({w.lower() for s in sentences for w in _TOKEN.findall(s) if "-" not in w and not any(c.isdigit() for c in w)})
    analyses = zulu_stems.analyse(wanted) if wanted else {}
    return [tag_sentence(s, analyses, detail=detail) for s in sentences]
