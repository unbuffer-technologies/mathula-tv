"""isiZulu punctuation: where commas go, from 530 k sentences of tagged news (module 7 of the grammar foundation).

Every figure is a count over ``working/grammar/tagged_news`` (tokens + ZulMorph-style POS per token), made by ``scripts/grammar_mine_punctuation.py``.  The module states what the
news does and how often, never a quota: a rule here is a pattern the writers of real isiZulu news follow, with the number that shows it.  Where the corpus does NOT settle a point
the text says so, and the decision is the ear's (and the grammar reviewer's).

Two uses: ``render()`` is read by the dub agent with the other six modules, and ``check(text)`` is a signal for ``check_text`` (never a gate): the places where a comma goes against
what the news does, each with its count.
"""
from __future__ import annotations

import re
from typing import Any

# comma straight after an opening word: sentences that open with the word / of those, the ones with a comma right after it (news, 530 k sentences)
OPENING = {
    "kodwa": (6262, 79), "futhi": (891, 19), "ngakho": (936, 39), "njengoba": (2534, 2), "uma": (9318, 1), "lapho": (451, 9), "noma": (1329, 3),
    "nakuba": (1176, 0), "ngoba": (220, 0), "kuthe": (1097, 0), "ngenxa": (1026, 0), "ngemuva": (2256, 2), "ngaphambi": (778, 0),
}
# a comma BEFORE a conjunction in the middle of a sentence: uses / uses with a comma before
BEFORE = {
    "kodwa": (38442, 8397), "futhi": (40924, 3419), "ngakho": (4375, 852), "bese": (8926, 1414), "ngoba": (33741, 1307), "noma": (21333, 1039),
    "ukuze": (17556, 709), "ukuthi": (144414, 971),
}
# a sentence that opens with a clause or a fronted adverbial: how many close it with a comma within a few words
OPENING_CLAUSE_COMMA = {"njengoba": (2534, 1820), "uma": (9318, 5241), "nakuba": (1176, 602), "ngemuva": (2256, 1347), "ngenxa": (1026, 669), "kuthe": (1097, 657)}   # within 15 tokens
FRONTED_ADVERB = (76391, 27931)        # sentences that start with an adverb or locative: with a comma inside the first eight tokens
# a sentence-head subject with something put between it and its verb
BRACKETED_HEAD = 5267                  # subject, comma, an apposition / relative clause / age / aside, comma, verb ("Unozinti weSundowns, uWayne Sandilands, ukhale wemuka")
ASIDE_SHAPES = {"no_comma": 4374, "both_commas": 76, "comma_after_aside_only": 237, "comma_after_subject_only": 71}   # an adverbial phrase between a subject and its verb
APPOSITION_AFTER_NAME = 2348           # a person's name, comma, a second noun phrase, comma: "uTu Nokwe, umqondisi, ..."
SPEECH_VERBS = {"uthe": (36198, 735, 11), "wathi": (7354, 208, 1), "ethi": (4853, 199, 2), "uthi": (14683, 209, 1), "bathi": (3556, 41, 0)}   # uses / comma right after / "ukuthi" right after

_OPENERS = tuple(OPENING)
_SENTENCE = re.compile(r"[^.?!]+[.?!]?")


def _rate(pair: tuple[int, int]) -> str:
    n, k = pair
    return f"{100 * k / max(n, 1):.1f}%"


def render() -> str:
    before = ", ".join(f"{w} {_rate(p)}" for w, p in BEFORE.items())
    opening = ", ".join(f"{w} {_rate(p)}" for w, p in OPENING.items() if p[0] >= 900)
    closing = ", ".join(f"{w} {100 * k // n}%" for w, (n, k) in OPENING_CLAUSE_COMMA.items())
    return f"""ISIZULU PUNCTUATION -- commas as written in 530 k sentences of real news. These are what writers do, with the counts; they are not a quota, and in speech a comma is a short breath
(module 8 has the measured pause), so use one where it does work.
1. An opening word is never followed by a comma. Sentences that open with it and put a comma straight after it: {opening}. Write "Kodwa lokho ...", "Uma kunjalo, ...", never "Kodwa, lokho".
2. An opening clause (njengoba, uma, nakuba, ngemuva kokuthi, ngenxa yokuthi, kuthe) is closed by a comma before the main clause in most sentences: {closing} had a comma within fifteen
   words. "Njengoba ngichazile, i-IDAC ...", "Uma kunjalo, ...".
3. Before a conjunction in mid-sentence: {before} (share of its uses with a comma before it). kodwa and ngakho take one when they join two full clauses; ukuthi (the "that" of
   reported speech and of "the question of whether") takes none, and ngoba, noma, ukuze rarely.
4. Something put between a subject and its verb is bracketed, the commas come as a pair. {BRACKETED_HEAD:,} sentence-head subjects are followed by a comma, an insertion and a second comma before the
   verb: an apposition ("uWayne Sandilands"), an age ("48"), a relative clause ("nowajoyina iLidoda Duvha"), a circumstance ("esitatimendeni", "nokho"). A comma on one side only is not the pattern: pairs
   {ASIDE_SHAPES['both_commas']}, one comma only {ASIDE_SHAPES['comma_after_aside_only'] + ASIDE_SHAPES['comma_after_subject_only']}. After a name, a position held ("uTu Nokwe, umqondisi, ...") is bracketed the same way
   ({APPOSITION_AFTER_NAME:,} cases). The corpus does NOT make the pair compulsory for a short time adverbial ("ngaleso sikhathi"): {ASIDE_SHAPES['no_comma']:,} subject + adverbial + verb sentences have no comma, but most
   of those phrases belong to the noun (a modifier: "iminyaka engu-101", "ngaleli kolishi"), not to the sentence. When the phrase is an aside the English also sets off ("the IDAC, at that time,
   was ..."), bracket it with the pair: it also gives a name or acronym that is taken from the speaker a clean edge.
5. Reported speech: the news starts it without a comma and without a quotation mark: "uthe" is followed by a comma in only {_rate((SPEECH_VERBS['uthe'][0], SPEECH_VERBS['uthe'][1]))} of {SPEECH_VERBS['uthe'][0]:,} uses, "wathi" {_rate((SPEECH_VERBS['wathi'][0], SPEECH_VERBS['wathi'][1]))},
   and "ukuthi" follows "uthe" in only {SPEECH_VERBS['uthe'][2]}. A direct quotation is therefore not a news pattern: news turns what was said into reported speech. The dub of a speaker who QUOTES (an interview,
   a cross-examination) is not news: the corpus gives no rule for the comma before a direct quotation; the ear decides.
6. A fronted adverbial ("Ngemuva kwalokho", "Ngesikhathi ...") has a comma inside the first eight words in {_rate(FRONTED_ADVERB)} of {FRONTED_ADVERB[0]:,} sentences: short ones go without it, long ones are closed.
7. Emphasis (from the listener's ear in a hearing, not from counts: the news corpus has none). A commissioner who questions leans on words: a word the speaker stresses and holds ("Now, ... arresting a
   national commissioner") is written with an exclamation mark, as a writer marks emphasis: "Manje! selubopha uKhomishana Kazwelonke?". The voice then leans on the word and lets it decay (four dots gave a
   tail that stopped, a doubled vowel a second syllable, a question mark a rise). Use it sparingly, on a word or short phrase the speaker singles out: emphasis on everything is none."""


_OPEN_COMMA = re.compile(r"(?:^|(?<=[.?!]\s))(?P<word>" + "|".join(_OPENERS) + r"),", re.I)
_BEFORE_COMPLEMENT = re.compile(r",\s+(?P<word>ukuthi|ukuze)\b", re.I)


def check(text: str) -> list[dict[str, Any]]:
    """The places where a comma goes against what the news does: a comma straight after an opening word, a comma before "ukuthi" or "ukuze".  A signal with its count, never a gate."""
    flags: list[dict[str, Any]] = []
    for sentence in _SENTENCE.findall(str(text)):
        match = _OPEN_COMMA.match(sentence.strip())
        if match:
            word = match.group("word").lower()
            n, k = OPENING[word]
            flags.append({"flag": "comma_after_opening_word", "word": match.group("word"), "note": f"a comma straight after '{match.group('word')}' is rare in news ({k} of {n:,} sentences that open with it): drop the comma, or if it is meant as a pause leave it to the ear"})
    for match in _BEFORE_COMPLEMENT.finditer(str(text)):
        word = match.group("word").lower()
        n, k = BEFORE[word]
        flags.append({"flag": "comma_before_complement", "word": word, "note": f"a comma before '{word}' is unusual ({k} of {n:,} uses): '{word}' normally follows its verb or noun with no comma"})
    return flags
