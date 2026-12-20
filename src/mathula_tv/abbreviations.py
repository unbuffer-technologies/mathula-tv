"""Abbreviations the voice would read wrongly, written out before it is given the text.

The agent writes the way a newsroom writes: "Mnu. Mashaba", "Dr. Smith", "Prof. Mbeki", "20 km", "etc.".  The voice reads an abbreviation as the letters it sees or skips it, so a title came out as "mnu".  The
rule is the one a listener's ear has always asked for: every abbreviation that has a spoken form is written out, by the system, before the text reaches the voice, whatever the agent wrote and whatever
name follows it.  Only the hidden spoken text changes; the approved translation and the captions keep their spelling.

* The isiZulu honorifics (Mnu, Nkk, Nksz, Dkt: pronunciation.py's table, with a Zulu prefix glued on or not) say the Zulu word.
* The English and Afrikaans titles say the word the way it is said aloud in a Zulu news bulletin (Dr -> Doctor, Mnr -> Meneer): English as spoken is the default for what has no Zulu word the corpora attest.
* "e.g.", "i.e.", "etc." and a few units after a figure (km, kg, ...) say what they stand for.

A title is only taken where it cannot be an ordinary word: a full stop after it, or a capital letter after it (a name follows a title).  The abbreviations that are also words or names (Gen, Col, Rev, Hon, Lt, Capt, Maj,
Sgt, Jr, Sr) need their full stop.  ``expand`` is idempotent: what it wrote has no abbreviation left in it.
"""
from __future__ import annotations

import re
from typing import Any, Iterable

from .pronunciation import _ZU_FUSED_HONORIFIC, _ZU_HONORIFIC_EXPANSIONS, ZU_GLUED_PREFIX, _english_cardinal_word, _zulu_native_honorific_tts

# said before a name, spoken as the word they stand for; the capital after them is what tells a title from a word
TITLES_BY_CAPITAL = {"dr": "Doctor", "prof": "Professor", "adv": "Advocate", "mr": "Mister", "mrs": "Missus", "ms": "Miss", "mnr": "Meneer", "mev": "Mevrou", "cllr": "Councillor"}
# also ordinary words or names without their stop ("Gen Z"), so these need it
TITLES_WITH_STOP = {"hon": "Honourable", "rev": "Reverend", "gen": "General", "col": "Colonel", "capt": "Captain", "lt": "Lieutenant", "maj": "Major", "sgt": "Sergeant", "jr": "Junior", "sr": "Senior"}
UNITS = {"km/h": "kilometres per hour", "km": "kilometres", "kg": "kilograms", "cm": "centimetres", "mm": "millimetres", "ml": "millilitres"}

_PREFIX = r"(?P<prefix>" + ZU_GLUED_PREFIX + r")?"
_BY_CAPITAL = re.compile(r"(?<![\w.])" + _PREFIX + r"(?P<abbr>" + "|".join(sorted(TITLES_BY_CAPITAL, key=len, reverse=True)) + r")(?:\.(?=\s|$)|(?=\s+(?-i:[A-Z])))", re.IGNORECASE | re.UNICODE)
_WITH_STOP = re.compile(r"(?<![\w.])" + _PREFIX + r"(?P<abbr>" + "|".join(sorted(TITLES_WITH_STOP, key=len, reverse=True)) + r")\.(?=\s|$)", re.IGNORECASE | re.UNICODE)
_LATIN = ((re.compile(r"(?<![\w.])e\.g\.", re.IGNORECASE), "for example"), (re.compile(r"(?<![\w.])i\.e\.", re.IGNORECASE), "that is"), (re.compile(r"(?<![\w.])etc\.", re.IGNORECASE), "et cetera."))
_NUMBER = re.compile(r"(?<![\w.])No\.(?=\s*\d)\s*")
# A Zulu prefix written straight onto an acronym ("weEFF", "neANC") reaches the voice as one word and is read as one: "weEe Eff Eff" came out "wey-FF" (prod-w9, heard).  Written with the hyphen ("we-EFF") the
# prefix and the letters are said apart, which a listener heard as clean (prod-w4).  KZN is left as it is: its fused prefixes ("eKZN") are known to the pronunciation dictionary.
_FUSED_ACRONYM = re.compile(r"(?<![\w-])(?P<prefix>[a-z]{1,4})(?P<acronym>(?!KZN(?![A-Za-z]))[A-Z]{2,}(?![A-Za-z0-9_]))")
# Heard on job 105f8a7b (ear tests of "eqondile ku-EFF", two to three takes each): after ku-, kwa-, yi-, kwi-, kwe- and ne- the voice swallowed, dragged or echoed the E of an acronym that begins with the letter E
# (none of those takes was good), while after i-, we- and ye- it said the whole acronym in a good take (not in every take).  "ku EFF" and "ku-E-FF" rush the end, and "ku-E-F-F", the letters said one by one, keeps
# every letter (robotic, accepted as the last resort).  So the six failing prefixes before such an acronym get the letters spelled out.  Corpus counts (web news, EFF) show it is not simply written frequency: ne-
# (135) and kwe- (38) are common written forms and still failed.  The other prefixes (le-, be-, se-, e-) have not been heard.
_SWALLOWED_E = re.compile(r"(?<![\w-])(?P<prefix>(?i:ku|kwa|yi|kwi|kwe|ne))-(?P<acronym>E[A-Z]+)(?![A-Za-z0-9_])")
# A name with its figure written on it ("News24", "le-News24", "Radio702"): the voice takes the digits as part of the word and says "News24" in 0.3 s, a quarter of the time "News twenty-four" needs (job 498abe36: all
# three of them swallowed).  The figure is written out as the English words it is said with, apart from the name; a Zulu prefix stays glued to the name.  Two digits are one number ("twenty-four"), three or four are said
# digit by digit the way a station's frequency is ("seven oh two"); a year-like or longer figure is left to the figure rules.
_NAME_FIGURE = re.compile(r"(?<![\w-])(?P<prefix>(?:[a-z]{1,6}-)?)(?P<name>[A-Z][a-z]{2,}(?:[A-Z][a-z]+)*)(?P<figure>\d{1,3})(?![\w])")
_DIGIT_WORDS = ("oh", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
_UNIT = re.compile(r"(?<=\d)\s?(?P<unit>km/h|km|kg|cm|mm|ml)(?![\w/])")


# Zulu class, locative and linking prefixes that an English word is kept after ("ama-details", "ezingu-forty", "kwa-workshops"); two letters or more, so "e-mail" and the like are left alone
CLASS_PREFIXES = frozenset({"ama", "aba", "abe", "abo", "izi", "izin", "izim", "imi", "isi", "ezi", "ezin", "ezim", "ezingu", "ezama", "ezaba", "eyama", "nama", "nezi", "nezin", "neza", "nge", "ngama", "ngezi", "ngezin",
                            "ngo", "nga", "kuma", "kuzi", "kwama", "kwezi", "kwa", "ne", "na", "no", "ku", "ka", "wa", "ya", "za", "la", "ba", "lo", "so", "uku", "we", "ye", "ze", "le", "se", "ngu", "ngi", "sino", "nino"})
_GLUED_TOKEN = re.compile(r"(?P<lead>[^\w]*)(?P<prefix>[a-z]{2,6})-(?P<stem>[a-z]{4,})(?P<tail>[^\w-]*)")


def english_stem(prefix: str, stem: str) -> bool:
    """Whether ``stem`` is an English word kept in English after the Zulu class prefix ``prefix``: a known prefix, a lower-case stem of four letters or more that the Zulu spelling rules do not make."""
    from .pronunciation_search import looks_isizulu

    return prefix in CLASS_PREFIXES and stem.isalpha() and stem.islower() and len(stem) >= 4 and not looks_isizulu(stem)


# The English number words the dub writes after a Zulu prefix ("ngo-nineteen-ninety-four", "engu-sixty-seven", "engu-seeks"): plain, and as respelled for the voice (pronunciation._ZU_CODE_SWITCH_NUMBER_RESPELLINGS) -> the plain word
NUMBER_RESPELLED = {"wan": "one", "waan": "one", "tuu": "two", "fayiv": "five", "faif": "five", "seeks": "six", "eyt": "eight", "nayn": "nine", "thurteen": "thirteen", "eyteen": "eighteen", "naynteen": "nineteen", "thethi": "thirty"}
_NUMBER_PLAIN = frozenset("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand oh".split())
NUMBER_WORDS = _NUMBER_PLAIN | frozenset(NUMBER_RESPELLED)
_FIGURE_WORDS = NUMBER_WORDS | {"and"}          # "two-hundred-and-eighty-six": the "and" of an amount belongs to the figure (2026-12-19), but is not a number word on its own
_TENS = frozenset("twenty thirty forty fifty sixty seventy eighty ninety thethi".split())
_ONES = frozenset("one two three four five six seven eight nine wan waan tuu fayiv faif seeks eyt nayn".split())
_FIGURE_TOKEN = re.compile(r"(?P<lead>[^\w]*)(?P<core>[A-Za-z]+(?:-[A-Za-z]+)+)(?P<tail>[^\w-]*)")


def figure_split(core: str) -> tuple[str, list[str]] | None:
    """(the Zulu prefix, the English number words) of a word like "ngo-nineteen-ninety-four", "u-nineteen-ninety-four" or "engu-seeks", else None: a short lower-case prefix (one letter is enough: Zulu news writes "u-2015"
    183 times) that is not itself a number word, then only number words, so "e-mail" is never a figure."""
    parts = core.split("-")
    for at in range(1, len(parts)):
        if parts[at - 1].isalpha() and 1 <= len(parts[at - 1]) <= 8 and parts[at - 1].lower() not in NUMBER_WORDS and all(p.lower() in _FIGURE_WORDS for p in parts[at:]) and parts[-1].lower() != "and":
            return "-".join(parts[:at]), parts[at:]
    return None


def _bare_figure_words(token: str) -> tuple[list[str]] | None:
    """The number words of a token that is ONLY a run of hyphen-joined English number words with three or more parts and no "oh" ("twenty-twenty-six", "nineteen-ninety-four"), when the voice should be given
    them as groups; else None.  A prefix-glued figure is figure_split's; a two-part number ("twenty-six") stays one word; a year with its zero ("twenty-oh-six", respelled by ear) is left as it was."""
    f = _FIGURE_TOKEN.fullmatch(token)
    if not f:
        return None
    parts = f.group("core").split("-")
    lower = [p.lower() for p in parts]
    if len(parts) < 3 or "oh" in lower or not all(p in _FIGURE_WORDS for p in lower) or lower[0] == "and" or lower[-1] == "and":
        return None
    return (parts,) if len(spoken_figure(parts).split()) >= 2 else None


def bare_figures(text: str) -> bool:
    """Whether ``text`` has a year or figure written as one hyphenated run of English number words ("ngo-April twenty-twenty-six"): a unit made before the rule has it spoken as digits, so the studio keys such a
    unit differently and it is spoken again; every other unit keeps its audio."""
    return any(_bare_figure_words(token) for token in str(text or "").split())


def spoken_figure(words: Iterable[str]) -> str:
    """A figure's words as the voice is given them: apart, with a tens word and the ones after it joined ("nineteen ninety-four", "sixty-seven", "twenty twenty-four")."""
    out: list[str] = []
    for word in words:
        if out and out[-1].split("-")[-1].lower() in _TENS and "-" not in out[-1] and word.lower() in _ONES:
            out[-1] = f"{out[-1]}-{word}"
        else:
            out.append(word)
    return " ".join(out)


def name_figures(text: str) -> bool:
    """Whether ``text`` has a name with its figure on it ("le-News24"): a unit made before the rule has the swallowed word in its audio, so the studio keys it differently and it is spoken again."""
    return bool(_NAME_FIGURE.search(str(text or "")))


def _figure_words(figure: str) -> str:
    return _english_cardinal_word(int(figure)) if len(figure) <= 2 else " ".join(_DIGIT_WORDS[int(d)] for d in figure)


def title_words() -> frozenset[str]:
    """Every title, abbreviated or written out, lower case: none of them is part of a name (omnivoice_tts.ReferenceBank.dub_name_runs)."""
    words = set(_ZU_HONORIFIC_EXPANSIONS) | set(TITLES_BY_CAPITAL) | set(TITLES_WITH_STOP)
    words |= {w.lower() for w in _ZU_HONORIFIC_EXPANSIONS.values()} | {w.lower() for w in TITLES_BY_CAPITAL.values()} | {w.lower() for w in TITLES_WITH_STOP.values()}
    words |= {"mnumzane", "umnumzane", "umnumzana", "solwazi"}
    return frozenset(words)


OLD_PREFIXES = frozenset("kwa ngo lika ku no ne na ka u sino nino".split())          # the prefixes a title was first recognised after, before any lower-case stretch glued to its capital was


def glued_titles(text: str) -> bool:
    """Whether ``text`` has a title with a prefix glued on that only the general rule recognises ("onguDkt.").  A unit made before the rule has the raw title in its audio, so the studio keys such a unit
    differently and it is spoken again; every other unit keeps its audio."""
    for pattern in (_ZU_FUSED_HONORIFIC, _BY_CAPITAL):
        for match in pattern.finditer(str(text or "")):
            prefix = (match.group("prefix") or "").casefold()
            if prefix and prefix not in OLD_PREFIXES:
                return True
    return False


def _cased(word: str, like: str) -> str:
    """``word`` with the first letter in the case the abbreviation had ("dr." -> "doctor", "Dr." -> "Doctor")."""
    return (word[:1].lower() + word[1:]) if like[:1].islower() else word


_CAPITAL_LOCATIVE = re.compile(r"\bE(?=[A-Z][a-z])")          # EJohannesburg, ETshwane (not EFF, ENCA, Eskom, English)
_CAPITAL_I_PREFIX = re.compile(r"\bI-(?=[A-Za-z])")          # "I-mic" at the start of a sentence: the noun prefix i- is lower case, a capital I is read as the English letter ("Ay-mik", job e323ddc4)

_OPENER = re.compile(r"(?:(?<=^)|(?<=[.?!][\"')\]”]\s)|(?<=[.?!]\s))(?P<lead>[\"'(\[“]*)(?P<word>[A-Z][a-z]{2,}(?:-[a-z]+)*)(?![A-Za-z'’-])(?P<follow>\s+[A-Z])?")


def lower_openers(text: str, names: Iterable[str] = (), ordinary: Any = None) -> str:
    """The text with the capital of an ordinary word that opens a sentence written as a small letter ("Manje selubopha ..." -> "manje selubopha ...").  The sentence-case capital is a convention of the page; the
    voice reads it as part of the word (job e323ddc4 0:31: "Manje" and "manje" differ in length and in the pause after the word).  Left alone: a name (in ``names``, lower case; one that is written with a
    capital elsewhere in the text; one that a second capitalised word follows, "Khumalo Mothibi"), an acronym, a word with a capital inside it (kaManyama, iPhone).  ``ordinary`` says whether the capitalised word
    is ordinary written Zulu that only a sentence start capitalises (attestation.zulu_guard: the corpus has it in lower case, far more often); without it nothing is changed, so a name that opens a sentence ("Adams, nokho.") is never taken for a word."""
    text = str(text or "")
    skip = {str(n).lower() for n in names}
    inside = {m.group(0) for m in re.finditer(r"(?<![.?!]\s)(?<!^)\b[A-Z][a-z]{2,}\b", text)}          # capitalised in the middle of a sentence: a name

    def fix(match: re.Match[str]) -> str:
        word = match.group("word")
        if ordinary is None or match.group("follow") or word.lower() in skip or word in inside or not ordinary(word):
            return match.group(0)
        return match.group("lead") + word[:1].lower() + word[1:] + (match.group("follow") or "")

    return _OPENER.sub(fix, text)



def expand(text: str) -> tuple[str, list[dict[str, str]]]:
    """(the text with its abbreviations written out as they are said, what was changed as [{was, now}])."""
    changes: list[dict[str, str]] = []

    def record(was: str, now: str) -> str:
        if was != now:
            changes.append({"was": was, "now": now})
        return now

    def zulu(match: re.Match[str]) -> str:
        return record(match.group(0), _zulu_native_honorific_tts(match))

    def english(table: dict[str, str]):
        def swap(match: re.Match[str]) -> str:
            abbr = match.group("abbr")
            return record(match.group(0), (match.group("prefix") or "") + _cased(table[abbr.casefold()], abbr))
        return swap

    out = _ZU_FUSED_HONORIFIC.sub(zulu, str(text or ""))
    out = _BY_CAPITAL.sub(english(TITLES_BY_CAPITAL), out)
    out = _WITH_STOP.sub(english(TITLES_WITH_STOP), out)
    for pattern, spoken in _LATIN:
        out = pattern.sub(lambda m, spoken=spoken: record(m.group(0), spoken), out)
    out = _CAPITAL_I_PREFIX.sub(lambda m: record(m.group(0), "i-"), out)
    out = _CAPITAL_LOCATIVE.sub(lambda m: record(m.group(0), "e"), out)          # the locative prefix is lower case before a name: the voice reads a capital E as an English word
    out = _FUSED_ACRONYM.sub(lambda m: record(m.group(0), m.group("prefix") + "-" + m.group("acronym")), out)
    out = _SWALLOWED_E.sub(lambda m: record(m.group(0), m.group("prefix") + "-" + "-".join(m.group("acronym"))), out)
    out = _NAME_FIGURE.sub(lambda m: record(m.group(0), f"{m.group('prefix')}{m.group('name')} {_figure_words(m.group('figure'))}"), out)
    out = _NUMBER.sub(lambda m: record(m.group(0), "Number "), out)
    out = _UNIT.sub(lambda m: record(m.group(0), " " + UNITS[m.group("unit").lower()]), out)
    return out, changes


def separate_stems(text: str, keep: Iterable[str] = ()) -> tuple[str, list[int]]:
    """(the text with each English word kept after a glued Zulu class prefix written as two words ("ama-details" -> "ama details"), how many words each word of the original became).

    Only for a sentence the voice speaks and whose audio is heard as it is, or whose word is taken from the speaker's own audio (omnivoice_tts speak): the voice reads the glued form as one Zulu word and
    swallows the stem's consonants (prod-x1: the t of "details" in 5 of 6 draws; with a space, 3 of 3 seeds said it).  It is NOT written into the dub text: in the sentence the word is cut out of, the glued
    form leaves the word after it whole (the "oku" of "okugcina": 11 of 12 draws glued, 4 of 8 spaced), and a word in ``keep`` (lower case: the words that will be cut out) stays glued.  The caller folds the voice's
    word times back to the original words with ``fold_words``."""
    kept = {str(k).lower() for k in keep}
    out: list[str] = []
    groups: list[int] = []
    changed = False
    for token in str(text or "").split():
        f = _FIGURE_TOKEN.fullmatch(token)
        figure = figure_split(f.group("core")) if f else None
        if figure and len(figure[1]) >= 2 and not ({w.lower() for w in figure[1]} | {NUMBER_RESPELLED.get(w.lower(), w.lower()) for w in figure[1]}) & kept:          # a year or a figure after its prefix ("ngo-nineteen-ninety-four"): the prefix apart and the number as the voice says it, or the glued form is read as one Zulu word (q5 "bad", the half-glued "chopped at 19"; with a space the same sentence was right 4 of 4)
            number = spoken_figure(figure[1])
            out.extend((f.group("lead") + figure[0], number + f.group("tail")))
            groups.append(1 + len(number.split()))
            changed = True
            continue
        bare = _bare_figure_words(token) if f and not figure else None
        if bare:                                                                      # a year after a month ("ngo-April twenty-twenty-six"): the same groups apart as after a prefix, or the voice reads the one hyphenated word as digits ("two zero two six", job e323ddc4 0:04, 3 of 3 listens)
            number = spoken_figure(bare[0])
            out.append(f.group("lead") + number + f.group("tail"))
            groups.append(len(number.split()))
            changed = True
            continue
        m = _GLUED_TOKEN.fullmatch(token)
        if m and english_stem(m.group("prefix"), m.group("stem")) and m.group("stem").lower() not in kept:
            out.extend((m.group("lead") + m.group("prefix"), m.group("stem") + m.group("tail")))
            groups.append(2)
            changed = True
        else:
            out.append(token)
            groups.append(1)
    return (" ".join(out) if changed else str(text or "")), groups


def fold_words(words: Any, groups: list[int]) -> Any:
    """The word times of a text written with ``separate_stems``, as the words of the original text: a word that became two takes the start of the first and the end of the last (None when either has no time).
    A list that does not match the groups is returned as it is."""
    if not isinstance(words, list) or sum(groups) != len(words) or all(g == 1 for g in groups):
        return words
    folded: list[Any] = []
    at = 0
    for g in groups:
        chunk = words[at:at + g]
        at += g
        if g == 1:
            folded.append(chunk[0])
        elif all(chunk):
            folded.append({**chunk[0], "start": chunk[0]["start"], "end": chunk[-1]["end"]})
        else:
            folded.append(None)
    return folded
