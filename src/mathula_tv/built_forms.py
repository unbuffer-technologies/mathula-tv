"""A noun with a verb-like stack of prefixes in front of it ("useyiphini": u- + se- + yi- + iphini, "he is now the deputy"), shown with how often real text writes the word and the noun alone.

OmniVoice fits every word of a sentence into one fixed length, so a long fused word takes more of that length and the words beside it are said faster.  A listener heard it in prod-w3: the letters
of "we-EFF" beside "useyiphini" were clipped into an echo, and "…we-EFF, iphini lemeya" was clean.  Zulu writers rarely build that word (useyiphini 5 times in 8 M news words; the noun iphini about 2,000),
and they put the same idea as the noun in a phrase ("iphini lemeya").

This is evidence the agent reads in ``check_text`` and on every submit, never a gate and never a threshold: many built words are ordinary and fine, and the counts are what lets the agent tell.  What counts as built is structural,
not a cut on counts: ZulMorph analyses the word as a copula on a noun with an auxiliary in front (``u[SC] se[AuxVStem] e[SCSit] yi[CopPre] ... [NStem]``).  A short copula on a noun (uyiphini, ungumuntu)
has no auxiliary and is not mentioned.  A word ZulMorph cannot parse is not seen here (the reflection audit lists those as unparsed).
"""
from __future__ import annotations

import re
from typing import Any, Callable, Iterable, Mapping, Sequence

from .zulu_reflection import is_name_or_figure, plain_word

_MORPHEME = re.compile(r"([A-Za-z']+)(?:\.[0-9\-]+)?\[([A-Za-z]+)\]")
MIN_NOUN_LETTERS = 3

NOTE = ("A noun under a stack of verb prefixes is one long word, and the voice fits every word of a sentence into a fixed length: a long fused word takes more of it and the words beside it are said faster "
        "(heard in prod-w3, w4 and w9: the letters of we-EFF beside \"useyiphini\" were clipped into an echo and the word itself came out as \"you-say-pini\"; \"we-EFF, iphini lemeya\" was clean). "
        "Real text rarely builds such a word. The English's \"now\" or \"is\" is not a reason to keep one: the sentence can say it with the noun in a phrase, or with the short copula, without the stack. "
        "Keep a built word only when real text writes it often (the count shows). The lines give the word without its \"se-\" when that is a word real text writes, the noun alone, and how real text leads into and goes on after the noun.")


def tags(analysis: str) -> list[tuple[str, str]]:
    return [(m.group(1), m.group(2)) for m in _MORPHEME.finditer(analysis)]


def is_built(analysis: str) -> bool:
    """A copula on a noun with an auxiliary in front of it (se-, be-): the stack that is long enough to cost the sentence something."""
    names = {tag for _, tag in tags(analysis)}
    return {"CopPre", "NStem", "AuxVStem"} <= names and "VRoot" not in names


def is_plain_noun(analysis: str) -> bool:
    names = [tag for _, tag in tags(analysis)]
    return bool(names) and names[0] == "NPrePre" and names[-1] == "NStem" and not ({"CopPre", "AuxVStem", "VRoot"} & set(names)) and not any(t.startswith("SC") for t in names)


def is_plain_copula(analysis: str) -> bool:
    """A subject concord and a copula on a noun with no auxiliary in front (uyiphini, kuyiqiniso): what a built word becomes without its ``se-``."""
    names = {tag for _, tag in tags(analysis)}
    return {"CopPre", "NStem"} <= names and not ({"AuxVStem", "VRoot"} & names)


def _without_se_forms(word: str, analyses: Sequence[str]) -> list[str]:
    """The word with its aspect ``se-`` ("now") taken out, one form for each place the letters se sit in it, when ZulMorph reads the aux of the word as ``se``.  Only ``se`` is removed: ``be``/``kwa`` carry
    the past, and a form with the tense changed would say something else."""
    if not any(is_built(a) and ("se", "AuxVStem") in tags(a) for a in analyses):
        return []
    found = []
    start = word.find("se")
    while start != -1:
        form = word[:start] + word[start + 2:]
        if form not in found and len(form) >= MIN_NOUN_LETTERS + 1:
            found.append(form)
        start = word.find("se", start + 1)
    return found


def written(resources: Any, form: str) -> int:
    """How many times the corpora write the form (lexicon-and-text corpus, news web text, other web text)."""
    try:
        st = resources.status(form.lower())
    except Exception:                                                # noqa: BLE001 - a corpus that cannot answer is no evidence
        return 0
    return int(st.get("corpus_count") or 0) + int(st.get("web_news") or 0) + int(st.get("web_other") or 0)


def noun_inside(word: str, analyses: Mapping[str, Sequence[str]]) -> str | None:
    """The longest end of the word that ZulMorph reads as a plain noun with its own prefix (useyiphini -> iphini)."""
    for start in range(1, len(word) - MIN_NOUN_LETTERS + 1):
        tail = word[start:]
        if any(is_plain_noun(a) for a in analyses.get(tail) or ()):
            return tail
    return None


PHRASINGS = 6          # the words that most often follow the noun in real text: enough to show the shape of its phrases, few enough to read at a glance


def phrasings(index: Any, noun: str) -> str:
    """How real text continues the noun (``iphini likamengameli 293, iphini lemeya 82 ...``), or an empty string when there is no index or the noun is never followed by a word."""
    try:
        following = index.followers(noun.lower(), PHRASINGS) if index is not None else []
    except Exception:                                                # noqa: BLE001 - evidence that cannot be built is left out
        return ""
    return ", ".join(f"{noun} {word} {count}" for word, count in following)


def lead_ins(index: Any, noun: str) -> str:
    """How real text leads into the noun (``waba iphini 120, ube iphini 90 ...``): the words writers put before it where the built word put its prefixes.  Empty when there is no index or nothing precedes it."""
    try:
        before = index.preceders(noun.lower(), PHRASINGS) if index is not None and hasattr(index, "preceders") else []
    except Exception:                                                # noqa: BLE001 - evidence that cannot be built is left out
        return ""
    return ", ".join(f"{word} {noun} {count}" for word, count in before)


RARE_BUILT = 20          # a built word the corpora write fewer times than this is one writers almost never build: the finish gate asks the agent to rewrite it or say why it keeps it


def accounted(word: str, choice_points: Any, approach_notes: Any) -> bool:
    """Whether the agent has said why it keeps ``word``: a choice point that names it and gives a reason, or the word in its approach notes.  What it says is for the person reading the run, never judged here."""
    low = str(word).lower()
    if low and low in str(approach_notes or "").lower():
        return True
    for point in choice_points or []:
        if isinstance(point, dict) and str(point.get("why") or "").strip() and low in " ".join(str(point.get(k) or "") for k in ("zulu", "why", "english", "evidence")).lower():
            return True
    return False


def find(text: str, resources: Any, analyse: Callable[[Iterable[str]], Mapping[str, Sequence[str]]] | None = None, index: Any = None) -> list[str]:
    """One line for each built word of the text: the word, the noun in it, how often each is written, and (with the word-pair index) how real text goes on after the noun."""
    return [d["line"] for d in find_detailed(text, resources, analyse, index)]


def find_detailed(text: str, resources: Any, analyse: Callable[[Iterable[str]], Mapping[str, Sequence[str]]] | None = None, index: Any = None) -> list[dict[str, Any]]:
    """``find`` with the numbers: [{word, noun, written, noun_written, line}] for each built word of the text."""
    if analyse is None:
        from .zulu_stems import analyse as stems_analyse

        analyse = stems_analyse
    words = []
    for raw in re.split(r"\s+", str(text or "")):
        word = plain_word(raw).lower()
        if word and not is_name_or_figure(plain_word(raw)) and word not in words:
            words.append(word)
    if not words:
        return []
    first = analyse(words)
    built = [w for w in words if any(is_built(a) for a in first.get(w) or ())]
    if not built:
        return []
    tails = sorted({w[i:] for w in built for i in range(1, len(w) - MIN_NOUN_LETTERS + 1)})
    candidates = {w: _without_se_forms(w, first.get(w) or ()) for w in built}
    second = analyse(sorted(set(tails) | {c for forms in candidates.values() for c in forms}))
    lines = []
    for word in built:
        noun = noun_inside(word, second)
        if noun is None:
            continue
        count, noun_count = written(resources, word), written(resources, noun)
        line = f"“{word}” is the noun “{noun}” with “{word[:len(word) - len(noun)]}” in front: written {count} times in the corpora, the noun alone {noun_count} times"
        plain = next((c for c in candidates.get(word, ()) if any(is_plain_copula(a) for a in second.get(c) or ())), None)
        if plain:
            line += f"; without its “se-” (“now”) the same word is “{plain}”, written {written(resources, plain)} times"
        leads, phrases = lead_ins(index, noun), phrasings(index, noun)
        lines.append({"word": word, "noun": noun, "written": count, "noun_written": noun_count, **({"without_se": plain, "without_se_written": written(resources, plain)} if plain else {}),
                      "line": line + (f"; real text leads into the noun with: {leads}" if leads else "") + (f"; real text goes on after the noun with: {phrases}" if phrases else "")})
    return lines
