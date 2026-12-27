"""Check the object-concord and reflexive builder (src/mathula_tv/zulu_object.py) against ZulMorph.

    scripts/grammar_verify_object.sh

Builds verbs with an object concord (every person, every class, the reflexive) in several tense forms from module 2, for consonant-initial and vowel-initial roots, and asks ZulMorph
whether each parses with an object concord and a verb root.  Also checks the subject concord before a vowel-initial root (ngenza, senza, ...), and the absolute pronouns.
"""
from __future__ import annotations

import importlib.resources as r
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import zulmorph.zulmorph as zm                                         # noqa: E402
from mathula_tv.zulu_object import ABSOLUTE_PRONOUNS, join_concord, with_object   # noqa: E402
from mathula_tv.zulu_tam import conjugate, SC                          # noqa: E402

TARGETS = ["1ps", "2ps", "1pp", "2pp", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "14", "15", "refl"]
C_ROOTS = ["thand", "bon", "bhek", "fund", "nik", "phath", "buz", "hlonipha"[:-1]]
V_ROOTS = ["enz", "akh", "and", "ethemb", "ond"]            # regular -a verbs (azi "know" ends in -i, so az + a is not a word)
FORMS = ["present_long", "future", "perfect", "negative_present", "potential"]
fst = zm.load_fst(str(r.files("zulmorph.res").joinpath("zul.fom")))


def analyse(word: str) -> list[str]:
    out, it = [], fst.apply_up(word)
    while len(out) < 30:
        try:
            out.append(next(it))
        except StopIteration:
            break
    return out


def report(label: str, words: list[tuple[str, tuple[str, ...]]], need_any: tuple[str, ...]) -> int:
    parsed = tagged = 0
    no_parse, other = [], []
    for w, need in words:
        a = analyse(w)
        if not a:
            no_parse.append(w)
            continue
        parsed += 1
        if any(all(n in x for n in need) and any(t in x for t in need_any) for x in a):
            tagged += 1
        else:
            other.append((w, a[0]))
    n = len(words)
    print(f"{label:44} parse {parsed / n:6.1%}   expected tags {tagged / n:6.1%}   ({n} words)")
    for w in no_parse[:4]:
        print(f"{'':44} no parse: {w}")
    for w, an in other[:2]:
        print(f"{'':44} other analysis: {w} -> {an}")
    return 0 if tagged / n >= 0.6 else 1


def main() -> int:
    bad = 0
    for label, roots in (("consonant-initial roots", C_ROOTS), ("vowel-initial roots (merge)", V_ROOTS)):
        words = []
        for form in FORMS:
            for tgt in TARGETS:
                for root in roots:
                    words.append((conjugate(with_object(root, tgt), "1pp", form), ("[VRoot]",)))
        bad += report(f"object concord + {label}", words, ("[OC]",))
    # class 1 'mu' for roots without a vowel
    bad += report("class 1 mu- before a vowel-less root", [(conjugate(with_object(r_, "1"), "1ps", "present_long"), ("[VRoot]",)) for r_ in ("dl", "ph")], ("[OC]",))
    # subject concord before a vowel-initial root
    sc_words = []
    for s in ("1ps", "1pp", "2pp", "2", "9", "5", "8", "11", "15", "6"):
        for root in V_ROOTS[:3]:
            sc_words.append((join_concord(SC[s], root) + "a", ("[VRoot]",)))
    bad += report("subject concord + vowel-initial root", sc_words, ("[SC]", "[SCPT]", "[SCSit]"))
    bad += report("absolute pronouns", [(w, ()) for w in ABSOLUTE_PRONOUNS.values()], ("[PronStem]", "[AbsPron]", "[Pron"))
    print(f"\n{bad} group(s) below 60%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
