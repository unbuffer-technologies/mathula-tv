"""Check the relative-clause builder (src/mathula_tv/zulu_relative.py) against ZulMorph.

    scripts/grammar_verify_relative.sh

For each form, verb root and antecedent class (and, for object-type relatives, person subject) it builds the word and asks ZulMorph whether it parses and carries
a relative concord (RC / RCPT) or, where the surface is the same, the situative concord (e- and a- forms are ambiguous), with -yo tagged RelSuf where claimed.
"""
from __future__ import annotations

import importlib.resources as r
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import zulmorph.zulmorph as zm                                         # noqa: E402
from mathula_tv.zulu_relative import ORDER, relative                   # noqa: E402

ROOTS = ["sebenz", "hamb", "khulum", "fund", "thand", "bon", "bhek", "buy", "phind", "nik", "shay", "lung"]
CLASSES = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "14", "15"]
PERSONS = ["1ps", "1pp", "2pp"]
RC_TAGS = ("[RC]", "[RCPT]", "[SCSit]")
fst = zm.load_fst(str(r.files("zulmorph.res").joinpath("zul.fom")))


def analyse(word: str) -> list[str]:
    out, it = [], fst.apply_up(word)
    while len(out) < 30:
        try:
            out.append(next(it))
        except StopIteration:
            break
    return out


def check(label: str, words: list[tuple[str, str]], need: tuple[str, ...]) -> int:
    parsed = tagged = 0
    no_parse, other = [], []
    for subj, w in words:
        a = analyse(w)
        if not a:
            no_parse.append(w)
            continue
        parsed += 1
        if any(any(t in x for t in RC_TAGS) and all(n in x for n in need) for x in a):
            tagged += 1
        else:
            other.append((w, a[0]))
    n = len(words)
    print(f"{label:34} parse {parsed / n:6.1%}   relative tag {tagged / n:6.1%}   ({n} words)")
    for w in no_parse[:3]:
        print(f"{'':34} no parse: {w}")
    for w, an in other[:3]:
        print(f"{'':34} parses, other analysis: {w} -> {an}")
    return 0 if tagged / n >= 0.6 else 1


def main() -> int:
    bad = 0
    need = {"present_yo": ("[RelSuf]",), "future": ("[Fut]",), "still": ("[ProgPre]",), "negative": ("[NegPre]",), "perfect": ("[VTPerf]",)}
    for form in ORDER:
        words = []
        for cls in CLASSES:
            for root in ROOTS:
                try:
                    words.append((cls, relative(root, cls, form)))
                except ValueError:
                    pass
        if words:
            bad += check(f"subject relative, {form}", words, need.get(form, ()))
    for form in ("present", "present_yo", "perfect", "negative"):
        words = [(p, relative(root, "9", form, subject=p)) for p in PERSONS for root in ROOTS]
        bad += check(f"person subject (engi-, esi-, eni-), {form}", words, need.get(form, ()))
    words = [(p, relative(root, "9", "present_yo", subject=p, oc=oc)) for p in PERSONS for root in ROOTS for oc in ("yi", "ba", "zi")]
    bad += check("person subject + object concord", words, ("[OC]", "[RelSuf]"))
    print(f"\n{bad} group(s) below 60%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
