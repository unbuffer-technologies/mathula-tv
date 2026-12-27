"""Check the verb-extension builder (src/mathula_tv/zulu_extensions.py) against ZulMorph.

    scripts/grammar_verify_extensions.sh

Builds ngi- + root + extensions + ending for many roots and extension stacks, and asks ZulMorph whether each parses with the expected extension tags.  It also builds the
UNSOFTENED passives of labial-final roots (khulumwa, bambwa ...), which the module says are not isiZulu, and reports how many ZulMorph nevertheless accepts as a passive.
"""
from __future__ import annotations

import importlib.resources as r
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import zulmorph.zulmorph as zm                                         # noqa: E402
from mathula_tv.zulu_extensions import extend                          # noqa: E402

PLAIN_ROOTS = ["fund", "thand", "bon", "bhek", "buy", "lung", "shay", "sebenz", "hlal", "dl", "vum", "nik"]
TAG = {"caus": "CausExt", "appl": "ApplExt", "recip": "RecipExt", "neut": "NeutExt", "pass": "PassExt", "intens": "IntensExt"}
STACKS = [["caus"], ["appl"], ["recip"], ["neut"], ["pass"], ["caus", "pass"], ["appl", "pass"], ["caus", "recip"], ["appl", "recip"],
          ["caus", "appl"], ["caus", "appl", "pass"], ["appl", "neut"]]
SOFT = [("bop", "boshwa", "bopwa"), ("khulum", "khulunywa", "khulumwa"), ("bamb", "banjwa", "bambwa"), ("gweb", "gwetshwa", "gwebwa"), ("gubh", "gujwa", "gubhwa"),
        ("thum", "thunywa", "thumwa"), ("hlamb", "hlanjwa", "hlambwa"), ("lamb", "lanjwa", "lambwa"), ("hleph", "hleshwa", "hlephwa")]
fst = zm.load_fst(str(r.files("zulmorph.res").joinpath("zul.fom")))


def analyse(word: str) -> list[str]:
    out, it = [], fst.apply_up(word)
    while len(out) < 30:
        try:
            out.append(next(it))
        except StopIteration:
            break
    return out


def report(label: str, words: list[tuple[str, list[str]]]) -> int:
    parsed = tagged = 0
    no_parse, other = [], []
    for w, need in words:
        a = analyse(w)
        if not a:
            no_parse.append(w)
            continue
        parsed += 1
        if any(all(f"[{n}]" in x for n in need) for x in a):
            tagged += 1
        else:
            other.append((w, a[0]))
    n = len(words)
    print(f"{label:38} parse {parsed / n:6.1%}   expected tags {tagged / n:6.1%}   ({n} words)")
    for w in no_parse[:3]:
        print(f"{'':38} no parse: {w}")
    for w, an in other[:2]:
        print(f"{'':38} other analysis: {w} -> {an}")
    return 0 if tagged / n >= 0.6 else 1


def main() -> int:
    bad = 0
    for stack in STACKS:
        words = [("ngi" + extend(root, stack), [TAG[e] for e in stack]) for root in PLAIN_ROOTS]
        bad += report("+".join(stack), words)
    bad += report("passive with the labial softened", [("u" + extend(root, ["pass"]), ["PassExt"]) for root, _, _ in SOFT])
    stacked = [("u" + extend(root, stack), ["PassExt"] + [TAG[e] for e in stack[:-1]]) for root in ("vum", "thum", "hamb", "khomb", "xhum", "bamb")
               for stack in (["appl", "pass"], ["caus", "pass"])]
    bad += report("softened root + extension + passive", stacked)
    accepted = [w for _, _, w in SOFT if any("[PassExt]" in x for x in analyse("u" + w))]
    print(f"{'unsoftened forms (not written)':38} ZulMorph still reads {len(accepted)}/{len(SOFT)} as passives ({', '.join('u' + w for w in accepted)}): it is permissive here;"
          " the news counts (2,697 softened, 1 unsoftened) are the evidence")
    vowel = [("kw" + extend(r_, ["pass"]), ["PassExt"]) for r_ in ("enz", "akh", "az", "eng", "and")]
    bad += report("vowel-initial root passive (-iw-)", vowel)
    perfect = [("ngi" + extend(r_, ["recip"], ending="ile"), ["RecipExt"]) for r_ in ("hluk", "bhek", "ngen", "hlangan", "xhum")]
    bad += report("reciprocal perfect (-ene)", perfect)
    print(f"\n{bad} group(s) below 60%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
