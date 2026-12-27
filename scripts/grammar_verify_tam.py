"""Check the tense / aspect / mood builder (src/mathula_tv/zulu_tam.py) against ZulMorph, the Pretorius/Bosch isiZulu morphological analyser.

    scripts/grammar_verify_tam.sh      (runs this in the ZulMorph environment with libfoma preloaded)

For every form, verb root and subject (person or noun class) it builds the word and asks ZulMorph: does it parse at all, and does an analysis carry the tag the
form claims (ya -> LongPres, sa -> ProgPre, zo -> Fut, nga -> Pot, -ile -> VTPerf, a-...-i -> NegPre + VTNeg ...).  A word ZulMorph cannot parse is not
proof of an error (its lexicon lacks some roots), so the report separates 'does not parse' from 'parses without the expected tag' and lists examples.
"""
from __future__ import annotations

import importlib.resources as r
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import zulmorph.zulmorph as zm                                         # noqa: E402
from mathula_tv.zulu_tam import FORMS, conjugate                       # noqa: E402

ROOTS = ["hamb", "khulum", "fund", "sebenz", "thand", "bon", "bhek", "buy", "phind", "nik", "shay", "lung"]
SUBJECTS = ["1ps", "2ps", "1pp", "2pp", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "15"]
EXPECT = {
    "present_long": ["[LongPres]"], "still": ["[ProgPre]"], "already": ["[AuxVStem]", "[ProgPre]"], "future": ["[Fut]"], "perfect": ["[VTPerf]"],
    "potential": ["[Pot]"], "subjunctive": ["[VTSubj]"], "participial": ["[SCPT]", "[SCSit]"], "negative_present": ["[NegPre]", "[VTNeg]"],
    "negative_perfect": ["[NegPre]"], "negative_future": ["[NegPre]"], "ngeke": ["[VTSubj]", "[VTPerf]", "[VT]"], "not_yet": ["[ExclNeg]", "[NegPre]"], "remote_past": ["[SCPT]", "[SC]"],
    "present_short": ["[SC]"],
}

fst = zm.load_fst(str(r.files("zulmorph.res").joinpath("zul.fom")))


def analyse(word: str) -> list[str]:
    out, it = [], fst.apply_up(word)
    while len(out) < 30:
        try:
            out.append(next(it))
        except StopIteration:
            break
    return out


def main() -> int:
    bad = 0
    print(f"{len(ROOTS)} roots x {len(SUBJECTS)} subjects per form\n")
    for form in FORMS:
        total = parsed = tagged = 0
        no_parse: list[str] = []
        wrong_tag: list[tuple[str, str]] = []
        per_subject: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        # the participial concord differs from the indicative only in classes 1, 2, 6 and 9; the other subjects use the indicative concord
        for subj in (["1", "2", "6", "9"] if form.key == "participial" else SUBJECTS):
            for root in ROOTS:
                try:
                    word = conjugate(root, subj, form.key)
                except ValueError:
                    continue                                  # a combination the module says it has no checked form for
                total += 1
                per_subject[subj][1] += 1
                parts = word.split()                                  # 'ngeke ngihambe': every word must parse; the tag is looked for on the last
                if not all(analyse(p) for p in parts):
                    no_parse.append(word)
                    continue
                a = analyse(parts[-1])
                parsed += 1
                if any(any(tag in x for tag in EXPECT[form.key]) for x in a):
                    tagged += 1
                    per_subject[subj][0] += 1
                else:
                    wrong_tag.append((word, a[0]))
        print(f"{form.key:18} parse {parsed / total:6.1%}   expected tag {tagged / total:6.1%}   ({form.pattern})")
        weak = [s for s, (ok, n) in per_subject.items() if ok / n < 0.5]
        if weak:
            print(f"{'':18} weak subjects (under half tagged as expected): {', '.join(weak)}")
        for w in no_parse[:3]:
            print(f"{'':18} no parse: {w}")
        for w, an in wrong_tag[:3]:
            print(f"{'':18} parses, other analysis: {w} -> {an}")
        if tagged / total < 0.6:
            bad += 1
    print(f"\n{bad} form(s) below 60% expected-tag rate")
    return 0


if __name__ == "__main__":
    sys.exit(main())
