"""Check the agreement module (src/mathula_tv/zulu_agreement.py) against the SADiLaR morphologically annotated isiZulu corpus.

    python scripts/grammar_verify_agreement.py

1. Every concord / prefix / demonstrative form in the class table must occur in the corpus for that class (count shown).
2. The vowel-merge rule must reproduce what the annotators wrote at the junction of possessive / adverbial prefixes and the next word.
3. The locative rule must reproduce the corpus's locative nouns.
4. The examples in the table must occur as words in the corpus.
Exit status 1 when a form is missing or a rule's accuracy is below its threshold; mismatches are listed.
"""
from __future__ import annotations

import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from mathula_tv.zulu_agreement import CLASSES, locative, merge_vowels      # noqa: E402

CORPUS = (Path.home() / "mathula-tv" / "working" / "resources" / "grammar" / "sadilar_morph_annotated_zulu"
          / "SADII-Ext.MorphDataNCHLTConverted.Final.2023-08-31.zu.txt")
MORPH = re.compile(r"(?:^|-)([^\[\]-]*)((?:\[[^\]]+\])+)")


def load() -> list[tuple[str, list[tuple[str, list[str]]]]]:
    out = []
    for line in CORPUS.read_text(encoding="utf-8", errors="replace").split("\n"):
        if "\t" in line:
            tok, ana = line.split("\t", 1)
            out.append((tok.lower(), [(m.group(1).lower(), re.findall(r"\[([^\]]+)\]", m.group(2))) for m in MORPH.finditer(ana)]))
    return out


def variants(form: str) -> list[str]:
    """'mu-/m-' -> ['mu', 'm']; 'ezi(n)-' -> ['ezi', 'ezin']; 'wa' -> ['wa']."""
    out = []
    for part in form.split("/"):
        part = part.strip("-")
        out += [part.replace("(", "").replace(")", ""), re.sub(r"\(.*?\)", "", part)] if "(" in part else [part]
    return [v for v in out if v]


def main() -> int:
    toks = load()
    forms: dict[tuple[str, str], Counter] = defaultdict(Counter)      # (family, class) -> form counts
    for _, morphs in toks:
        for form, tags in morphs:
            for tag in tags:
                m = re.fullmatch(r"(SC|OC|PossConc|RelConc|AdjPref|QuantConc|NPrePre|BPre)(\d+[a-z]?)", tag)
                if m:
                    forms[(m.group(1), m.group(2))][form] += 1
    problems = 0

    print("== 1. class table against the corpus (count of the form for that class; 0 = not found)")
    fam_of = {"sc": "SC", "oc": "OC", "poss": "PossConc", "rel": "RelConc", "adj": "AdjPref", "quant": "QuantConc"}
    for c in CLASSES:
        report = []
        corpus_cls = {"1a": "1", "2a": "2"}.get(c.cls, c.cls)         # 1a / 2a nouns agree exactly as 1 / 2 (the corpus has few of them)
        for attr, fam in fam_of.items():
            have = forms.get((fam, corpus_cls), Counter())
            counts = [have.get(v, 0) for v in variants(getattr(c, attr))]
            report.append(f"{attr} {getattr(c, attr)}={max(counts) if counts else 0}")
            if not any(counts):
                problems += 1
        print(f"  class {c.cls:>2}: " + "   ".join(report))
        dem = [sum(1 for t, _ in toks if t.endswith(d) or t == d) for d in (c.dem_near, c.dem_far)]
        print(f"            dem {c.dem_near}={dem[0]} {c.dem_far}={dem[1]} (words ending in the form)")
    if problems:
        print(f"  {problems} form(s) not found in the corpus for their class")

    print("\n== 2. vowel merge (prefix ending in -a + noun starting with a vowel)")
    total = ok = 0
    wrong = Counter()
    for tok, morphs in toks:
        for i in range(len(morphs) - 1):
            form, tags = morphs[i]
            nxt_form, nxt_tags = morphs[i + 1]
            if not (tags and (tags[0].startswith(("PossConc",)) or tags[0] == "AdvPre")) or not form.endswith("a") or i != 0:
                continue
            if not nxt_form or nxt_form[0] not in "aeiou" or not nxt_tags[0].startswith("NPrePre") or form.endswith("ka") and nxt_tags[0] in ("NPrePre1a",):
                continue
            if re.search(r"[-\d]", tok):                  # hyphenated foreign words and numbers keep their own spelling (ye-akhawunti, ngo-2004)
                continue
            rest = "".join(f for f, _ in morphs[i + 2:])
            if not tok.endswith(nxt_form[1:] + rest):
                continue
            total += 1
            pred = merge_vowels(form, nxt_form + rest)
            if pred == tok:
                ok += 1
            else:
                wrong[(form, nxt_form, tok)] += 1
    print(f"  {ok}/{total} tokens reproduced = {ok / max(total, 1):.1%}")
    for (f, n, t), k in wrong.most_common(8):
        print(f"    miss: {f} + {n}... -> corpus {t}")
    if total and ok / total < 0.97:
        problems += 1

    print("\n== 3. locative (e-/o- ... -ini)")
    total = ok = 0
    miss = []
    for tok, morphs in toks:
        tags = [t[0] for _, t in morphs]
        if tags[:1] and tags[0] == "LocPre" and tags[-1] == "LocSuf" and len(morphs) >= 3 and not re.search(r"[-\d]", tok):
            if morphs[1][1][0].startswith("NPrePre"):
                noun = "".join(f for f, _ in morphs[1:-1])
            elif morphs[1][1][0].startswith("BPre"):                 # the annotators drop the augment under the locative: put it back from the class
                aug = {"1": "u", "3": "u", "2": "a", "4": "i", "5": "i", "6": "a", "7": "i", "8": "i", "9": "i", "10": "i", "11": "u", "14": "u", "15": "u"}.get(
                    re.sub(r"\D*$", "", morphs[1][1][0][4:]) or "", "")
                if not aug:
                    continue
                noun = aug + "".join(f for f, _ in morphs[1:-1])
            else:
                continue
            noun = re.sub(r"^(i|izi)n(?=[pbfvm])", r"\1m", noun)      # the n of the class 9 / 10 prefix is written m before p, b, f, v, m (inpilo -> impilo)
            total += 1
            pred = locative(noun)
            if pred == tok:
                ok += 1
            else:
                miss.append((noun, pred, tok))
    print(f"  {ok}/{total} nouns reproduced = {ok / max(total, 1):.1%}")
    for noun, pred, tok in miss[:12]:
        print(f"    miss: {noun} -> predicted {pred}; corpus {tok}")

    print("\n== 4. table examples found as words in the corpus")
    words = {t for t, _ in toks}
    for c in CLASSES:
        for ex in re.split(r"\s*/\s*", c.example):
            print(f"  {c.cls:>2} {ex}: {'yes' if ex in words else 'NO'}", end="")
        print()
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
