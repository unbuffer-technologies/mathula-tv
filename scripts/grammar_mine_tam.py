"""Mine the SADiLaR morphologically annotated isiZulu corpus for the verb: tense, aspect, mood and negation markers and the templates they build.

    python scripts/grammar_mine_tam.py

Prints (and writes to working/grammar/tam_table.json) the morpheme forms behind each tense / mood tag with counts, and the most frequent verb templates (the
sequence of tags in a verb, class numbers folded) with real example words.  The grammar module's tense/aspect/mood section is written from this, not from memory.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

CORPUS = (Path.home() / "mathula-tv" / "working" / "resources" / "grammar" / "sadilar_morph_annotated_zulu"
          / "SADII-Ext.MorphDataNCHLTConverted.Final.2023-08-31.zu.txt")
OUT = Path.home() / "mathula-tv" / "working" / "grammar" / "tam_table.json"
MORPH = re.compile(r"(?:^|-)([^\[\]-]*)((?:\[[^\]]+\])+)")
EXT = {"ApplExt", "CausExt", "PassExt", "NeutExt", "RecipExt", "IntensExt", "ComplExt", "RIntrans", "RTrans", "Intrans"}
TAM = {"Pres", "Perf", "Fut", "Pot", "ProgPre", "AuxVStem", "NegPre", "ExclNeg", "Past", "NPas", "ImpPre", "ReflPre", "Interrog", "VCop", "CopPre",
       "HortPre", "NegSuf", "InterrogSuf", "RelSuf", "PreLoc-s"}


def fold(tag: str) -> str:
    tag = re.sub(r"^(SC|OC)(\d+[a-z]?|1ps|1pp|2ps|2pp)$", r"\1", tag)
    return "Ext" if tag in EXT else tag


def main() -> None:
    toks = []
    for line in CORPUS.read_text(encoding="utf-8", errors="replace").split("\n"):
        if "\t" in line:
            tok, ana = line.split("\t", 1)
            toks.append((tok.lower(), [(m.group(1).lower(), re.findall(r"\[([^\]]+)\]", m.group(2))) for m in MORPH.finditer(ana)]))

    forms: dict[str, Counter] = defaultdict(Counter)
    for tok, morphs in toks:
        for form, tags in morphs:
            for t in tags:
                if t in TAM or t == "VerbTerm":
                    forms[t][form] += 1
    print("== markers (form: count)")
    for t in sorted(forms, key=lambda x: -sum(forms[x].values())):
        print(f"  {t:12} {sum(forms[t].values()):>6}  " + "  ".join(f"{f or '(none)'}:{n}" for f, n in forms[t].most_common(8)))

    patterns: dict[str, Counter] = defaultdict(Counter)
    examples: dict[str, list[str]] = defaultdict(list)
    for tok, morphs in toks:
        tags = [t[0] for _, t in morphs]
        if "VRoot" not in tags or re.search(r"[-\d]", tok):
            continue
        parts = []
        for form, ts in morphs:
            t = fold(ts[0])
            if t in TAM or t == "VerbTerm":
                parts.append(f"{t}={form}")
            else:
                parts.append(t)
        pat = " ".join(parts)
        patterns[pat][tok] += 1
        if len(examples[pat]) < 4 and tok not in examples[pat]:
            examples[pat].append(tok)
    print(f"\n== verb templates: {len(patterns)} distinct, {sum(sum(c.values()) for c in patterns.values())} verb tokens")
    ranked = sorted(patterns.items(), key=lambda kv: -sum(kv[1].values()))
    for pat, c in ranked[:45]:
        print(f"  {sum(c.values()):>5}  {pat}   e.g. {', '.join(examples[pat])}")

    OUT.write_text(json.dumps({"markers": {t: forms[t].most_common(12) for t in forms},
                               "templates": [{"template": p, "count": sum(c.values()), "examples": examples[p]} for p, c in ranked[:150]]},
                              ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
