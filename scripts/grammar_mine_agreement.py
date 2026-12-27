"""Mine the SADiLaR morphologically annotated isiZulu corpus (45,933 tokens, linguist-checked) for noun-class agreement.

    python scripts/grammar_mine_agreement.py

Writes working/grammar/agreement_table.json: for every noun class and agreement family (subject / object / possessive / relative / adjectival / quantitative
concord, demonstrative, pronoun stem, noun pre-prefix and basic prefix) the morpheme forms the annotators wrote, with counts and example tokens; and how the
final vowel of a prefix merges with the first vowel of the word that follows (the hiatus rules), counted from the tokens themselves.
Everything the grammar module states about agreement comes from this table, not from memory.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

GRAMMAR = Path.home() / "mathula-tv" / "working" / "resources" / "grammar" / "sadilar_morph_annotated_zulu"
CORPUS = GRAMMAR / "SADII-Ext.MorphDataNCHLTConverted.Final.2023-08-31.zu.txt"
OUT = Path.home() / "mathula-tv" / "working" / "grammar" / "agreement_table.json"
MORPH = re.compile(r"(?:^|-)([^\[\]-]*)((?:\[[^\]]+\])+)")        # a morpheme may carry several tags, e.g. lo[Dem1][Pos1]
FAMILIES = ("SC", "OC", "PossConc", "RelConc", "AdjPref", "QuantConc", "Dem", "PronStem", "AbsPron", "NPrePre", "BPre", "DemCop", "PossPron")
CLASS = re.compile(r"^(" + "|".join(FAMILIES) + r")(\d+[a-z]?|1ps|1pp|2ps|2pp)$")
CLASS_ORDER = ["1", "1a", "2", "2a", "3", "4", "5", "6", "7", "8", "9", "10", "11", "14", "15", "16", "17", "1ps", "1pp", "2ps", "2pp"]


def parse(analysis: str) -> list[tuple[str, str]]:
    """(form, first tag) per morpheme."""
    return [(m.group(1).lower(), re.findall(r"\[([^\]]+)\]", m.group(2))[0]) for m in MORPH.finditer(analysis)]


def parse_stacked(analysis: str) -> list[tuple[str, list[str]]]:
    return [(m.group(1).lower(), re.findall(r"\[([^\]]+)\]", m.group(2))) for m in MORPH.finditer(analysis)]


def main() -> None:
    tokens: list[tuple[str, list[tuple[str, str]]]] = []
    demonstratives: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    for line in CORPUS.read_text(encoding="utf-8", errors="replace").split("\n"):
        if "\t" in line:
            tok, ana = line.split("\t", 1)
            tokens.append((tok, parse(ana)))
            for form, tags in parse_stacked(ana):                       # demonstratives: the class tag and the position tag sit on one morpheme
                dem = next((re.fullmatch(r"Dem(\d+[a-z]?)", t) for t in tags if t.startswith("Dem")), None)
                pos = next((t for t in tags if t in ("Pos1", "Pos2", "Pos3")), None)
                if dem and pos:
                    demonstratives[dem.group(1)][pos][tok.lower()] += 1
    print(f"{len(tokens)} annotated tokens")

    forms: dict[str, dict[str, Counter]] = {f: defaultdict(Counter) for f in FAMILIES}
    examples: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for tok, morphs in tokens:
        for form, tag in morphs:
            m = CLASS.match(tag)
            if m:
                fam, cls = m.groups()
                forms[fam][cls][form] += 1
                if len(examples[(fam, cls, form)]) < 3 and tok.lower() not in examples[(fam, cls, form)]:
                    examples[(fam, cls, form)].append(tok.lower())

    # how the end of a prefix and the start of what follows merge at the junction, counted from the tokens
    junction: dict[str, dict[str, Counter]] = {k: defaultdict(Counter) for k in ("PossConc", "AdvPre", "CopPre", "RelConc", "SC")}
    junction_examples: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for tok, morphs in tokens:
        low = tok.lower()
        for i in range(len(morphs) - 1):
            form, tag = morphs[i]
            fam = CLASS.match(tag).group(1) if CLASS.match(tag) else tag
            if fam not in junction or not form or form[-1] not in "aeiou":
                continue
            nxt_form, nxt_tag = morphs[i + 1]
            if not nxt_form or nxt_form[0] not in "aeiou" or not nxt_tag.startswith(("NPrePre", "NPre", "Pos", "Abs", "Pron", "Dem", "Adj", "Quant", "RelConc", "SC")):
                continue
            # only when this prefix opens the token, so that what comes before it cannot have changed it
            if i != 0 or not low.startswith(form[:-1]):
                continue
            rest = "".join(f for f, _ in morphs[i + 2:]) if True else ""
            underlying_after = nxt_form[1:] + rest
            if not low.endswith(underlying_after):
                continue
            merged = low[len(form) - 1: len(low) - len(underlying_after)]
            key = f"{form[-1]}+{nxt_form[0]}"
            junction[fam][key][merged] += 1
            if len(junction_examples[(fam, key, merged)]) < 3:
                junction_examples[(fam, key, merged)].append(low)

    table = {"tokens": len(tokens), "families": {}, "junction": {}, "demonstrative_by_position": {
        cls: {pos: c.most_common(4) for pos, c in sorted(by_pos.items())} for cls, by_pos in demonstratives.items()}}
    for fam in FAMILIES:
        table["families"][fam] = {}
        for cls in sorted(forms[fam], key=lambda c: CLASS_ORDER.index(c) if c in CLASS_ORDER else 99):
            top = forms[fam][cls].most_common(6)
            table["families"][fam][cls] = [
                {"form": f, "count": n, "examples": examples[(fam, cls, f)]} for f, n in top]
    for fam, keys in junction.items():
        table["junction"][fam] = {k: [{"merged": mg, "count": n, "examples": junction_examples[(fam, k, mg)]} for mg, n in c.most_common(4)]
                                  for k, c in sorted(keys.items())}
    OUT.write_text(json.dumps(table, ensure_ascii=False, indent=1), encoding="utf-8")

    for fam in FAMILIES:
        print(f"\n== {fam}")
        for cls, rows in table["families"][fam].items():
            print(f"  {cls:>4}: " + "   ".join(f"{r['form']}({r['count']})" for r in rows[:4]))
    print("\n== demonstratives by class and position (Pos1 near, Pos2 medial, Pos3 far)")
    for cls in sorted(table["demonstrative_by_position"], key=lambda c: CLASS_ORDER.index(c) if c in CLASS_ORDER else 99):
        print(f"  {cls:>4}: " + "   ".join(f"{pos} " + ", ".join(f"{w}({n})" for w, n in rows[:3]) for pos, rows in table["demonstrative_by_position"][cls].items()))
    print("\n== junction (end of prefix + start of next word -> what is written)")
    for fam, keys in table["junction"].items():
        print(f"  {fam}")
        for k, rows in keys.items():
            print(f"    {k}: " + "   ".join(f"{r['merged'] or '(nothing)'}({r['count']}) e.g. {r['examples'][0]}" for r in rows))


if __name__ == "__main__":
    main()
