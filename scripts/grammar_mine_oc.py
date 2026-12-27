"""Mine real isiZulu news (ZulMorph analyses of 113 k word forms, token-weighted) for object concords and the reflexive.

    python scripts/grammar_mine_oc.py

Reports: the object-concord form for each person and noun class; the class 1 alternation (m / mu / wu) by what the root starts with; what happens where an object
concord meets a vowel-initial root (ku + azi -> kwazi); where the reflexive zi- and the object concord sit among the tense markers.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path

W = Path.home() / "mathula-tv" / "working"
ana: dict[str, str] = {}
for line in (W / "grammar" / "census_results.tsv").read_text(encoding="utf-8").split("\n"):
    p = line.split("\t")
    if len(p) == 3 and p[2]:
        ana[p[1]] = p[2]
R = W / "resources" / "attestation"
text = (R / "web" / "web_news.txt").read_text(encoding="utf-8") + "\n" + "\n".join(
    l.split("\t", 3)[-1] for l in (R / "crawl" / "isolezwe.tsv").read_text(encoding="utf-8").splitlines())
counts = Counter(w.lower() for w in re.findall(r"[A-Za-z]+", text))
MORPH = re.compile(r"([^\[\]]*)((?:\[[^\]]+\])+)")


def morphs(a: str) -> list[tuple[str, list[str]]]:
    """(form, tags). ZulMorph writes the class as a second bracket (ba[OC][2]); fold it into the tag (OC2) as the annotated corpus does."""
    out = []
    for m in MORPH.finditer(a):
        tags = re.findall(r"\[([^\]]+)\]", m.group(2))
        if len(tags) > 1 and tags[0] in ("SC", "OC", "RC", "PC", "AC", "QC", "SCPT", "SCSit", "RCPT") and re.fullmatch(r"\d+[a-z]?|1ps|1pp|2ps|2pp", tags[1]):
            tags = [tags[0] + tags[1]] + tags[2:]
        out.append((m.group(1), tags))
    return out


oc_forms: dict[str, Counter] = defaultdict(Counter)
class1_by_root: dict[str, Counter] = defaultdict(Counter)
glide: dict[tuple[str, str], Counter] = defaultdict(Counter)
glide_ex: dict[tuple[str, str, str], list[str]] = defaultdict(list)
position: Counter = Counter()
pos_ex: dict[str, list[str]] = defaultdict(list)
refl: Counter = Counter()
refl_ex: dict[str, list[str]] = defaultdict(list)

for w, a in ana.items():
    n = counts.get(w, 0)
    if not n:
        continue
    ms = morphs(a)
    tags = [t[0] for _, t in ms]
    if "VRoot" not in tags:
        continue
    r0 = tags.index("VRoot")
    root = ms[r0][0]
    for i, (f, t) in enumerate(ms):
        m = re.fullmatch(r"OC(\d+[a-z]?|1ps|1pp|2ps|2pp)", t[0])
        if not m:
            continue
        cls = m.group(1)
        oc_forms[cls][f] += n
        if i + 1 == r0 and cls == "1":
            kind = "vowel" if root[:1] in "aeiou" else ("monosyllable" if len(re.findall(r"[aeiou]", root)) <= 1 else "consonant, longer")
            class1_by_root[kind][f] += n
        if i + 1 == r0 and root[:1] in "aeiou" and f:
            under = "".join(x for x, _ in ms)
            j = 0
            while j < min(len(under), len(w)) and under[j] == w[j]:
                j += 1
            # the letters of the concord + root start as written
            start_u = f + root[:2]
            k = w.find(f[:1])
            written = w[len(w) - len(under[under.index(f + root):]) :][: len(f) + 2] if (f + root) in under else ""
            key = (cls, f)
            glide[key][written[: len(f) + 1]] += n
            if len(glide_ex[(cls, f, written[: len(f) + 1])]) < 2:
                glide_ex[(cls, f, written[: len(f) + 1])].append(w)
        seq = " ".join(t[0] if re.fullmatch(r"(Fut|Pot|ProgPre|AuxVStem|NegPre|ExclNeg|Pres|ReflPre|LongPres|Past)", t[0]) else
                       ("SC" if re.fullmatch(r"SC[^T]*", t[0]) or t[0] in ("SCPT", "SCSit") else ("OC" if t[0].startswith("OC") else t[0])) for _, t in ms[: r0 + 1])
        position[seq] += n
        if len(pos_ex[seq]) < 3:
            pos_ex[seq].append(w)
    if "ReflPre" in tags:
        seq = " ".join(t[0] if re.fullmatch(r"(Fut|Pot|ProgPre|AuxVStem|NegPre|ExclNeg|Pres|ReflPre|LongPres|Past)", t[0]) else
                       ("SC" if t[0].startswith("SC") else ("OC" if t[0].startswith("OC") else t[0])) for _, t in ms[: r0 + 1])
        refl[seq] += n
        if len(refl_ex[seq]) < 3:
            refl_ex[seq].append(w)

print("== object concord forms (news tokens)")
for cls in ["1ps", "2ps", "1pp", "2pp", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "14", "15", "16", "17"]:
    c = oc_forms.get(cls)
    if c:
        print(f"  {cls:>4} {sum(c.values()):>7}  " + "  ".join(f"{f or '(none)'}:{n}" for f, n in c.most_common(5)))
print("\n== class 1 object concord by what the root is")
for kind, c in class1_by_root.items():
    print(f"  {kind:20} " + "  ".join(f"{f}:{n}" for f, n in c.most_common(4)))
print("\n== object concord + vowel-initial root: how the written word begins (concord form -> written start)")
for (cls, f), c in sorted(glide.items(), key=lambda kv: -sum(kv[1].values()))[:14]:
    print(f"  OC{cls:<4} {f!r:>6}: " + "  ".join(f"{s!r}:{n} e.g. {glide_ex[(cls, f, s)][0]}" for s, n in c.most_common(3)))
print("\n== where the object concord sits (tags before the root)")
for seq, n in position.most_common(14):
    print(f"  {n:>7}  {seq}   e.g. {', '.join(pos_ex[seq])}")
print("\n== reflexive zi-")
print(f"  {sum(refl.values())} tokens")
for seq, n in refl.most_common(10):
    print(f"  {n:>7}  {seq}   e.g. {', '.join(refl_ex[seq])}")
