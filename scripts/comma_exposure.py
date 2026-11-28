"""How often is a boundary of each kind marked with a comma in real text, and what does the voice do with a comma there?

For every adjacent pair of words (tag before, tag after; class numbers dropped) in the tagged news and the tagged speech transcripts: how many pairs there are, in how many a comma stands between the words, and
so how often writers and transcribers mark that kind of boundary.  Beside it, the pause the voice put at a comma of that class in ``comma_pause_experiment.py`` (median seconds with the comma and without).
If the voice drops commas where speech does not mark a boundary, the two columns move together.  Facts for a person to read: no threshold, no verdict.

    python scripts/comma_exposure.py
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

WORK = Path.home() / "mathula-tv" / "working"


def coarse(tag: str) -> str:
    return re.sub(r"\d+[a-z]?$", "", tag)


def boundary_counts(folder: Path) -> tuple[Counter, Counter, int]:
    tokens = (folder / "tokens.txt").read_text(encoding="utf-8").splitlines()
    tags = (folder / "tags.txt").read_text(encoding="utf-8").splitlines()
    pairs: Counter = Counter()
    commas: Counter = Counter()
    words = 0
    for a, b in zip(tokens, tags):
        ws, ts = a.split(), b.split()
        i = 0
        prev = None                       # the last word that is not punctuation, and whether a comma came after it
        comma = False
        for w, t in zip(ws, ts):
            if t == "PUNC":
                comma = comma or w == ","
                if w != ",":
                    prev, comma = None, False       # a sentence mark or a quote ends the run
                continue
            words += 1
            if prev is not None:
                key = (coarse(prev), coarse(t))
                pairs[key] += 1
                commas[key] += comma
            prev, comma = t, False
    return pairs, commas, words


def main() -> int:
    experiment = json.loads((WORK / "grammar" / "comma_experiment" / "result.json").read_text(encoding="utf-8"))["comma"]
    by_class: dict[str, list[dict]] = {}
    for r in experiment:
        by_class.setdefault(r["class"], []).append(r)
    stats = {}
    for name, folder in (("news", WORK / "grammar" / "tagged_news"), ("speech", WORK / "grammar" / "tagged_speech")):
        if not (folder / "tokens.txt").is_file():
            print(f"{name}: not tagged ({folder})")
            continue
        stats[name] = boundary_counts(folder)
        print(f"{name}: {stats[name][2]} words tagged")
    print("\nclass       | voice: pause with comma / without (s) | comma adds more than 0.1 s | " + " | ".join(f"{n}: pairs, with a comma, share" for n in stats))
    rows = []
    for cls, rs in sorted(by_class.items(), key=lambda kv: -statistics.median(r["pause_with_comma"] - r["pause_without"] for r in kv[1])):
        a, b = cls.split("->")
        with_c = statistics.median(r["pause_with_comma"] for r in rs)
        without = statistics.median(r["pause_without"] for r in rs)
        adds = sum(r["pause_with_comma"] - r["pause_without"] > 0.1 for r in rs)
        cells = []
        shares = {}
        for name, (pairs, commas, _w) in stats.items():
            n, c = pairs[(a, b)], commas[(a, b)]
            shares[name] = c / n if n else 0.0
            cells.append(f"{n:8d} {c:7d} {100 * shares[name]:5.1f}%")
        rows.append((cls, with_c, without, adds, len(rs), shares))
        print(f"{cls:11s} | {with_c:5.2f} / {without:5.2f}                          | {adds} of {len(rs)}                      | " + " | ".join(cells))
    for name in stats:
        xs = [r[5][name] for r in rows]
        ys = [r[1] - r[2] for r in rows]
        ranks = lambda v: [sorted(v).index(x) + sum(1 for y in v if y == x) / 2 - 0.5 for x in v]
        rx, ry = ranks(xs), ranks(ys)
        mx, my = statistics.mean(rx), statistics.mean(ry)
        num = sum((x - mx) * (y - my) for x, y in zip(rx, ry))
        den = (sum((x - mx) ** 2 for x in rx) * sum((y - my) ** 2 for y in ry)) ** 0.5
        print(f"\nrank correlation, {name} comma share of a boundary class vs the pause the voice adds at a comma of that class (12 classes): {num / den if den else float('nan'):+.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
