"""Check the numeral builder (src/mathula_tv/zulu_numerals.py) two ways.

    scripts/grammar_verify_numerals.sh

1. ZulMorph: does every word of every generated phrase parse?
2. The news: does the phrase (or its first two words) occur in 8.4 million words of isiZulu news?  Also the few places where two spellings compete
   (ngama- or yi- with a plural number of tens; the paper's forms against the renderer's).
"""
from __future__ import annotations

import importlib.resources as r
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import zulmorph.zulmorph as zm                                         # noqa: E402
from mathula_tv.zulu_numerals import AGREEMENT_CLASSES, cardinal       # noqa: E402

W = Path.home() / "mathula-tv" / "working" / "resources" / "attestation"
text = (W / "web" / "web_news.txt").read_text(encoding="utf-8") + "\n" + "\n".join(
    l.split("\t", 3)[-1] for l in (W / "crawl" / "isolezwe.tsv").read_text(encoding="utf-8").splitlines())
words = re.findall(r"[a-z]+", text.lower())
unigram = Counter(words)
bigram = Counter(zip(words, words[1:]))
fst = zm.load_fst(str(r.files("zulmorph.res").joinpath("zul.fom")))
NUMBERS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 15, 20, 21, 25, 30, 50, 60, 100, 101, 105, 200, 500, 1000, 1005, 2000, 2500, 5000, 9999]


def parses(word: str) -> bool:
    found = False
    for seen, _ in enumerate(fst.apply_up(word), 1):          # read the analyses out: an abandoned iterator keeps about 3.4 MB (measured), a read-out one 23 KB
        found = True
        if seen >= 200:
            break
    return found


def attested(phrase: str) -> int:
    ws = phrase.split()
    if len(ws) == 1:
        return unigram[ws[0]]
    return bigram[(ws[0], ws[1])]


def main() -> int:
    print("== 1. ZulMorph: every word of every phrase")
    tokens = Counter()
    for cls in (*AGREEMENT_CLASSES, None):
        for n in NUMBERS:
            for t in cardinal(n, cls).split():
                tokens[t] += 1
    ok = [t for t in tokens if parses(t)]
    bad = sorted(t for t in tokens if t not in ok)
    print(f"  {len(ok)}/{len(tokens)} distinct words parse ({len(ok) / len(tokens):.1%})")
    print(f"  not parsed: {bad[:40]}")

    print("\n== 2. the news: is the phrase (or its first two words) written?")
    for cls in (*AGREEMENT_CLASSES, None):
        seen = tot = 0
        missing = []
        for n in NUMBERS:
            ph = cardinal(n, cls)
            c = attested(ph)
            tot += 1
            seen += c > 0
            if not c:
                missing.append(f"{n}:{ph.split()[0]}")
        label = f"class {cls}" if cls else "no agreement"
        print(f"  {label:13} {seen}/{tot} attested   missing: {', '.join(missing[:9])}")
    print("\n  small numbers, count of the written word (class: 2 3 4 5):")
    for cls in AGREEMENT_CLASSES:
        print(f"   class {cls:>2}: " + "   ".join(f"{cardinal(n, cls)}={unigram[cardinal(n, cls)]}" for n in (2, 3, 4, 5, 6, 10)))

    print("\n== 3. competing spellings")
    pairs = [
        ("plural tens with 6-9, class 8/10: ngama- or yi-", "ezingamashumi ayisi", "eziyishumi ayisi"),
        ("plural tens with 2-5, class 8/10", "ezingamashumi ama", "eziyishumi ama"),
        ("plural tens with 2-5, class 2", "abangamashumi ama", "abayishumi ama"),
        ("plural tens with 2-5, class 6", "angamashumi ama", "ayishumi ama"),
        ("plural hundreds, no agreement", "amakhulu ama", "ikhulu ama"),
        ("the paper's 5 (nanhlanu) against the renderer's (nesihlanu)", "nanhlanu", "nesihlanu"),
    ]
    for label, a, b in pairs:
        ca = len(re.findall(r"\b" + a, text.lower()))
        cb = len(re.findall(r"\b" + b, text.lower()))
        print(f"  {label:62} {a!r}: {ca:>5}    {b!r}: {cb:>5}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
