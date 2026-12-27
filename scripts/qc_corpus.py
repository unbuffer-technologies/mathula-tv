"""The Zulu corpus for quality control by hand: how often Zulu news writes a wording, with example sentences, and how professional translators wrote an English phrase.

    python scripts/qc_corpus.py "regex for isiZulu" ... [--en "english phrase" ...]

News text only (working/resources/attestation/web/web_news.txt) and the translation pairs (human_translations).  A count of nothing is not proof a form is wrong: isiZulu inflects, so ask by stem.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

SHOWN = 2


def main(argv: list[str]) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cut = argv.index("--en") if "--en" in argv else len(argv)
    patterns, english = argv[:cut], argv[cut + 1:]
    compiled = [re.compile(p, re.IGNORECASE) for p in patterns]
    counts, examples = [0] * len(patterns), [[] for _ in patterns]
    with open("working/resources/attestation/web/web_news.txt", encoding="utf-8", errors="ignore") as news:
        for line in news:
            for n, pattern in enumerate(compiled):
                if pattern.search(line) is None:
                    continue
                for sentence in re.split(r"(?<=[.?!])\s+", line):
                    if pattern.search(sentence):
                        counts[n] += 1
                        if len(examples[n]) < SHOWN and len(sentence) < 230:
                            examples[n].append(sentence.strip())
    for pattern, count, shown in zip(patterns, counts, examples):
        print(f"{pattern}: {count} news sentences")
        for sentence in shown:
            print(f"    {sentence}")
    if english:
        from mathula_tv.human_translations import PairsDB

        pairs = PairsDB(Path("working/resources/grammar/human_pairs.sqlite"))
        for phrase in english:
            print(f"EN '{phrase}': {pairs.lookup(phrase, limit=4)}"[:900])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
