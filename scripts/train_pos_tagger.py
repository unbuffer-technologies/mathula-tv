"""Train a part-of-speech tagger for isiZulu (a CRF over prefix/suffix/neighbour features) on the SADiLaR/NCHLT gold data in its 2026 tag scheme (noun and concord classes in the tag: N09, POSS04, REL, COP, V...).

The NCHLT hunpos release tags relative verbs as plain verbs and scores 28-38% against that gold, so ``constructions.py`` is built on this tagger instead.  Held out: the NCHLT test file and the last 10% of the news file.
Model -> ``working/grammar/pos/zu_pos.crfsuite``.   Run on the server:  python scripts/train_pos_tagger.py
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

import pycrfsuite

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mathula_tv.zulu_pos import features, model_path  # noqa: E402

WORK = Path.home() / "mathula-tv" / "working"
GRAMMAR = WORK / "resources" / "grammar"
MODEL = model_path(WORK)


def read(path: Path, tag_column: int = -1) -> list[list[tuple[str, str]]]:
    sentences: list[list[tuple[str, str]]] = []
    current: list[tuple[str, str]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("<LINE") or not line.strip():
            if current:
                sentences.append(current)
                current = []
            continue
        cols = line.split("\t")
        if len(cols) >= 2:
            current.append((cols[0], cols[tag_column]))
    if current:
        sentences.append(current)
    return sentences


def tag_sentences(tagger: pycrfsuite.Tagger, sentences: list[list[str]]) -> list[list[str]]:
    return [tagger.tag(features(s)) if s else [] for s in sentences]


def main() -> int:
    nchlt_train = read(GRAMMAR / "nchlt_zulu_pos_lemma" / "SAD-IV.NCHLT_Lemma-Morph-POS.Final_TRAIN.2026-03-31.zu.txt")
    nchlt_test = read(GRAMMAR / "nchlt_zulu_pos_lemma" / "SAD-IV.NCHLT_Lemma-Morph-POS.Final_TEST.2026-03-31.zu.txt")
    domains = {p.name.split(".")[1]: read(p) for p in sorted((GRAMMAR / "zulu_pos_5_domains").glob("SAD-IV.*.POS.*.zu.txt"))}
    news = domains.pop("News")
    cut = int(len(news) * 0.9)
    news_train, news_test = news[:cut], news[cut:]
    train = nchlt_train + news_train + [s for d in domains.values() for s in d]
    print(f"train: {len(train)} sentences, {sum(len(s) for s in train)} tokens; held out: NCHLT test {len(nchlt_test)} sentences, news {len(news_test)} sentences")
    print("tags:", Counter(t for s in train for _, t in s).most_common(14))
    trainer = pycrfsuite.Trainer(verbose=False)
    for s in train:
        trainer.append(features([w for w, _ in s]), [t for _, t in s])
    trainer.set_params({"c1": 0.05, "c2": 0.05, "max_iterations": 120, "feature.possible_transitions": True})
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    trainer.train(str(MODEL))
    tagger = pycrfsuite.Tagger()
    tagger.open(str(MODEL))
    for label, test in (("NCHLT test", nchlt_test), ("held-out news", news_test)):
        guess = tag_sentences(tagger, [[w for w, _ in s] for s in test])
        total = right = coarse = 0
        confusion: Counter[tuple[str, str]] = Counter()
        for gold, pred in zip(test, guess):
            for (_, g), p in zip(gold, pred):
                total += 1
                right += g == p
                coarse += re.sub(r"\d.*", "", g) == re.sub(r"\d.*", "", p)
                if g != p:
                    confusion[(g, p)] += 1
        print(f"{label}: {total} tokens, tag accuracy {right / total:.1%}, ignoring the class number {coarse / total:.1%}")
        print("   confusions (gold -> tagger):", ", ".join(f"{g}->{p} {n}" for (g, p), n in confusion.most_common(10)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
