"""The isiZulu part-of-speech tagger: a CRF over prefix, suffix and neighbour features, trained on the SADiLaR/NCHLT gold data in its 2026 tag scheme (``scripts/train_pos_tagger.py``;
91% on held-out gold).  The tags carry the noun and concord class (N09, POSS04, REL, COP, V, ADV, NLOC, PUNC...), which is what ``constructions.py`` searches by.

``pycrfsuite`` is imported only when a model is opened, so a machine without it (or without the model) loses the tagger and nothing else.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

TOKEN = re.compile(r"[^\W\d_][\w'’\-]*|\d+(?:[.,]\d+)*|[^\w\s]")


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text)


def model_path(work_dir: Path) -> Path:
    return Path(work_dir) / "grammar" / "pos" / "zu_pos.crfsuite"


def shape(word: str) -> str:
    return re.sub(r"[a-z]+", "a", re.sub(r"[A-Z]+", "A", re.sub(r"\d+", "0", word)))[:6]


def word_features(words: list[str], i: int) -> list[str]:
    w = words[i]
    low = w.lower()
    f = ["bias", f"w={low}", f"shape={shape(w)}", f"cap={w[:1].isupper()}", f"len={min(len(low), 12)}", f"hyph={'-' in w}"]
    for k in range(1, 6):
        if len(low) >= k:
            f.append(f"p{k}={low[:k]}")
            f.append(f"s{k}={low[-k:]}")
    if "-" in low:
        head, _, tail = low.partition("-")
        f += [f"hhead={head}", f"htail={tail[:4]}"]
    for offset in (-2, -1, 1, 2):
        j = i + offset
        if 0 <= j < len(words):
            o = words[j].lower()
            f += [f"{offset}w={o}", f"{offset}p2={o[:2]}", f"{offset}s3={o[-3:]}", f"{offset}cap={words[j][:1].isupper()}"]
        else:
            f.append(f"{offset}edge")
    return f


def features(words: list[str]) -> list[list[str]]:
    return [word_features(words, i) for i in range(len(words))]


class Tagger:
    def __init__(self, tagger: Any) -> None:
        self._tagger = tagger

    _loaded: dict[str, "Tagger | None"] = {}

    @classmethod
    def load(cls, work_dir: Path) -> "Tagger | None":
        path = model_path(work_dir)
        key = str(path)
        if key in cls._loaded:
            return cls._loaded[key]
        found: "Tagger | None" = None
        if path.is_file():
            try:
                import pycrfsuite

                tagger = pycrfsuite.Tagger()
                tagger.open(str(path))
                found = cls(tagger)
            except ImportError:
                found = None
        cls._loaded[key] = found
        return found

    def tag(self, tokens: list[str]) -> list[str]:
        return list(self._tagger.tag(features(tokens))) if tokens else []

    def tag_text(self, text: str) -> list[tuple[str, str]]:
        tokens = tokenize(text)
        return list(zip(tokens, self.tag(tokens)))
