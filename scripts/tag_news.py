"""Tag the Zulu news text with the isiZulu part-of-speech tagger trained by ``train_pos_tagger.py`` (91% on held-out gold), for ``constructions.py``.

Writes, into ``working/grammar/tagged_news/``, two files whose lines match one to one: ``tokens.txt`` (a sentence's tokens joined by a space) and ``tags.txt`` (its tags, joined the same way).
The tags carry the noun and concord class (N09, POSS04, REL, COP, V...).

    python scripts/tag_news.py [--limit N]
    python scripts/tag_news.py --source speech     # the speech transcripts (resources/spoken/*.jsonl) -> working/grammar/tagged_speech/
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import pycrfsuite

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mathula_tv.zulu_pos import TOKEN, features, model_path  # noqa: E402

WORK = Path.home() / "mathula-tv" / "working"
MODEL = model_path(WORK)
MIN_TOKENS, MAX_TOKENS = 3, 70
_tagger: pycrfsuite.Tagger | None = None


def sentences(text: str):
    for block in text.split("\n"):
        for s in re.split(r"(?<=[.?!])\s+", block):
            tokens = TOKEN.findall(s)
            if MIN_TOKENS <= len(tokens) <= MAX_TOKENS:
                yield tokens


def _tag(batch: list[list[str]]) -> list[tuple[list[str], list[str]]]:
    global _tagger
    if _tagger is None:
        _tagger = pycrfsuite.Tagger()
        _tagger.open(str(MODEL))
    return [(tokens, _tagger.tag(features(tokens))) for tokens in batch]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="stop after this many sentences (a trial)")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--source", choices=("news", "speech"), default="news")
    args = parser.parse_args()
    out = WORK / "grammar" / ("tagged_speech" if args.source == "speech" else "tagged_news")
    out.mkdir(parents=True, exist_ok=True)
    if args.source == "speech":          # what people SAY: one transcript a line, each once (the transcripts repeat)
        lines: dict[str, None] = {}
        for path in sorted((WORK / "resources" / "spoken").glob("*.jsonl")):
            for row in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                try:
                    transcript = str(json.loads(row).get("transcript") or "").strip()
                except ValueError:
                    continue
                if transcript:
                    lines[" ".join(transcript.split())] = None
        text = "\n".join(lines)
    else:
        text = (WORK / "resources" / "attestation" / "web" / "web_news.txt").read_text(encoding="utf-8", errors="ignore")

    def batches():
        batch: list[list[str]] = []
        count = 0
        for tokens in sentences(text):
            batch.append(tokens)
            count += 1
            if len(batch) >= 2000:
                yield batch
                batch = []
            if args.limit and count >= args.limit:
                break
        if batch:
            yield batch

    done = 0
    with open(out / "tokens.txt", "w", encoding="utf-8") as tf, open(out / "tags.txt", "w", encoding="utf-8") as gf, Pool(args.workers) as pool:
        for result in pool.imap(_tag, batches()):          # imap keeps the order, so the files stay aligned
            for tokens, tags in result:
                tf.write(" ".join(tokens) + "\n")
                gf.write(" ".join(tags) + "\n")
            done += len(result)
            if done % 20000 < 2000:
                print(f"{done} sentences", flush=True)
    print(f"done: {done} sentences -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
