"""What does the voice do at a full stop?  The companion of ``comma_pause_experiment.py`` (same voice, same seed, word timings from the voice's own aligner).

Part 1, real adjacent sentences from the Zulu news, by the length of the first sentence (short / medium / long): spoken as ONE text ("S1. S2.") and as TWO spans with no gap asked for (how the dub speaks a
unit's sentences).  The pause at the boundary is the voice's own silence there.
Part 2, the sentences of the comma experiment whose comma the voice dropped (subject or modifier -> verb and similar): the comma turned into a full stop (same words, next word capitalised), spoken as one text.  Beside
the pause the comma gave and the pause without it, this shows whether a sentence boundary holds where a comma does not.  The cut makes a fragment of some of these (it is a measurement of the voice, not a rewrite).

    python scripts/fullstop_pause_experiment.py --job JOB --run RUN --unit 2
Draws: 2 per pair in part 1 (default 24 pairs) + 1 per sentence in part 2 (35).
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import random
import re
import statistics
import sys
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comma_pause_experiment import WORK, Voice, gaps_of  # noqa: E402

DROPPED = {"N->V", "POSS->V", "V->V", "N->N", "N->CONJ", "REL->V", "NLOC->V"}
BINS = {"short (6-9 words)": (6, 9), "medium (10-14)": (10, 14), "long (15-20)": (15, 20)}


def pairs(per_bin: int) -> dict[str, list[tuple[str, str]]]:
    """Adjacent sentences of one news text, both with ordinary words only (no figures, names, acronyms, quotes), by the length of the first."""
    rng = random.Random(11)
    text = (WORK / "resources" / "attestation" / "web" / "web_news.txt").read_text(encoding="utf-8", errors="ignore")
    lines = [l for l in text.split("\n") if len(l) > 200]
    rng.shuffle(lines)
    ok_word = re.compile(r"^[a-z][a-z'’\-]{0,15}$")
    out: dict[str, list[tuple[str, str]]] = {k: [] for k in BINS}
    for line in lines:
        sents = [s.strip() for s in re.split(r"(?<=[.])\s+", line) if s.strip()]
        for a, b in zip(sents, sents[1:]):
            def clean(s: str) -> bool:
                ws = s.rstrip(".").split()
                return s.endswith(".") and s.count(".") == 1 and "," not in s and all(ok_word.match(w.lower()) for w in ws) and not any(w[:1].isupper() for w in ws[1:]) and not any(re.search(r"[a-z][A-Z]", w) for w in ws)
            if not (clean(a) and clean(b)) or not 8 <= len(b.split()) <= 14:
                continue
            for label, (lo, hi) in BINS.items():
                if lo <= len(a.split()) <= hi and len(out[label]) < per_bin:
                    out[label].append((a, b))
        if all(len(v) >= per_bin for v in out.values()):
            break
    return out


def speak_spans(voice: Voice, spans: list[str], gaps_ms: list[int], seed: int) -> list[dict | None]:
    """Word timings of several spans on one timeline (the spans' own offsets added)."""
    answer = voice.be.client.synthesize(spans=spans, gaps_ms=gaps_ms, reference=voice.reference, speed=voice.speed, lora=voice.be.lora, generation=voice.be.generation, align=True, seeds=[seed] * len(spans))
    voice.draws += len(spans)
    starts = answer.get("span_starts_s") or [0.0] * len(spans)
    flat: list[dict | None] = []
    for k, words in enumerate(answer.get("words") or []):
        for w in words or []:
            flat.append(None if not w else {"start": float(w["start"]) + float(starts[k]), "end": float(w["end"]) + float(starts[k])})
    return flat


def part1(voice: Voice, per_bin: int, seed: int) -> list[dict]:
    rows = []
    for label, items in pairs(per_bin).items():
        for a, b in items:
            n1 = len(a.split())
            one = voice.speak(f"{a} {b}", seed)
            two = speak_spans(voice, [a, b], [0], seed)
            if len(one) != n1 + len(b.split()) or len(two) != n1 + len(b.split()):
                continue
            g1, g2 = gaps_of(one)[n1 - 1], gaps_of(two)[n1 - 1]
            if g1 is None or g2 is None:
                continue
            rows.append({"bin": label, "first_words": n1, "pause_one_text": round(g1, 3), "pause_two_spans": round(g2, 3), "a": a, "b": b})
        print(f"{label}: {len(items)} pairs spoken, {voice.draws} draws so far", flush=True)
    return rows


def part2(voice: Voice, seed: int) -> list[dict]:
    result = json.loads((WORK / "grammar" / "comma_experiment" / "result.json").read_text(encoding="utf-8"))["comma"]
    rows = []
    for r in result:
        if r["class"] not in DROPPED:
            continue
        words = r["text"].split()
        k = next(i for i, w in enumerate(words) if w.endswith(","))
        words[k] = words[k].rstrip(",") + "."
        words[k + 1] = words[k + 1][:1].upper() + words[k + 1][1:]
        stop_words = voice.speak(" ".join(words), seed)
        if len(stop_words) != len(words):
            continue
        g = gaps_of(stop_words)[k]
        if g is None:
            continue
        rows.append({"class": r["class"], "text": " ".join(words), "pause_full_stop": round(g, 3), "pause_with_comma": r["pause_with_comma"], "pause_without": r["pause_without"]})
    print(f"part 2: {len(rows)} sentences, {voice.draws} draws so far", flush=True)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--unit", type=int, default=2)
    parser.add_argument("--per-bin", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    voice = Voice(args.job, args.run, args.unit)
    out = WORK / "grammar" / "comma_experiment"
    result = {"part1": part1(voice, args.per_bin, args.seed)}
    (out / "fullstop_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    result["part2"] = part2(voice, args.seed)
    (out / "fullstop_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\nPart 1: pause at the full stop between two real sentences (s)")
    for label in BINS:
        rs = [r for r in result["part1"] if r["bin"] == label]
        if rs:
            print(f"  {label:20s} n={len(rs)}  one text: median {statistics.median(r['pause_one_text'] for r in rs):.2f} (range {min(r['pause_one_text'] for r in rs):.2f}-{max(r['pause_one_text'] for r in rs):.2f})   "
                  f"two spans, no gap asked: median {statistics.median(r['pause_two_spans'] for r in rs):.2f} (range {min(r['pause_two_spans'] for r in rs):.2f}-{max(r['pause_two_spans'] for r in rs):.2f})")
    print("\nPart 2: the dropped commas, turned into full stops (median s)")
    by: dict[str, list[dict]] = {}
    for r in result["part2"]:
        by.setdefault(r["class"], []).append(r)
    for cls, rs in sorted(by.items()):
        print(f"  {cls:9s} n={len(rs)}  full stop {statistics.median(r['pause_full_stop'] for r in rs):.2f}   comma {statistics.median(r['pause_with_comma'] for r in rs):.2f}   neither {statistics.median(r['pause_without'] for r in rs):.2f}   "
              f"(full stop longer than 0.1 s in {sum(r['pause_full_stop'] > 0.1 for r in rs)} of {len(rs)})")
    print(f"\ndraws used: {voice.draws}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
