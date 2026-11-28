"""What does the voice do with a comma?  A controlled experiment on real news sentences.

For each comma BOUNDARY CLASS (the tag of the word before the comma and the tag of the word after it, class numbers dropped: N->V, POSS->V, REL->V...) it takes real Zulu news sentences with exactly one
comma, and speaks each twice with the same seed and the voice of a job's unit: once as written, once with the comma taken out.  The voice's own word timings give the pause at that boundary in both; the
difference is the effect of the comma.  The pauses at the sentence's other word boundaries show what an ordinary boundary looks like in the same render.  Nothing is scored or thresholded: the table is the result.

A second part takes one sentence whose word was rushed (kahle in "ukungaziphathi kahle okubucayi") and measures each word's speed (letters a second) in the full sentence, with a comma moved, and in shorter
pieces of the same sentence.

    python scripts/comma_pause_experiment.py --job JOB --run RUN --unit 2 --per-class 6 --classes 10
Run on the server (it speaks through the same OmniVoice service and reference as the dub).  Draws used: 2 x per-class x classes, plus 15 for the second part.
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
from collections import Counter, defaultdict
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

WORK = Path.home() / "mathula-tv" / "working"
KAHLE = ("Ngesonto eledlule kwavezwa ukungaziphathi kahle okubucayi kwamaphoyisa nesimo esibi emsebenzini, lapho abaphathi abafana naye u-Manyama bekhipha imiyalelo yokumisa imisebenzi ethile.")


def coarse(tag: str) -> str:
    return re.sub(r"\d+[a-z]?$", "", tag)


def candidates() -> dict[tuple[str, str], list[tuple[str, int]]]:
    """Real news sentences with exactly one comma and ordinary words only, by (tag before, tag after) the comma: [(text, index of the word before the comma)]."""
    tokens = (WORK / "grammar" / "tagged_news" / "tokens.txt").read_text(encoding="utf-8").split("\n")
    tags = (WORK / "grammar" / "tagged_news" / "tags.txt").read_text(encoding="utf-8").split("\n")
    found: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)
    for a, b in zip(tokens, tags):
        ws, ts = a.split(), b.split()
        if not 10 <= len(ws) <= 20 or ws.count(",") != 1 or ws[-1] != ".":
            continue
        if any(re.search(r"[^\w'’\-]", w) and w not in {",", "."} for w in ws):          # no quotes, brackets, other marks
            continue
        if any(any(ch.isdigit() for ch in w) for w in ws) or any(w[:1].isupper() for w in ws[1:]) or any(len(w) > 16 for w in ws) or any(re.search(r"[a-z][A-Z]|[A-Z]{2,}", w) for w in ws):
            continue                                              # figures, names, acronyms: the voice's reading of those is another question
        if any(t.startswith("FOR") for t in ts):
            continue                                              # English words in the sentence
        k = ws.index(",")
        if not 3 <= k <= len(ws) - 5:
            continue
        text = re.sub(r" ([,.])", r"\1", " ".join(ws))
        found[(coarse(ts[k - 1]), coarse(ts[k + 1]))].append((text, k - 1))
    return found


class Voice:
    def __init__(self, job: str, run: str, unit: int) -> None:
        from mathula_tv.config import load_settings
        from mathula_tv.console import Console

        console = Console(Path(load_settings().work_dir))
        corpus, group, _spans, _gaps, _ref = console._draw_unit(job, run, unit)
        self.be = console._omni_with(console._run_voice(job, run))
        self.reference = self.be.reference_for(group, corpus)
        ratio, _info = self.be.pinned_ratio(self.be.bank_for(corpus), group)
        self.speed = round(self.be.speed * ratio, 3)
        self.draws = 0

    def speak(self, text: str, seed: int) -> list[dict | None]:
        """The voice's word timings for the text, one entry per whitespace-separated word."""
        answer = self.be.client.synthesize(spans=[text], gaps_ms=[], reference=self.reference, speed=self.speed, lora=self.be.lora, generation=self.be.generation, align=True, seeds=[seed])
        self.draws += 1
        words = []
        for span_words in answer.get("words") or []:
            for w in span_words or []:
                words.append(None if not w else {"start": float(w["start"]), "end": float(w["end"])})
        audio, rate = sf.read(io.BytesIO(base64.b64decode(answer["audio_b64"])))
        self.last_seconds = len(audio) / rate
        return words


def gaps_of(words: list[dict | None]) -> list[float | None]:
    return [None if not a or not b else b["start"] - a["end"] for a, b in zip(words, words[1:])]


def comma_part(voice: Voice, per_class: int, classes: int, seed: int) -> list[dict]:
    rng = random.Random(7)
    pool = candidates()
    chosen = sorted(pool, key=lambda k: -len(pool[k]))[:classes]
    rows = []
    for cls in chosen:
        sample = rng.sample(pool[cls], min(per_class, len(pool[cls])))
        for text, k in sample:
            plain = text.replace(",", "")
            with_words, without_words = voice.speak(text, seed), voice.speak(plain, seed)
            if len(with_words) != len(text.split()) or len(without_words) != len(plain.split()):
                continue
            gw, gn = gaps_of(with_words), gaps_of(without_words)
            if gw[k] is None or gn[k] is None:
                continue
            others_w = [g for i, g in enumerate(gw) if g is not None and i != k]
            others_n = [g for i, g in enumerate(gn) if g is not None and i != k]
            rows.append({"class": f"{cls[0]}->{cls[1]}", "text": text, "pause_with_comma": round(gw[k], 3), "pause_without": round(gn[k], 3), "other_gaps_median_with": round(statistics.median(others_w), 3) if others_w else None,
                         "other_gaps_median_without": round(statistics.median(others_n), 3) if others_n else None})
        print(f"{cls}: {len(sample)} sentences spoken, {voice.draws} draws so far", flush=True)
    return rows


def kahle_part(voice: Voice) -> list[dict]:
    comma_after = lambda s, word: s.replace(word, word + ",", 1)
    variants = {
        "as written": KAHLE,
        "comma after kahle": comma_after(KAHLE, "kahle"),
        "comma after kwamaphoyisa": comma_after(KAHLE, "kwamaphoyisa"),
        "only 'Ukungaziphathi kahle.'": "Ukungaziphathi kahle.",
        "only 'Kwavezwa ukungaziphathi kahle okubucayi kwamaphoyisa.'": "Kwavezwa ukungaziphathi kahle okubucayi kwamaphoyisa.",
    }
    rows = []
    for label, text in variants.items():
        for seed in (41, 42, 43):
            words = voice.speak(text, seed)
            tokens = text.split()
            if len(words) != len(tokens):
                continue
            per_word = []
            for tok, w in zip(tokens, words):
                letters = len(re.sub(r"[^A-Za-z]", "", tok))
                per_word.append({"word": tok, "ms": round((w["end"] - w["start"]) * 1000) if w else None, "letters_per_s": round(letters / (w["end"] - w["start"]), 1) if w and w["end"] > w["start"] else None})
            i = next(j for j, t in enumerate(tokens) if t.lower().startswith("kahle"))
            gap_before = None if not words[i - 1] or not words[i] else round((words[i]["start"] - words[i - 1]["end"]) * 1000)
            gap_after = None if i + 1 >= len(words) or not words[i] or not words[i + 1] else round((words[i + 1]["start"] - words[i]["end"]) * 1000)
            rates = [p["letters_per_s"] for p in per_word if p["letters_per_s"]]
            rows.append({"variant": label, "seed": seed, "kahle_ms": per_word[i]["ms"], "kahle_letters_per_s": per_word[i]["letters_per_s"], "sentence_median_letters_per_s": round(statistics.median(rates), 1),
                         "gap_before_ms": gap_before, "gap_after_ms": gap_after, "words": per_word})
    return rows


def summarise(rows: list[dict]) -> str:
    out = ["class        n   pause with comma (median, s)   pause without (median, s)   comma adds (median, s)   other boundaries in the same render (median, s)"]
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by[r["class"]].append(r)
    for cls, rs in sorted(by.items(), key=lambda kv: -len(kv[1])):
        adds = [r["pause_with_comma"] - r["pause_without"] for r in rs]
        others = [r["other_gaps_median_with"] for r in rs if r["other_gaps_median_with"] is not None]
        out.append(f"{cls:11s} {len(rs):2d}   {statistics.median(r['pause_with_comma'] for r in rs):5.2f}   {statistics.median(r['pause_without'] for r in rs):5.2f}   {statistics.median(adds):+5.2f}   "
                   f"{statistics.median(others) if others else float('nan'):5.2f}      (comma added more than 0.1 s in {sum(a > 0.1 for a in adds)} of {len(rs)})")
    return "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--unit", type=int, default=2)
    parser.add_argument("--per-class", type=int, default=6)
    parser.add_argument("--classes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--skip-comma", action="store_true")
    args = parser.parse_args()
    voice = Voice(args.job, args.run, args.unit)
    print(f"voice speed {voice.speed}", flush=True)
    out = WORK / "grammar" / "comma_experiment"
    out.mkdir(parents=True, exist_ok=True)
    result: dict = {}
    if not args.skip_comma:
        rows = comma_part(voice, args.per_class, args.classes, args.seed)
        result["comma"] = rows
        (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        print("\n" + summarise(rows), flush=True)
    rows = kahle_part(voice)
    result["kahle"] = rows
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\nkahle: variant | seed | kahle ms | letters/s (sentence median) | gap before/after ms")
    for r in rows:
        print(f"{r['variant'][:52]:52s} {r['seed']}  {r['kahle_ms']:>4} ms  {r['kahle_letters_per_s']} ({r['sentence_median_letters_per_s']})  {r['gap_before_ms']}/{r['gap_after_ms']}")
    print(f"\ndraws used: {voice.draws}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
