"""Every number the recogniser heard must survive restoration: python scripts/check_restored_numbers.py JOBPREFIX...
Compares, segment by segment, the numbers in the source text with those in the restored text (digits and number words as values)."""
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SMALL = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split())}
TENS = {w: 10 * i for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
SCALE = {"hundred": 100, "thousand": 1000, "million": 10**6, "billion": 10**9}


def values(text: str) -> Counter:
    text = re.sub(r"(?<=\d)\s*,\s*(?=\d{3})", "", text.lower())          # "400 ,000" -> 400000
    found: Counter = Counter()
    run: list[int] = []

    def close():
        if run:
            total = part = 0
            for v in run:
                if v >= 1000:
                    total, part = total + max(part, 1) * v, 0
                elif v == 100:
                    part = max(part, 1) * 100
                else:
                    part += v
            value = total + part
            if value > 1:          # "one" is mostly not a figure
                found[value] += 1
            run.clear()

    for token in re.findall(r"\d+(?:\.\d+)?|[a-z]+", text):
        if token[0].isdigit():
            value = float(token) if "." in token else int(token)
            if run and value >= 1000:
                close()
            run.append(value)
        elif token in SMALL or token in TENS or (token in SCALE and run):
            run.append(SMALL.get(token, TENS.get(token, SCALE.get(token))))
        elif token == "and" and run:
            continue
        else:
            close()
    close()
    return found


for prefix in sys.argv[1:]:
    jobs = sorted(Path("working/jobs").glob(prefix + "*"))
    path = jobs[0] / "native_dub" / "pass1_restored_transcript.json" if jobs else None
    if not path or not path.is_file():
        print(prefix, "no restored transcript")
        continue
    bad = 0
    for s in json.loads(path.read_text(encoding="utf-8")).get("segments") or []:
        heard, kept = values(s.get("source_text") or ""), values(s.get("restored_text") or "")
        if heard != kept:
            bad += 1
            print(f"{prefix} {s.get('segment_id')} at {int(s.get('start_ms') or 0) / 1000:.0f} s: heard {sorted((heard - kept).elements())} not kept; restored has {sorted((kept - heard).elements())} not heard")
    print(prefix, "numbers agree" if not bad else f"{bad} segment(s) with changed numbers")
