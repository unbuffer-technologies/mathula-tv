"""How does the voice say a year after each prefix?  The sentence of u-03, "... kwaze kwaba <prefix>nineteen-ninety-four.", spoken with each prefix the news uses before a year, three draws each, in the voice of the job's unit.
The year's own duration and letters a second are read from the voice's word timings; the first draw of each is written out (loudness-matched) to listen to.

    python scripts/year_prefix_experiment.py --job JOB --run RUN --unit 2
"""
from __future__ import annotations

import argparse
import base64
import io
import re
import statistics
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comma_pause_experiment import Voice  # noqa: E402

LEAD = "Saphila ngaphansi kohlelo olunesihluku isikhathi eside kwaze kwaba "
PREFIXES = ["ngo-", "ngu-", "wu-", "u-", "ngowe-", ""]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--unit", type=int, default=2)
    parser.add_argument("--out", default="/tmp/year")
    args = parser.parse_args()
    voice = Voice(args.job, args.run, args.unit)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    print("prefix        year ms (3 draws)         letters/s            sentence s")
    for prefix in PREFIXES:
        text = f"{LEAD}{prefix}nineteen-ninety-four."
        ms, rates, totals = [], [], []
        for seed in (41, 42, 43):
            answer = voice.be.client.synthesize(spans=[text], gaps_ms=[], reference=voice.reference, speed=voice.speed, lora=voice.be.lora, generation=voice.be.generation, align=True, seeds=[seed])
            voice.draws += 1
            words = [w for ws in (answer.get("words") or []) for w in (ws or [])]
            audio, rate = sf.read(io.BytesIO(base64.b64decode(answer["audio_b64"])))
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            last = words[-1]
            d = float(last["end"]) - float(last["start"])
            ms.append(round(d * 1000))
            rates.append(round(len(re.sub(r"[^A-Za-z]", "", text.split()[-1])) / d, 1))
            totals.append(round(len(audio) / rate, 1))
            if seed == 41:
                seg = audio[int(max(0, float(words[-3]["start"]) - 0.4) * rate): int(min(len(audio) / rate, float(last["end"]) + 0.6) * rate)]
                sf.write(f"{args.out}/year_{prefix.strip('-') or 'none'}.wav", np.clip(seg / (np.sqrt(np.mean(seg ** 2)) + 1e-9) * 0.08, -1, 1), rate)
        print(f"{prefix or '(none)':12s}  {ms}  median {statistics.median(ms):5.0f}   {rates}   {totals}")
    print(f"draws used: {voice.draws}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
