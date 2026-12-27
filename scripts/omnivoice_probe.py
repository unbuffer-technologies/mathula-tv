"""A probe of the voice: one thing changed at a time, randomness off, everything else exactly as sentence_dub would send it.

    python scripts/omnivoice_probe.py capture 3 4            # the request the tool would send for these sentences (nothing is sent)
    python scripts/omnivoice_probe.py sweep steps 3 4        # VOICE USED: one setting swept; results are kept, a point already made is not made again
    python scripts/omnivoice_probe.py report steps           # the table

Only the MAIN generation of a sentence is probed (the bare reference, Zulu): not the second draws tagged or primed words are cut from, and no cleaning of the audio.
Results: working/sentences/<sheet>/study/probe/  (results.jsonl, one wav a point, request_<n>.pkl).  Run on the server, with PYTHONPATH=src."""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import pickle
import re
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

SHEET = "cdcb-v2"
BASE_GENERATION = {"position_temperature": 0.0, "num_step": 64}
# sweep name -> list of (label, what changes): "generation" knobs, "extra" seconds on the asked length, "text" a function of the text
SWEEPS = {
    "steps": [(f"{k} steps", {"generation": {"num_step": k}}) for k in (1, 2, 4, 8, 16, 32, 64)],
    "guidance": [(f"guidance {g}", {"generation": {"guidance_scale": g}}) for g in (0.0, 1.0, 2.0, 3.0, 4.0)],
    "schedule": [(f"t_shift {t}", {"generation": {"t_shift": t}}) for t in (0.05, 0.1, 0.3, 1.0)] + [(f"layer penalty {p}", {"generation": {"layer_penalty_factor": p}}) for p in (0.0, 5.0, 10.0)],
    "length": [(f"asked {d:+.2f}", {"extra": d}) for d in (-1.5, -1.25, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)],
    "dial": [(f"asked {d:+.2f}", {"extra": d}) for d in (-1.0, -0.5, 0.0, 0.5, 1.0)],          # the same ladder, coarser, for more sentences
    "text": [("as written", {}), ("no punctuation", {"text": lambda t: re.sub(r"\s+", " ", re.sub(r"[.,;:?!]", "", t)).strip()}),
             ("all commas", {"text": lambda t: " ".join(w.rstrip(".,;:?!") + "," for w in t.split())[:-1] + "."}),
             ("sentence a comma", {"text": lambda t: re.sub(r"[;:]", ",", t)}), ("lower case", {"text": str.lower})],
}


def home() -> Path:
    out = Path("working/sentences") / SHEET / "study/probe"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _backend(console, entry, old):
    from mathula_tv import sentence_dub as sd

    backend = sd._backend(console, {**entry, "ref_start": float(old["reference"])}, entry.get("tagged") or {})
    backend.tagged_words = dict(old.get("tagged") or {})
    backend.generation = {**(backend.generation or {}), **BASE_GENERATION}
    return backend


def _setup():
    from mathula_tv.dub_service_mcp import load_env

    os.environ.update(load_env())
    from mathula_tv import draws, sentence_dub as sd

    work = Path("working")
    sheet = sd.load(work, SHEET)
    console = sd._console(work)
    corpus = sd._corpus(console, sheet)
    draws.load = lambda job_root: {"marks": {}}
    return work, sheet, console, corpus


def capture(numbers):
    """The main request speak() would send, kept as a file.  speak() also asks for second draws: every call is recorded and the main one (no language tag, shortest reference) is kept."""
    from mathula_tv import sentence_dub as sd

    class Caught(Exception):
        pass

    work, sheet, console, corpus = _setup()
    for n in numbers:
        entry = sheet["sentences"][n - 1]
        old = sd.take_of(entry, entry["choice"]["take"])
        backend = _backend(console, entry, old)
        calls = []
        real = backend.client.synthesize

        def record(**ask):
            calls.append(ask)
            raise Caught()

        backend.client.synthesize = record
        restore = sd._pin(backend, [old["text"]], {0: old["pin"]})
        try:
            backend.speak(sd._group(entry, old["text"]), [old["text"]], [], corpus, retakes={0: 902}, lead_in=old.get("lead") or None)
        except Exception:          # noqa: BLE001 - our own stop, possibly wrapped
            if not calls:
                raise
        finally:
            time.sleep(3)          # calls already handed to other threads are recorded too
            restore()
            backend.client.synthesize = real
        main = min((c for c in calls if not c.get("languages")), key=lambda c: c["reference"].seconds)
        assert len(main["spans"]) == 1, f"sentence {n} is sent as {len(main['spans'])} spans"
        (home() / f"request_{n}.pkl").write_bytes(pickle.dumps(main))
        print(f"sentence {n}: asked {main['durations_s']} s, reference {main['reference'].seconds:.2f} s, {len(calls)} call(s) seen")


def quiet_seconds(audio, rate):
    """Time in the file below 12% of its loud level, in stretches of 0.2 s or more: a check on the pauses that needs no aligner."""
    n = int(0.02 * rate)
    level = np.array([np.sqrt(np.mean(audio[i:i + n] ** 2)) for i in range(0, len(audio) - n, n)])
    quiet, total, run = level < 0.12 * np.percentile(level, 90), 0.0, 0
    for q in list(quiet) + [False]:
        if q:
            run += 1
        else:
            total += run * 0.02 if run * 0.02 >= 0.2 else 0.0
            run = 0
    return round(total, 2)


def measure(audio, rate, text, times, table):
    from mathula_tv import zulu_pace as zp

    words = [{"text": w, "start": float(t["start"]), "end": float(t["end"]), "score": float(t.get("score", 1.0))} for w, t in zip(text.split(), times or []) if t]
    if len(words) < 2:          # too garbled for the aligner to place its words
        return {"file_s": round(len(audio) / rate, 2), "words_s": 0.0, "paused_s": 0.0, "pauses": [], "pace": 0.0, "quiet_s": quiet_seconds(audio, rate), "sure": 0.0, "unsure_words": len(text.split())}
    cut = zp.phrases(words)
    pauses, index = [], 0
    for a, b in zip(words, words[1:]):
        index += 1
        if b["start"] - a["end"] >= zp.PAUSE_S:
            pauses.append([index, a["text"], round(b["start"] - a["end"], 2)])
    return {"file_s": round(len(audio) / rate, 2), "words_s": round(sum(p[-1]["end"] - p[0]["start"] for p in cut), 2), "paused_s": round(sum(p[2] for p in pauses), 2), "pauses": pauses,
            "pace": zp.speed(words, table), "quiet_s": quiet_seconds(audio, rate), "sure": round(float(np.median([w["score"] for w in words])), 2), "unsure_words": sum(w["score"] < 0.4 for w in words)}


def sweep(name, numbers):
    from mathula_tv import zulu_pace as zp

    work, sheet, console, corpus = _setup()
    table, _voice = zp.load(work)
    log = home() / "results.jsonl"
    done = {(r["sweep"], r["n"], r["label"]) for r in map(json.loads, log.read_text(encoding="utf-8").splitlines())} if log.is_file() else set()
    requests = {n: pickle.loads((home() / f"request_{n}.pkl").read_bytes()) for n in numbers}
    entry = sheet["sentences"][numbers[0] - 1]
    client = _backend(console, entry, {"reference": entry["ref_start"], "tagged": {}}).client
    todo = [(n, label, change) for label, change in SWEEPS[name] for n in numbers if (name, n, label) not in done]
    groups = {}          # one request carries one reference and one set of settings: points that share both travel together
    for n, label, change in todo:
        generation = {**requests[n]["generation"], **change.get("generation", {})}
        groups.setdefault((requests[n]["reference"].text, len(requests[n]["reference"].wav), json.dumps(generation, sort_keys=True)), []).append((n, label, change, generation))
    print(f"{name}: {len(todo)} generation(s) in {len(groups)} request(s)")
    for points in groups.values():
        for part in (points[i:i + 14] for i in range(0, len(points), 14)):
            first = requests[part[0][0]]
            texts = [change.get("text", lambda t: t)(requests[n]["spans"][0]) for n, _l, change, _g in part]
            asked = [round(requests[n]["durations_s"][0] + change.get("extra", 0.0), 3) for n, _l, change, _g in part]
            ask = {k: v for k, v in first.items() if k not in ("spans", "gaps_ms", "durations_s", "seeds", "languages", "generation")}
            ask.update(spans=texts, gaps_ms=[0] * (len(part) - 1), durations_s=asked, seeds=[902] * len(part), generation=part[0][3], align=True)
            reply = client.synthesize(**ask)
            audio, rate = sf.read(io.BytesIO(base64.b64decode(reply["audio_b64"])), dtype="float32", always_2d=True)
            audio = audio.mean(1)
            with log.open("a", encoding="utf-8") as f:
                for k, (n, label, _change, generation) in enumerate(part):
                    a = int(reply["span_starts_s"][k] * rate)
                    piece = audio[a:a + int(reply["span_ms"][k] / 1000.0 * rate)]
                    file = f"{name}_{n}_{re.sub(r'[^A-Za-z0-9.+-]+', '-', label)}.wav"
                    sf.write(str(home() / file), piece, rate)
                    row = {"sweep": name, "n": n, "label": label, "asked": asked[k], "generation": generation, "text": texts[k], "file": file, **measure(piece, rate, texts[k], reply["words"][k], table)}
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"  {len(part)} done", flush=True)


def report(name):
    rows = [json.loads(line) for line in (home() / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    order = [label for label, _ in SWEEPS[name]]
    for n in sorted({r["n"] for r in rows if r["sweep"] == name}):
        mine = sorted((r for r in rows if r["sweep"] == name and r["n"] == n), key=lambda r: order.index(r["label"]))
        print(f"\nsentence {n}: {name}")
        for r in mine:
            print(f"  {r['label']:<18} asked {r['asked']:5.2f} | file {r['file_s']:5.2f} | words {r['words_s']:5.2f} | pauses {r['paused_s']:4.2f} (quiet {r['quiet_s']:4.2f}) | pace {r['pace']:5.1f}% | sure {r['sure']:.2f}/{r['unsure_words']} | "
                  + " ".join(f"{p[0]}:{p[2]}" for p in r["pauses"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["capture", "sweep", "report"])
    parser.add_argument("rest", nargs="+")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if args.command == "capture":
        capture([int(x) for x in args.rest])
    elif args.command == "sweep":
        sweep(args.rest[0], [int(x) for x in args.rest[1:]])
    else:
        report(args.rest[0])


if __name__ == "__main__":
    main()
