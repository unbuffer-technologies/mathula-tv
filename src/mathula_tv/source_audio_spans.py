"""Stretches of a video whose own audio is kept as it is: a language the recogniser cannot write and the dub does not translate (a speaker who mixes in Sepedi, job 28dfda70).

    python -m mathula_tv.source_audio_spans --job <job id> --add 66.6-89.9 --language Sepedi [--note "..."] [--rebuild]
    python -m mathula_tv.source_audio_spans --job <job id> --list

Whisper has no Sepedi: it writes English-looking nonsense for it ("when I was really busy, you would have a robot"), and a dub of that nonsense would be a lie.  The speaker's OWN audio is played there instead
(``original_audio.lay``, at the finish), the picture is not cut, and the words the recogniser made of it are taken out of the transcript so the agent is never given them to translate: ``rebuild`` writes
``azure_diarization.json`` again from the raw recognition without the words inside the stretches, and removes ``transcript_en_raw.json`` so the next pass 1 builds its segments from what is left.
The stretches are kept in ``analysis/source_audio_spans.json``: [{"start_s", "end_s", "language", "note"}].  The agent is told about them (open_clip ``source_audio_stretches``): its unit before a stretch ends on a
complete clause, and nothing in the stretch is dubbed.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

FILE = Path("analysis") / "source_audio_spans.json"


def load(job_root: Path | str) -> list[dict[str, Any]]:
    """The job's stretches of kept source audio, in time order; [] when it has none."""
    try:
        data = json.loads((Path(job_root) / FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    rows = data.get("spans") if isinstance(data, dict) else data
    out = [{"start_s": float(r["start_s"]), "end_s": float(r["end_s"]), "language": str(r.get("language") or ""), "note": str(r.get("note") or "")}
           for r in rows or [] if isinstance(r, Mapping) and r.get("start_s") is not None and r.get("end_s") is not None and float(r["end_s"]) > float(r["start_s"])]
    return sorted(out, key=lambda r: r["start_s"])


def save(job_root: Path | str, spans: Sequence[Mapping[str, Any]]) -> Path:
    path = Path(job_root) / FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"spans": list(spans)}, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def inside(spans: Sequence[Mapping[str, Any]], start_s: float, end_s: float) -> bool:
    """Whether the middle of [start_s, end_s] falls in one of the stretches."""
    middle = (start_s + end_s) / 2.0
    return any(float(s["start_s"]) <= middle <= float(s["end_s"]) for s in spans)


def drop_from_raw(raw: Mapping[str, Any], spans: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The raw recognition (Azure Fast Transcription shape) without the words inside the stretches: a phrase left with no words is dropped, one left with some has its text, start and length rebuilt from them."""
    out = copy.deepcopy(dict(raw))
    phrases = []
    for phrase in out.get("phrases") or []:
        words = phrase.get("words") or []
        if not words:
            if not inside(spans, float(phrase.get("offsetMilliseconds", 0)) / 1000.0, (float(phrase.get("offsetMilliseconds", 0)) + float(phrase.get("durationMilliseconds", 0))) / 1000.0):
                phrases.append(phrase)
            continue
        kept = [w for w in words if not inside(spans, float(w.get("offsetMilliseconds", 0)) / 1000.0, (float(w.get("offsetMilliseconds", 0)) + float(w.get("durationMilliseconds", 0))) / 1000.0)]
        if not kept:
            continue
        if len(kept) != len(words):
            first, last = kept[0], kept[-1]
            phrase["words"] = kept
            phrase["text"] = " ".join(str(w.get("text", "")) for w in kept)
            phrase["offsetMilliseconds"] = first.get("offsetMilliseconds", 0)
            phrase["durationMilliseconds"] = int(last.get("offsetMilliseconds", 0)) + int(last.get("durationMilliseconds", 0)) - int(first.get("offsetMilliseconds", 0))
        phrases.append(phrase)
    out["phrases"] = phrases
    out["combinedPhrases"] = [{"channel": 0, "text": " ".join(str(p.get("text", "")) for p in phrases)}]
    return out


def rebuild(job_root: Path | str) -> dict[str, Any]:
    """azure_diarization.json again from the raw recognition without the kept stretches' words; transcript_en_raw.json is removed so pass 1 starts from the new one (run ``native-translate --pass 1 --force`` after)."""
    from . import azure_stt
    from .atomic_io import atomic_write_json

    root = Path(job_root)
    analysis = root / "analysis"
    raw = json.loads((analysis / "azure_stt.json").read_text(encoding="utf-8"))
    spans = load(root)
    old = json.loads((analysis / "azure_diarization.json").read_text(encoding="utf-8")) if (analysis / "azure_diarization.json").is_file() else {}
    backup = analysis / "azure_diarization.before_source_audio.json"
    if old and not backup.exists():
        backup.write_text(json.dumps(old, ensure_ascii=False), encoding="utf-8")
    cut = drop_from_raw(raw, spans)
    words_before = sum(len(p.get("words") or []) for p in raw.get("phrases") or [])
    words_after = sum(len(p.get("words") or []) for p in cut.get("phrases") or [])
    atomic_write_json(analysis / "azure_diarization.json", azure_stt.normalize(cut, provider=old.get("provider") or "azure-speech-fast-transcription"))
    (analysis / "transcript_en_raw.json").unlink(missing_ok=True)
    return {"spans": spans, "words_before": words_before, "words_after": words_after}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mathula_tv.source_audio_spans")
    parser.add_argument("--job", required=True)
    parser.add_argument("--add", action="append", default=[], help='"start-end" in seconds, e.g. 66.6-89.9 (repeatable)')
    parser.add_argument("--language", default="")
    parser.add_argument("--note", default="")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--rebuild", action="store_true", help="write azure_diarization.json again without the stretches' words (then run pass 1 with --force)")
    args = parser.parse_args(argv)

    from .config import load_settings

    root = Path(load_settings().work_dir) / "jobs" / args.job
    spans = load(root)
    for text in args.add:
        a, b = (float(x) for x in text.split("-", 1))
        spans = [s for s in spans if not (s["start_s"] == a and s["end_s"] == b)] + [{"start_s": a, "end_s": b, "language": args.language, "note": args.note}]
    if args.add:
        save(root, sorted(spans, key=lambda s: s["start_s"]))
    print(json.dumps({"spans": load(root)}, indent=2))
    if args.rebuild:
        print(json.dumps(rebuild(root), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
