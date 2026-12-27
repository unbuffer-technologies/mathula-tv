"""A second reader of the finished script for MEANING, report only: it changes nothing and never fails a dub.

The four SABC videos of 2026-12-27, read by hand, shipped with "a fault line" said as "a big mistake", a recall said as an expulsion, and a claim turned round: faults the writer's instructions already forbid,
with no reader left that compares the Zulu with the English (the agent runs with ``--no-judge``, and grammar_review reads grammar and force).  Two model calls per video read the wording the video was made from,
sentence by sentence: one that sees only the isiZulu says what a listener takes from it, and one compares that with the English (read together, the reader forgave the Zulu what it had just glossed).  (dub_judge's fidelity judge, tried first, found 1 of the faults read by hand: it scores a whole unit, and
these units run to 89 s.)  The reader is a model: an opinion, not a verdict.

    python -m mathula_tv.meaning_read --job <job id> --run <run id>

Written: ``working/jobs/<job id>/output/meaning_read.json``.
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import is_dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

REPORT = "meaning_read.json"

HEARD_PROMPT = """You read isiZulu as it will be heard in a news broadcast. You do NOT get the English. Each item is a unit of the broadcast; the items follow each other. For every numbered sentence, in order, write "takes":
in plain literal English, what a listener takes from it, as its words are built. Do not repair or smooth it. Where a word points at something ("them", "that", "this", "it", "that on its own"), write what a listener
would think it points at from what has been said so far, or "nothing said". Where a sentence is not a whole thought, say so.
Reply with JSON only: {"items":[{"id":"...","sentences":[{"n":1,"takes":"..."}]}]} with one entry per id."""

COMPARE_PROMPT = """You check an isiZulu news dub against what the speaker said, before it goes out. For each unit you get "english" (an automatic transcript: it can mishear a name) and "sentences": each with its isiZulu
("zulu") and "heard", what a listener takes from that isiZulu, written by someone who never saw the English. For EVERY sentence give:
"said": the English words it renders, copied exactly.
"difference": every way "heard" is not what was said, however small, in one short sentence; "" when there is none.
"weight": 0 none; 1 the listener gets the same message (other words or order, a filler, repeat or lesser detail left out); 2 the listener gets another message.
It is 2 when: an act or a judgement is stronger, weaker or another one (a figure of speech turned into a verdict, one way of losing office said as another); who or what something is said about has changed, or what
"that" points at; a cause, a time or a condition is tied to another thing or turned round; a word points at something never said; the sentence says nothing by itself; a fact is there that the speaker did not say.
It is also 2 when the speaker plainly slipped (said a thing that contradicts the rest of what they are arguing) and the dub carries the slip: judge against what the speaker meant.
Reply with JSON only: {"items":[{"id":"...","sentences":[{"n":1,"said":"...","difference":"...","weight":0}]}]} with one entry per id."""


def english_by_segment(job_root: Path) -> dict[str, str]:
    """{segment id: its English}, from the restored transcript the agent wrote against; the recogniser's own where there is none."""
    try:
        segments = json.loads((Path(job_root) / "native_dub" / "pass1_restored_transcript.json").read_text(encoding="utf-8")).get("segments") or []
    except (OSError, ValueError):
        segments = []
    found = {str(s.get("segment_id")): str(s.get("restored_text") or s.get("source_text") or s.get("text") or "") for s in segments if s.get("segment_id") is not None}
    if found:
        return found
    from .grammar_inspect import source_english

    return source_english(job_root)


def sentences_of(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.?!])\s+", str(text or "")) if s.strip()]


def notes(units: Sequence[Mapping[str, Any]], answers: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """One line per difference, in the order of the video, with the sentence it is in; a unit or sentence the reader did not answer is said to be unread, never counted as passed."""
    lines: list[str] = []
    for unit in sorted(units, key=lambda u: u["start_s"]):
        at = int(unit["start_s"])
        where = f"{unit['id']} ({at // 60}:{at % 60:02d})"
        read = {str(s.get("n")): s for s in (answers.get(unit["id"]) or {}).get("sentences") or [] if isinstance(s, dict)}
        unread = 0
        for n, sentence in enumerate(unit["sentences"], 1):
            found = read.get(str(n))
            if found is None:
                unread += 1
            elif str(found.get("weight")) == "2":
                lines.append(f"{where}: \"{sentence}\" -> {str(found.get('difference') or '').strip()}")
        if unread:
            lines.append(f"{where}: {unread} of {len(unit['sentences'])} sentences not read")
    return lines


def read(job_root: Path, run_dir: Path, client: Any) -> dict[str, Any]:
    from .dub_judge import _call_all

    items = json.loads((Path(run_dir) / "submission.json").read_text(encoding="utf-8")).get("items") or []
    english = english_by_segment(job_root)
    units = [{"id": str(i.get("item_id")), "english": " ".join(english.get(str(x), "") for x in i.get("source_segment_ids") or []).strip(), "sentences": sentences_of(i.get("zulu_text")),
              "start_s": float(i.get("start_ms") or 0) / 1000.0} for i in items]
    usage: dict[str, int] = {}
    asked = [u for u in units if u["sentences"]]
    heard = _call_all(client, HEARD_PROMPT, [{"id": u["id"], "sentences": [{"n": n, "zulu": z} for n, z in enumerate(u["sentences"], 1)]} for u in asked], usage)
    takes = {(u["id"], str(x.get("n"))): str(x.get("takes") or "") for u in asked for x in (heard.get(u["id"]) or {}).get("sentences") or [] if isinstance(x, dict)}
    payload = [{"id": u["id"], "english": u["english"], "sentences": [{"n": n, "zulu": z, "heard": takes[(u["id"], str(n))]} for n, z in enumerate(u["sentences"], 1) if takes.get((u["id"], str(n)))]} for u in asked]
    answers = _call_all(client, COMPARE_PROMPT, [p for p in payload if p["sentences"]], usage)          # a sentence never heard is not compared, and notes() says it was not read
    return {"run": Path(run_dir).parent.parent.name, "notes": notes(units, answers), "heard": heard, "read": answers, "usage": usage}


def _careful(config: Any) -> Any:
    """The judges' model, thinking as hard as it can: a reading of two calls a video can afford it, and at the standing level it saw "a big mistake" for "a fault line" and let it through."""
    return replace(config, thinking_level="high") if is_dataclass(config) and hasattr(config, "thinking_level") else config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mathula_tv.meaning_read")
    parser.add_argument("--job", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", help="write the report here and not into the job's output folder")
    args = parser.parse_args(argv)
    from .config import load_settings
    from .dub_agent import native_client_config, new_chat_client
    from .experience_store import ExperienceStore

    work = Path(load_settings().work_dir)
    job_root = work / "jobs" / args.job
    report = read(job_root, ExperienceStore(work).repeat_dir(args.run, args.job[:8], 1), new_chat_client(_careful(native_client_config())))
    out = Path(args.out) if args.out else job_root / "output" / REPORT
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    for line in report["notes"]:
        print(f"[meaning] {line}")
    print(f"[meaning] {len(report['notes'])} to weigh; tokens {report['usage']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
