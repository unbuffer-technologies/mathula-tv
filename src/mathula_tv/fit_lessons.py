"""What a fit run learned, compacted so the next run starts from it: ``working/fit_lessons.json``.

``fit_dub`` writes ``fit_report.json`` for each run: per round, the units that missed (the trigger: how far off, at the unit's pace, and whether it was already at the syllable budget), what the
model changed and why, and, measured by the service after the round, whether the unit stopped missing (``outcome``).  This module folds those reports into a short list the next run reads:

* one record per (trigger class, change), merged with a count, and ``fixed`` counted only where the service's own score stopped flagging the unit: the model's reason is kept as a hypothesis, the
  outcome is the evidence;
* what the model said cannot be fixed by rewriting (``unfixable``) is kept the same way, with its count, so the next run does not spend a round on it;
* the store is bounded (``MAX_RECORDS``, oldest and least-seen go first) and what a prompt gets is a few lines per trigger class (``for_prompt``).

No model is called here.  A lesson is a hypothesis the writer reads, not a rule: the prompt says a counter-example outweighs it.

    python -m mathula_tv.fit_lessons --show
    python -m mathula_tv.fit_lessons --ingest --job J --run R --clip C
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

FILE = "fit_lessons.json"
MAX_RECORDS = 120
PER_CLASS_SHOWN = 3
CLASSES = ("over_window", "short_at_budget", "short_with_room", "listener_point", "other")
TEXT_CHARS = 160


def trigger_class(unit: Mapping[str, Any]) -> str:
    """The kind of miss a unit was, from the numbers the service gave the round (``to_fit``): runs past its window, short with the budget already full, short with room, or a listener point only."""
    fit = unit.get("to_fit") if isinstance(unit.get("to_fit"), Mapping) else {}
    if fit:
        if float(fit.get("to_window_ms") or 0) < 0:
            return "over_window"
        if fit.get("at_budget"):
            return "short_at_budget"
        return "short_with_room"
    return "listener_point" if unit.get("flags") or unit.get("ends_early_ms") else "other"


def _path(work_dir: Path | str) -> Path:
    return Path(work_dir) / FILE


def load(work_dir: Path | str) -> dict[str, Any]:
    try:
        data = json.loads(_path(work_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    data.setdefault("records", [])
    return data


def _clip(text: Any) -> str:
    return " ".join(str(text or "").split())[:TEXT_CHARS]


def fold(records: list[dict[str, Any]], report: Mapping[str, Any], *, job_id: str) -> list[dict[str, Any]]:
    """The records with one run's report folded in."""
    out = [dict(r) for r in records]
    index = {(r["kind"], r["trigger"], r["text"]): r for r in out}
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for rnd in report.get("rounds") or []:
        triggers = rnd.get("triggers") or {}
        outcomes = rnd.get("outcomes") or {}
        for entry in rnd.get("units") or []:
            if not isinstance(entry, Mapping) or not entry.get("change"):
                continue
            unit_id = str(entry.get("item_id"))
            klass = triggers.get(unit_id) or "other"
            fixed = outcomes.get(unit_id)
            key = ("changed", klass, _clip(entry["change"]))
            record = index.get(key) or {"kind": "changed", "trigger": klass, "text": _clip(entry["change"]), "reason": _clip(entry.get("reason")), "seen": 0, "fixed": 0, "jobs": [], "last": now}
            record["seen"] += 1
            record["fixed"] += 1 if fixed is True else 0
            record["last"] = now
            if job_id not in record["jobs"]:
                record["jobs"] = [*record["jobs"], job_id][-6:]
            if key not in index:
                index[key] = record
                out.append(record)
        for entry in rnd.get("unfixable") or []:
            if not isinstance(entry, Mapping) or not entry.get("why"):
                continue
            klass = triggers.get(str(entry.get("item_id"))) or "other"
            key = ("unfixable", klass, _clip(entry["why"]))
            record = index.get(key) or {"kind": "unfixable", "trigger": klass, "text": _clip(entry["why"]), "seen": 0, "fixed": 0, "jobs": [], "last": now}
            record["seen"] += 1
            record["last"] = now
            if job_id not in record["jobs"]:
                record["jobs"] = [*record["jobs"], job_id][-6:]
            if key not in index:
                index[key] = record
                out.append(record)
    out.sort(key=lambda r: (r["fixed"], r["seen"], r["last"]), reverse=True)
    return out[:MAX_RECORDS]


def ingest(work_dir: Path | str, *, job_id: str, run_id: str, clip_id: str, directory: Path | str) -> dict[str, Any]:
    """Fold the run's fit_report.json into the store; returns what was added."""
    report = json.loads((Path(directory) / "fit_report.json").read_text(encoding="utf-8"))
    store = load(work_dir)
    before = len(store["records"])
    store["records"] = fold(store["records"], report, job_id=job_id)
    store["updated"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    path = _path(work_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(store, ensure_ascii=False, indent=1), encoding="utf-8")
    temp.replace(path)
    return {"run": run_id, "clip": clip_id, "records_before": before, "records_after": len(store["records"])}


def for_prompt(work_dir: Path | str) -> list[str]:
    """A few lines per class of miss for the writer's message: what changed and was measured to fix it (with how often), and what was left because rewriting cannot fix it."""
    lines: list[str] = []
    records = load(work_dir)["records"]
    for klass in CLASSES:
        fixed = [r for r in records if r["trigger"] == klass and r["kind"] == "changed" and r["fixed"] > 0][:PER_CLASS_SHOWN]
        left = [r for r in records if r["trigger"] == klass and r["kind"] == "unfixable"][:2]
        for r in fixed:
            lines.append(f"{klass}: {r['text']}" + (f" ({r['reason']})" if r.get("reason") else "") + f" - the score stopped flagging the unit {r['fixed']} of {r['seen']} times")
        for r in left:
            lines.append(f"{klass}: left alone because {r['text']} (said {r['seen']} times)")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mathula_tv.fit_lessons")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--ingest", action="store_true")
    parser.add_argument("--job")
    parser.add_argument("--run")
    parser.add_argument("--clip")
    args = parser.parse_args(argv)
    from .config import load_settings
    from .experience_store import ExperienceStore

    settings = load_settings()
    if args.ingest:
        clip = args.clip or str(args.job)[:8]
        print(json.dumps(ingest(settings.work_dir, job_id=args.job, run_id=args.run, clip_id=clip, directory=ExperienceStore(settings.work_dir).repeat_dir(args.run, clip, 1)), indent=2))
    if args.show or not args.ingest:
        print("\n".join(for_prompt(settings.work_dir)) or "(no lessons yet)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
