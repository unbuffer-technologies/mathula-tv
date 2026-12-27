"""Repair what a finished dub still has wrong, the way a person did it by hand on job 66b33a83 and 801d7c80 (2026-12-20): measure the finished audio, trace each hole to its cause, ask the second reader about the grammar,
give the agent ONE focused run over the units that need it, finish again, and keep the better of the two renders.  Bounded: one attempt, never a loop.

    python -m mathula_tv.dub_hole_repair --job <job id> --run <run id>

What is repaired (hole_report): a unit that ends before its window while the English is still speaking (it says too little: the agent is told what the English still says there), and a sentence that ends after the English
phrase for the next one has begun (it says too much: shorten THAT sentence).  A matched pause and the voice's own pause inside a sentence are reported, never repaired.  What is read (grammar_inspect): the phrases the
second reader finds ungrammatical, each with its fix; the agent applies the ones it agrees with or the English shows wrong.  A run with nothing to repair is left alone (no tokens, no time); a repair that fails, or
leaves more English talking over silence than before, leaves the dub as it was (the original run is finished again).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from . import hole_report

AGENT_BELOW_BAR = 2          # dub_production's exit code for a run that did not meet the bar (accepted, as in dub_reword)


def grammar_findings(items: Sequence[Mapping[str, Any]], job_root: Path) -> dict[str, list[dict[str, Any]]]:
    """{item id: [issue]} from the product's second reader (grammar_inspect); nothing when the reader cannot be reached (a repair never waits on an opinion)."""
    try:
        from .dub_agent import native_client_config, new_chat_client
        from .grammar_inspect import inspect, job_glossary, source_english

        report = inspect(items, source_english(job_root), new_chat_client(native_client_config()), job_glossary(Path(job_root) / "native_dub"))
    except Exception:                                                                   # noqa: BLE001 - advice only
        return {}
    return {row["item_id"]: list(row["issues"]) for row in report["units"] if row["issues"]}


def reason(found: Sequence[Mapping[str, Any]], grammar: Mapping[str, Sequence[Mapping[str, Any]]], items: Sequence[Mapping[str, Any]]) -> str:
    """The agent's whole task for this repair: each open hole with its cause, each grammar finding with its fix, and the rules that kept earlier repairs from doing harm."""
    text = {str(i.get("item_id")): str(i.get("zulu_text") or "") for i in items}
    lines = ["This dub was finished and its audio measured. Change ONLY the units named below, and only what each line asks. A hole is a symptom of something the render did: never write '!' or '...' or a ~pause marker to cover one, "
             "never pad with filler or address words. Say what the English says. Edit each unit once, in one pass, then measure it again: any edit re-draws what follows it in the unit.", ""]
    for hole in hole_report.repairable(found):
        unit = hole["unit"]
        if hole["kind"] == "unit_short":
            lines.append(f"- {unit} ENDS {hole['unit_ends_before_window_s']:.2f} s BEFORE ITS WINDOW (the window ends at {hole['window_end_s']:.2f} s) and the English speaker is still talking for {hole['english_inside_s']:.2f} s of the "
                         f"{hole['seconds']:.2f} s of silence before the next unit. The English there: \"{hole['english']}\". The unit says too little: put into its LAST sentence what the English still says in that stretch "
                         f"(a fact or a clause the Zulu left out), as natural Zulu. Its text now: {text.get(unit, '')}")
        elif hole["kind"] == "collision":
            lines.append(f"- {unit} RUNS {hole['overlap_s']:.2f} s INTO {hole['next_unit']}: its last word ends at {hole['unit_end_s']:.2f} s (its window ends at {hole['window_end_s']:.2f} s) and {hole['next_unit']} begins at "
                         f"{hole['next_starts_s']:.2f} s, so two voices talk over each other. The unit says too much: cut it (leave a least-important detail out of its LAST sentences, never a fact the English stresses), do not touch "
                         f"{hole['next_unit']}. The English there: \"{hole['english']}\". Its text now: {text.get(unit, '')}")
        else:
            lines.append(f"- {unit} sentence {hole['sentence']} ENDS {hole['late_s']:.2f} s AFTER the English phrase for the next sentence has begun (at {hole['english_phrase_begins_s']:.2f} s), so the join sits at its floor and a hole of "
                         f"{hole['seconds']:.2f} s follows ('{hole['after']}' ... '{hole['before']}'). The English there: \"{hole['english']}\". Shorten THAT sentence (leave a least-important detail out); do not lengthen the next one. "
                         f"Its text now: {text.get(unit, '')}")
    for unit, issues in grammar.items():
        for issue in issues:
            lines.append(f"- {unit} GRAMMAR (the second reader, an opinion): \"{issue.get('phrase', '')}\": {issue.get('problem', '')}  ->  {issue.get('fix', '')}. Apply it when you agree or the English shows the Zulu wrong; "
                         "leave a phrase you can defend (an English-speaking reader is often wrong about applicatives, locatives after na-, and compaction made for fit).")
    return "\n".join(lines)


def units_to_repair(found: Sequence[Mapping[str, Any]], grammar: Mapping[str, Sequence[Any]]) -> list[str]:
    return sorted({h["unit"] for h in hole_report.repairable(found)} | set(grammar))


def _run(argv: Sequence[str], progress: Callable[[str], None]) -> int:
    progress("[repair] " + " ".join(str(a) for a in argv[2:6]) + " ...")
    return subprocess.run(list(argv), env=os.environ.copy()).returncode


def _keep(work: Path, job_id: str, run_id: str) -> None:
    """Write which run's audio is in the output now (``output/repaired_run.txt``): the stages after this one continue from that run."""
    out = work / "jobs" / job_id / "output"
    out.mkdir(parents=True, exist_ok=True)
    (out / "repaired_run.txt").write_text(run_id, encoding="utf-8")


def repair(settings: Any, *, job_id: str, run_id: str, progress: Callable[[str], None] = print, python: str | None = None) -> dict[str, Any]:
    work = Path(settings.work_dir)
    _keep(work, job_id, run_id)                                                         # until a repair is kept, the run the caller gave is the one in the output
    py = python or sys.executable
    run_dir = work / "experience" / "runs" / run_id / job_id[:8] / "r1"
    items = list(json.loads((run_dir / "submission.json").read_text(encoding="utf-8")).get("items") or [])
    before = hole_report.holes(settings, job_id, run_id)
    try:        # the agent's measured length against the finished one, per unit, kept beside the master: what the next study of the fit loop reads (the measure audio is pruned after a run)
        out = work / "jobs" / job_id / "output"
        out.mkdir(parents=True, exist_ok=True)
        (out / "measured_vs_finished.json").write_text(json.dumps({"run": run_id, "units": hole_report.measured_vs_finished(settings, job_id, run_id)}, indent=1), encoding="utf-8")
    except Exception:                                                                   # noqa: BLE001 - a record, never a reason the repair does not run
        pass
    grammar = grammar_findings(items, work / "jobs" / job_id)
    ids = [i for i in units_to_repair(before, grammar) if i in {str(x.get("item_id")) for x in items}]
    if not ids:
        progress("[repair] no unit is short or running over and the second reader has nothing to say: nothing to repair")
        return {"repaired": [], "holes": hole_report.over_english(before)}
    new_run = f"{run_id}-x"
    note = work / "scratch" / f"repair_{new_run}.txt"
    note.parent.mkdir(parents=True, exist_ok=True)
    note.write_text(reason(before, grammar, items), encoding="utf-8")
    progress(f"[repair] units {','.join(ids)}: {len(hole_report.repairable(before))} hole(s), {sum(len(v) for v in grammar.values())} grammar finding(s); one agent repair as run {new_run}")
    code = _run([py, "-u", "-m", "mathula_tv.dub_production", "--job", job_id, "--run-id", new_run, "--repair-from", run_id, "--focus-units", ",".join(ids), "--focus-reason", "@" + str(note),
                 "--mode", "live", "--no-reflect", "--no-judge", "--no-render", "--fresh"], progress)
    if code not in (0, AGENT_BELOW_BAR):
        progress(f"[repair] the repair run ended with code {code}: the dub stays as it was")
        return {"repaired": [], "failed": "repair", "code": code}
    code = _run([py, "-u", "-m", "mathula_tv.dub_finish", "--job", job_id, "--run", new_run], progress)
    if code != 0:
        progress(f"[repair] finishing {new_run} failed (code {code}): finishing {run_id} again so the output is the dub as it was")
        _run([py, "-u", "-m", "mathula_tv.dub_finish", "--job", job_id, "--run", run_id], progress)
        return {"repaired": [], "failed": "finish", "code": code}
    after = hole_report.holes(settings, job_id, new_run)
    was, now = hole_report.over_english(before), hole_report.over_english(after)
    if now > was:
        progress(f"[repair] the repair left more English talking over silence ({now:.2f} s against {was:.2f} s): finishing {run_id} again so the output is the dub as it was")
        _run([py, "-u", "-m", "mathula_tv.dub_finish", "--job", job_id, "--run", run_id], progress)
        return {"repaired": [], "kept": run_id, "holes_before": was, "holes_after": now, "run_tried": new_run}
    _keep(work, job_id, new_run)
    progress(f"[repair] done: {run_id} -> {new_run}; English over silence {was:.2f} s -> {now:.2f} s")
    return {"repaired": ids, "run": new_run, "holes_before": was, "holes_after": now}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mathula_tv.dub_hole_repair")
    parser.add_argument("--job", required=True)
    parser.add_argument("--run", required=True)
    args = parser.parse_args(argv)
    from .config import load_settings

    print(json.dumps(repair(load_settings(), job_id=args.job, run_id=args.run), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
