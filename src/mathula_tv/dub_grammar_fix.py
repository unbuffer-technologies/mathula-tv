"""Grammar repairs, made automatically after the finish: the product's second reader (grammar_inspect) names the phrases of the finished dub that are ungrammatical, each with its fix; every
"grammar" finding whose phrase stands once in its unit is replaced by the reader's fix, the dub is finished again as a new run, and that run is kept unless it left more English talking over silence
or made a collision or an overrun (then the dub is finished again as it was).  One pass, no loop.

What it does not do: a "fused" finding (a rewrite of a long phrase: a person decides), a fix that changes a figure, a phrase that stands twice, and any unit with no finding.  Nothing is spoken or scored here:
the reader is advice, and the replacements are its own words, so the listener hears what the reader said was right.  The run keeps the voice settings of the run it came from (voice.json: the pace and the
slack the agent fitted with), which a run written by a repair agent does not."""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from . import hole_report

APPLY_KINDS = ("grammar",)
_DIGITS = re.compile(r"\d+")


def apply_fixes(items: Sequence[Mapping[str, Any]], grammar: Mapping[str, Sequence[Mapping[str, Any]]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """(the items with the reader's fixes put in, what was applied, what was left alone and why)."""
    out = [copy.deepcopy(dict(i)) for i in items]
    applied: list[dict[str, Any]] = []
    left: list[dict[str, Any]] = []
    for item in out:
        unit = str(item.get("item_id"))
        for issue in grammar.get(unit) or []:
            phrase, fix, kind = str(issue.get("phrase") or ""), str(issue.get("fix") or ""), str(issue.get("kind") or "")
            text = str(item.get("zulu_text") or "")
            why = None
            if kind not in APPLY_KINDS:
                why = f"a {kind or 'unnamed'} finding is for a person to weigh"
            elif not phrase or not fix or phrase == fix:
                why = "no replacement"
            elif text.count(phrase) != 1:
                why = f"the phrase stands {text.count(phrase)} times in the unit"
            elif _DIGITS.findall(phrase) != _DIGITS.findall(fix):
                why = "the fix changes a figure"
            if why:
                left.append({"unit": unit, "phrase": phrase, "fix": fix, "why": why})
                continue
            item["zulu_text"] = text.replace(phrase, fix)
            applied.append({"unit": unit, "phrase": phrase, "fix": fix, "problem": str(issue.get("problem") or "")})
    return out, applied, left


def _run(argv: Sequence[str], progress: Callable[[str], None]) -> int:
    progress("[grammar] " + " ".join(str(a) for a in argv[2:6]) + " ...")
    return subprocess.run(list(argv), env=os.environ.copy()).returncode


def _keep(work: Path, job_id: str, run_id: str) -> None:
    out = work / "jobs" / job_id / "output"
    out.mkdir(parents=True, exist_ok=True)
    (out / "repaired_run.txt").write_text(run_id, encoding="utf-8")


def _trouble(found: Sequence[Mapping[str, Any]]) -> tuple[int, float]:
    """(collisions and overruns, seconds of English talking over silence)."""
    return sum(1 for h in found if h.get("kind") in ("collision", "overrun")), hole_report.over_english(found)


def repair(settings: Any, *, job_id: str, run_id: str, progress: Callable[[str], None] = print, python: str | None = None) -> dict[str, Any]:
    from .dub_hole_repair import grammar_findings

    work = Path(settings.work_dir)
    py = python or sys.executable
    short = job_id[:8]
    run_root = work / "experience" / "runs" / run_id
    items = list(json.loads((run_root / short / "r1" / "submission.json").read_text(encoding="utf-8")).get("items") or [])
    _keep(work, job_id, run_id)
    try:        # the agent's measured length against the finished one, kept beside the master (what the study of the fit loop reads)
        out = work / "jobs" / job_id / "output"
        (out / "measured_vs_finished.json").write_text(json.dumps({"run": run_id, "units": hole_report.measured_vs_finished(settings, job_id, run_id)}, indent=1), encoding="utf-8")
    except Exception:                                                                   # noqa: BLE001 - a record, never a reason the repair does not run
        pass
    grammar = grammar_findings(items, work / "jobs" / job_id)
    fixed, applied, left = apply_fixes(items, grammar)
    for row in left:
        progress(f"[grammar] left alone in {row['unit']}: \"{row['phrase']}\" ({row['why']})")
    if not applied:
        progress("[grammar] nothing to fix: the second reader found no grammar error it could replace")
        return {"fixed": [], "left": left}
    new_run = f"{run_id}-g"
    target = work / "experience" / "runs" / new_run
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(run_root, target)                                                   # the whole run, so its voice.json (pace, slack) comes along
    sub_path = target / short / "r1" / "submission.json"
    data = json.loads(sub_path.read_text(encoding="utf-8"))
    data["items"] = fixed
    data["run_id"] = new_run
    sub_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    for row in applied:
        progress(f"[grammar] {row['unit']}: \"{row['phrase']}\" -> \"{row['fix']}\"")
    before = hole_report.holes(settings, job_id, run_id)
    code = _run([py, "-u", "-m", "mathula_tv.dub_finish", "--job", job_id, "--run", new_run], progress)
    if code != 0:
        progress(f"[grammar] finishing {new_run} failed (code {code}): finishing {run_id} again so the output is the dub as it was")
        _run([py, "-u", "-m", "mathula_tv.dub_finish", "--job", job_id, "--run", run_id], progress)
        return {"fixed": [], "failed": "finish", "code": code, "applied": applied}
    after = hole_report.holes(settings, job_id, new_run)
    (bad_before, over_before), (bad_after, over_after) = _trouble(before), _trouble(after)
    if bad_after > bad_before or over_after > over_before + 0.3:
        progress(f"[grammar] the fixes left more trouble ({bad_after} collision/overrun against {bad_before}; English over silence {over_after:.2f} s against {over_before:.2f} s): finishing {run_id} again")
        _run([py, "-u", "-m", "mathula_tv.dub_finish", "--job", job_id, "--run", run_id], progress)
        return {"fixed": [], "kept": run_id, "run_tried": new_run, "applied": applied, "left": left}
    _keep(work, job_id, new_run)
    progress(f"[grammar] done: {run_id} -> {new_run}; {len(applied)} fix(es); English over silence {over_before:.2f} s -> {over_after:.2f} s")
    return {"fixed": sorted({a["unit"] for a in applied}), "run": new_run, "applied": applied, "left": left, "holes_before": over_before, "holes_after": over_after}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mathula_tv.dub_grammar_fix")
    parser.add_argument("--job", required=True)
    parser.add_argument("--run", required=True)
    args = parser.parse_args(argv)
    from .config import load_settings

    print(json.dumps(repair(load_settings(), job_id=args.job, run_id=args.run), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
