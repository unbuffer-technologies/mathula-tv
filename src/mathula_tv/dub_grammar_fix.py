"""Grammar repairs, made automatically BEFORE the finish: the product's second reader (grammar_inspect) names the phrases of the agent's final wording that are ungrammatical, each with its fix, one unit per
reading and all asked side by side; every "grammar" finding whose phrase stands once in its unit is replaced by the reader's fix and the run is kept as a copy (``<run>-g``) that the finish then makes ONCE.
(Until 2026-12-21 the finish ran first and the dub was finished a second time with the fixes, kept unless it was worse: 6.6 minutes on a 153 s clip, a second finish of 3.2 of them.)

What it does not do: a "fused" finding (a rewrite of a long phrase: a person decides), a fix that changes a figure, a phrase that stands twice, a fix that changes the unit's length by more than MAX_WEIGHT_CHANGE
points of text weight (the agent fitted the unit to its window with the length it had: a fix that moves it more is a new fit, not a grammar repair), and any unit with no finding.  Nothing is spoken or scored here; the reader
is advice, and the replacements are its own words, so the listener hears what the reader said was right.  The run keeps the voice settings of the run it came from (voice.json: the pace and slack the agent fitted with).
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import shutil
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from . import hole_report

APPLY_KINDS = ("grammar",)
MAX_WEIGHT_CHANGE = 15          # a fix that makes a unit this much text weight longer or shorter (about a second) is a new fit, not a repair
_DIGITS = re.compile(r"\d+")


def _weight(text: str) -> int:
    from .speech_density import text_weight

    return text_weight(text)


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
            elif abs(_weight(fix) - _weight(phrase)) > MAX_WEIGHT_CHANGE:
                why = f"the fix changes the length by {abs(_weight(fix) - _weight(phrase))} points"
            if why:
                left.append({"unit": unit, "phrase": phrase, "fix": fix, "why": why})
                continue
            item["zulu_text"] = text.replace(phrase, fix)
            applied.append({"unit": unit, "phrase": phrase, "fix": fix, "problem": str(issue.get("problem") or "")})
    return out, applied, left


def _keep(work: Path, job_id: str, run_id: str) -> None:
    out = work / "jobs" / job_id / "output"
    out.mkdir(parents=True, exist_ok=True)
    (out / "repaired_run.txt").write_text(run_id, encoding="utf-8")


def repair(settings: Any, *, job_id: str, run_id: str, progress: Callable[[str], None] = print, grammar_reader: Callable[..., Any] | None = None) -> dict[str, Any]:
    """Put the second reader's grammar fixes into a copy of the run (``<run>-g``) and say, in ``output/repaired_run.txt``, which run the finish is to make: the copy when there was a fix, else the run itself."""
    from .dub_hole_repair import grammar_findings

    work = Path(settings.work_dir)
    short = job_id[:8]
    run_root = work / "experience" / "runs" / run_id
    items = list(json.loads((run_root / short / "r1" / "submission.json").read_text(encoding="utf-8")).get("items") or [])
    _keep(work, job_id, run_id)
    grammar = (grammar_reader or grammar_findings)(items, work / "jobs" / job_id)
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
    _keep(work, job_id, new_run)
    progress(f"[grammar] done: {run_id} -> {new_run}; {len(applied)} fix(es) in, the finish makes {new_run}")
    return {"fixed": sorted({a["unit"] for a in applied}), "run": new_run, "applied": applied, "left": left}


def record_measured_vs_finished(settings: Any, job_id: str, run_id: str) -> None:
    """The agent's measured length against the finished one, kept beside the master (what the study of the fit loop reads); a record, never a reason a step fails."""
    try:
        out = Path(settings.work_dir) / "jobs" / job_id / "output"
        (out / "measured_vs_finished.json").write_text(json.dumps({"run": run_id, "units": hole_report.measured_vs_finished(settings, job_id, run_id)}, indent=1), encoding="utf-8")
    except Exception:                                                                   # noqa: BLE001
        pass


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
