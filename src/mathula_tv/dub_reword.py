"""Reword what the voice cannot say: one agent repair of the units whose finished audio still swallows a syllable, then the finish again.  Bounded: one attempt, never a loop.

    python -m mathula_tv.dub_reword --job <job id> --run <run id>

The take repair (omnivoice_tts, ``repair_defects``) speaks a unit again when a word of it has a hole, is dragged out or loses a syllable of a doubled pair (ku-ku, draw_defects ``swallowed_syllable``) and keeps the
better take.  When the same word goes by too fast in every take, drawing again cannot mend it: the voice gives a word time by its letters, and a word with a syllable to every two letters is squeezed (job e323ddc4
"ukukugxeka": 0.50, 0.52, 0.60 and 0.60 s in four draws, and the listener heard "ukugxeka" in the draws it listened to).  What is left is another WORDING, which only the agent can write, so this module asks it for exactly that:
the units the finish left with a swallowed syllable (``draw_defects.json`` beside the master) are given to one focused agent run (``dub_production --repair-from --focus-units --focus-reason``), and the run it writes is finished.
A run with nothing swallowed is left alone (no tokens, no time); a repair that fails leaves the dub as it was (the original run is finished again if the new finish had started).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

AGENT_BELOW_BAR = 2          # dub_production's exit code for a run that did not meet the bar (the service accepts it, dub_service_mcp.AGENT_BELOW_BAR)
KIND = "swallowed_syllable"


def swallowed(output_dir: Path) -> list[dict[str, Any]]:
    """The swallowed-syllable defects in ``draw_defects.json`` beside the master (dub_finish.defect_audit), one per word: [{"unit" (1 is the first), "word", "at_s", ...}]."""
    try:
        found = json.loads((Path(output_dir) / "draw_defects.json").read_text(encoding="utf-8")).get("defects") or []
    except (OSError, ValueError):
        return []
    seen: set[tuple[Any, Any]] = set()
    out = []
    for defect in found:
        key = (defect.get("unit"), defect.get("word"))
        if defect.get("kind") == KIND and key not in seen:
            seen.add(key)
            out.append(defect)
    return out


def reason(defects: Sequence[dict[str, Any]], items: Sequence[dict[str, Any]]) -> str:
    """The agent's whole task for this repair: which word of which unit, what the voice does to it, and what is wanted instead."""
    lines = ["The voice drops a syllable of a word that has a syllable said twice in a row (ku-ku, la-la): it gives a word time by its letters, and such a word has a syllable to every two letters, so it is squeezed. "
             "The unit was spoken again several times and the same word went by too fast every time, so no new draw will mend it: the WORDING has to change. "
             "In each unit below, reword the phrase so that no word of four or more syllables has a syllable said twice in a row (use another form of the verb, drop an object concord the sentence does not need, or another word). "
             "Keep every fact and the meaning exactly; keep the Zulu natural (a native speaker's phrasing, not a calque); change nothing else in the unit; do not touch the other units. "
             "Do not use a spelling trick or a hyphen to hide the word: the voice reads the words as written.", ""]
    for defect in defects:
        index = int(defect["unit"]) - 1
        item = items[index] if 0 <= index < len(items) else {}
        lines.append(f"- unit {item.get('item_id', index + 1)}: the word \"{defect['word']}\" goes by in {defect.get('seconds', 0):.2f} s for {defect.get('syllables', 0)} syllables "
                     f"({defect.get('seconds_a_syllable', 0):.2f} s each, the unit's median {defect.get('unit_median', 0):.2f}). Its text now: {item.get('zulu_text', '')}")
    return "\n".join(lines)


def _run(argv: Sequence[str], progress: Callable[[str], None]) -> int:
    progress("[reword] " + " ".join(str(a) for a in argv[2:6]) + " ...")
    return subprocess.run(list(argv), env=os.environ.copy()).returncode


def reword(settings: Any, *, job_id: str, run_id: str, progress: Callable[[str], None] = print, python: str | None = None) -> dict[str, Any]:
    work = Path(settings.work_dir)
    output = work / "jobs" / job_id / "output"
    defects = swallowed(output)
    if not defects:
        progress("[reword] no syllable is swallowed in the finished audio: nothing to reword")
        return {"reworded": []}
    py = python or sys.executable
    run_dir = work / "experience" / "runs" / run_id / job_id[:8] / "r1"
    items = list(json.loads((run_dir / "submission.json").read_text(encoding="utf-8")).get("items") or [])
    units = sorted({int(d["unit"]) for d in defects})
    ids = [items[u - 1]["item_id"] for u in units if 0 < u <= len(items)]
    if not ids:
        return {"reworded": [], "note": "the units of the defects are not in the submission"}
    new_run = f"{run_id}-w"
    note = work / "scratch" / f"reword_{new_run}.txt"
    note.parent.mkdir(parents=True, exist_ok=True)
    note.write_text(reason(defects, items), encoding="utf-8")
    progress(f"[reword] {len(defects)} swallowed word(s) in units {units}: one agent repair of {','.join(ids)} as run {new_run}")
    code = _run([py, "-u", "-m", "mathula_tv.dub_production", "--job", job_id, "--run-id", new_run, "--repair-from", run_id, "--focus-units", ",".join(ids), "--focus-reason", "@" + str(note),
                 "--mode", "live", "--no-reflect", "--no-judge", "--no-render", "--fresh"], progress)
    if code not in (0, AGENT_BELOW_BAR):
        progress(f"[reword] the repair run ended with code {code}: the dub stays as it was")
        return {"reworded": [], "failed": "repair", "code": code}
    code = _run([py, "-u", "-m", "mathula_tv.dub_finish", "--job", job_id, "--run", new_run], progress)
    if code != 0:
        progress(f"[reword] finishing {new_run} failed (code {code}): finishing {run_id} again so the output is the dub as it was")
        _run([py, "-u", "-m", "mathula_tv.dub_finish", "--job", job_id, "--run", run_id], progress)
        return {"reworded": [], "failed": "finish", "code": code}
    left = swallowed(output)
    progress(f"[reword] done: {run_id} -> {new_run}; swallowed syllables left: {len(left)}")
    return {"reworded": ids, "run": new_run, "still_swallowed": [d["word"] for d in left]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mathula_tv.dub_reword")
    parser.add_argument("--job", required=True)
    parser.add_argument("--run", required=True)
    args = parser.parse_args(argv)
    from .config import load_settings

    print(json.dumps(reword(load_settings(), job_id=args.job, run_id=args.run), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
