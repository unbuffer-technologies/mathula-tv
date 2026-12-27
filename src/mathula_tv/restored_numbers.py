"""Every number the recogniser heard must survive restoration (job 4b7fdb87: "february 2026" came out of restoration as 2024, unlogged, and the dub said 2024).

Compares, segment by segment, the numbers of the source text with those of the restored text.  Where exactly one number the recogniser wrote in digits was changed to another of the same length, the heard one is
put back and noted on the segment; anything else is only reported.  ``python -m mathula_tv.restored_numbers JOBPREFIX...`` reports; ``--fix`` also writes."""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

SMALL = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split())}
TENS = {w: 10 * i for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
SCALE = {"hundred": 100, "thousand": 1000, "million": 10**6, "billion": 10**9}


def values(text: str) -> Counter:
    """The figures of an English text as values, however written ("400 ,000" and "four hundred thousand" are 400000)."""
    text = re.sub(r"(?<=\d)\s*,\s*(?=\d{3})", "", str(text or "").lower())
    found: Counter = Counter()
    run: list[float] = []

    def close() -> None:
        if len(run) > 1 and 10 <= run[0] <= 20 and 10 <= run[1] < 100 and max(run) < 100:          # "twenty twenty six", "nineteen eighty four"
            found[run[0] * 100 + sum(run[1:])] += 1
            run.clear()
        if run:
            total = part = 0
            for v in run:
                if v >= 1000:
                    total, part = total + max(part, 1) * v, 0
                elif v == 100:
                    part = max(part, 1) * 100
                else:
                    part += v
            if total + part > 1:          # "one" is mostly not a figure
                found[total + part] += 1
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


def put_back(restored: str, wrong: Any, heard: Any) -> str | None:
    """``restored`` with the figure ``wrong`` written as ``heard``; None when ``wrong`` is not there in digits exactly once."""
    spots = [m for m in re.finditer(r"\d+(?:,\d{3})*(?:\.\d+)?", restored) if values(m.group()) == Counter([wrong])]
    if len(spots) != 1:
        return None
    return restored[: spots[0].start()] + str(heard) + restored[spots[0].end():]


def check(job_root: Path, *, fix: bool = False) -> list[str]:
    """What differs, one line a segment; with ``fix`` the single swapped figures are put back in the restored transcript."""
    path = Path(job_root) / "native_dub" / "pass1_restored_transcript.json"
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    lines, changed = [], False
    for s in data.get("segments") or []:
        heard, kept = values(s.get("source_text")), values(s.get("restored_text"))
        lost, new = list((heard - kept).elements()), list((kept - heard).elements())
        if not lost and not new:
            continue
        line = f"{s.get('segment_id')} at {int(s.get('start_ms') or 0) / 1000:.0f} s: the recogniser heard {lost}, restored has {new}"
        swapped = len(lost) == 1 and len(new) == 1 and len(str(lost[0])) == len(str(new[0])) and str(lost[0]) in re.sub(r"(?<=\d)\s*,\s*(?=\d{3})", "", str(s.get("source_text") or ""))
        text = put_back(str(s.get("restored_text") or ""), new[0], lost[0]) if fix and swapped else None
        if text is not None:
            s["number_put_back"] = {"restored_had": new[0], "heard": lost[0]}
            s["restored_text"], changed = text, True
            line += " -> the heard figure is put back"
        lines.append(line)
    if changed:
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(path)
    return lines


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    fix = "--fix" in args
    for prefix in (a for a in args if a != "--fix"):
        jobs = sorted(Path("working/jobs").glob(prefix + "*"))
        lines = check(jobs[0], fix=fix) if jobs else ["no such job"]
        print(prefix, "; ".join(lines) if lines else "numbers agree")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
