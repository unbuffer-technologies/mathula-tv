"""Score saved grammar-test answers again against the CURRENT gold (after a builder was corrected), without asking the model anything.

    python scripts/grammar_test_rescore.py [run_dir]      (default: the newest run in working/grammar/grammar_test)
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from mathula_tv import grammar_test                                    # noqa: E402

ROOT = Path.home() / "mathula-tv" / "working" / "grammar" / "grammar_test"


def main() -> int:
    run = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted(ROOT.iterdir())[-1]
    answers = json.loads((run / "answers.json").read_text(encoding="utf-8"))
    items = grammar_test.build_items()
    arms = list(answers)
    acc = {a: defaultdict(list) for a in arms}
    for arm in arms:
        for item in items:
            reps = answers[arm].get(item.id, {})
            acc[arm][item.category].append(sum(grammar_test.correct(item, x) for x in reps.values()) / max(len(reps), 1))
    print(f"{run.name}: {len(items)} items, arms {arms}\n")
    print(f"{'category':12}" + "".join(f"{a:>12}" for a in arms))
    for cat in (*grammar_test.CATEGORIES, "ALL"):
        row = f"{cat:12}"
        for arm in arms:
            vals = [v for vs in acc[arm].values() for v in vs] if cat == "ALL" else acc[arm][cat]
            row += f"{sum(vals) / max(len(vals), 1):>12.1%}"
        print(row)
    print("\nwrong in every attempt of every arm:")
    for item in items:
        if all(sum(grammar_test.correct(item, x) for x in answers[a].get(item.id, {}).values()) == 0 for a in arms):
            seen = Counter(grammar_test.normalise(x) for a in arms for x in answers[a].get(item.id, {}).values())
            print(f"  {item.id} gold {item.accept[0]!r}: {dict(seen.most_common(3))}")
    print("\nstill wrong sometimes (not in all attempts), plain / reference:")
    for item in items:
        res = {a: sum(grammar_test.correct(item, x) for x in answers[a].get(item.id, {}).values()) for a in arms}
        if any(0 < v < 3 for v in res.values()) or (res.get("plain", 3) != res.get("reference", 3) and any(v for v in res.values())):
            print(f"  {item.id} {res} gold {item.accept[0]!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
