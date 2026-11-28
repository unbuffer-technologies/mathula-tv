"""Summarise the comma and full-stop experiments into ``working/grammar/comma_experiment/voice_breaks.json`` (what ``voice_breaks.py`` reads).  Run on the server after the experiments:

    python scripts/voice_breaks_table.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mathula_tv import voice_breaks  # noqa: E402

WORK = Path.home() / "mathula-tv" / "working"


def main() -> int:
    folder = WORK / "grammar" / "comma_experiment"
    comma = json.loads((folder / "result.json").read_text(encoding="utf-8"))["comma"]
    full = json.loads((folder / "fullstop_result.json").read_text(encoding="utf-8"))
    table = voice_breaks.build_table(comma, full["part1"], full["part2"])
    voice_breaks.table_path(WORK).write_text(json.dumps(table, ensure_ascii=False, indent=1), encoding="utf-8")
    for cls, e in sorted(table["classes"].items(), key=lambda kv: kv[1]["median_added_s"]):
        print(f"{cls:10s} comma adds {e['median_added_s']:+.2f} s (n={e['n']})" + (f"   full stop {e['pause_with_full_stop_s']} s" if "full_stop_n" in e else ""))
    print("between real sentences:", table["between_sentences"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
