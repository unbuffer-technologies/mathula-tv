from __future__ import annotations

import json
from pathlib import Path

from mathula_tv import dub_reword as rw

JOB = "e323ddc471fa4d9599781a52c99ff52f"


def _output(tmp: Path, defects: list) -> Path:
    out = tmp / "jobs" / JOB / "output"
    out.mkdir(parents=True)
    (out / "draw_defects.json").write_text(json.dumps({"defects": defects}), encoding="utf-8")
    return out


def test_only_a_swallowed_syllable_is_listed_once_per_word(tmp_path: Path) -> None:
    out = _output(tmp_path, [{"kind": "swallowed_syllable", "unit": 3, "word": "ukukugxeka", "at_s": 46.3}, {"kind": "swallowed_syllable", "unit": 3, "word": "ukukugxeka", "at_s": 46.3},
                             {"kind": "stretched_word", "unit": 2, "word": "abantu", "at_s": 20.0}, {"kind": "hole_in_word", "unit": 4, "word": "yayisolwa", "at_s": 66.0}])
    assert [(d["unit"], d["word"]) for d in rw.swallowed(out)] == [(3, "ukukugxeka")]
    assert rw.swallowed(tmp_path / "nowhere") == []


def test_the_task_names_the_unit_the_word_and_what_is_wanted() -> None:
    items = [{"item_id": "seg-00001", "zulu_text": "a"}, {"item_id": "seg-00002", "zulu_text": "b"}, {"item_id": "seg-00003", "zulu_text": "Ngakho ukukugxeka kwami wukuthi"}]
    text = rw.reason([{"unit": 3, "word": "ukukugxeka", "seconds": 0.6, "syllables": 5, "seconds_a_syllable": 0.12, "unit_median": 0.15}], items)
    assert "seg-00003" in text and "ukukugxeka" in text and "Ngakho ukukugxeka kwami wukuthi" in text and "WORDING" in text and "change nothing else" in text


def test_a_run_with_nothing_swallowed_is_left_alone(tmp_path: Path) -> None:
    _output(tmp_path, [{"kind": "stretched_word", "unit": 2, "word": "abantu", "at_s": 20.0}])

    class Settings:
        work_dir = str(tmp_path)

    calls: list = []
    answer = rw.reword(Settings(), job_id=JOB, run_id="r", progress=lambda m: calls.append(m))
    assert answer == {"reworded": []} and len(calls) == 1
