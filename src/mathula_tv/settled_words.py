"""The words settled in earlier videos (config/settled_words.json), carried into every new one.

Each clip's glossary is decided afresh, so a word chosen once was looked up again in the next video, and a made-up one ("Khisilidi", job d2aa206e) could be decided as binding.  What is listed here wins over the
model's own choice wherever the clip's English says the word; what is listed under "never" is reported by check_text."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping

PATH = Path(__file__).resolve().parents[2] / "config" / "settled_words.json"


def load(path: Path | str | None = None) -> dict[str, Any]:
    """The file's contents; empty when it is missing or broken (a memory, never a reason a job cannot open)."""
    try:
        data = json.loads(Path(path or PATH).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _says(text: str, term: str) -> bool:
    return bool(re.search(rf"(?<![A-Za-z]){re.escape(term)}s?(?![A-Za-z])", text, re.IGNORECASE))


def apply(glossary: Mapping[str, Any], english: str, data: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The clip's glossary with the settled words its English says: their terms replace the model's for the same English, and the names kept in English join do_not_translate.  The contract's limits hold."""
    data = load() if data is None else data
    terms = [dict(t) for t in glossary.get("terms") or []]
    keep = [str(x) for x in glossary.get("do_not_translate") or []]
    settled: list[dict[str, Any]] = []
    for entry in data.get("words") or []:
        for said in entry.get("english") or []:
            if _says(english, str(said)):
                settled.append({"english": str(said), "zulu": str(entry["zulu"]), "kind": str(entry.get("kind") or "other"), "note": "settled in an earlier video"})
    taken = {t["english"].casefold() for t in settled}
    terms = settled + [t for t in terms if str(t.get("english") or "").casefold() not in taken]
    kept = [str(e["english"]) for e in data.get("keep_in_english") or [] if _says(english, str(e["english"]))]
    lowered = {k.casefold() for k in kept}
    terms = [t for t in terms if str(t.get("english") or "").casefold() not in lowered]
    keep = kept + [k for k in keep if k.casefold() not in lowered]
    return {**dict(glossary), "terms": terms[:80], "do_not_translate": keep[:30]}


def never_written(zulu: str, data: Mapping[str, Any] | None = None) -> list[str]:
    """Words of a wording that must not be used, each with what to write instead."""
    data = load() if data is None else data
    found = []
    for entry in data.get("never") or []:
        match = re.search(rf"[A-Za-z\-]*{re.escape(str(entry['stem']))}[A-Za-z\-]*", str(zulu), re.IGNORECASE)
        if match:
            found.append(f"'{match.group(0)}': write {entry['instead']} ({entry.get('why')})")
    return found
