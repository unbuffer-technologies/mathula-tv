"""Which English phrase does each dub sentence answer?  A listener's pairing, used as a best-effort hint for where the dub's blocks go.

The block placement (block_sync) puts each sentence of a unit where the English phrase it answers begins, but it can only do that where the aligned words give an anchor (names, numbers, corpus translations); where they
give none the join is left as the voice made it.  Gemini listens to the English and the dub of the clip together, with both sets of words numbered and timed, and pairs each dub phrase with the English phrase it
answers (``pairs``).  Nothing here is strict: a sentence with no pair, or whose pair is not confirmed by a second listening, is simply left where it is.

``confirmed``  the pairs of one listening that a second listening also made: the same dub phrase start, the English phrase beginning within AGREE_S of the same time.
``build``      for each unit (by its id) and each sentence in it: the normalised first word and the second at which the English phrase answering it begins (None where no confirmed pair starts at that word).
``save`` / ``load`` / ``stamp``  the file ``analysis/phrase_pairs.json`` of the job's corpus folder, and a short stamp of it for the studio's cache key.
``english_start``  the second the English phrase answering sentence ``k`` of a unit (whose first word is given) begins, else None.
``fill_targets``   the targets of ``block_sync.boundary_targets`` with each join that has none filled from the pairing (and the order kept: a target not after the one before it is dropped).

The pairing is display and hint only; it needs the dub's aligned words, so it is made from a render and used by the next one.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

FILE = "phrase_pairs.json"
AGREE_S = 0.3                   # the two listenings agree when the English phrase of a pair begins within this many seconds of the other's


def _norm(word: Any) -> str:
    return re.sub(r"[\W_]+", "", str(word or "").lower())


def confirmed(first: Sequence[Mapping[str, Any]], second: Sequence[Mapping[str, Any]], english: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """The pairs of ``first`` that ``second`` also makes: a pair of ``second`` starting at the same dub word whose English phrase begins within AGREE_S of this one's.  ``english`` are the English words (``i``, ``s``)."""
    start = {int(w["i"]): float(w["s"]) for w in english}
    out = []
    for p in first:
        try:
            z, e = int(p["dub"][0]), int(p["english"][0])
        except (KeyError, TypeError, ValueError, IndexError):
            continue
        for q in second:
            try:
                if int(q["dub"][0]) == z and abs(start[int(q["english"][0])] - start[e]) <= AGREE_S:
                    out.append(p)
                    break
            except (KeyError, TypeError, ValueError, IndexError):
                continue
    return out


def build(pairs: Sequence[Mapping[str, Any]], dub: Sequence[Mapping[str, Any]], english: Sequence[Mapping[str, Any]], unit_ids: Sequence[str]) -> dict[str, Any]:
    """{"units": {unit id: [{"first": normalised first word, "english_start": seconds or None} for each sentence]}}.

    ``dub`` are the dub's words in order (``i``, ``w``, ``unit`` = the unit's position, ``sent`` = the sentence's position in the unit); ``english`` the English words (``i``, ``s``)."""
    starts = {int(w["i"]): float(w["s"]) for w in english}
    at: dict[int, float] = {}
    for p in pairs:
        try:
            at.setdefault(int(p["dub"][0]), starts[int(p["english"][0])])
        except (KeyError, TypeError, ValueError, IndexError):
            continue
    units: dict[str, list[dict[str, Any]]] = {}
    seen: set[tuple[int, int]] = set()
    for w in dub:
        key = (int(w["unit"]), int(w["sent"]))
        if key in seen:
            continue
        seen.add(key)
        if not 0 <= key[0] < len(unit_ids):
            continue
        sentences = units.setdefault(str(unit_ids[key[0]]), [])
        while len(sentences) <= key[1]:
            sentences.append({"first": "", "english_start": None})
        sentences[key[1]] = {"first": _norm(w["w"]), "english_start": None if int(w["i"]) not in at else round(at[int(w["i"])], 3)}
    return {"version": 1, "units": units}


def _path(corpus: Path | str) -> Path:
    return Path(str(corpus)) / "analysis" / FILE


def save(corpus: Path | str, data: Mapping[str, Any]) -> None:
    path = _path(corpus)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def load(corpus: Path | str | None) -> dict[str, Any]:
    try:
        data = json.loads(_path(corpus).read_text(encoding="utf-8")) if corpus else {}
    except (OSError, ValueError):
        data = {}
    return data if isinstance(data, dict) and isinstance(data.get("units"), dict) else {"units": {}}


def stamp(corpus: Path | str | None) -> str:
    """A short fingerprint of the file for a cache key ('' when there is none)."""
    try:
        return hashlib.sha256(_path(corpus).read_bytes()).hexdigest()[:12] if corpus else ""
    except OSError:
        return ""


def english_start(corpus: Path | str | None, unit_id: str, k: int, first_word: str) -> float | None:
    """Where the English phrase answering sentence ``k`` of the unit begins, if the pairing has one for it and the sentence's first word is the one it was made for."""
    entries = load(corpus)["units"].get(str(unit_id)) or []
    if not 0 <= k < len(entries):
        return None
    entry = entries[k]
    if not isinstance(entry, dict) or entry.get("english_start") is None or entry.get("first") != _norm(first_word):
        return None
    return float(entry["english_start"])


def fill_targets(targets: Sequence[float | None], spans: Sequence[str], unit_id: str, corpus: Path | str | None, first_english_s: float) -> list[float | None]:
    """``targets`` (one per join between the unit's spans: seconds after the speaker's first word) with each missing one taken from the pairing: the English phrase answering the span after the join begins
    at its ``english_start``.  A target is kept only if it is after the one before it."""
    out: list[float | None] = list(targets)
    for i in range(len(out)):
        if out[i] is not None or i + 1 >= len(spans):
            continue
        words = str(spans[i + 1]).split()
        wanted = english_start(corpus, unit_id, i + 1, words[0] if words else "")
        if wanted is not None and wanted - float(first_english_s) > 0:
            out[i] = round(wanted - float(first_english_s), 3)
    for i in range(1, len(out)):
        if out[i] is not None and out[i - 1] is not None and out[i] <= out[i - 1]:
            out[i] = None
    return out
