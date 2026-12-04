"""What the voice did with a spelled acronym (EFF, ANC, we-EFF): how long it took, and, for the acronyms whose letters we can read, which letters a phone recogniser hears.  Display only.

The voice swallows, shortens or doubles the letters of an acronym that follows a Zulu prefix (job 105f8a7b, 2026-12-02/03: "ku-EFF" lost its E in every draw; "we-EFF" came out "we-EF-EFF" once).  The sound
is the only judge, so this does not choose or discard anything: it shows the agent (and the finish listen list) what a recogniser heard, next to what the text asked for, and says plainly that it can be wrong.

* ``timing``: the seconds the voice gave the word, against what that word typically takes (od.ACRONYM_FACTOR times its weight at the unit's own pace).  On 126 acronym words the middle half ran 1.6-2.1 times
  the formula's weight, so a short one is a hint, not a verdict: swallowed draws (1.3-1.8) sit inside that range.
* ``heard``: for an acronym that is E followed by letters named with the vowel e (F, L, M, N, R, S, X: EFF, EMS), the E and the EF-style letters counted in the phones of the word's own window
  (facebook/wav2vec2-xlsr-53-espeak-cv-ft, the model of pronunciation_assess.LocalGop).  Checked by ear on 36 draws of "EFF" after ku-, kwa-, yi-, kwi-, i-, we-, ye-, ne-, kwe-: it saw the missing E after a prefix
  that does not end in i, the missing EF, and the extra EF of one echo ("we-EF-EFF").  It cannot tell whether the E is there after a prefix that ends in i (i-, yi-, kwi-): the two vowels run together.
"""
from __future__ import annotations

import json
import re
import statistics
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from . import omnivoice_duration as od

WINDOW_BEFORE_S = 0.1          # the cut around a word: a little before it starts and after it ends
WINDOW_AFTER_S = 0.1
MIN_OTHER_WORDS = 4            # the unit's own pace needs this many ordinary words
LETTER_NAMED_WITH_E = frozenset("FLMNRSX")          # letter names that say an "e" and then the letter's own sound: ef, el, em, en, er, es, ex
_PHONE_E_LETTER = {"ɛ", "ɛː", "æ"}                  # how the recogniser writes the vowel of those letter names
_PHONE_E_LONG = {"i", "iː", "ɪ"}                     # and of the letter E itself ("ee")
_ACRONYM = re.compile(r"^\W*(?P<prefix>(?:[a-z]{1,4}-)?)(?P<acronym>[A-Z]{2,6})\W*$")
_PREFIX_ENDS_IN_I = re.compile(r"(?:^|-)[a-z]*i-$")          # i-, yi-, kwi-, ngi-: its vowel runs into the E


def acronym_parts(word: str) -> tuple[str, str] | None:
    """(prefix, letters) of a spelled acronym word ("we-EFF," -> ("we-", "EFF")), else None."""
    match = _ACRONYM.match(str(word))
    return (match.group("prefix"), match.group("acronym")) if match else None


def readable(letters: str) -> bool:
    """An acronym whose letters this module reads: E, then only letters named with an e."""
    return len(letters) >= 2 and letters[0] == "E" and all(ch in LETTER_NAMED_WITH_E for ch in letters[1:])


def read_phones(phones: Sequence[str], prefix: str, letters: str) -> dict[str, Any]:
    """What the phones of an acronym word say about its letters: the E (heard, missing, or not checkable after a prefix ending in i) and the count of the e-named letters against the text's."""
    wanted = len(letters) - 1
    heard_e = sum(1 for p in phones if p in _PHONE_E_LONG)
    heard_letters = sum(1 for p in phones if p in _PHONE_E_LETTER)
    notes: list[str] = []
    e_checkable = not _PREFIX_ENDS_IN_I.search(prefix or "")
    if e_checkable and heard_e < 1:
        notes.append("no E heard (the letter E is swallowed)")
    if heard_letters < wanted:
        notes.append(f"{heard_letters} of {wanted} letters after the E heard (one is swallowed or run into the next)")
    elif heard_letters > wanted or (e_checkable and heard_e > 1):
        notes.append(f"extra sounds heard ({heard_letters} letters after the E, the text has {wanted}): a repeat, as in 'we-EF-EFF'")
    spoken = (["E"] if heard_e else []) + ["E" + ch for ch in letters[1:1 + min(heard_letters, wanted)]] + ([f"+{heard_letters - wanted} extra"] if heard_letters > wanted else [])
    return {"heard_phones": " ".join(phones), "heard": ", ".join(spoken) if e_checkable else None, "e_checkable": e_checkable, "notes": notes}


def words_of_manifest(manifest: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    natural = manifest.get("natural") or {}
    return [w for w in (natural.get("words") or []) if isinstance(w, Mapping) and w.get("text") is not None]


def timing_rows(words: Sequence[Mapping[str, Any]], factor: float = od.ACRONYM_FACTOR) -> list[dict[str, Any]]:
    """For each spelled acronym word of a unit: its seconds, and the seconds a word of that weight typically takes at this unit's own pace (the median seconds per weight of its ordinary words, times ``factor``)."""
    ordinary = []
    for w in words:
        dur = float(w["end_s"]) - float(w["start_s"])
        weight = od.weight(str(w["text"]))
        if weight > 0 and dur > 0.05 and not od.is_spelled_acronym_word(str(w["text"])):
            ordinary.append(dur / weight)
    if len(ordinary) < MIN_OTHER_WORDS:
        return []
    pace = statistics.median(ordinary)
    rows = []
    for index, w in enumerate(words):
        parts = acronym_parts(str(w["text"]))
        if not parts:
            continue
        dur = float(w["end_s"]) - float(w["start_s"])
        typical = factor * od.weight(str(w["text"])) * pace
        rows.append({"index": index, "word": str(w["text"]), "prefix": parts[0], "letters": parts[1], "start_s": float(w["start_s"]), "end_s": float(w["end_s"]),
                     "seconds": round(dur, 2), "typical_seconds": round(typical, 2), "span": w.get("span")})
    return rows


_listener: list[Any] = [None, False]


def shared_listener() -> Any | None:
    """The phone recogniser, loaded once for this process; None when it cannot be loaded (no torch, no weights): the check then shows timing only."""
    if not _listener[1]:
        _listener[1] = True
        try:
            from .pronunciation_assess import LocalGop

            _listener[0] = LocalGop()
        except Exception:        # noqa: BLE001 - a display: never a reason a measurement fails
            _listener[0] = None
    return _listener[0]


def _phones_of(audio_path: Path, start_s: float, end_s: float, listener: Any) -> list[str] | None:
    import tempfile

    import soundfile as sf

    try:
        info = sf.info(str(audio_path))
        a, b = max(0, int((start_s - WINDOW_BEFORE_S) * info.samplerate)), int((end_s + WINDOW_AFTER_S) * info.samplerate)
        audio, rate = sf.read(str(audio_path), start=a, stop=b, dtype="float32", always_2d=True)
        with tempfile.TemporaryDirectory() as folder:
            cut = Path(folder) / "word.wav"
            sf.write(str(cut), audio.mean(axis=1), rate)
            return [token for token, _, _ in listener.decode_timed(cut)]
    except Exception:        # noqa: BLE001
        return None


CAVEAT = ("a phone recogniser's reading of the word's own sound: it can be wrong, and it cannot see an E after a prefix ending in i (i-, yi-, kwi-). Where it says a letter is missing or repeated, the ear decides.")


def check_unit(audio_path: Any, listener: Any | None = None, factor: float = od.ACRONYM_FACTOR) -> dict[str, Any] | None:
    """The acronym rows of a measured unit (its audio and the manifest beside it), with what was heard where the letters are readable.  None when the unit has no spelled acronym or no word times."""
    try:
        audio_path = Path(str(audio_path))
        manifest = json.loads(audio_path.with_suffix(".omnivoice.json").read_text(encoding="utf-8"))
        rows = timing_rows(words_of_manifest(manifest), factor)
    except Exception:        # noqa: BLE001 - another voice, no manifest: nothing to show
        return None
    if not rows:
        return None
    listener = listener if listener is not None else shared_listener()
    out = []
    for row in rows:
        item = {"word": row["word"], "seconds": row["seconds"], "typical_seconds": row["typical_seconds"], "at_s": round(row["start_s"], 2), "span": row["span"]}
        if listener is not None and readable(row["letters"]):
            phones = _phones_of(audio_path, row["start_s"], row["end_s"], listener)
            if phones is not None:
                item.update(read_phones(phones, row["prefix"], row["letters"]))
        out.append(item)
    return {"acronyms": out, "note": CAVEAT}


def track_rows(track: Any, sentences: Sequence[Mapping[str, Any]], listener: Any | None = None, factor: float = od.ACRONYM_FACTOR) -> list[dict[str, Any]]:
    """Every spelled acronym of a finished dub, to listen to: ``sentences`` are the Studio's (each with its unit and its words at their time in the whole track).  The same rows as ``check_unit``, with the time in the track."""
    listener = listener if listener is not None else shared_listener()
    by_unit: dict[Any, list[dict[str, Any]]] = {}
    for sentence in sentences:
        for w in sentence.get("words") or []:
            by_unit.setdefault(sentence.get("unit"), []).append({"span": sentence.get("index"), "text": w["text"], "start_s": w["start"], "end_s": w["end"]})
    rows: list[dict[str, Any]] = []
    for unit, words in by_unit.items():
        for row in timing_rows(words, factor):
            item = {"unit": unit, "word": row["word"], "at_s": round(row["start_s"], 2), "seconds": row["seconds"], "typical_seconds": row["typical_seconds"]}
            if listener is not None and readable(row["letters"]):
                phones = _phones_of(Path(str(track)), row["start_s"], row["end_s"], listener)
                if phones is not None:
                    item.update(read_phones(phones, row["prefix"], row["letters"]))
            rows.append(item)
    return rows


def report(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """One line for each acronym a phone recogniser heard something wrong in: where to listen, and what it heard."""
    lines = []
    for row in rows:
        if row.get("notes"):
            at = float(row["at_s"])
            lines.append(f"{int(at // 60)}:{at % 60:04.1f}  {row['word'].strip(',.')}: " + "; ".join(row["notes"]) + (f" (heard {row['heard']})" if row.get("heard") else ""))
    return lines
