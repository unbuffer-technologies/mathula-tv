"""Two free readings of a whole script, shown to the writer on every submit (2026-12-27, from reading four finished videos by hand).

``cut_sentences``: a unit whose English stops in the middle of the speaker's sentence, which the same speaker carries on in the next unit, while the Zulu closes it with a full stop (job 48246d26: the second half
came out as "From South African voters"; job fc8caef3: "although they are there" with the solutions in the next unit).  The voice speaks nothing over a full stop, so the two halves are heard as two thoughts.

``said_often``: a phrase of two words or more that stands three times or more in the script (job 48246d26: "lokho kukodwa", the English "that on its own", three times).

Both are evidence, not gates: a speaker may really say a thing three times.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Mapping, Sequence

CLOSED = ".?!…"
TIMES = 3
LONGEST = 5


def _end(text: str) -> str:
    """The last character of a text once the quotes and brackets around its end are off."""
    return str(text or "").rstrip().rstrip("\"'”’)]").rstrip()[-1:]


def cut_sentences(items: Sequence[Mapping[str, Any]], english_of: Callable[[Mapping[str, Any]], str]) -> list[dict[str, str]]:
    found: list[dict[str, str]] = []
    for item, after in zip(items, items[1:]):
        english = str(english_of(item) or "").strip()
        zulu = str(item.get("zulu_text") or "").strip()
        if not english or not zulu or item.get("speaker_id") != after.get("speaker_id"):          # another speaker cutting in ends the sentence
            continue
        if _end(english) not in CLOSED and _end(zulu) in CLOSED:
            found.append({"item_id": str(item.get("item_id")), "next_item_id": str(after.get("item_id")),
                          "english_stops_at": " ".join(english.split()[-6:]), "zulu_closes_with": " ".join(zulu.split()[-4:])})
    return found


def said_often(items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    counts: dict[tuple[str, ...], list[str]] = {}
    for item in items:
        for clause in re.split(r"[.,;:?!…]+", str(item.get("zulu_text") or "")):
            words = re.findall(r"[^\s\"“”()]+", clause)
            for size in range(2, LONGEST + 1):
                for start in range(len(words) - size + 1):
                    gram = words[start:start + size]
                    if all(any(c.isupper() for c in w) for w in gram):          # a name said again is not a habit of the writing
                        continue
                    counts.setdefault(tuple(w.casefold() for w in gram), []).append(str(item.get("item_id")))
    often = {gram: units for gram, units in counts.items() if len(units) >= TIMES}
    inside = lambda short, long: any(long[i:i + len(short)] == short for i in range(len(long) - len(short) + 1))  # noqa: E731
    return [{"phrase": " ".join(gram), "times": len(units), "units": sorted(set(units))} for gram, units in sorted(often.items(), key=lambda kv: (-len(kv[1]), -len(kv[0])))
            if not any(len(other) > len(gram) and len(often[other]) >= len(units) and inside(gram, other) for other in often)]


def for_submit(items: Sequence[Mapping[str, Any]], english_of: Callable[[Mapping[str, Any]], str]) -> dict[str, Any]:
    """The keys a submit adds; nothing when there is nothing to say."""
    out: dict[str, Any] = {}
    cut = cut_sentences(items, english_of)
    if cut:
        out["sentences_cut_at_a_unit_edge"] = {"units": cut, "note": "The speaker's sentence runs on into the next unit but your Zulu ends here with a full stop: each half is heard as a thought of its own. Write the whole sentence in one of the two units, or end this one with a comma and continue it, with no word left pointing across the edge at something not said."}
    often = said_often(items)
    if often:
        out["phrases_said_often"] = {"phrases": often, "note": "These stand three times or more. Keep them only if the speaker really said so that often; an English filler carried word for word is left out."}
    return out
