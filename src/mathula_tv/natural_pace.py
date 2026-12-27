"""Natural isiZulu pace in the full dub: what the per-sentence path does, for ``omnivoice_tts.speak``.

The listener, 2026-12-27, on job 48246d26 (every sentence 122-136% of natural Zulu): "this should not be possible because pin duration + % trageting natural zulu pace", then "check how we processed cdcb5e0f and
update the agent with the lessons and settings".  Job cdcb5e0f was made with: every sentence asked for the length natural Zulu takes (zulu_pace.ask_s at 100%), one sentence a generation, nothing spoken after
"." or "?" and no lead-in after one, up to 8 takes until one is at pace (within 8%) with no faded word, and a reference clip that does not stutter.  Switched on by ``OMNIVOICE_NATURAL_PACE=1``."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import zulu_pace as zp

BAND = 0.08          # a take this close to natural pace is good (sentence_dub.SPEED_BAND)
TAKES = 8          # the most takes of a unit while a sentence of it has none that is good
FADED_DB = -8.0          # a word this far under its sentence was swallowed (sentence_dub.FADED_DB)
SHORT_S = 1.2          # s of normal talk: a shorter line ("Yebo.") is left to the voice; the least length that can be asked is about 2 s, which drags one word out
STUTTER_COST = 0.5          # what each word said twice in a row costs a clip as a reference; at most three count
_ENDS = re.compile(r"""[.?!]["'”’)\]]*\s*$""")


def models(job_root: Path | str | None) -> tuple[Mapping[str, Any], Mapping[str, Any]] | None:
    """(the Zulu phrase model, the voice's fill model) from the working folder of this job, None when they have not been fitted."""
    places = [] if job_root is None else list(Path(job_root).parents[:3])          # job_root is the job's corpus folder (working/experience/corpus/<job>)
    for work in [*places, Path("working")]:
        table, voice = zp.load(work)
        if table is not None and voice is not None:
            return table, voice
    return None


def leads_in(previous: str | None) -> bool:
    """Whether the sentence before may lead a take in: not after "." or "?" (the user's rule: nothing is spoken after such a sentence either)."""
    return bool(previous) and not _ENDS.search(str(previous))


def asked(text: str, table: Mapping[str, Any], voice: Mapping[str, Any]) -> float | None:
    """The length to ask the voice for so that ``text`` is said at natural pace; None for a line too short to ask a length of (SHORT_S)."""
    return None if zp.speech_s(text, table) < SHORT_S else zp.ask_s(text, 100.0, table, voice)


def off(words: Sequence[Mapping[str, Any]], table: Mapping[str, Any]) -> float:
    """How far a timed sentence is from natural pace (0.10 = 10% faster or slower); 0 when it cannot be read or is too short to judge (SHORT_S)."""
    short = not words or zp.speech_s(" ".join(str(w["text"]) for w in words), table) < SHORT_S
    speed = None if short else zp.speed(words, table)
    return 0.0 if not speed else abs(speed / 100.0 - 1.0)


def stutters(text: str) -> int:
    """Words said twice in a row ("And and and and it was expected" has 3): a clip like that teaches the voice the stumble."""
    words = [w for w in (re.sub(r"[^\w'-]", "", x).casefold() for x in str(text or "").split()) if w]
    return sum(a == b for a, b in zip(words, words[1:]))
