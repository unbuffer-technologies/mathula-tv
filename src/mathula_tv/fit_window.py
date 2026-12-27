"""Will a Zulu wording fit its English window?  Answered before anything is voiced, so the writer corrects itself for free (the listener, 2026-12-26:
"it can iterate and self correct without expensive omnivoice calls").

Measured on 543 takes of one job, two speakers (2026-12-26):
  - asked the calculated length (zulu_pace.ask_s), a take came out at the calculated length on average (middle -0.02 s, 1 sd 0.32 s, 8 in 10 within 0.3 s);
  - each extra second asked gives 0.71 s of sentence (0.24 talking, 0.42 pauses), so the asked length (the pin) moves a sentence a little without moving the words' pace much;
  - a pin 8-14% shorter than the calculated one sped the words up 4 points, a longer one slowed them 4; takes within natural pace fell from 70% to about 50%.
So a wording fits when the calculated pin (or a slightly shorter one, for a wording a little long) makes it likely that one of 8 takes lands inside the window.  Otherwise the wording is what has to change, and
this says by how much.  The pin never goes OVER the calculated one (the listener, 2026-12-26: "If we need more time that the weight algorithm dictates then there is something wrong with how the sentence is
constructed"): the extra time went into pauses while the words stayed quick.

``window`` is the seconds from the sentence's first word to its last that may be used (``window_s``).

    python -m mathula_tv.fit_window plan SHEET
    python -m mathula_tv.fit_window weigh SHEET N "wording" ["another wording" ...]
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Mapping

from . import zulu_pace as zp

DIAL = 0.71              # seconds of sentence for each extra second asked
STRETCH = 0.08           # the pin may go this share UNDER the calculated one, never over it
LEFT_S = 0.6             # the most a take may fall short of its window (with the 0.4 s kept before the next sentence that is 1.0 s of silence)
AIM_S = 0.3              # a length is aimed this far inside the window
TAKES = 8
SURE = 0.75              # a wording "fits" when the chance that one of the takes fits is at least this; even the best one only reaches about 0.83
BIAS_SD = 0.2            # a wording's own offset from the calculated length, shared by all its takes, 1 sd
PACE_OFF = 0.15          # the share of wordings the voice says too fast or slow on every take, whatever the pin
_NODES = ((-2.0, 0.061), (-1.0, 0.245), (0.0, 0.388), (1.0, 0.245), (2.0, 0.061))
TALK_TO_LENGTH = 1.19          # seconds of sentence for each second of calculated talking time (the pin formula's own slope)
SOUND_S, WORD_S = 0.098, 0.5          # seconds of talking for one more sound, and for one more word of about six sounds


def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def spread_s(expected: float) -> float:
    """1 sd of one take of a wording against that wording's own length: about 0.14 s for a two-second sentence, 0.25 s for a long one."""
    return 0.7 * min(0.35, 0.18 + 0.012 * expected)


def natural_share(stretch: float) -> float:
    """The share of takes within 8% of natural pace when the pin is ``stretch`` (a share) from the calculated one: 70% at it, 54% at 8% off."""
    return max(0.3, 0.7 - 2.0 * abs(stretch))


def chance(expected: float, window: float, takes: int = TAKES, stretch: float = 0.0) -> float:
    """The chance that at least one of ``takes`` takes lands in [window - LEFT_S, window] at a natural pace, when a take is expected to be ``expected`` long.
    Fitted on 59 wordings (2026-12-26): where it says 70-80%, a fitting take turned up 77% of the time; 80-90%, 87%; under 20%, 5%."""
    sd, share, total = spread_s(expected), natural_share(stretch), 0.0
    for z, weight in _NODES:
        middle = expected + z * BIAS_SD
        one = share * max(0.0, _phi((window - middle) / sd) - _phi((window - LEFT_S - middle) / sd))
        total += weight * (1.0 - (1.0 - one) ** takes)
    return (1.0 - PACE_OFF) * total


def plan(text: str, window: float, table: Mapping[str, Any], voice: Mapping[str, Any]) -> dict[str, Any]:
    """The pin to ask for this wording in this window, the length expected from it, the chance that one of 8 takes fits, and what to change in the wording when the chance is low."""
    natural_pin = zp.ask_s(text, 100.0, table, voice)
    natural = natural_pin - float(voice["overhead"])
    pin = natural_pin
    if natural > window - 0.1:          # a little long: a shorter pin may bring it in.  A short wording gets no extra time: it needs words
        move = (window - AIM_S - natural) / DIAL
        pin = natural_pin + max(-STRETCH * natural_pin, min(0.0, move))
    expected = natural + DIAL * (pin - natural_pin)
    likely = chance(expected, window, stretch=pin / natural_pin - 1.0)
    talk = 0.0 if likely >= SURE else (window - AIM_S - natural) / TALK_TO_LENGTH          # seconds of talking to add (negative: to cut)
    return {"window": round(window, 2), "natural_s": round(natural, 2), "natural_pin": round(natural_pin, 2), "pin": round(pin, 2), "expected_s": round(expected, 2), "chance": round(likely, 3),
            "fits": likely >= SURE, "talk_change_s": round(talk, 2), "words_change": round(talk / WORD_S), "sounds_change": round(talk / SOUND_S)}


def advice(p: Mapping[str, Any]) -> str:
    """One line for a writer: what the plan means."""
    head = f"window {p['window']:.2f} s, this wording is {p['natural_s']:.2f} s at natural pace"
    if p["fits"]:
        moved = "" if abs(p["pin"] - p["natural_pin"]) < 0.05 else f" (natural is {p['natural_pin']:.2f})"
        return f"{head}: FITS, ask for {p['pin']:.2f} s{moved}, chance that one of {TAKES} takes fits {100 * p['chance']:.0f}%"
    what = "add" if p["talk_change_s"] > 0 else "cut"
    size = f"about {max(1, abs(p['words_change']))} word{'s' if abs(p['words_change']) > 1 else ''} ({abs(p['sounds_change'])} sounds, {abs(p['talk_change_s']):.1f} s of talking)"
    return f"{head}: {'TOO SHORT' if what == 'add' else 'TOO LONG'}, {what} {size} | chance as it is {100 * p['chance']:.0f}%"


def window_s(start: float, next_start: float, text: str) -> float:
    """The seconds a sentence may use: to the next one's start, less the silence kept before it (a full stop's less the allowed overflow)."""
    from . import sentence_dub as sd

    words = text.split()
    return next_start - start - sd.space_s([{"text": words[-1]}] if words else [])


def placed(work: Path, sheet: Mapping[str, Any]) -> list[tuple[float, float | None]]:
    """(start, next sentence's start) of each sentence where a build of the sheet would put it; the last one ends where its English does."""
    from . import sentence_dub as sd

    dub = sd.dub_words(sheet)
    count = len(sheet["sentences"])
    starts = [min(a for a, _, k in dub if k == n) for n in range(1, count + 1)]
    last = sheet["sentences"][-1]
    end = last.get("english_end")
    return [(starts[i], starts[i + 1] if i + 1 < count else (float(end) + 0.4 if end else None)) for i in range(count)]


def current(sheet: Mapping[str, Any], n: int) -> str:
    from . import sentence_dub as sd

    entry = sheet["sentences"][n - 1]
    choice = entry.get("choice")
    text = sd.take_of(entry, choice["take"])["text"] if choice and choice["take"] != "locked" else entry["text"]
    return text.replace("...", ",")


def main(argv: list[str] | None = None) -> int:
    from . import sentence_dub as sd

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["plan", "weigh"])
    parser.add_argument("sheet")
    parser.add_argument("rest", nargs="*", help="weigh: the sentence number, then the wordings")
    parser.add_argument("--work", default="working")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    work = Path(args.work)
    sheet = sd.load(work, args.sheet)
    table, voice = sd.models(work)
    spots = placed(work, sheet)
    if args.command == "weigh":
        n = int(args.rest[0])
        start, nxt = spots[n - 1]
        for text in args.rest[1:]:
            print(advice(plan(text, window_s(start, nxt, text), table, voice)) + f"\n    {text}")
        return 0
    for n, (start, nxt) in enumerate(spots, 1):
        if nxt is None:
            continue
        text = current(sheet, n)
        print(f"{n:2d} | {advice(plan(text, window_s(start, nxt, text), table, voice))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
