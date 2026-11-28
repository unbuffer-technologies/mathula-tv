"""The English as the dub agent is shown it.

The voice clones the speaker's cadence, pauses and breathing from the audio, so the English is shown for what it SAYS, not for how it was punctuated.  An English comma is a mark of the English speaker's pause or of
English grammar; when the agent sees it, it carries it into the Zulu, and in prod-w1 every comma the voice was measured not to pause at (14 of 14) stood where the English had one.  So the commas that mark a clause or an
aside in the English (a comma followed by a lowercase word: "areas, because", "honestly, they", "party, we've") are not shown.  A comma before a capital letter or a figure stays: it separates the items of a list of names,
places or numbers, which the agent needs to read as separate, and a comma inside a figure (4,500) is not followed by a space and is never touched.  Full stops, question marks and everything else stay.

``MATHULA_ENGLISH_COMMAS=1`` shows the English as it was transcribed (for comparing runs).
"""
from __future__ import annotations

import os
import re

_CLAUSE_COMMA = re.compile(r",(?=[\"'”’)]*\s+[a-z])")


def plain(text: object) -> str:
    """``text`` without its clause and aside commas (see the module text)."""
    value = str(text or "")
    if os.environ.get("MATHULA_ENGLISH_COMMAS") == "1" or "," not in value:
        return value
    return re.sub(r"[ \t]{2,}", " ", _CLAUSE_COMMA.sub("", value))
