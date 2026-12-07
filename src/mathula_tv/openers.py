"""An English lead-in that is a filler of unscripted speech ("Well,", "So,", "You know,", "I mean,"): a reminder for the agent, never a gate.

The speaker is thinking aloud: "Well, I can only speak for our party" is what a person says while finding the words, and it carries no content.  A dub is written with time to think, so a prepared speaker
would not say it: the line opens on what he means, worded the way a Zulu speaker would put it with time to choose ("Ngiyaxolisa, mina ngikhulumela kuphela i-MK Party").  The agent rendered "Well," as "Phela"
(job 498abe36 live-9 1:52): "phela" continues a train of thought and is not a Zulu opening, and no word can stand for a filler whose English job is to buy time.  Aligned human translations are not consulted:
translators carry the English moves over, which is the mistake.  A lead-in that carries content ("Yes,", "No,", a name) is left alone.
"""
from __future__ import annotations

import re
from typing import Any

FILLERS = frozenset({"well", "so", "now", "look", "listen", "you know", "i mean", "you see", "actually", "basically", "anyway", "okay", "ok", "right", "like", "um", "uh", "er", "erm", "hmm", "see",
                     "frankly", "honestly", "obviously", "of course", "to be honest", "let me say", "you know what"})
_LEAD = re.compile(r"^[^\w]*(?P<lead>[A-Za-z']+(?: [A-Za-z']+){0,2})\s*,\s+\S")


def lead_in(english: str) -> str | None:
    """The one to three words the English opens with before its first comma, when something follows them; else None."""
    match = _LEAD.match(str(english or "").strip())
    return match.group("lead") if match else None


def check(source_text: str) -> dict[str, Any] | None:
    """A reminder when the English opens with a filler lead-in; else None."""
    lead = lead_in(source_text)
    if not lead or lead.casefold() not in FILLERS:
        return None
    return {"flag": "english_opens_with_a_filler", "english_opens_with": lead + ",",
            "note": f"'{lead},' is a filler of unscripted speech: the speaker is thinking aloud, and it carries no content. You have time to think and he did not: leave it out and open on what he means, worded as a "
                    "Zulu speaker would put it with time to choose (a polite opening such as an apology only where the content is itself a polite limit or refusal). Do not look for a Zulu word that stands for it: "
                    "a particle like 'phela' continues a train of thought and does not open a reply. If the filler does a job the story needs (a pause before bad news), say that job in Zulu's own way."}
