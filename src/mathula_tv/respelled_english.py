"""An English word the Zulu text spells the Zulu way ("phrophaganda" for "propaganda"): evidence for the agent, never a gate.

The voice reads the letters it is given.  The agent wrote "wephrophaganda" for "of propaganda", a spelling no Zulu text holds, and the voice said "pofaganda" (job 498abe36 live-9, 0:28): there was no Zulu
word to recognise and no English word either.  A word the speaker says in English stays the English word after its Zulu prefix ("we-propaganda") unless real Zulu text writes the respelling.  Found by the
consonants: the word's consonant skeleton (aspirates folded: ph -> p, kh -> k) ends the skeleton of an unattested Zulu token, so the token is the English word under another spelling.  Nothing is changed or decided here.
"""
from __future__ import annotations

import re
from typing import Any, Callable

from .spoken_zulu import MIN_SKELETON, skeleton_english, skeleton_zulu

MIN_LETTERS = 7
_ENGLISH = re.compile(r"[A-Za-z]{%d,}" % MIN_LETTERS)
_ZULU = re.compile(r"[A-Za-z][A-Za-z'’\-]*")


def find(spoken_zulu: str, source_english: str, attested: Callable[[str], bool]) -> list[dict[str, Any]]:
    """One row for each token of the Zulu text that is an unattested respelling of an English word the source says: {token, english, note}."""
    words = {w.lower(): skeleton_english(w) for w in _ENGLISH.findall(str(source_english or ""))}
    words = {w: sk for w, sk in words.items() if len(sk) >= MIN_SKELETON}
    if not words:
        return []
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for match in _ZULU.finditer(str(spoken_zulu or "")):
        token = match.group(0).strip("-'’")
        flat = token.replace("-", "").replace("'", "").replace("’", "").lower()
        if len(flat) < MIN_LETTERS or flat in seen:
            continue
        seen.add(flat)
        skeleton = skeleton_zulu(flat)
        for english, wanted in words.items():
            if english in flat or not skeleton.endswith(wanted) or len(skeleton) > len(wanted) + 3:
                continue              # the English word itself ("we-propaganda") is what the voice should be given; a long prefix on it is the prefix's business
            try:
                known = bool(attested(flat))
            except Exception:        # noqa: BLE001 - nothing to judge by, nothing said
                known = True
            if known:
                continue
            out.append({"token": token, "english": english,
                        "note": f"'{token}' has the consonants of the English '{english}' but is not a word real Zulu text writes. The voice reads the letters, and a spelling nobody writes was said wrongly before "
                                f"('phrophaganda' came out 'pofaganda'). If no Zulu word exists, keep the English word as the speaker says it after the prefix (we-{english}, not a respelling); if you mean a Zulu word, check it with attested_zulu."})
            break
    return out
