"""isiZulu delivery: what the marks in the text do to the speaking voice, measured against real speech (module 8 of the grammar foundation).

Modules 1-7 say how to WRITE isiZulu; this one says how the writing is SPOKEN.  Two measurements sit side by side, both made by the scripts in ``working/scratch/tools``:

* real read isiZulu: 316 word-aligned recordings of the African Next Voices corpus (8,364 words, transcripts that keep the writer's punctuation), ``mine_anv_punct.py``;
* the voice: 125 units made for dubs, 4,308 word pairs inside one spoken span, words timed by the forced aligner, ``mine_voice_punct.py``.

The numbers are facts about gaps, never targets or quotas.  The ear of the listener is the gate for every use of them; where this module is silent the corpus and the listener decide.
"""
from __future__ import annotations

# silence between a word that ends in the mark and the next word (seconds): median, middle half, share of gaps >= 250 ms and >= 500 ms
REAL = {"comma": (0.66, 0.46, 0.96, 92, 69, 400), "full stop": (0.66, 0.50, 1.06, 95, 78, 63), "no mark": (0.12, 0.08, 0.32, 29, 16, 3613)}
VOICE = {"comma": (0.34, 0.08, 0.46, 62, 21, 404), "full stop": (0.46, 0.34, 0.60, 91, 44, 104), "question mark": (0.48, 0.16, 0.66, 71, 43, 14), "three dots": (0.38, 0.32, 0.54, 83, 28, 18), "no mark": (0.06, 0.04, 0.08, 7, 2, 3756)}
# in real read speech: of the gaps of 250 ms or more, the share that has NO mark in the transcript; and before which words a reader breathes without a comma
UNMARKED_SHARE = 71
BREATH_BEFORE = {"kanye": (64, 36), "noma": (43, 28), "futhi": (37, 30), "ukuze": (33, 15), "ukuthi": (24, 59)}      # share of its uses (no comma) with a gap of 250 ms or more, of n
VOICE_BEFORE = {"kanye": 32, "noma": 29, "ukuze": 36, "futhi": 0, "ukuthi": 4}


def _row(name: str, t: tuple) -> str:
    return f"{name} {t[0]:.2f} s ({t[1]:.2f}-{t[2]:.2f}; {t[3]}% reach 0.25 s, {t[4]}% reach 0.5 s)"


def render() -> str:
    r_comma, r_stop = _row("comma", REAL["comma"]), _row("full stop", REAL["full stop"])
    v_comma, v_stop, v_dots = _row("comma", VOICE["comma"]), _row("full stop", VOICE["full stop"]), _row("three dots", VOICE["three dots"])
    breath = ", ".join(f"{w} {a}% of {n}" for w, (a, n) in BREATH_BEFORE.items())
    spoken = ", ".join(f"{w} {a}%" for w, a in VOICE_BEFORE.items())
    return f"""ISIZULU DELIVERY -- what the text is turned into when the voice speaks it. Measured on real read isiZulu (316 recordings) and on the voice (125 units we made); these are gaps, not targets.
1. A comma is a breath, not a stop. The silence after a word that ends in a comma: real speech {r_comma}; the voice {v_comma}. So about four commas in ten
   give the voice no real pause at all. Where the English speaker truly stops, a comma is the weakest way to say it. A comma that only sets off an address or an aside ("Ukugxekwa kwakho, Advocate Mothibi, wukuthi") is still right: a speaker takes a light breath there, and module 7's bracketing stays.
2. Three dots ("...") give the voice a held pause inside the same run: {v_dots}. It is the voice's own pause, not an inserted silence, and it was checked by ear ("Kodwa... lokho", job e323ddc4: clean, no stutter and no vowel stretched), so use it where the English holds. Use it where the English holds for
   about half a second or more inside a sentence (the render already writes it for a hold of 0.6 s or more and for the word the English holds); never a token of dots alone (the voice then
   invents a syllable), never ~pauseN inside a sentence.
3. A full stop ends the thought: real speech {r_stop}; the voice {v_stop} inside a span. Between two spans the render plans the gap itself.
4. Real readers pause without any mark: {UNMARKED_SHARE}% of the real gaps of 0.25 s or more have no punctuation in the transcript. Where: before a joining word, after the clause it joins to.
   Share of the word's uses (no comma) that follow a gap of 0.25 s or more, real speech: {breath}. The voice: {spoken}. So an unmarked "kanye", "noma", "futhi" or "ukuze" at a clause
   boundary is read nearly without a breath; if the English speaker pauses there, give it the pause (a comma, or three dots for a longer one).
5. An exclamation mark after a word makes the voice lean on it and let it decay; a question mark makes it rise. Both were judged by ear (job e323ddc4): "Manje!" was right for a held
   opening word, "manje?" gave a second rise, and in "Manje! selubopha uKhomishana Kazwelonke?" the mark acts on its own word while the question still rises at the end; a doubled vowel ("manjee") a second syllable and four dots a tail that stopped.
6. Words are read as written, so write them in the standard spelling: no respelling, no apostrophes to teach the voice, and a sentence-opening ordinary word in lower case is read as
   Zulu where a capital makes the voice treat it as an English name (names and acronyms keep their capital).
7. Rushing is the voice's habit: the pauses a speaker makes between clauses are what keep the dub from sounding rushed, and the fit to the mouth is made by word choice. If a stretch
   of the English has a real pause, keep it as a mark; do not remove a mark to save time."""
