"""Gemini listens to the draws of one sentence, for the agent.

A sentence can be drawn again (a retake: another seed at the same pin, ``draws.py``).  Which draw sounds like THIS speaker is a question of delivery, and the ear is the measurement (no count of pace
or pauses told apart the draws of a sentence the user's ear had picked).  The listening design that did, on that sentence (working/ear_set, design D4: three calls, first or second of nine each time) has two
stages: the coach states the English speaker's own pace and phrasing from the source alone; then, with that profile in the prompt and the source beside the candidates, each candidate is compared with the
speaker phrase by phrase and told not to reward a faster or tighter delivery.  Here the candidates are the WHOLE UNIT spoken with one retake of the sentence in question, so the sentence is heard in its place
between its neighbours: how it joins them is part of what is judged (continuity), which a take heard alone cannot show.

``hear`` returns evidence for the agent to weigh, never a choice: per retake the listener's marks and notes over CALLS blind calls (letters and order shuffled each call), the ranking each call gave, and whether
the calls agree on the best.  Gemini is unstable between calls, so the agreement is reported; a ranking the calls do not share is a reason to listen again or to leave the sentence as it is.  Our own audio only.
"""
from __future__ import annotations

import base64
import random
import re
from statistics import mean
from typing import Any, Callable, Mapping, Sequence

CALLS = 2                    # blind rankings per hearing: more than one so that the agent can see whether they agree

PROFILE = """You are a speech coach. The audio is an English speaker (a Commissioner at a formal inquiry) saying {what}. Describe HIS OWN delivery as numbers and words a dubber can match: how many phrases he groups it into and where he breathes; how long his pauses are (short / about half a second / long); his pace in words per second overall and in each phrase (does he speed up or slow down inside it?); how much melody and weight he gives the name and the key accusation; whether he sounds measured or hurried.
Reply with JSON only: {{"phrases": [{{"words": "", "pace_wps": 0, "pause_before_s": 0, "weight": ""}}], "overall_wps": 0, "style": "", "what_a_good_dub_must_keep": ""}}"""

COMPARE = """You are a senior dubbing expert who LISTENS. The first audio is the ENGLISH SOURCE speaker; here is his delivery, profiled by a coach: {profile}
Then come {n} isiZulu dubs of the same {what}, lettered {letters}, made by a cloned voice. They are the same sentences and differ ONLY in how one sentence is drawn: the sentence that begins "{first_words}". Judge that sentence in its place, between the sentences before and after it. You may not follow every isiZulu word: judge what you HEAR.
For EACH dub compare that sentence with the speaker PHRASE BY PHRASE (at most four phrases): is its pace slower / the same / faster than his in that phrase, is the pause before the phrase shorter / the same / longer than his, and does the melody and weight carry the way his do? Then give: fits_speaker 1-10 (does it sound like this speaker's own delivery in isiZulu: the same measured pace, phrase groups and pauses), drags 0-10 (stretched or slow-motion against his pace), hurried 0-10, continuity 1-10 (does the sentence sit naturally between its neighbours: the same voice, energy and pace, no jolt where it joins them), and in a few words what is off, if anything (a word said oddly, an ending, a join).
Do not reward a dub for being faster or tighter than the speaker, and do not reward matching clock times; reward delivery that has HIS pace and phrase groups and joins its neighbours without a jolt.
Then rank the dubs from the best fit to the speaker to the worst. Reply with JSON only: {{"per_dub": {{"<letter>": {{"phrases": [{{"pace": "slower|same|faster", "pause": "shorter|same|longer"}}], "fits_speaker": 0, "drags": 0, "hurried": 0, "continuity": 0, "off": ""}}}}, "ranking_best_to_worst": []}}"""


def _audio(wav: bytes) -> dict[str, Any]:
    return {"inline_data": {"mime_type": "audio/wav", "data": base64.b64encode(wav).decode()}}


def _num(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def profile(ask: Callable[[list[dict[str, Any]]], Mapping[str, Any]], source_wav: bytes, what: str) -> dict[str, Any]:
    """The coach's profile of the English speaker's own delivery of this stretch ({} when the listener gave none)."""
    answer = ask([{"text": PROFILE.format(what=what)}, _audio(source_wav)])
    return dict(answer) if isinstance(answer, Mapping) else {}


def compare(ask: Callable[[list[dict[str, Any]]], Mapping[str, Any]], speaker: Mapping[str, Any], source_wav: bytes, candidates: Sequence[tuple[Any, bytes]], first_words: str, what: str,
            seed: int) -> dict[str, Any]:
    """One blind call: {"ranking": [retake, ...] best first, "marks": {retake: {fits, drags, hurried, continuity, off}}}; empty where the listener gave nothing usable."""
    order = list(candidates)
    random.Random(seed).shuffle(order)
    letters = [chr(ord("A") + i) for i in range(len(order))]
    by_letter = {letter: retake for letter, (retake, _wav) in zip(letters, order)}
    parts: list[dict[str, Any]] = [{"text": COMPARE.format(profile=str(dict(speaker))[:2500], n=len(order), what=what, letters=", ".join(letters), first_words=first_words)}, {"text": "ENGLISH SOURCE:"}, _audio(source_wav)]
    for letter, (_retake, wav) in zip(letters, order):
        parts += [{"text": f"DUB {letter}:"}, _audio(wav)]
    answer = ask(parts)
    if not isinstance(answer, Mapping):
        return {"ranking": [], "marks": {}}
    marks: dict[Any, dict[str, Any]] = {}
    for key, verdict in (answer.get("per_dub") or {}).items():
        letter = re.sub(r"[^A-Za-z]", "", str(key)).upper()[:1]
        if letter in by_letter and isinstance(verdict, Mapping):
            marks[by_letter[letter]] = {"fits": _num(verdict.get("fits_speaker")), "drags": _num(verdict.get("drags")), "hurried": _num(verdict.get("hurried")), "continuity": _num(verdict.get("continuity")),
                                        "off": str(verdict.get("off") or "")[:120]}
    ranking = [by_letter[re.sub(r"[^A-Za-z]", "", str(x)).upper()[:1]] for x in (answer.get("ranking_best_to_worst") or []) if re.sub(r"[^A-Za-z]", "", str(x)).upper()[:1] in by_letter]
    return {"ranking": ranking, "marks": marks}


def hear(ask: Callable[[list[dict[str, Any]]], Mapping[str, Any]], source_wav: bytes, candidates: Sequence[tuple[Any, bytes]], first_words: str, what: str = "stretch of questions", calls: int = CALLS) -> dict[str, Any]:
    """The evidence for the agent: the speaker's profile, per retake the mean of each mark over the calls and the listener's notes, each call's ranking, and whether the calls share the best retake."""
    speaker = profile(ask, source_wav, what)
    runs = [compare(ask, speaker, source_wav, candidates, first_words, what, seed) for seed in range(1, max(1, calls) + 1)]
    per: dict[Any, dict[str, Any]] = {}
    for retake, _wav in candidates:
        rows = [run["marks"][retake] for run in runs if retake in run["marks"]]
        per[retake] = {"heard_in_calls": len(rows)}
        for field in ("fits", "drags", "hurried", "continuity"):
            values = [row[field] for row in rows if row.get(field) is not None]
            per[retake][field] = round(mean(values), 1) if values else None
        per[retake]["off"] = [row["off"] for row in rows if row.get("off")][:2]
    rankings = [run["ranking"] for run in runs if run["ranking"]]
    best = [r[0] for r in rankings]
    return {"speaker": {k: speaker.get(k) for k in ("overall_wps", "style", "what_a_good_dub_must_keep")}, "per_retake": per, "rankings_best_first": rankings,
            "calls_agree_on_best": bool(best) and len(set(best)) == 1 and len(best) == len(runs), "best_in_each_call": best}
