"""Words with times + speaker turns -> the transcription JSON the rest of the pipeline already reads (Azure Fast Transcription's shape).

The recogniser (Whisper) gives words with start/end seconds and no speaker; the diarizer (pyannote) gives who spoke when and no words.  This joins them and writes the response in the shape
``azure_stt.normalize`` reads (``combinedPhrases``, ``durationMilliseconds`` and ``phrases`` of one speaker each, every phrase with its words and punctuation), so replacing the provider
changes nothing downstream.  The service (gcp/stt_service) carries a copy of this file; a test keeps the two identical.

* a word takes the speaker whose turn covers it; where two speakers' turns cover it (the diarizer's overlapped speech) it takes the one whose turn BEGAN last, the one who cut in (see ``assign_speakers``);
  a word in a gap takes the nearest turn within ``NEAR_S`` seconds, else the speaker before it;
* speakers are numbered 1, 2, ... by the time they first speak (Azure's convention; the labels are job-local);
* a phrase is a sentence of one speaker: it ends at a speaker change, at a word that closes a sentence, at a long silence, or at a hard length.
"""
from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

NEAR_S = 1.0               # a word in a silence takes the turn that is at most this far away
BRIEF_WORDS = 2               # a run of at most this many words ...
BRIEF_S = 0.6                 # ... and this many seconds, between two runs of one speaker, is that speaker's
COVER_MIN = 0.3            # a turn covers a word when it is over at least this share of it
RUN_JOIN_S = 0.5           # two turns of one speaker this close are one run: the run's start is when the speaker took the floor
GAP_BREAK_S = 1.2          # a silence this long ends a phrase even without punctuation
MAX_PHRASE_WORDS = 45
MAX_PHRASE_S = 25.0
_SENTENCE_END = re.compile(r"[.?!][\"')\]]*$")
_ABBREVIATIONS = frozenset({"mr", "mrs", "ms", "dr", "prof", "adv", "hon", "rev", "sen", "gen", "col", "capt", "st", "jr", "sr", "vs", "etc", "inc", "ltd", "no", "eg", "ie"})          # a full stop after these does not end a sentence
_STRONG_END = re.compile(r"[?!][\"')\]]*$")
_OPEN = re.compile(r"^[\"'(\[]*[A-Z0-9]")


def speaker_numbers(turns: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Diarizer label -> 1, 2, ... in the order the speakers first speak."""
    order: dict[str, int] = {}
    for turn in sorted(turns, key=lambda t: float(t["start"])):
        order.setdefault(str(turn["speaker"]), len(order) + 1)
    return order


def _runs(turns: Sequence[Mapping[str, Any]]) -> list[tuple[float, float, str]]:
    """The turns as (start, end, speaker) runs: one speaker's turns closer than RUN_JOIN_S are one run, so a turn's start is when the speaker took the floor and not where the diarizer cut its output."""
    runs: list[list[Any]] = []
    for turn in sorted(turns, key=lambda t: (str(t["speaker"]), float(t["start"]))):
        start, end, speaker = float(turn["start"]), float(turn["end"]), str(turn["speaker"])
        if runs and runs[-1][2] == speaker and start - runs[-1][1] <= RUN_JOIN_S:
            runs[-1][1] = max(runs[-1][1], end)
        else:
            runs.append([start, end, speaker])
    return sorted((tuple(r) for r in runs), key=lambda r: (r[0], r[1]))        # type: ignore[misc]


def assign_speakers(words: Sequence[Mapping[str, Any]], turns: Sequence[Mapping[str, Any]]) -> list[int | None]:
    """The speaker number of each word (None only when there are no turns at all).

    ``turns`` may overlap (the diarizer's own speech-in-overlap output, not its "exclusive" one).  A word covered by one speaker's run takes that speaker.  A word covered by two takes the speaker whose run
    began last: the one who cut in.  Taking the run that overlaps the word most gave the floor-holder every word of an interjection, because the diarizer's turn for a speaker who is cut in on runs on past
    the cut-in: on job 498abe36 the interviewer's "No, I'm asking, are you happy" and "Do you think the coalition remains strong in Tshwane?" (both detected as overlapped speech) went to the speaker he cut
    in on, and the dub spoke them in the wrong voice; with this rule all 15 words of the two interjections are the interviewer's and 72 of his 79 words are found (64 by most overlap)."""
    numbers = speaker_numbers(turns)
    runs = _runs(turns)
    result: list[int | None] = []
    previous: int | None = None
    for word in words:
        start, end = float(word["start"]), float(word["end"])
        length = max(end - start, 0.04)
        covering = [r for r in runs if r[0] < end and min(end, r[1]) - max(start, r[0]) >= COVER_MIN * length]
        best = max(covering, key=lambda r: (r[0], min(end, r[1]) - max(start, r[0]))) if covering else None
        if best is None:
            touching = [r for r in runs if r[0] < end and min(end, r[1]) - max(start, r[0]) > 0]       # covered by less than COVER_MIN of it: the one covering most
            best = max(touching, key=lambda r: min(end, r[1]) - max(start, r[0])) if touching else None
        if best is None and runs:        # a word in a silence: the nearest turn, when it is close
            middle = (start + end) / 2
            nearest = min(runs, key=lambda r: 0.0 if r[0] <= middle <= r[1] else min(abs(middle - r[0]), abs(middle - r[1])))
            distance = 0.0 if nearest[0] <= middle <= nearest[1] else min(abs(middle - nearest[0]), abs(middle - nearest[1]))
            if distance <= NEAR_S or previous is None:
                best = nearest
        speaker = numbers[str(best[2])] if best is not None else previous
        result.append(speaker)
        previous = speaker if speaker is not None else previous
    return _absorb_brief_runs(words, result)


def _absorb_brief_runs(words: Sequence[Mapping[str, Any]], speakers: list[int | None]) -> list[int | None]:
    """A run of at most BRIEF_WORDS words and BRIEF_S seconds that has one and the same speaker on both sides joins them.

    In overlapped speech the diarizer's turns jitter, so the cut-in rule alternates word by word ("is precisely what" / "I'm trying" / "to get from", job fa2398a8 152-153 s) and one sentence becomes six
    phrases of two voices.  A speaker's interjection is longer than two words or 0.6 s ("Do you think the coalition remains strong in Tshwane?"), and one shorter than that is not worth a voice change."""
    spans: list[list[int]] = []
    for index, speaker in enumerate(speakers):
        if spans and speakers[spans[-1][0]] == speaker:
            spans[-1][1] = index
        else:
            spans.append([index, index])
    for before, middle, after in zip(spans, spans[1:], spans[2:]):
        first, last = middle
        around = speakers[before[0]]
        if around is None or around != speakers[after[0]] or speakers[first] is None:
            continue
        if last - first + 1 <= BRIEF_WORDS and float(words[last]["end"]) - float(words[first]["start"]) <= BRIEF_S:
            for index in range(first, last + 1):
                speakers[index] = around
    return speakers


def build_phrases(words: Sequence[Mapping[str, Any]], speakers: Sequence[int | None]) -> list[dict[str, Any]]:
    """Group the words into phrases (sentences of one speaker), each as Azure's ``phrases`` entry."""
    phrases: list[dict[str, Any]] = []
    current: list[tuple[Mapping[str, Any], int | None]] = []

    def flush() -> None:
        if not current:
            return
        first, last = current[0][0], current[-1][0]
        start_ms, end_ms = int(round(float(first["start"]) * 1000)), int(round(float(last["end"]) * 1000))
        probabilities = [float(w["probability"]) for w, _ in current if w.get("probability") is not None]
        entry: dict[str, Any] = {
            "offsetMilliseconds": start_ms, "durationMilliseconds": max(1, end_ms - start_ms), "text": " ".join(str(w["text"]).strip() for w, _ in current),
            "words": [{"text": str(w["text"]).strip(), "offsetMilliseconds": int(round(float(w["start"]) * 1000)), "durationMilliseconds": max(1, int(round((float(w["end"]) - float(w["start"])) * 1000)))}
                      for w, _ in current],
            "locale": "", "confidence": round(sum(probabilities) / len(probabilities), 4) if probabilities else None}
        if current[0][1] is not None:
            entry["speaker"] = current[0][1]
        phrases.append(entry)
        current.clear()

    for index, (word, speaker) in enumerate(zip(words, speakers)):
        text = str(word["text"]).strip()
        if not text:
            continue
        if current:
            gap = float(word["start"]) - float(current[-1][0]["end"])
            before = str(current[-1][0]["text"]).strip()
            abbreviation = before.rstrip(".").lower().lstrip("\"'([") in _ABBREVIATIONS and before.endswith(".")
            ended = bool(_SENTENCE_END.search(before)) and not abbreviation and (bool(_OPEN.match(text)) or bool(_STRONG_END.search(before)))          # "Mr. Smith" does not end a sentence; "?" and "!" do
            if speaker != current[0][1] or ended or gap >= GAP_BREAK_S or len(current) >= MAX_PHRASE_WORDS or float(word["end"]) - float(current[0][0]["start"]) > MAX_PHRASE_S:
                flush()
        current.append((word, speaker))
    flush()
    return phrases


def to_azure_raw(words: Sequence[Mapping[str, Any]], turns: Sequence[Mapping[str, Any]], *, duration_s: float, locale: str) -> dict[str, Any]:
    """The whole response: ``words`` (text, start, end, probability), the diarizer's ``turns`` (speaker, start, end; may be empty), the audio length and the locale asked for."""
    speakers = assign_speakers(words, turns) if turns else [None] * len(words)
    phrases = build_phrases(words, speakers)
    for phrase in phrases:
        phrase["locale"] = locale
    return {"durationMilliseconds": int(round(duration_s * 1000)), "combinedPhrases": [{"text": " ".join(p["text"] for p in phrases).strip()}], "phrases": phrases}
