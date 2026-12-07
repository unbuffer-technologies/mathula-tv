from __future__ import annotations

import re
from typing import Any


_CHAIR_VOCATIVE_AT_START = re.compile(
    r"^\s*(?:well[,.]?\s+|yes[,.]?\s+|no[,.]?\s+|thank\s+you[,.]?\s+)?"
    r"chair(?:person|man|woman)?\b",
    re.IGNORECASE,
)
_CHAIR_VOCATIVE_AT_END = re.compile(
    r"\bchair(?:person|man|woman)?\s*[.!?]*\s*$",
    re.IGNORECASE,
)
_WITHIN_PHRASE_PAUSE_SECONDS = 2.5
_MAX_CONTEXTUAL_RESPONDENT_DISTANCE_SECONDS = 180.0
_BROADCAST_HANDOFF_MINIMUM_GAP_SECONDS = 1.5
_BROADCAST_HANDOFF_MAXIMUM_GAP_SECONDS = 15.0
_BROADCAST_HANDOFF_CONTEXT_SECONDS = 120.0
_BROADCAST_HANDOFF_CUE = re.compile(
    r"\b(?:let(?:'s| us)\s+(?:take you|cross|go)\s+(?:then\s+)?to|"
    r"take you\s+(?:then\s+)?to|joining us live|over to)\b.*"
    r"\b(?:anchor|reporter|correspondent|journalist)\b|"
    r"\b(?:anchor|reporter|correspondent|journalist)\b.*"
    r"\b(?:joining us live|live (?:there|from|in)|over to)\b",
    re.IGNORECASE | re.DOTALL,
)
_BROADCAST_REPLY_CUE = re.compile(
    r"^\s*(?:well|yes|thank you|thanks)[,.]?\b.{0,80}"
    r"\b(?:good (?:morning|afternoon|evening)|as you (?:say|said)|"
    r"to (?:you|the)\b)",
    re.IGNORECASE | re.DOTALL,
)
CONTEXTUAL_SPEAKER_TURN_REPAIR_VERSION = (
    "v13.18.31-broadcast-handoff-and-chair-vocative-turn-repair"
)


def _overlap(start: float, end: float, turn: dict) -> float:
    return max(0.0, min(end, float(turn["end"])) - max(start, float(turn["start"])))


def assign_words(words: list[dict], diarization: list[dict], tolerance: float = 0.35) -> list[dict]:
    assigned = []
    for word in words:
        start, end = float(word["start"]), float(word["end"])
        scored = [(turn, _overlap(start, end, turn)) for turn in diarization]
        best, amount = max(scored, key=lambda item: item[1], default=(None, 0.0))
        warning = None
        if amount <= 0:
            midpoint = (start + end) / 2
            near = [(turn, min(abs(midpoint - float(turn["start"])), abs(midpoint - float(turn["end"])))) for turn in diarization]
            best, distance = min(near, key=lambda item: item[1], default=(None, float("inf")))
            if distance > tolerance:
                best = None
                warning = "no speaker within tolerance"
        duration = max(end - start, 0.001)
        raw_speaker = best["speaker"] if best else "UNKNOWN"
        assigned.append({**word, "speaker": raw_speaker, "raw_speaker": raw_speaker, "speaker_assignment_confidence": min(1.0, amount / duration) if amount else (0.25 if best else 0.0), "overlap": sum(1 for _, score in scored if score > 0) > 1, "assignment_warning": warning})
    return assigned


def _phrase_runs(words: list[dict]) -> list[list[dict]]:
    """Group consecutive Azure words by recognition phrase provenance."""

    runs: list[list[dict]] = []
    for index, word in enumerate(words):
        phrase_id = word.get("source_phrase_id")
        key = ("phrase", phrase_id) if phrase_id is not None else ("word", index)
        if runs:
            previous = runs[-1][0]
            previous_id = previous.get("source_phrase_id")
            previous_key = (
                ("phrase", previous_id)
                if previous_id is not None
                else ("word", index - 1)
            )
            if key == previous_key:
                runs[-1].append(word)
                continue
        runs.append([word])
    return runs


def _run_text(run: list[dict]) -> str:
    return " ".join(str(word.get("text") or "").strip() for word in run).strip()


def _run_speaker(run: list[dict]) -> str:
    counts: dict[str, int] = {}
    for word in run:
        speaker = str(word.get("speaker") or "UNKNOWN")
        counts[speaker] = counts.get(speaker, 0) + 1
    return max(counts, key=lambda speaker: (counts[speaker], speaker))


def _run_start(run: list[dict]) -> float:
    return float(run[0]["start"])


def _run_end(run: list[dict]) -> float:
    return float(run[-1]["end"])


def _is_short_chair_vocative(run: list[dict]) -> bool:
    text = _run_text(run)
    if len(run) > 14 or _run_end(run) - _run_start(run) > 6.0:
        return False
    return bool(
        _CHAIR_VOCATIVE_AT_START.search(text)
        or _CHAIR_VOCATIVE_AT_END.search(text)
    )


def _repair_chair_vocative_turns(words: list[dict]) -> list[dict[str, Any]]:
    """Repair high-confidence vocative replies that Azure assigns to the chair.

    Fast diarization occasionally absorbs a very short interjection into the
    dominant speaker on either side.  In commission and court footage this can
    make the chair appear to answer themself (for example, ``19 August,
    Chair``).  Repeated correctly diarized uses of the vocative establish both
    the chair and likely respondents.  Only short, whole Azure recognition
    phrases are eligible; the acoustic/raw speaker remains attached as audit
    provenance.
    """

    runs = _phrase_runs(words)
    if len(runs) < 3:
        return []

    speakers = [_run_speaker(run) for run in runs]
    chair_links: dict[str, int] = {}
    vocative_indexes = [
        index for index, run in enumerate(runs) if _is_short_chair_vocative(run)
    ]
    for index in vocative_indexes:
        current = speakers[index]
        for neighbour_index in (index - 1, index + 1):
            if not 0 <= neighbour_index < len(runs):
                continue
            neighbour = speakers[neighbour_index]
            if neighbour == current or neighbour == "UNKNOWN":
                continue
            if neighbour_index < index:
                gap = _run_start(runs[index]) - _run_end(runs[neighbour_index])
            else:
                gap = _run_start(runs[neighbour_index]) - _run_end(runs[index])
            if gap <= 5.0:
                chair_links[neighbour] = chair_links.get(neighbour, 0) + 1

    if not chair_links:
        return []
    chair_speaker, chair_evidence = max(
        chair_links.items(), key=lambda item: (item[1], item[0])
    )
    # One isolated "Chair" is not enough authority to rewrite diarization.
    if chair_evidence < 2:
        return []

    respondent_vocatives: dict[str, int] = {}
    for index in vocative_indexes:
        speaker = speakers[index]
        if speaker not in {chair_speaker, "UNKNOWN"}:
            respondent_vocatives[speaker] = respondent_vocatives.get(speaker, 0) + 1
    if not respondent_vocatives:
        return []

    speaker_centres: dict[str, list[float]] = {}
    for run, speaker in zip(runs, speakers):
        if speaker != chair_speaker:
            speaker_centres.setdefault(speaker, []).append(
                (_run_start(run) + _run_end(run)) / 2.0
            )

    repairs: list[dict[str, Any]] = []
    for index in vocative_indexes:
        run = runs[index]
        if speakers[index] != chair_speaker:
            continue
        centre = (_run_start(run) + _run_end(run)) / 2.0
        ranked: list[tuple[float, str, float]] = []
        for candidate, evidence in respondent_vocatives.items():
            distances = [
                abs(centre - candidate_centre)
                for candidate_centre in speaker_centres.get(candidate, [])
            ]
            if not distances:
                continue
            distance = min(distances)
            if distance > _MAX_CONTEXTUAL_RESPONDENT_DISTANCE_SECONDS:
                continue
            ranked.append((evidence * 30.0 - distance, candidate, distance))
        if not ranked:
            continue
        _score, replacement, distance = max(ranked)
        phrase_id = run[0].get("source_phrase_id")
        repair = {
            "repair_version": CONTEXTUAL_SPEAKER_TURN_REPAIR_VERSION,
            "source_phrase_id": phrase_id,
            "text": _run_text(run),
            "original_speaker": chair_speaker,
            "repaired_speaker": replacement,
            "reason": "chair_cannot_be_own_vocative_respondent",
            "chair_evidence_count": chair_evidence,
            "respondent_evidence_count": respondent_vocatives[replacement],
            "nearest_respondent_distance_seconds": round(distance, 3),
        }
        for word in run:
            word["speaker"] = replacement
            word["speaker_assignment_method"] = "contextual_vocative_repair"
            word["speaker_repair"] = repair
        speakers[index] = replacement
        repairs.append(repair)
    return repairs


def _repair_broadcast_handoff_turns(words: list[dict]) -> list[dict[str, Any]]:
    """Split an explicit live handoff that Azure merged into one speaker.

    Broadcast mixes can make a studio presenter and remote correspondent sound
    similar enough for Azure to assign both to one raw speaker.  The boundary
    remains explicit in the words: the presenter introduces a named news role,
    asks a question, a satellite/production pause follows, and the remote voice
    replies with a greeting.  Only that complete pattern is authoritative
    enough to create a new effective speaker label.
    """

    runs = _phrase_runs(words)
    if len(runs) < 2:
        return []
    speakers = [_run_speaker(run) for run in runs]
    repairs: list[dict[str, Any]] = []
    split_raw_speakers: set[str] = set()

    for boundary_index in range(1, len(runs)):
        previous = runs[boundary_index - 1]
        following = runs[boundary_index]
        original_speaker = speakers[boundary_index]
        if (
            not original_speaker
            or original_speaker == "UNKNOWN"
            or original_speaker in split_raw_speakers
            or speakers[boundary_index - 1] != original_speaker
        ):
            continue
        gap = _run_start(following) - _run_end(previous)
        if not (
            _BROADCAST_HANDOFF_MINIMUM_GAP_SECONDS
            <= gap
            <= _BROADCAST_HANDOFF_MAXIMUM_GAP_SECONDS
        ):
            continue

        context_runs: list[list[dict]] = []
        for candidate_index in range(boundary_index - 1, -1, -1):
            candidate = runs[candidate_index]
            if speakers[candidate_index] != original_speaker:
                break
            if (
                _run_end(previous) - _run_start(candidate)
                > _BROADCAST_HANDOFF_CONTEXT_SECONDS
            ):
                break
            context_runs.append(candidate)
        context_runs.reverse()
        introduction_text = " ".join(_run_text(run) for run in context_runs)
        reply_text = _run_text(following)
        if not _BROADCAST_HANDOFF_CUE.search(introduction_text):
            continue
        if not _BROADCAST_REPLY_CUE.search(reply_text):
            continue
        # A live handoff normally ends in a direct question.  Requiring that
        # punctuation prevents ordinary story narration from splitting a
        # speaker merely because it mentions a reporter.
        if "?" not in introduction_text[-500:]:
            continue

        repaired_speaker = f"{original_speaker}__CONTEXT_HANDOFF_01"
        affected_runs = [
            run
            for index, run in enumerate(runs)
            if index >= boundary_index and speakers[index] == original_speaker
        ]
        repair = {
            "repair_version": CONTEXTUAL_SPEAKER_TURN_REPAIR_VERSION,
            "source_phrase_id": following[0].get("source_phrase_id"),
            "text": reply_text,
            "original_speaker": original_speaker,
            "repaired_speaker": repaired_speaker,
            "reason": "explicit_broadcast_handoff_merged_by_diarization",
            "boundary_gap_seconds": round(gap, 3),
            "introduction_text": introduction_text,
            "affected_phrase_count": len(affected_runs),
        }
        for run in affected_runs:
            for word in run:
                word["speaker"] = repaired_speaker
                word["speaker_assignment_method"] = (
                    "contextual_broadcast_handoff_repair"
                )
                word["speaker_repair"] = repair
        for index in range(boundary_index, len(runs)):
            if speakers[index] == original_speaker:
                speakers[index] = repaired_speaker
        split_raw_speakers.add(original_speaker)
        repairs.append(repair)

    return repairs


# Nobody changes speaker in the middle of a sentence without a pause.  When the diarizer gives one short phrase to the other speaker while the same speaker says
# the words on both sides of it, with no gap and the sentence still open (job dbb3fe16: "good evening, and let me also greet | your viewers | at home." with
# "your viewers" labelled as the host), the phrase goes back to the speaker around it.  The test is the shape of the transcript alone: the speaker on both sides,
# the gaps, and no sentence end before the phrase or at its end.
_FLICKER_MAX_GAP_SECONDS = 0.35
_FLICKER_MAX_SECONDS = 4.0
_FLICKER_MAX_WORDS = 12
_SENTENCE_END = re.compile(r"[.!?…][\"')\]]*\s*$")


def _repair_mid_sentence_speaker_flicker(words: list[dict]) -> list[dict[str, Any]]:
    runs = _phrase_runs(words)
    if len(runs) < 3:
        return []
    speakers = [_run_speaker(run) for run in runs]
    repairs: list[dict[str, Any]] = []
    for index in range(1, len(runs) - 1):
        before, run, after = runs[index - 1], runs[index], runs[index + 1]
        around = speakers[index - 1]
        if around == "UNKNOWN" or speakers[index + 1] != around or speakers[index] == around:
            continue
        if len(run) > _FLICKER_MAX_WORDS or _run_end(run) - _run_start(run) > _FLICKER_MAX_SECONDS:
            continue
        if _run_start(run) - _run_end(before) > _FLICKER_MAX_GAP_SECONDS or _run_start(after) - _run_end(run) > _FLICKER_MAX_GAP_SECONDS:
            continue
        if _SENTENCE_END.search(_run_text(before)) or _SENTENCE_END.search(_run_text(run)):
            continue
        repair = {
            "repair_version": CONTEXTUAL_SPEAKER_TURN_REPAIR_VERSION,
            "source_phrase_id": run[0].get("source_phrase_id"),
            "text": _run_text(run),
            "original_speaker": speakers[index],
            "repaired_speaker": around,
            "reason": "no_speaker_change_inside_one_sentence",
            "sentence_around": f"{_run_text(before)} | {_run_text(run)} | {_run_text(after)}"[:300],
        }
        for word in run:
            word["speaker"] = around
            word["speaker_assignment_method"] = "mid_sentence_speaker_flicker_repair"
            word["speaker_repair"] = repair
        speakers[index] = around
        repairs.append(repair)
    return repairs


# YouTube's captions mark a change of speaker with ">>" on the word the new turn begins on.  The diarizer works in phrases of up to fifteen seconds and puts the edge a word or two off
# (job 0afa30e8: "...aren't there anymore? | it's going to be very difficult" with "it's" given to the anchor who had just finished, and "...scratching the back of the EFF. yes | Samkele, I'll try
# and stay in my ideal world" with the anchor's "yes" given to the reporter).  The words the mark begins on are matched in the transcript, and when the speaker before that word is also its speaker while
# the speaker who follows is another within a few words, the words up to that change go to the speaker who follows.  A mark with no speaker change near it is left alone and reported, since the
# mark says a boundary is there but not who speaks, and the voices decide that.
_MARK_WINDOW_BEFORE_SECONDS = 3.5          # caption lines run late: the mark can be a second or more after the word it names
_MARK_WINDOW_AFTER_SECONDS = 1.5
_MARK_MAX_WORDS_MOVED = 4
_MARK_MAX_SECONDS_MOVED = 3.0
_MARK_MIN_TOKENS_MATCHED = 2
_MARK_LOOKAHEAD_WORDS = 8
_MARK_TOKEN = re.compile(r"[a-z]+")


def _mark_tokens(text: Any) -> list[str]:
    return _MARK_TOKEN.findall(str(text or "").lower())


def _repair_turns_marked_by_captions(words: list[dict], marks: list[dict[str, Any]] | None) -> tuple[list[dict[str, Any]], list[str]]:
    repairs: list[dict[str, Any]] = []
    notes: list[str] = []
    for mark in marks or []:
        wanted = _mark_tokens(mark.get("text"))
        time = float(mark.get("time") or 0.0)
        if not wanted:
            continue
        start_at = None
        for index in range(1, len(words)):
            if not time - _MARK_WINDOW_BEFORE_SECONDS <= float(words[index]["start"]) <= time + _MARK_WINDOW_AFTER_SECONDS:
                continue
            ahead: list[str] = []
            for word in words[index:index + _MARK_LOOKAHEAD_WORDS]:
                ahead.extend(_mark_tokens(word.get("text")))
            if not ahead or ahead[0] != wanted[0]:
                continue
            position, matched = 0, 0
            for token in wanted:
                if token in ahead[position:]:
                    position = ahead.index(token, position) + 1
                    matched += 1
            if matched >= _MARK_MIN_TOKENS_MATCHED:
                start_at = index
                break
        if start_at is None:
            continue
        first, before = words[start_at], words[start_at - 1]
        if first.get("speaker") != before.get("speaker") or before.get("speaker") in (None, "UNKNOWN"):
            continue          # the diarizer already put a change here
        change = next((j for j in range(start_at + 1, min(len(words), start_at + 1 + _MARK_MAX_WORDS_MOVED))
                       if words[j].get("speaker") != first.get("speaker") and words[j].get("speaker") not in (None, "UNKNOWN")), None)
        if change is None or float(words[change]["start"]) - float(first["start"]) > _MARK_MAX_SECONDS_MOVED:
            notes.append(f"YouTube marks a change of speaker at {time:.1f} s ('{' '.join(wanted[:4])}') where the diarizer finds none")
            continue
        repair = {
            "repair_version": CONTEXTUAL_SPEAKER_TURN_REPAIR_VERSION,
            "source_phrase_id": first.get("source_phrase_id"),
            "text": " ".join(str(w.get("text", "")).strip() for w in words[start_at:change]),
            "original_speaker": first.get("speaker"),
            "repaired_speaker": words[change].get("speaker"),
            "reason": "youtube_caption_marks_the_turn_here",
            "sentence_around": f"{str(before.get('text') or '').strip()} | " + " ".join(str(w.get("text", "")).strip() for w in words[start_at:change + 3])[:200],
            "caption_mark_seconds": round(time, 2),
        }
        for word in words[start_at:change]:
            word["speaker"] = words[change].get("speaker")
            word["overlap"] = words[change].get("overlap", word.get("overlap"))
            word["speaker_assignment_method"] = "contextual_caption_turn_mark_repair"
            word["speaker_repair"] = repair
        repairs.append(repair)
    return repairs, notes


def repair_contextual_speaker_turns(words: list[dict], caption_marks: list[dict[str, Any]] | None = None, notes: list[str] | None = None) -> list[dict[str, Any]]:
    """Apply conservative transcript-authoritative speaker-turn repairs.  ``notes`` collects what the captions' turn marks found that no repair could settle."""

    caption_repairs, caption_notes = _repair_turns_marked_by_captions(words, caption_marks)
    if notes is not None:
        notes.extend(caption_notes)
    repairs = caption_repairs + _repair_chair_vocative_turns(words)
    repairs.extend(_repair_broadcast_handoff_turns(words))
    repairs.extend(_repair_mid_sentence_speaker_flicker(words))
    repairs.extend(_repair_sentence_completed_across_a_cut_in(words))
    return repairs


# A speech recogniser that loses the thread over silence, music or a crowd can write one word again and again ("Ralphs, Ralphs, and Ralphs. Ralphs, Ralphs, ...": eleven
# times over fifteen seconds after a list of names, job 1abf3388).  Nobody said it, and the dub would read it out.  The test is the shape of the text alone, no score:
# one word, six times or more, with nothing but "and" between the repeats.
LOOP_MIN_REPEATS = 6
_LOOP_FILLER = frozenset({"and"})


def _loop_token(text: Any) -> str:
    return re.sub(r"[^\w']", "", str(text or "")).casefold()


def recogniser_loops(words: list[dict]) -> list[tuple[int, int]]:
    """The index ranges (first and last, inclusive) of the words that are one word repeated ``LOOP_MIN_REPEATS`` times or more, with only "and" between."""
    tokens = [_loop_token(w.get("text")) for w in words]
    loops: list[tuple[int, int]] = []
    i = 0
    while i < len(words):
        token = tokens[i]
        if not token or token in _LOOP_FILLER:
            i += 1
            continue
        j, count, last = i, 0, i
        while j < len(words) and (tokens[j] == token or tokens[j] in _LOOP_FILLER):
            if tokens[j] == token:
                count, last = count + 1, j
            j += 1
        if count >= LOOP_MIN_REPEATS:
            loops.append((i, last))
            i = last + 1
        else:
            i += 1
    return loops


def _describe_loop(run: list[dict]) -> dict[str, Any]:
    return {"text": " ".join(str(w.get("text", "")).strip() for w in run), "start": float(run[0]["start"]), "end": float(run[-1]["end"]),
            "words": len(run), "word_ids": [w["word_id"] for w in run if w.get("word_id")]}


def drop_recogniser_loops(words: list[dict]) -> tuple[list[dict], list[dict[str, Any]]]:
    """The words without the recogniser's loops, and a description of each loop that was dropped."""
    loops = recogniser_loops(words)
    if not loops:
        return list(words), []
    gone = {i for first, last in loops for i in range(first, last + 1)}
    return [w for i, w in enumerate(words) if i not in gone], [_describe_loop(words[first:last + 1]) for first, last in loops]


def loop_warning(loop: dict[str, Any]) -> str:
    return f"dropped a recogniser loop ({loop['words']} words, {loop['start']:.1f}s-{loop['end']:.1f}s): {loop['text'][:80]}"


def drop_loops_from_transcript(transcript: dict[str, Any]) -> list[dict[str, Any]]:
    """The same drop for a transcript that is already built (words and segments): the loop's words go, each segment that held some is rewritten from the words it has
    left (text, word and phrase ids, times) and a segment with none left goes.  Returns what was dropped; the transcript is changed in place."""
    words = transcript.get("words") or []
    kept, loops = drop_recogniser_loops(words)
    if not loops:
        return []
    gone = {i for w in loops for i in w["word_ids"]}
    by_id = {w["word_id"]: w for w in words if w.get("word_id")}
    segments = []
    for segment in transcript.get("segments") or []:
        ids = list(segment.get("source_word_ids") or [])
        if not any(i in gone for i in ids):
            segments.append(segment)
            continue
        left = [by_id[i] for i in ids if i not in gone and i in by_id]
        if not left:
            continue
        confidences = [float(w["confidence"]) for w in left if w.get("confidence") is not None]
        segments.append({**segment, "source_text": " ".join(str(w.get("text", "")).strip() for w in left).strip(), "source_word_ids": [w["word_id"] for w in left],
                         "source_phrase_ids": list(dict.fromkeys(w["source_phrase_id"] for w in left if w.get("source_phrase_id"))),
                         "start": float(left[0]["start"]), "end": float(left[-1]["end"]),
                         "recognition_confidence": sum(confidences) / len(confidences) if confidences else segment.get("recognition_confidence")})
    transcript["words"], transcript["segments"] = kept, segments
    transcript.setdefault("warnings", []).extend(loop_warning(loop) for loop in loops)
    transcript["recogniser_loops_dropped"] = [*transcript.get("recogniser_loops_dropped", []), *loops]
    if isinstance(transcript.get("complete_text"), str):
        for loop in loops:
            transcript["complete_text"] = transcript["complete_text"].replace(loop["text"], "").replace("  ", " ").strip()
    return loops


TRANSCRIPT_FILES = ("transcript_en_raw.json", "transcript_en.json", "corrected_transcript.json", "transcript_en.autocorrect_source.json")


def drop_loops_in_job(job_root: Any) -> dict[str, list[dict[str, Any]]]:
    """``drop_loops_from_transcript`` on a job's English transcript files (each kept once beside itself as ``.before_loop_drop.json``).  What was dropped, per file."""
    import json
    import shutil
    from pathlib import Path

    done: dict[str, list[dict[str, Any]]] = {}
    for name in TRANSCRIPT_FILES:
        path = Path(job_root) / "analysis" / name
        if not path.is_file():
            continue
        transcript = json.loads(path.read_text(encoding="utf-8"))
        loops = drop_loops_from_transcript(transcript)
        if not loops:
            continue
        keep = path.with_name(path.stem + ".before_loop_drop.json")
        if not keep.is_file():
            shutil.copyfile(path, keep)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(transcript, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)
        done[name] = loops
    return done


def reconcile(words: list[dict], diarization: list[dict], *, source: str = "azure", tolerance: float = 0.35, max_pause: float = 1.2,
              caption_marks: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    # Canonical IDs are scoped to one transcript.  Retaining the function cache
    # across jobs can otherwise shift SPEAKER_XX IDs after a rebuild.
    if hasattr(_map_to_canonical_speaker_id, "_mapping"):
        del _map_to_canonical_speaker_id._mapping
    words, loops = drop_recogniser_loops(words)
    enriched = assign_words(words, diarization, tolerance)
    mark_notes: list[str] = []
    speaker_turn_repairs = repair_contextual_speaker_turns(enriched, caption_marks, mark_notes)
    segments: list[dict] = []
    warnings: list[str] = [loop_warning(loop) for loop in loops] + mark_notes
    current: list[dict] = []
    for word in enriched:
        same_source_phrase = bool(
            current
            and word.get("source_phrase_id") is not None
            and word.get("source_phrase_id") == current[-1].get("source_phrase_id")
        )
        allowed_pause = max_pause
        if same_source_phrase:
            allowed_pause = max(max_pause, _WITHIN_PHRASE_PAUSE_SECONDS)
        if current and (word["speaker"] != current[-1]["speaker"] or float(word["start"]) - float(current[-1]["end"]) > allowed_pause or word["overlap"] != current[-1]["overlap"]):
            segments.append(_segment(current, len(segments), source))
            current = []
        current.append(word)
        if word.get("assignment_warning"):
            warnings.append(f"{word.get('text', '')}: {word['assignment_warning']}")
    if current:
        segments.append(_segment(current, len(segments), source))
    return {"schema_version": "transcript-v1", "language": "en-ZA", "diarization_source": source, "segments": segments, "words": enriched, "speaker_turn_repairs": speaker_turn_repairs, "warnings": warnings,
            **({"recogniser_loops_dropped": loops} if loops else {})}


def _segment(words: list[dict], index: int, source: str) -> dict:
    confidences = [float(w.get("confidence", 0)) for w in words if w.get("confidence") is not None]
    assignments = [float(w["speaker_assignment_confidence"]) for w in words]
    effective_speaker = str(words[0]["speaker"])
    raw_speakers = list(
        dict.fromkeys(str(word.get("raw_speaker") or word["speaker"]) for word in words)
    )
    raw_speaker = raw_speakers[0]
    
    # Map to canonical speaker ID (SPEAKER_00, SPEAKER_01, etc.)
    canonical_speaker = _map_to_canonical_speaker_id(effective_speaker, index)
    
    return {
        "segment_id": f"seg-{index + 1:05d}",
        "speaker": canonical_speaker,
        "speaker_id": canonical_speaker,
        "raw_speaker": raw_speaker,
        "start": float(words[0]["start"]),
        "end": float(words[-1]["end"]),
        "source_text": " ".join(str(w.get("text", "")).strip() for w in words).strip(),
        "source_word_ids": [w["word_id"] for w in words if w.get("word_id")],
        "source_phrase_ids": list(dict.fromkeys(w["source_phrase_id"] for w in words if w.get("source_phrase_id"))),
        "recognition_confidence": sum(confidences) / len(confidences) if confidences else None,
        "speaker_assignment_confidence": sum(assignments) / len(assignments),
        "diarization_source": source,
        "overlap": any(w["overlap"] for w in words),
        "warnings": [w["assignment_warning"] for w in words if w.get("assignment_warning")],
        "speaker_assignment_method": (
            next(
                (
                    str(w["speaker_assignment_method"])
                    for w in words
                    if str(w.get("speaker_assignment_method") or "").startswith(
                        "contextual_"
                    )
                ),
                "diarization_overlap",
            )
        ),
        "speaker_repairs": list(
            {
                str(w["speaker_repair"]): w["speaker_repair"]
                for w in words
                if isinstance(w.get("speaker_repair"), dict)
            }.values()
        ),
    }


def _map_to_canonical_speaker_id(raw_speaker: str, segment_index: int) -> str:
    """Map raw diarization speaker ID to canonical speaker ID.
    
    This function creates a stable mapping from raw diarization IDs (like AZURE_1)
    to canonical speaker IDs (like SPEAKER_00) based on first occurrence order.
    
    The mapping is deterministic: the first unique raw speaker encountered
    becomes SPEAKER_00, the second becomes SPEAKER_01, etc.
    
    Args:
        raw_speaker: Raw speaker ID from diarization (e.g., "AZURE_1")
        segment_index: Index of the current segment (for ordering)
    
    Returns:
        Canonical speaker ID (e.g., "SPEAKER_00")
    """
    # Use a module-level cache to maintain mapping across calls
    if not hasattr(_map_to_canonical_speaker_id, "_mapping"):
        _map_to_canonical_speaker_id._mapping = {}
    
    mapping = _map_to_canonical_speaker_id._mapping
    
    if raw_speaker not in mapping:
        # Assign next available canonical ID
        canonical_id = f"SPEAKER_{len(mapping):02d}"
        mapping[raw_speaker] = canonical_id
    
    return mapping[raw_speaker]


if __name__ == "__main__":
    import sys

    for job in sys.argv[1:]:
        for name, loops in drop_loops_in_job(job).items():
            for loop in loops:
                print(f"{name}: {loop_warning(loop)}")


# A speaker who is cut in on leaves a sentence that cannot end where it stops ("...the withdrawal of the EFF in Tswane, that"), and the diarizer gives the words that finish it to the speaker who
# cut in ("is? Well, the EFF will have to answer that.").  The dub then speaks the end of the question in the guest's voice ("ETshwane?") and leaves the question open.  The test is the shape of
# the transcript alone: the words before the change are a preposition, article, conjunction or auxiliary (a sentence does not end on them), the change follows at once, and the other speaker's
# first few words close a sentence ("?", "!", "." or "...").  Those words go back to the speaker whose sentence they finish (job 498abe36: "that | is?", "How does the | party feel about that?",
# "what I'm saying to | you is...", "remains strong in | Swane?").
_COMPLETION_MAX_GAP_SECONDS = 0.6
_COMPLETION_MAX_WORDS = 5
_COMPLETION_MAX_SECONDS = 2.0
_SENTENCE_CANNOT_END_ON = frozenset(
    "a an the of in on at to for with by from into onto over under between about as than that which who whom whose this these those and or but if because while although so "
    "is are was were be been am will would can could shall should may might must has have had do does did not my your our their his her its".split()
)


def _word_token(word: dict) -> str:
    return re.sub(r"[^\w']", "", str(word.get("text") or "")).casefold()


def _repair_sentence_completed_across_a_cut_in(words: list[dict]) -> list[dict[str, Any]]:
    repairs: list[dict[str, Any]] = []
    index = 1
    while index < len(words):
        before, first = words[index - 1], words[index]
        if (
            first.get("speaker") == before.get("speaker")
            or before.get("speaker") in (None, "UNKNOWN")
            or _word_token(before) not in _SENTENCE_CANNOT_END_ON
            or _SENTENCE_END.search(str(before.get("text") or ""))
            or float(first["start"]) - float(before["end"]) > _COMPLETION_MAX_GAP_SECONDS
        ):
            index += 1
            continue
        end = None
        for last in range(index, min(len(words), index + _COMPLETION_MAX_WORDS)):
            if words[last].get("speaker") != first.get("speaker") or float(words[last]["end"]) - float(first["start"]) > _COMPLETION_MAX_SECONDS:
                break
            if _SENTENCE_END.search(str(words[last].get("text") or "")):
                end = last
                break
        if end is None or end + 1 >= len(words) or words[end + 1].get("speaker") != first.get("speaker"):
            index += 1
            continue
        repair = {
            "repair_version": CONTEXTUAL_SPEAKER_TURN_REPAIR_VERSION,
            "source_phrase_id": first.get("source_phrase_id"),
            "text": " ".join(str(w.get("text", "")).strip() for w in words[index:end + 1]),
            "original_speaker": first.get("speaker"),
            "repaired_speaker": before.get("speaker"),
            "reason": "sentence_finished_by_the_speaker_who_began_it",
            "sentence_around": f"{str(before.get('text') or '').strip()} | " + " ".join(str(w.get("text", "")).strip() for w in words[index:end + 1])[:200],
        }
        for word in words[index:end + 1]:
            word["speaker"] = before.get("speaker")
            if "overlap" in before:
                word["overlap"] = before["overlap"]
            word["speaker_assignment_method"] = "contextual_sentence_completion_repair"
            word["speaker_repair"] = repair
        repairs.append(repair)
        index = end + 1
    return repairs
