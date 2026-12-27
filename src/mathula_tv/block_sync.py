"""Phrase blocks placed where the English speaker's phrases begin.

A unit is spoken as separate blocks (one sentence to a generation) joined by silence.  The silence at a join was chosen without looking at the clock: a long Zulu sentence pushes every later block
late, and the dub then talks while the speaker's mouth is closed or stays shut while it moves (job e323ddc4: the dub's words came 1 s from the English ones, 5 s at worst, and the joins left almost
no room to slide a block as a whole).  This puts each block where the English phrase it answers begins, by changing only the silence between the blocks: nothing is stretched, compressed or cut, no
word of the voice is touched, and the first block does not move (the studio puts a unit's first word at the speaker's).

Two parts, both measurements and placements, never a judgement:

``boundary_targets``  for every join between two blocks, the second at which the English speaker's next phrase starts (relative to his first word), found from the aligned words (word_alignment: names,
                      numbers and corpus translations are the anchors) in the same way ``span_cuts.boundary_gaps`` finds where he paused; None where nothing aligns.
``retime``            the audio of the unit with the silence at each join lengthened or shortened so the block after it starts at its target, within three limits: the silence stays at least ``floor_s`` (real
                      isiZulu speakers pause about 0.5-0.75 s at a sentence end), at most MAX_GAP_S, and the last block never ends later than the window does.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Mapping, Sequence

import numpy as np

MAX_GAP_S = 1.4                 # no silence INSIDE a sentence is made longer than this: a longer hole is heard as the speaker stopping.  A new sentence waits for its onset however long that is
RUN_ON = -1.0                   # a join's target when the English speaker does not pause at the point it answers: the next block follows at once (RUN_ON_S) instead of waiting there (a hole while he talks)
RUN_ON_S = 0.25                 # the silence of such a join: the voice's own breath between two sentences
TAIL_ALLOWED_S = 0.2            # the last block may end this long after the window (the next unit starts at its own first word)
SILENT = 0.008                  # peak amplitude under which the middle of a join counts as silence (so that cutting there removes no sound)
KEEP_EDGE_S = 0.02              # the part of a join next to speech that is never cut


def boundary_targets(spans: Sequence[str], inside: Sequence[Mapping[str, Any]], aligner: Callable[..., Any] | None, run_on_below_s: float | None = None) -> list[float | None]:
    """For each join between consecutive ``spans``, the seconds after the speaker's first word at which the English phrase answering the next span begins; None where the words give no anchor.

    ``inside`` are the English words of the unit's window (``text``, ``start``, ``end`` in seconds).  With ``run_on_below_s`` a join whose English phrase begins after a silence shorter than that (he
    does not pause there) is RUN_ON instead: the dub does not hold the next sentence for a phrase that follows his last word at once."""
    from .comma_check import NEAR_CHARS, NEAR_FRACTION, _place_in_zulu

    joins = len(spans) - 1
    if joins < 1 or len(inside) < 3 or aligner is None:
        return [None] * max(joins, 0)
    flat: list[dict[str, Any]] = []
    boundaries: list[int] = []
    cursor = 0
    for text in spans:
        for token in str(text).split():
            cursor += len(token) + 1
            flat.append({"word": token, "end": cursor})
        boundaries.append(cursor)
    boundaries = boundaries[:-1]
    if not flat or len(boundaries) != joins:
        return [None] * joins
    english = list(inside)
    try:
        pairs = aligner([str(w["text"]) for w in english], [w["word"] for w in flat]) or []
    except Exception:                      # noqa: BLE001 - no alignment: nothing is moved
        pairs = []
    if not pairs:
        return [None] * joins
    lengths = [len(str(w["text"])) + 1 for w in english]
    cumulative = [sum(lengths[:i + 1]) for i in range(len(lengths))]
    total_z = flat[-1]["end"]
    first = float(english[0]["start"])
    best: list[tuple[float, int] | None] = [None] * joins          # per join: (distance in letters, English word k that ends the phrase before it)
    for k in range(len(english) - 1):
        target, window = _place_in_zulu(k, pairs, english, flat, cumulative, total_z)
        nearest = min(range(joins), key=lambda i: abs(boundaries[i] - target))
        distance = abs(boundaries[nearest] - target)
        if distance > window:
            continue
        gap = float(english[k + 1]["start"]) - float(english[k]["end"])
        score = distance - 0.0001 * gap          # nearer wins; of two equally near, the one before the longer silence
        if best[nearest] is None or score < best[nearest][0]:
            best[nearest] = (score, k)
    out: list[float | None] = []
    for entry in best:
        if entry is None:
            out.append(None)
        elif run_on_below_s is not None and float(english[entry[1] + 1]["start"]) - float(english[entry[1]]["end"]) < run_on_below_s:
            out.append(RUN_ON)
        else:
            out.append(round(float(english[entry[1] + 1]["start"]) - first, 3))
    for i in range(1, len(out)):          # the phrases come in order: a join whose target is not after the one before it has no usable anchor
        if out[i] is not None and out[i - 1] is not None and out[i] != RUN_ON and out[i - 1] != RUN_ON and out[i] <= out[i - 1]:
            out[i] = None
    return out


SILENT_MARGIN_S = 0.01          # next to a sound inside a join the cut keeps this much of the silent stretch


def _silent_stretch(audio: np.ndarray, rate: int, lo: int, hi: int) -> tuple[int, int] | None:
    """The longest stretch (start, end in samples) of ``audio[lo:hi]`` whose 5 ms frames all peak under SILENT * 4, or None where there is none."""
    if hi <= lo:
        return None
    frame = max(1, int(rate * 0.005))
    best: tuple[int, int] | None = None
    start: int | None = None
    position = lo
    while position < hi:
        end = min(hi, position + frame)
        quiet = float(np.max(np.abs(audio[position:end]))) <= SILENT * 4
        if quiet and start is None:
            start = position
        if not quiet and start is not None:
            if best is None or position - start > best[1] - best[0]:
                best = (start, position)
            start = None
        position = end
    if start is not None and (best is None or hi - start > best[1] - best[0]):
        best = (start, hi)
    return best


def retime(audio: np.ndarray, rate: int, words: Sequence[Mapping[str, Any]], targets: Sequence[float | None], room_s: float, *, floor_s: float = 0.45, run_on_s: float = RUN_ON_S) -> tuple[np.ndarray, list[dict[str, Any]], list[float]]:
    """(the unit's audio with each join's silence changed, the words with their times moved with it, the change made at each join in seconds).

    ``words`` are the studio's ({"span", "start_s", "end_s", ...}, unit-relative seconds); ``targets`` are ``boundary_targets`` (seconds after the unit's first word); ``room_s`` is the
    length of the window from the speaker's first word to its end.  A join without a target, or one that cannot be changed without cutting sound, is left as the voice made it."""
    spans: dict[int, list[float]] = {}
    for w in words:
        k = int(w["span"])
        a, b = float(w["start_s"]), float(w["end_s"])
        spans[k] = [min(a, spans[k][0]), max(b, spans[k][1])] if k in spans else [a, b]
    order = sorted(spans)
    last_word: dict[int, str] = {int(w["span"]): str(w.get("text") or "") for w in sorted(words, key=lambda w: float(w["end_s"]))}
    audio = np.asarray(audio, dtype="float32")
    if len(order) < 2 or not len(targets):
        return audio, [dict(w) for w in words], [0.0] * max(len(targets), 0)
    first_start = spans[order[0]][0]
    last_end = spans[order[-1]][1]
    changes: list[float] = [0.0] * (len(order) - 1)
    cut_at: dict[int, int] = {}          # join -> the sample the silence is taken out around (the middle of the silent stretch it is taken from)
    shift = {order[0]: 0.0}
    cum = 0.0
    for i in range(len(order) - 1):
        a_end = spans[order[i]][1]
        b_start = spans[order[i + 1]][0]
        old = b_start - a_end
        target = targets[i] if i < len(targets) else None
        delta = 0.0
        if target is not None and old > 2 * KEEP_EDGE_S:
            if target == RUN_ON:          # he does not pause here: the next sentence follows, the silence is only the voice's breath
                new = max(min(old, run_on_s), 2 * KEEP_EDGE_S)
            else:
                wanted = (first_start + float(target)) - (a_end + cum)
                remaining = last_end - b_start
                ceiling = max(old, (first_start + room_s + TAIL_ALLOWED_S) - (a_end + cum) - remaining)
                said = last_word.get(order[i], "").rstrip("\"')\u201d\u2019")
                new_sentence = said.endswith((".", "?", "!")) and not said.endswith("...")          # the next block is its own sentence: it is placed at its onset
                new = min(max(wanted, min(floor_s, old)), ceiling, ceiling if new_sentence else max(MAX_GAP_S, old))
                new = max(new, 2 * KEEP_EDGE_S)
            delta = new - old
            if delta < 0:          # only silence is taken out: from the longest silent stretch of the join (a short sound that the voice leaves behind a sentence, a breath or an exhale of 0.04 s, no longer keeps the whole join from being cut: job 66b33a83 0:06 and 1:23)
                lo, hi = int((a_end + KEEP_EDGE_S) * rate), int((b_start - KEEP_EDGE_S) * rate)
                stretch = _silent_stretch(audio, rate, lo, hi)
                if stretch is None:
                    delta = 0.0
                else:
                    available = (stretch[1] - stretch[0]) / rate - (SILENT_MARGIN_S if stretch[0] > lo else 0.0) - (SILENT_MARGIN_S if stretch[1] < hi else 0.0)
                    if available < 2 * KEEP_EDGE_S:
                        delta = 0.0
                    else:
                        delta = -min(-delta, available)
                        cut_at[i] = (stretch[0] + stretch[1]) // 2
        changes[i] = delta
        cum += delta
        shift[order[i + 1]] = cum
    if not any(abs(c) > 1e-4 for c in changes):
        return audio, [dict(w) for w in words], changes
    pieces: list[np.ndarray] = []
    cursor = 0
    for i, delta in enumerate(changes):
        a_end = spans[order[i]][1]
        b_start = spans[order[i + 1]][0]
        middle = int(round(((a_end + b_start) / 2.0) * rate))
        if abs(delta) <= 1e-4:
            continue
        if delta > 0:
            pieces.append(audio[cursor:middle])
            pieces.append(np.zeros(int(round(delta * rate)), dtype="float32"))
            cursor = middle
        else:
            cut = int(round(-delta * rate))
            centre = cut_at.get(i, middle)
            pieces.append(audio[cursor:max(cursor, centre - cut // 2)])
            cursor = min(len(audio), centre + (cut - cut // 2))
    pieces.append(audio[cursor:])
    moved = [{**w, "start_s": round(float(w["start_s"]) + shift.get(int(w["span"]), 0.0), 3), "end_s": round(float(w["end_s"]) + shift.get(int(w["span"]), 0.0), 3)} for w in words]
    return np.concatenate(pieces).astype("float32"), moved, [round(c, 3) for c in changes]


MIN_HOLD_S = 0.5               # a silence of the English speaker this long inside a sentence is a hold he took on purpose (comma_check: a stall on a word is not one)
MAX_HOLD_MARK_S = 1.1
LONE_WORD_LETTERS = 6          # the word that opens a sentence and can take a hold without a comma is a short connective (Kodwa, Manje, Ngakho, Futhi), never a verb that a hold would cut from its object
CLOSE_FIT_CHARS = 4            # letters: how near a word end must fall to where a hold belongs for the hold to be placed after a word that has no comma
COMMA_HOLD_MAX_S = 0.9         # a silence after a comma is made at most this long (a hold of his of 1.1 s and more is a stall: the dub does not copy it whole)
LONE_HOLD_MAX_S = 0.45          # a silence after a lone connective is made at most this long: a longer one is heard as a dropout (Gemini on job e323ddc4: 0.9 s after "Kodwa" "feels like a dead editing glitch")


def _aligned(text: str, inside: Sequence[Mapping[str, Any]], aligner: Callable[..., Any] | None):
    """The text's words laid against the English words of the window: (tokens, flat words with the letter position of their end, token position of each flat word, aligned pairs, English words,
    cumulative English letters, Zulu letters) or None where nothing aligns.  A ``~pauseN`` marker in the text is not a word."""
    tokens = str(text).split()
    if len(inside) < 4 or aligner is None or len(tokens) < 4:
        return None
    flat: list[dict[str, Any]] = []
    index_of: list[int] = []          # flat position -> token position (markers already in the text are not words)
    cursor = 0
    for i, token in enumerate(tokens):
        if token.lower().startswith("~pause"):
            continue
        cursor += len(token) + 1
        flat.append({"word": token, "end": cursor})
        index_of.append(i)
    english = list(inside)
    try:
        pairs = aligner([str(w["text"]) for w in english], [w["word"] for w in flat]) or []
    except Exception:                      # noqa: BLE001
        pairs = []
    if not pairs or not flat:
        return None
    lengths = [len(str(w["text"])) + 1 for w in english]
    cumulative = [sum(lengths[:i + 1]) for i in range(len(lengths))]
    return tokens, flat, index_of, pairs, english, cumulative, flat[-1]["end"]


def _nearest_opener(flat: Sequence[Mapping[str, Any]], target: float) -> tuple[int, float] | None:
    """(position, distance in letters) of the short sentence-opening word whose end is nearest ``target``; None without one."""
    commas = {j for j, w in enumerate(flat[:-1]) if w["word"][-1:] in {",", ";", ":"}}
    openers = [j for j, w in enumerate(flat[:-1]) if j not in commas and (j == 0 or flat[j - 1]["word"][-1:] in {".", "?", "!"}) and len(re.sub(r"\W", "", w["word"])) <= LONE_WORD_LETTERS]
    if not openers:
        return None
    nearest = min(openers, key=lambda j: abs(flat[j]["end"] - target))
    return nearest, abs(flat[nearest]["end"] - target)


def _comma_holds(text: str, inside: Sequence[Mapping[str, Any]], aligner: Callable[..., Any] | None, minimum_s: float) -> dict[int, float]:
    """{position of a comma-ended Zulu word among the words of ``text``: seconds of silence the English speaker held where it falls}: only a comma-ended word that the aligned words say answers the hold, once each."""
    from .comma_check import _place_in_zulu, hold_after

    found = _aligned(text, inside, aligner)
    if found is None:
        return {}
    tokens, flat, index_of, pairs, english, cumulative, total_z = found
    holds: dict[int, float] = {}
    for k in range(len(english) - 1):
        hold = hold_after(english, k)
        if hold is None or hold < minimum_s:
            continue
        target, window = _place_in_zulu(k, pairs, english, flat, cumulative, total_z)
        commas = [j for j, w in enumerate(flat[:-1]) if w["word"][-1:] in {",", ";", ":"} and j + 1 < len(flat)
                  and not (index_of[j] + 1 < len(tokens) and tokens[index_of[j] + 1].lower().startswith("~pause"))]
        if not commas:
            continue
        nearest = min(commas, key=lambda j: abs(flat[j]["end"] - target))
        opener = _nearest_opener(flat, target)
        if opener is not None and opener[1] <= CLOSE_FIT_CHARS and opener[1] < abs(flat[nearest]["end"] - target):
            continue          # a lone opening connective answers this hold more closely (lone_holds)
        if abs(flat[nearest]["end"] - target) <= window and nearest not in holds:
            holds[nearest] = hold
    return holds


def hold_markers(text: str, inside: Sequence[Mapping[str, Any]], aligner: Callable[..., Any] | None, *, minimum_s: float = MIN_HOLD_S) -> str:
    """The text with a ``~pauseN`` after the comma where the English speaker held a silence of ``minimum_s`` or more inside the sentence: the marker turns into a join of N - 0.2 s between two generations
    (pre-segmentation: each phrase falls like the end of a sentence; the literature and the ear prefer ``comma_holds``, where the sentence is spoken whole)."""
    holds = _comma_holds(text, inside, aligner, minimum_s)
    if not holds:
        return str(text)
    tokens = str(text).split()
    positions = [i for i, t in enumerate(tokens) if not t.lower().startswith("~pause")]
    after = {positions[j]: int(round(min(hold, MAX_HOLD_MARK_S) * 1000.0 / 10.0)) * 10 for j, hold in holds.items() if j < len(positions)}
    out: list[str] = []
    for i, token in enumerate(tokens):
        out.append(token)
        if i in after:
            out.append(f"~pause{after[i]}")
    return " ".join(out)


def comma_holds(text: str, inside: Sequence[Mapping[str, Any]], aligner: Callable[..., Any] | None, *, minimum_s: float = MIN_HOLD_S) -> list[tuple[int, float]]:
    """[(position of a comma-ended Zulu word among the words of ``text``, seconds the silence after it is to last)] for the holds the English speaker took inside the sentence.  The sentence is spoken whole
    (the voice makes its own pause and phrase-continuing intonation at the comma) and ``insert_holds`` lengthens that pause in the finished audio: post-segmentation, which listeners preferred to generating each
    phrase alone by 19-60% (Sharma et al. 2021).  At most COMMA_HOLD_MAX_S."""
    found = _aligned(text, inside, aligner)
    tokens = found[0] if found else []
    flat = found[1] if found else []
    openers = {j for j, w in enumerate(flat[:-1]) if (j == 0 or flat[j - 1]["word"][-1:] in {".", "?", "!"}) and len(re.sub(r"\W", "", w["word"])) <= LONE_WORD_LETTERS}
    # the word that opens a sentence and has a comma ("Kodwa,") takes the shorter silence of a lone connective: a long one after a single word is heard as the speech coming apart
    return sorted((j, round(min(hold, LONE_HOLD_MAX_S if j in openers else COMMA_HOLD_MAX_S), 3)) for j, hold in _comma_holds(text, inside, aligner, minimum_s).items())


SPLIT_FROM_S = 1.2            # a hold this long after a lone opening word is written with two groups of dots: the voice's own pause after a single ellipsis is 0.2-0.7 s
SPLIT_MAX_S = 1.8
SPLIT_MARK = "!"               # after a lone opening word the speaker held for 1.2 s or more: an exclamation mark, the way a writer marks a word for emphasis (job e323ddc4 0:31 "manje!": the voice leans on the word and lets it decay; four dots gave the word and a tail that stopped, "manjee" a second syllable, "?" a rise).  Two groups of four dots, or a span of only dots, made the voice say "ya" before the word (omnivoice_tts.voice_hygiene)
ELLIPSIS_FROM_S = 0.6          # a hold of his this long or longer is written as an ellipsis after the Zulu word that answers it


def ellipsis_holds(text: str, inside: Sequence[Mapping[str, Any]], aligner: Callable[..., Any] | None, *, minimum_s: float = ELLIPSIS_FROM_S, split_pause_ms: int = 740) -> str:
    """The text with "..." in place of the comma (or after the word) where the English speaker held a silence of ``minimum_s`` or more: after a comma-ended word that answers the hold (``comma_holds``) or after a
    lone opening connective (``lone_holds``).  The voice itself pauses at an ellipsis (about 0.65 s after "Kodwa", the word drawn out a little, as a speaker holds a word), in the same run, with nothing cut or
    put into the audio: every way of stretching a pause inside a sentence the voice had spoken in one run was heard as a splice (a silence inserted after "Kodwa", or "njengoba ngisho", job e323ddc4 0:14, 1:15),
    and a comma or a plain space gave no pause worth the name.  A word followed by a capital letter is left alone (the sentence splitter would cut there)."""
    found = _aligned(text, inside, aligner)
    if found is None:
        return str(text)
    lone = _lone_raw(text, inside, aligner, minimum_s)
    holds = {**lone, **_comma_holds(text, inside, aligner, minimum_s)}
    if not holds:
        return str(text)
    tokens = str(text).split()
    positions = [i for i, t in enumerate(tokens) if not t.lower().startswith("~pause")]
    for j in sorted(holds):
        if j >= len(positions):
            continue
        i = positions[j]
        nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
        if not nxt or nxt[0].isupper() or tokens[i].endswith((".", "?", "!")) or nxt.lower().startswith("~pause"):
            continue
        long_hold = j in lone and lone[j] >= SPLIT_FROM_S and i == 0
        word = tokens[i].rstrip(",;:")
        tokens[i] = word + (SPLIT_MARK if long_hold else "...")
    return " ".join(tokens)


def pause_holds(text: str, inside: Sequence[Mapping[str, Any]], aligner: Callable[..., Any] | None) -> list[tuple[int, float]]:
    """The holds to lengthen in the finished audio of a unit: after a comma (``comma_holds``) and after a lone opening connective (``lone_holds``), by word position."""
    merged = dict(comma_holds(text, inside, aligner))
    for j, seconds in lone_holds(text, inside, aligner):
        merged.setdefault(j, seconds)
    return sorted(merged.items())


def pause_holds(text: str, inside: Sequence[Mapping[str, Any]], aligner: Callable[..., Any] | None) -> list[tuple[int, float]]:
    """The holds to lengthen in the finished audio of a unit: after a comma (``comma_holds``) and after a lone opening connective (``lone_holds``), by word position."""
    merged = dict(comma_holds(text, inside, aligner))
    for j, seconds in lone_holds(text, inside, aligner):
        merged.setdefault(j, seconds)
    return sorted(merged.items())


def _lone_raw(text: str, inside: Sequence[Mapping[str, Any]], aligner: Callable[..., Any] | None, minimum_s: float) -> dict[int, float]:
    """[(position of a Zulu word among the words of ``text``, seconds his silence lasts)] for the holds the English speaker took after a lone opening connective ("But ... that was in relation to"):
    the Zulu has no comma to stop on there, and a mark that splits the generation makes "Kodwa" a word of its own with a falling voice and a dead silence after it (heard so, job e323ddc4 0:14).  These are
    placed in the finished audio instead (``insert_holds``), so the sentence is spoken in one run and only its silence changes.  Only the word that opens a sentence, short, and a close fit."""
    from .comma_check import _place_in_zulu, hold_after

    found = _aligned(text, inside, aligner)
    if found is None:
        return {}
    tokens, flat, index_of, pairs, english, cumulative, total_z = found
    commas = {j for j, w in enumerate(flat[:-1]) if w["word"][-1:] in {",", ";", ":"}}
    out: dict[int, float] = {}
    for k in range(len(english) - 1):
        hold = hold_after(english, k)
        if hold is None or hold < minimum_s:
            continue
        target, window = _place_in_zulu(k, pairs, english, flat, cumulative, total_z)
        opener = _nearest_opener(flat, target)
        if opener is None or opener[1] > CLOSE_FIT_CHARS or opener[0] in out:
            continue
        if commas:
            near = min(abs(flat[j]["end"] - target) for j in commas)
            if near <= window and near <= opener[1]:
                continue          # a comma answers this hold at least as closely (comma_holds)
        out[opener[0]] = hold
    return out


def lone_holds(text: str, inside: Sequence[Mapping[str, Any]], aligner: Callable[..., Any] | None, *, minimum_s: float = MIN_HOLD_S) -> list[tuple[int, float]]:
    """[(position of a Zulu word among the words of ``text``, seconds of silence)] for the holds the English speaker took after a lone opening connective ("But ... that was in relation to"), capped at LONE_HOLD_MAX_S."""
    return sorted((j, round(min(hold, LONE_HOLD_MAX_S), 3)) for j, hold in _lone_raw(text, inside, aligner, minimum_s).items())


def lone_hold_positions(text: str, inside: Sequence[Mapping[str, Any]], aligner: Callable[..., Any] | None, *, minimum_s: float = ELLIPSIS_FROM_S) -> dict[int, float]:
    """{position of a Zulu word that answers a lone opening English word: seconds he held after it} for holds of ``minimum_s`` or more."""
    return _lone_raw(text, inside, aligner, minimum_s)


def lone_commas(text: str, inside: Sequence[Mapping[str, Any]], aligner: Callable[..., Any] | None) -> str:
    """The text with a comma after the lone opening connective where the English speaker held a silence after his ("But ... that was in relation"): the voice makes its own pause at a comma, in the same
    run and with the intonation of a word that goes on, so nothing is cut or spliced into the audio (a "Kodwa" spoken alone, or one with a silence put in after it, was heard as a word spliced in,
    job e323ddc4 0:14).  Nothing else in the text changes."""
    holds = lone_holds(text, inside, aligner)
    if not holds:
        return str(text)
    tokens = str(text).split()
    positions = [i for i, t in enumerate(tokens) if not t.lower().startswith("~pause")]
    for j, _ in holds:
        if j < len(positions) and not tokens[positions[j]].endswith((",", ";", ":", ".", "?", "!")):
            tokens[positions[j]] += ","
    return " ".join(tokens)




KEEP_AFTER_S = 0.26            # the voice's own quiet after a word that stays with it (its decay and the start of its pause)
KEEP_BEFORE_S = 0.10           # ... and before the next word (its run-up)
TAIL_FADE_FRACTION = 0.85      # the word's kept quiet dies away over this much of itself (a 20 ms fade left a hard stop: 12 dB in one step, job e323ddc4 0:31)
HEAD_FADE_S = 0.04             # and the next word's run-up comes in over this long


def insert_holds(audio: np.ndarray, rate: int, words: Sequence[Mapping[str, Any]], holds: Sequence[tuple[int, float]], fill: Any = None) -> tuple[np.ndarray, list[dict[str, Any]], list[float]]:
    """(the audio with the silence between word ``i`` and the next made ``seconds`` long for each (i, seconds) of ``holds``, the words with their times moved, what was added).

    The sentence was spoken in ONE run, so the word keeps the voice's own ending: KEEP_AFTER_S of its quiet after the word stays and KEEP_BEFORE_S of run-up stays before the next word, and only the middle
    of the gap becomes ``fill(n)`` (the studio's room tone, as every join) or exact silence (the finishing lays the floor into it).  A word cut at its aligned end and joined to a silence "dies" (job e323ddc4
    0:31 "manje": the voice gives a lone word only the time its text asks for); a silence put in at the lowest-energy point of a short gap, with a few ms of quiet either side, was heard as a splice (0:14).
    Only a gap shorter than the hold is changed; a word that does not match, or that is the last, is left alone."""
    audio = np.asarray(audio, dtype="float32")
    order = list(words)
    added = [0.0] * len(holds)
    edits: list[tuple[int, int, int, int]] = []          # (first sample made silent, first sample kept after, samples of silence there, samples of the word's kept quiet that die away)
    shift_after: list[tuple[int, float]] = []          # (word index from which words move, seconds)
    head_fade = max(1, int(HEAD_FADE_S * rate))
    for h, (i, seconds) in enumerate(holds):
        if not (0 <= i < len(order) - 1):
            continue
        a_end, b_start = float(order[i]["end_s"]), float(order[i + 1]["start_s"])
        gap = max(0.0, b_start - a_end)
        need = float(seconds) - gap
        if need <= 0.02:
            continue
        after = min(KEEP_AFTER_S, 0.6 * gap)
        before = min(KEEP_BEFORE_S, 0.4 * gap)
        first, last = int((a_end + after) * rate), int((b_start - before) * rate)
        if last < first or first < head_fade or last + head_fade > len(audio):
            continue
        edits.append((first, last, (last - first) + int(round(need * rate)), int(TAIL_FADE_FRACTION * after * rate)))
        shift_after.append((i + 1, need))
        added[h] = round(need, 3)
    if not edits:
        return audio, [dict(w) for w in words], added
    audio = audio.copy()
    pieces: list[np.ndarray] = []
    cursor = 0
    ramp = int(0.03 * rate)          # the room tone's own fade at each end of a fill (room_tone.FADE_S): taken off, the fill is laid in full and crossfaded
    quarter = lambda n: np.linspace(0.0, np.pi / 2.0, max(n, 1), dtype="float32")
    for first, last, length, dying in sorted(edits):
        head = audio[cursor:first]
        tail = max(1, min(len(head), dying))
        rest = audio[last:]
        hf = max(1, min(head_fade, len(rest)))
        size = length + tail + hf
        if fill is not None:
            body = np.asarray(fill(size + 2 * ramp), dtype="float32")[ramp:ramp + size]
            body = np.pad(body, (0, size - len(body)))
        else:
            body = np.zeros(size, dtype="float32")
        pieces.append(head[:-tail])
        pieces.append(head[-tail:] * np.cos(quarter(tail)) + body[:tail] * np.sin(quarter(tail)))          # the word's quiet dies away while the room comes up: two noises crossfaded, no notch between them
        pieces.append(body[tail:size - hf])
        pieces.append(body[size - hf:] * np.cos(quarter(hf)) + rest[:hf] * np.sin(quarter(hf)))
        cursor = last + hf
    pieces.append(audio[cursor:])
    moved = []
    for n, w in enumerate(order):
        push = sum(sec for first, sec in shift_after if n >= first)
        moved.append({**w, "start_s": round(float(w["start_s"]) + push, 3), "end_s": round(float(w["end_s"]) + push, 3)})
    return np.concatenate(pieces).astype("float32"), moved, added


MAX_START_SHIFT_S = 1.5        # a unit is started no more than this much later than its window opens
MIN_START_SHIFT_S = 0.15       # under this the window's own start stands


MAX_EARLY_SHIFT_S = 1.5        # a unit whose lone opening word sounds before its window opens is started no more than this much earlier


def early_start_shift(window_start_s: float, first_word_s: float) -> float:
    """How much EARLIER than its window's start a unit is to begin (a negative number of seconds): the window opens on the word after a hold (Whisper put "now" at 32.92 s inside a silence, the speaker said it at
    31.5-32.0 s and "arresting" at 33.6 s: the dub's "Manje" came a second after his mouth, job e323ddc4 0:32).  At most MAX_EARLY_SHIFT_S; 0.0 under MIN_START_SHIFT_S.  Only asked for a unit whose first Zulu word
    answers that lone word (``Backend.opener_early_shift``): a word that merely led into a phrase the Zulu glues together stays where the window put it."""
    early = min(max(0.0, float(window_start_s) - float(first_word_s)), MAX_EARLY_SHIFT_S)
    return round(-early, 3) if early >= MIN_START_SHIFT_S else 0.0


def late_start_shift(window_start_s: float, first_word_s: float, window_end_s: float, unit_end_s: float) -> float:
    """How much later than its window's start a unit is to begin: the seconds from the window's start to the speaker's first word (the recogniser opens a window on a word it timed inside a silence: job e323ddc4
    unit 4 opened at 64.8 s and the speaker's phrase began at 65.77 s, so the dub's first word came 1 s before his mouth opened), at most MAX_START_SHIFT_S, and never so late that the unit ends more than
    TAIL_ALLOWED_S after its window (``unit_end_s`` is where it would end if started at the window's start).  0.0 when the shift is under MIN_START_SHIFT_S."""
    late = min(max(0.0, float(first_word_s) - float(window_start_s)), MAX_START_SHIFT_S)
    room = max(0.0, float(window_end_s) + TAIL_ALLOWED_S - float(unit_end_s))
    shift = min(late, room)
    return round(shift, 3) if shift >= MIN_START_SHIFT_S else 0.0
