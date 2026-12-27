"""The dubbing agent's environment: real Azure TTS measurement and deterministic isiZulu checks.

A ``Workbench`` is plain Python with no transport. The hand-written agent loop
(``dub_agent``) calls its methods as tools directly, and the MCP server
(``dub_workbench_mcp``) exposes the very same methods to any other agent -- so
what an agent measures here is what ``submit_dub`` grades it on (both go through
``dub_fit.measure_text_fit``).

It prescribes no dubbing method. One-shot, candidate search, anything: the agent
chooses, then submits units.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

from .atomic_io import atomic_write_json, read_json
from .dub_fit import lead_in_after, measure_text_fit
from .placed_view import NOTE as PLACED_VIEW_NOTE
from .voice_limits import MURMUR_NOTE, murmurs
from .dub_submission import score_submission_dir, validate_submission, write_submission
from .episode_scoring import (
    GATE_NAMES, _known_entity_tokens, describe_missing_literal, english_leakage, find_fabricated_entities, find_numbers_not_in_english,
    find_restated_references, find_unsupported_doubling,
)
from .dub_pronunciation import register_clip_pronunciation
from .dub_voices import load_clip_voices, pick_voice_info
from .experience_store import ExperienceStore, glossary_changes

DEFAULT_TTS_BUDGET = 800
MAX_MEASURE_BATCH = 40     # a whole clip's worth of units; the pool measures them six at a time


_BAD_TIMING_FLAGS = frozenset({"overrun", "rushed", "dead_air"})


def segment_timing_status(card: dict[str, Any], items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per source segment: does the unit(s) covering it fit its time frame? (ok, plus why not.)

    Keyed by segment, not by unit, because an agent may regroup units between submissions while the
    segments they cover stay put. A segment split across several units fits only if all of them do.
    """
    by_unit = {str(g["group_id"]): g for g in card["groups"]}
    status: dict[str, dict[str, Any]] = {}
    for item in items:
        group = by_unit.get(str(item["item_id"]))
        if group is None:
            continue
        why = sorted(_BAD_TIMING_FLAGS & set(group["flags"]))
        if group.get("collision_ms"):
            why.append(f"collides {group['collision_ms']}ms with {group['collides_with']}")
        for segment_id in item["source_segment_ids"]:
            entry = status.setdefault(str(segment_id), {"ok": True, "unit": str(item["item_id"]), "why": []})
            if why:
                entry.update(ok=False, unit=str(item["item_id"]), why=why)
    return status


def merge_partial(
    previous: list[dict[str, Any]], update: list[dict[str, Any]], remove: list[str] | tuple[str, ...] = (),
) -> tuple[list[dict[str, Any]], list[str]]:
    """Fold a partial update into the last accepted submission.

    A current unit is replaced only if an updated unit has its item_id, or its id is in ``remove``; every other
    current unit carries over untouched. (Matching on shared source segments was too aggressive: units may
    legitimately share a boundary segment, and sending one of them silently dropped its neighbours.)
    Returns (merged units in time order, ids replaced or removed).
    """
    new_ids = {str(u["item_id"]) for u in update}
    removed = {str(r) for r in remove}
    kept, replaced = [], []
    for unit in previous:
        if str(unit["item_id"]) in new_ids or str(unit["item_id"]) in removed:
            replaced.append(str(unit["item_id"]))
        else:
            kept.append(unit)
    merged = sorted([*kept, *update], key=lambda u: int(u["start_ms"]))
    return merged, replaced


def timing_key(headline: dict[str, Any]) -> tuple[float, float, float]:
    """Lower is better: cross-speaker collisions, then collisions, then overruns."""
    return (
        float(headline.get("cross_speaker_collisions", 0)), float(headline.get("collisions", 0)),
        float(headline.get("groups_rushed", 0)),
    )


def _timing_summary(headline: dict[str, Any]) -> dict[str, Any]:
    return {k: headline.get(k) for k in ("cross_speaker_collisions", "collisions", "groups_rushed", "residual_dead_air_pct")}


def ratchet_regressions(locked: set[str], status: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Segments that fitted before and no longer do."""
    return [
        {"segment": sid, "unit": status[sid]["unit"], "now": status[sid]["why"]}
        for sid in sorted(locked) if sid in status and not status[sid]["ok"]
    ]


# How much Zulu fills a source window at a voice's natural speed: characters (spaces included, pauses and ~markers excluded) per second of
# window.  Measured on the finished, accepted dubs of one 25-unit clip from three runs (12.4, 12.5, 12.4; per unit 8 to 15: figures and
# English words run longer).  Known for the voice measured only; a voice without an entry gets no guide.
CHARS_PER_SECOND = {"zu-ZA-ThembaNeural": 12.4}


def length_guide(segments: list[dict[str, Any]], voices: dict[str, Any]) -> dict[str, int]:
    """segment_id -> the Zulu length (characters, to the nearest 5) that fills the segment's window at its speaker's voice's natural speed."""
    guide: dict[str, int] = {}
    for s in segments:
        rate = CHARS_PER_SECOND.get(str((voices.get(s.get("speaker_id")) or {}).get("selected_voice") or ""))
        seconds = (int(s["end_ms"]) - int(s["start_ms"])) / 1000
        if rate and seconds > 0:
            guide[str(s["segment_id"])] = max(5, int(round(seconds * rate / 5)) * 5)
    return guide


LENGTH_GAP_MIN_PCT = 6           # a unit within this share of its window gets no length advice


def spoken_chars(text: str) -> int:
    """Characters the length guide counts: spaces included, pause and ~ markers not."""
    from .delivery import PAUSE_MARKER, STRETCH_MARKER

    return len(re.sub(r"~|\[[^\]]*\]", "", PAUSE_MARKER.sub(" ", STRETCH_MARKER.sub(" ", text or ""))))     # a ~pause800 marker is silence: its letters are not spoken


ADD_NOTE = ("first with what the English says (english_left_out, a sentence said more fully); if it is all said, close the last stretch with a courteous discourse closer a Zulu speaker would say there "
            "(see Closing the window), never with a word glued to the English's own words, and a ~pause the speaker took is the honest filler only inside the unit")
LEAVE_SHORT_NOTE = ("the unit ends within about half a second of its window: leave it as it is. Adding a word glued to the English's own words to fill it costs the listener an odd or wrong phrase and packs the speech")
CLOSE_NOTE = ("the unit stops a second or more before the speaker's mouth closes and the viewer sees the lips move over silence: close it, with what the English says first, else with a courteous discourse "
              "closer a Zulu speaker would say there (thanks, agreement, respect, a connective; see Closing the window), about close_about_weight (text weight: a letter 1); never a name, figure or claim the English does not give")
CLOSE_MIN_MS = 700            # a unit that ends this much before its window (and is not at its budget) is closed with words, not left to the breath
CLOSE_TOLERANCE_MS = 300      # the mouth closes a little before the window: this much is left to the breath when sizing the closer


def length_gap(text: str, measured: dict[str, Any]) -> dict[str, Any]:
    """How the unit stands against its window in TEXT WEIGHT, from this very measurement: its weight (counted exactly, the writer does not count it reliably), the pace the voice took for it, and, when it runs
    more than 6% past its window, the weight to cut at the rate this text measured.  When it is short of the window it is told to add only the room beyond its breath margin (a tenth of the window, 0.3-1.5 s;
    the render puts that time between the sentences): a guide that said 'add 35 characters' read as a target to fill, and prod-74's 'Sanibonani.' (825 of 1120 ms) became 'Sanibonani ntambama.', which Zulu does not say."""
    from . import speech_density as sd

    chars, spoken, window = spoken_chars(text), int(measured.get("measured_ms") or 0), int(measured.get("window_ms") or 0)
    weight = sd.text_weight(text)
    if not (chars and weight and spoken and window):
        return {}
    out: dict[str, Any] = {"chars": chars, "weight": weight, "weight_per_s": round(weight / (spoken / 1000.0), 1)}
    advice = sd.fit_advice(window, spoken, weight)
    if advice is None:
        return out
    if spoken > window:
        if (spoken - window) / window * 100.0 >= LENGTH_GAP_MIN_PCT:
            out["cut_about_weight"] = max(5, int(round(-advice["weight_to_change"] / 5.0)) * 5)
        return out
    if window - spoken <= advice["breath_ms"]:
        out["shortfall_ms"] = window - spoken
        if window - spoken >= CLOSE_MIN_MS:          # a second of lips over silence: closed with words (what the English says, else discourse)
            out["close_about_weight"] = max(5, int(round((window - spoken - CLOSE_TOLERANCE_MS) / advice["ms_per_weight"] / 5.0)) * 5)
            out["close_note"] = CLOSE_NOTE
        else:
            out["leave_short"] = LEAVE_SHORT_NOTE
    elif advice["weight_to_change"] >= 5:
        out["add_about_weight"] = int(round(advice["weight_to_change"] / 5.0)) * 5
        out["add_note"] = ADD_NOTE
    return out


GRAMMAR_REVIEW_CEILING = 2      # grammar_review answers at most this many times in a run: a sampled reviewer flags different phrases in identical text from one reading to the next, so more readings chase noise
WORDS_MEASURED = 30            # words, names and initialisms the word list measures as written against the speaker (one clip of the voice each): all of the list, which candidate_words caps at 30. At 20 only the first 20 in the order of the text were measured, so Western (0.42) and the others after them sat unmeasured at the end of prod-52's list
PAIR_EXPECTED_MIN = 5.0          # naturalness: a pair of common words that never meets although chance would put it 5 times in the corpora (false alarm 1.0-1.5% of real sentences)
GATE_EVIDENCE_CHARS = 700          # characters of one failed gate's evidence a submit result carries (check_text gives it whole)
MAX_DECISIONS = 60              # settled terms the workbench keeps and shows (submit_dub decisions)
FIGURES_SHOWN = 30             # written numbers a submit result shows with the words the voice is given for them (figures_as_spoken)
UNIT_TEXTS_SHOWN = 8           # flagged units and claims whose current Zulu text a submit result carries, so the agent need not call get_submission to read them
UNIT_TEXT_CHARS = 360
CLAIMS_PER_SUBMIT = 6           # units a submit result asks the agent to check against the English, at most

SAVED_READINGS_MEASURED = 24   # saved readings measured for the reminder (the weakest six are shown): the cost is one clip each, once per run


_ENGLISH_MONEY = re.compile(r"(?i)\bR\s?\d|\brands?\b|[$\u00a3\u20ac]\s?\d")
_ZULU_MONEY_WORD = re.compile(r"(?i)\b\w*(?:marandi|zigidi|igidigidi|igidini|sigidi|nkulungwane)\w*")


def money_said_in_zulu(zulu_text: str, source_text: str) -> list[str]:
    """The isiZulu number and unit words an amount of money was written in, when the English says money (the user: money is said in English)."""
    if not _ENGLISH_MONEY.search(str(source_text or "")):
        return []
    return _ZULU_MONEY_WORD.findall(str(zulu_text or ""))


CHECK_NUM_STEP = 16          # the voice's refinement steps while the script is written: the length is set before the steps run, so a check does not need the final video's 64 (user, 2026-12-23)


def check_voice(backend: Any) -> None:
    """The voice the script is checked with while it is written: fewer refinement steps and one reading of each sentence.  The finished video is voiced by its own voice (the Studio's), with every step and draw.
    MATHULA_CHECK_NUM_STEP sets the steps (64 puts the old checks back), MATHULA_MEASURE_ALL_TAKES=1 the three readings."""
    steps = (os.environ.get("MATHULA_CHECK_NUM_STEP") or str(CHECK_NUM_STEP)).strip()
    client = getattr(backend, "client", None)
    if steps.isdigit() and int(steps) > 0 and isinstance(getattr(client, "default_generation", None), dict):
        client.default_generation = {**client.default_generation, "num_step": int(steps)}
    if hasattr(backend, "measure_all_takes") and (os.environ.get("MATHULA_MEASURE_ALL_TAKES") or "").strip() != "1":
        backend.measure_all_takes = False
    if hasattr(client, "estimator") and (os.environ.get("MATHULA_VOICE_ESTIMATE") or "1").strip() != "0":          # lengths are computed, not voiced (user, 2026-12-24); MATHULA_VOICE_ESTIMATE=0 voices them again
        client.estimator = True


@contextmanager
def voiced_as_finished(backend: Any):
    """With natural pace the submit is scored on the real voice, drawn as the finish draws it (every step, every reading): the estimate of a long unit was up to 4.7 s under what the voice then said, and the
    dub ran 2.7 s past the end of its video with its last words cut off (job 275c69c9, 2026-12-27).  The finish uses the same draws again (voice cache), so this is not paid twice.  Otherwise unchanged."""
    if not getattr(backend, "natural_pace", False):
        yield
        return
    from .omnivoice_tts import DEFAULT_NUM_STEP
    from .voice_estimator import real_voice

    client = getattr(backend, "client", None)
    generation, all_takes = getattr(client, "default_generation", None), getattr(backend, "measure_all_takes", None)
    if isinstance(generation, dict):
        client.default_generation = {**generation, "num_step": DEFAULT_NUM_STEP}
    if all_takes is not None:
        backend.measure_all_takes = True
    try:
        with real_voice(backend):
            yield
    finally:
        if isinstance(generation, dict):
            client.default_generation = generation
        if all_takes is not None:
            backend.measure_all_takes = all_takes


class BudgetExhausted(RuntimeError):
    """Raised when the agent asks for more measurements than its episode budget allows."""




def units_overview(card: dict[str, Any]) -> list[str]:
    """Every unit in one short string, so the agent can see the whole submission's fit without reading it: ``u14 858ch -1.0s`` is 858 characters ending 1.0 s before its window, ``+0.4s`` running
    0.4 s over, ``0`` fitting.  The latest submit result is the one thing compaction keeps, so this is what stops a get_submission turn just to see how the rest stands."""
    lines = []
    for g in card.get("groups", []):
        window, measured = int(g.get("window_ms") or 0), int(g.get("measured_ms") or 0)
        gap = measured - window
        fit = "0" if abs(gap) < 250 else f"{'+' if gap > 0 else '-'}{abs(gap) / 1000:.1f}s"
        lines.append(f"{g['group_id']} {len(str(g.get('spoken_text') or ''))}ch {fit}")
    return lines

DEAD_AIR_UNIT_TARGET_MS = 250          # a unit that ends this much before its window (after the render's own padding) holds part of the clip's residual dead air
DEAD_AIR_UNIT_TARGETS = 4              # the most such units named in one submit result


def dead_air_units(card: dict[str, Any], already: set[str] | frozenset[str] = frozenset()) -> list[dict[str, Any]]:
    """The groups that make up the clip's residual dead air when it is above the per-unit bar, biggest first: each is a unit the score does not flag (it ends 0.25-1 s early), so the agent read it as
    settled and had to find it again over later submits (job 28dfda70: 26 of 42 turns moved the clip from 10.8% to 3.8%).  Empty while the residual is at or under the bar."""
    from .dub_agent import DEFAULT_MAX_RESIDUAL_DEAD_AIR_PCT, PER_UNIT_RESIDUAL_FACTOR

    residual = (card.get("headline") or {}).get("residual_dead_air_pct")
    if residual is None or float(residual) <= DEFAULT_MAX_RESIDUAL_DEAD_AIR_PCT * PER_UNIT_RESIDUAL_FACTOR:
        return []
    rows = [(int(g.get("shortfall_ms") or 0) - int(g.get("tail_pad_ms") or 0), g) for g in card.get("groups", [])]
    rows = [(early, g) for early, g in rows if early >= DEAD_AIR_UNIT_TARGET_MS and str(g.get("group_id")) not in already]
    rows.sort(key=lambda r: -r[0])
    return [{**g, "_early_ms": early} for early, g in rows[:DEAD_AIR_UNIT_TARGETS]]


def settled_units(card: dict[str, Any]) -> list[str]:
    """The units with no flag and no failed gate at this submit: the ones to leave alone unless a point names them (kept in the latest submit result, so compaction does not lose it)."""
    return [str(g["group_id"]) for g in card.get("groups", []) if not g.get("flags") and not any(v["failed"] for v in g["gates"].values())]


def speaker_rates(card: dict[str, Any]) -> dict[str, float]:
    """Characters per second of speech each speaker's voice measured in this submit (the median over the speaker's units): the rate a length edit should be reckoned at."""
    rates: dict[str, list[float]] = {}
    for g in card.get("groups", []):
        measured = int(g.get("measured_ms") or 0)
        text = str(g.get("spoken_text") or "")
        if measured > 0 and text:
            rates.setdefault(str(g.get("speaker_id") or ""), []).append(len(text) / (measured / 1000.0))
    return {speaker: round(sorted(values)[len(values) // 2], 1) for speaker, values in rates.items() if values}


class Workbench:
    _spoken_cache: dict[str, Any] = {}               # the spoken-Zulu transcripts, read once per process

    def __init__(
        self, store: ExperienceStore, tts_factory: Callable[[], Any], *,
        scope: dict[str, Any] | None = None, subdir: str | None = None, measure_root: Path | None = None,
        timing_ratchet: bool = True, voices: dict[str, dict[str, Any]] | None = None, judge: Any = None,
    ) -> None:
        """``scope`` ({segment_ids, next_start_ms}) narrows this workbench to one speaker turn of the
        clip; ``subdir`` puts its episode files under ``<episode>/turns/<subdir>``; ``measure_root``
        shares one synthesis cache across workbenches (same text -> same audio file)."""
        self.store = store
        self._tts_factory = tts_factory
        self._tts: Any = None
        self.scope = scope
        self.subdir = subdir
        self._measure_root = Path(measure_root) if measure_root else None
        self.last_items: list[dict[str, Any]] | None = None
        self.voices: dict[str, dict[str, Any]] = dict(voices or {})
        self.pronunciation_root: Path | None = None
        self.segments: list[dict[str, Any]] = []
        self.source_corrections: list[dict[str, Any]] = []
        self.decisions: dict[str, dict[str, Any]] = {}              # how the agent settled recurring terms (submit_dub decisions), kept across compaction and into a repair run
        self.seed_decisions: dict[str, dict[str, Any]] = {}
        self.seed_unit_texts: dict[str, str] | None = None       # repair runs: the English each unit of the earlier submission was written against
        self.glossary_changes: list[dict[str, str]] = []
        self._pronunciation_lab: Any = None
        self._lost_sound_warned: set[tuple[str, str]] = set()
        self._readings_changed = 0                                # how many times a reading was changed in this run
        self.foreign_words_listed = False                       # whether the agent has looked at the English words its Zulu keeps
        self.pronunciation_choices: list[dict[str, Any]] = []   # spellings the agent chose with the lab, for the report
        self.glossary_corrections: list[str] = []                # glossary terms put right when the clip was opened (see english_prefix)
        from .pronunciation_ledger import Ledger

        self.ledger = Ledger()                                   # what the agent was shown about each word and what it did (see pronunciation_ledger)
        # Timing ratchet: once a source segment has fitted its time frame in an accepted submission it must
        # keep fitting. A submission that breaks one is rejected, so fixing one unit can never silently
        # break another, and the clip's flow only ever improves.
        self.timing_ratchet = timing_ratchet
        self.judge = judge        # a dub_judge.UnitJudge, or None for no meaning check
        self.grammar_reviewer: Any = None        # a dub_judge.UnitJudge used only by grammar_review, so the grammar can be read without the meaning judge running on every submission
        self.grammar_reviews = 0                 # how many times the agent has asked for it (GRAMMAR_REVIEW_CEILING)
        self._grammar_read: dict[str, str] = {}   # {unit id: the key of the wording the reviewer last read}: a second call reads only wording that changed since
        self.locked_segments: set[str] = set()
        self.episode: dict[str, Any] | None = None
        self.last_submit: dict[str, Any] | None = None   # the latest accepted submit_dub result, for the harness
        self.claims_shown: set[tuple[str, str]] = set()  # (unit id, spoken text) the agent has already been asked to check

    # -- plumbing -----------------------------------------------------------------
    @property
    def tts(self) -> Any:
        if self._tts is None:
            self._tts = self._tts_factory()
            if hasattr(self._tts, "placed_measure") and os.environ.get("MATHULA_PLACED_MEASURE", "1") != "0":          # what the agent measures is laid out as the render lays it (omnivoice_tts._place_blocks): its lengths are the ones the units will have
                self._tts.placed_measure = True
            check_voice(self._tts)
        return self._tts

    def _episode(self) -> dict[str, Any]:
        if not self.episode:
            raise RuntimeError("No clip is open. Call open_clip first.")
        return self.episode

    def _measure_dir(self) -> Path:
        """Where measured speech is kept.  Outputs are named by the unit's text, but what the voice says for a text depends on the readings in
        force, so every change of reading starts a new folder: the same text measured again then makes new speech instead of colliding with
        the old (the run that changed a reading re-measured a unit, and every measure and submit after it failed with a TTS idempotency error)."""
        base = self._measure_root or Path(self._episode()["dir"]) / "measure"
        return base / f"readings-{self._readings_changed}" if self._readings_changed else base

    def _spend(self, count: int) -> int:
        episode = self._episode()
        budget = int(episode["tts_budget"])
        if episode["tts_used"] + count > budget:
            raise BudgetExhausted(
                f"TTS measurement budget exhausted ({episode['tts_used']}/{budget}). "
                "Submit with what you have."
            )
        episode["tts_used"] += count
        atomic_write_json(Path(episode["dir"]) / "episode.json", dict(episode))
        return budget - episode["tts_used"]

    SENTENCE_TIMING_NOTE = ("per sentence of this unit: its characters, the seconds the voice took (dub_s), where it starts in the unit (at_s), and the source speaker's matching sentence "
                            "(source_s, source_at_s: matched by share of the speech, so only a guide). Where a unit is over or short, the sentences with the most seconds for their characters "
                            "or that run past where the source speaker's sentence was are where the time is.")

    @staticmethod
    def _measured_sentences(audio_path: Any) -> dict[str, Any] | None:
        """The sentences of a measured unit with their seconds, from the manifest the voice wrote beside the audio (OmniVoice: where each sentence falls, from the service's word times)."""
        try:
            manifest = Path(str(audio_path)).with_suffix(".omnivoice.json")
            natural = json.loads(manifest.read_text(encoding="utf-8")).get("natural") or {}
            sentences = natural.get("sentences")
        except Exception:  # noqa: BLE001 - another voice, a cached file without it: no sentence timing, never a failed measurement
            return None
        if not sentences:
            return None
        rows = [{"n": x["n"], "chars": x["chars"], "dub_s": x["dub_s"], "at_s": x["start_s"], "source_s": x.get("source_s"), "source_at_s": x.get("source_start_s"), "starts": x["text"][:28]} for x in sentences]
        return {"sentences": rows, "note": Workbench.SENTENCE_TIMING_NOTE}

    def _placed_view(self, audio_path: Any, item_id: Any, speaker_id: Any, start_ms: Any, end_ms: Any) -> dict[str, Any] | None:
        """A measured unit as the render lays it out (placed_view): the unit's sentences moved to where the English phrases they answer begin (block_sync.retime, the render's own step, which the measured length
        does not include), with the silence after each sentence and how much of it is over English speech.  Free, from the audio the unit was measured on and the word times written beside it; None when the voice
        does not anchor blocks, the unit has one sentence and nothing to say, or anything cannot be read (off with MATHULA_PLACED_VIEW=0).  Shown, never decided on."""
        backend = getattr(self, "tts", None)
        if os.environ.get("MATHULA_PLACED_VIEW", "1") == "0" or not audio_path or backend is None or not getattr(backend, "anchor_blocks", None) or not hasattr(backend, "block_targets"):
            return None
        try:
            import soundfile as sf

            from . import block_sync, placed_view
            from . import speech_density as sd
            from .comma_check import _window
            from .dub_fit import _group

            manifest = json.loads(Path(str(audio_path)).with_suffix(".omnivoice.json").read_text(encoding="utf-8"))
            words = (manifest.get("natural") or {}).get("words") or []
            spans = [str(s) for s in manifest.get("spans") or []]
            if not words or not spans:
                return None
            start, end = int(start_ms), int(end_ms)
            audio, rate = sf.read(str(audio_path), dtype="float32")
            if getattr(audio, "ndim", 1) > 1:
                audio = audio[:, 0]
            moved, changes, targets = words, [0.0] * max(len(spans) - 1, 0), []
            if len(spans) > 1:
                group = _group(item_id=str(item_id or "measure"), speaker_id=str(speaker_id or "SPEAKER_00"), start_ms=start, end_ms=end, source_text="")
                targets, room = backend.block_targets(group, spans, self.pronunciation_root)
                if any(t is not None for t in targets):
                    audio, moved, changes = block_sync.retime(audio, rate, words, targets, room, floor_s=backend.anchor_blocks / 1000.0)
            english = _window(backend.bank_for(self.pronunciation_root).refined_words(), start, end)
            found = placed_view.view(moved, spans, changes, targets, english, end / 1000.0, sd.text_weight(" ".join(spans)))
            if found is not None:
                found["placed_length_ms"] = int(round(len(audio) / rate * 1000))
            return found
        except Exception:  # noqa: BLE001 - a display: never a failed measurement
            return None

    @staticmethod
    def _density_check(audio_path: Any, measured_ms: Any, english: Any = None) -> dict[str, Any] | None:
        """How packed a measured unit's speech is against real spoken Zulu (speech_density): shown, never decided on; off with MATHULA_SPEECH_DENSITY=0, and any failure shows nothing.  ``english``: the seconds of
        the unit in which the source speaker is talking, which lets it also list the sparse stretches (the filler map)."""
        if os.environ.get("MATHULA_SPEECH_DENSITY", "1") == "0" or not audio_path or not measured_ms:
            return None
        try:
            from . import speech_density

            manifest = Path(str(audio_path)).with_suffix(".omnivoice.json")
            words = (json.loads(manifest.read_text(encoding="utf-8")).get("natural") or {}).get("words")
            found = speech_density.stretches(words or [], int(measured_ms) / 1000.0, english=english)
            if found:
                found["note"] = speech_density.note()
                if found.get("sparse"):
                    found["fill_note"] = speech_density.FILL_NOTE
            return found
        except Exception:  # noqa: BLE001 - a display: never a failed measurement
            return None

    @staticmethod
    def _acronym_check(audio_path: Any) -> dict[str, Any] | None:
        """What the voice did with each spelled acronym of a measured unit (acronym_listen): its seconds against what it typically takes, and, where the letters are readable, what a phone recogniser heard.  Shown, never decided on;
        off with MATHULA_ACRONYM_CHECK=0, and a failure of any kind shows nothing."""
        if os.environ.get("MATHULA_ACRONYM_CHECK", "1") == "0" or not audio_path:
            return None
        manifest = Path(str(audio_path)).with_suffix(".omnivoice.json")
        try:
            if json.loads(manifest.read_text(encoding="utf-8")).get("estimated"):
                return None          # nothing was voiced: there is nothing to listen to
        except (OSError, ValueError):
            pass
        try:
            from . import acronym_listen

            return acronym_listen.check_unit(audio_path)
        except Exception:  # noqa: BLE001 - a display: never a failed measurement
            return None

    FIT_NOISE_PCT = 1.0          # a unit this close to its window cannot be told from a fit by ear: the same unit's length moves by about 2% between wordings of nearly the same size
    FIT_NOTE = ("to_window_ms is the window minus the measured length (negative: it runs past the window); weight_to_change is that gap in text weight at this unit's own measured pace (ms_per_weight): negative, take about "
                "that much out, anywhere in the unit's speech; positive, there is room for that much beyond the breath (breath_ms: the time a unit may end before its window; the render puts it between the sentences). "
                "at_budget means the unit ends inside its breath: add nothing, unless close_about_weight says to close a silence with words.  When within_noise is true the unit fits as far as anyone can hear, and a further edit is as likely to move it away from the window as nearer.")

    @staticmethod
    def _fit_hint(window_ms: Any, measured_ms: Any, weight: Any) -> dict[str, Any] | None:
        """The gap between a unit's measured length and its window, in text weight at the unit's own measured pace and with its breath kept (speech_density.fit_advice).  Arithmetic from the measurement; the agent chooses where the words change."""
        from . import speech_density as sd

        advice = sd.fit_advice(window_ms, measured_ms, weight)
        if advice is None:
            return None
        window, gap = float(window_ms), advice["to_window_ms"]
        return {**advice, "within_noise": -Workbench.FIT_NOISE_PCT / 100.0 * window <= gap <= advice["breath_ms"] + Workbench.FIT_NOISE_PCT / 100.0 * window}

    def _voice_rate(self, speaker_id: str, start_ms: int, end_ms: int) -> float | None:
        """The text weight a second the voice says this speaker's Zulu at here: its reference clip and speed computed (speech_density.voice_pace), and the speaker's percentage; None without a voice."""
        from . import speech_density as sd
        from .dub_fit import _group

        if getattr(self.tts, "natural_pace", False):          # the voice speaks at natural Zulu pace whatever its clip's: the newsreaders' pace stands
            return None
        try:
            group = _group(item_id="estimate", speaker_id=str(speaker_id), start_ms=int(start_ms), end_ms=int(end_ms), source_text="")
            reference = self.tts.reference_for(group, self.pronunciation_root)
            unit_speed = getattr(self.tts, "unit_speed", None)
            rate = sd.voice_pace(reference.text, reference.seconds, float(unit_speed(group, self.pronunciation_root)) if unit_speed else 1.0)
            stretch = getattr(self.tts, "_unit_stretch", None)
            factor = float(stretch(group)) if stretch else 1.0
            pinned = getattr(self.tts, "_pace_goal", None)
            goal = pinned(reference, factor) if pinned else None          # one pace per speaker (one_pace): the draws are held to it, so the budget is at it
            if goal:
                return round(float(goal), 1)
            return round(rate / factor, 1) if rate else None
        except Exception:  # noqa: BLE001 - no voice, no reference: the newsreaders' pace stands
            return None

    def _english_held_s(self, start_ms: int, end_ms: int) -> float:
        """The seconds inside a window where the English speaker's mouth is shut (mouth_map: silences of the audio of 0.5 s or more, not those at the window's edges).  The dub is not to talk over them, so they are
        not time it can fill: a unit written to the whole window pads (job e323ddc4: "ngaphezu kwalokho" over a 1.4 s stall of the speaker's).  0.0 when the audio cannot be read."""
        try:
            from . import mouth_map

            backend = getattr(self, "tts", None)
            if backend is None or not hasattr(backend, "bank_for") or self.pronunciation_root is None:
                return 0.0
            quiet = mouth_map.silences_of(backend.bank_for(self.pronunciation_root).audio_path)
            return mouth_map.held_inside(quiet, int(start_ms) / 1000.0, int(end_ms) / 1000.0)
        except Exception:  # noqa: BLE001 - a display: without the audio the whole window stands
            return 0.0

    def _segment_budget(self, segment: dict[str, Any]) -> dict[str, Any]:
        """The weight budget of a segment's window (speech_density.budget) at the voice's pace, for open_clip: the window less the seconds the English speaker is silent in it (``english_silent_s``)."""
        from . import speech_density as sd

        try:
            window = (int(segment["end_ms"]) - int(segment["start_ms"])) / 1000.0
        except (KeyError, TypeError, ValueError):
            return {}
        if window <= 0:
            return {}
        held = self._english_held_s(segment["start_ms"], segment["end_ms"])
        b = sd.budget(max(window - held, 0.0), self._voice_rate(str(segment.get("speaker_id") or "SPEAKER_00"), segment["start_ms"], segment["end_ms"]))
        return {"weight_budget_about": b["about"], "window_weight_max": b["dense_from"], **({"english_silent_s": round(held, 1)} if held else {})}

    PACE_NOTE = ("source_pace is how fast the English speaker talks here (from their own word times); pace_vs_source puts this measurement beside it. A Zulu word carries more than an English word, so Zulu words a "
                 "second run lower at the same pace: the figure to read is words_per_s_ratio. On db2b0f9c unit 3 the ear judged a dub at about 0.8 of the English words a second nearest the English pace; one unit, one "
                 "listener, a starting point. The pauses count: a voice that talks at the speaker's rate but stops often sounds slow. This is information about the pace, not a reason to change one unit: a unit "
                 "stretched or compressed to fit its window speaks differently from the sentences around it, so the window is fitted by the words (fit_plan: how much text weight to add or take out, and the ladder).")

    PACE_TARGET_RATIO = 0.8          # Zulu words a second over the English speaker's, where the ear put the dub nearest the speaker's pace (db2b0f9c unit 3: one unit, one listener)

    def _source_pace(self, start_ms: int, end_ms: int) -> dict[str, Any]:
        """The English speaker's pace in a window (speech_density.english_pace); empty when the job has no word times."""
        from . import speech_density as sd

        try:
            return sd.english_pace(self._source_word_timings(self._episode()["clip_id"]), int(start_ms) / 1000.0, int(end_ms) / 1000.0)
        except Exception:  # noqa: BLE001 - a display: never a failed measurement
            return {}

    def _add_pace_vs_source(self, text: str, start_ms: int, end_ms: int, result: dict[str, Any]) -> None:
        """pace_vs_source on a measurement: the English speaker's pace in the unit's window beside the Zulu's (speech_density.dub_pace over the measured length), and the ratios."""
        from . import speech_density as sd

        source = self._source_pace(start_ms, end_ms)
        dub = sd.dub_pace(text, float(result.get("measured_ms") or 0) / 1000.0)
        if not source or not dub:
            return
        out: dict[str, Any] = {"source": source, "dub": dub, "words_per_s_ratio": round(dub["words_per_s"] / source["words_per_s"], 2) if source["words_per_s"] else None,
                               "weight_per_s_ratio": round(dub["weight_per_s"] / source["weight_per_s"], 2) if source["weight_per_s"] else None}
        if not self.__dict__.get("_pace_note_given"):
            self.__dict__["_pace_note_given"] = True                    # said once: every measurement result is re-read on every later turn
            out["note"] = self.PACE_NOTE
        result["pace_vs_source"] = out

    def _add_fit_plan(self, text: str, start_ms: int, end_ms: int, result: dict[str, Any]) -> None:
        """fit_plan on a measurement (fit_plan.plan): whether the speech ends inside its window and, if not, how much text weight to add or take out.  Never a reason a measurement fails."""
        try:
            from . import fit_plan as fp
            from . import speech_density as sd
            from .delivery import strip_pauses
            spoken_s, window_s = float(result.get("measured_ms") or 0) / 1000.0, (int(end_ms) - int(start_ms)) / 1000.0 - self._english_held_s(start_ms, end_ms)
            clean = strip_pauses(text)
            source = self._source_pace(start_ms, end_ms)
            planned = fp.plan(spoken_s=spoken_s, window_s=window_s, breath_s=sd.breath_margin_s(window_s), words=len(clean.split()), weight=sd.text_weight(clean),
                              source_words_per_s=(source or {}).get("words_per_s"))
            if planned:
                result["fit_plan"] = planned
        except Exception:  # noqa: BLE001 - a hint
            pass

    def _segment_pace(self, segment: dict[str, Any]) -> dict[str, Any]:
        """For open_clip: the text weight a second this unit's voice speaks at on its reference clip, and the weight that fills the window at that pace.  Empty when the voice is not OmniVoice."""
        from . import speech_density as sd

        try:
            start, end = int(segment["start_ms"]), int(segment["end_ms"])
            if end <= start:
                return {}
            rate = self._voice_rate(str(segment.get("speaker_id") or "SPEAKER_00"), start, end)
            if not rate:
                return {}
            b = sd.budget(max((end - start) / 1000.0 - self._english_held_s(start, end), 0.0), rate)
        except Exception:  # noqa: BLE001 - a display: never a failed open
            return {}
        return {"voice_weight_per_s": rate, "weight_to_fill_at_voice_pace": b["about"]}

    def reference_clips(self, speaker_id: str | None = None) -> dict[str, Any]:
        """For open_clip and choose_reference: each speaker's clips the voice can be cloned from (the job's own, and those fetched from other recordings of the speaker), with the pace each gives the Zulu
        (voice_weight_per_s), how fluent it is (the voice copies a clip's pauses with its pace), and which one the voice uses now.  Empty when the voice is not OmniVoice."""
        from . import speech_density as sd
        from . import voice_pace

        backend = getattr(self, "tts", None)
        if backend is None or not hasattr(backend, "bank_for") or not hasattr(backend, "unit_reference_start"):
            return {}
        try:
            bank = backend.bank_for(self.pronunciation_root)
        except Exception:  # noqa: BLE001 - a display: no bank, no list
            return {}
        out: dict[str, Any] = {}
        for speaker in dict.fromkeys(str(s.get("speaker_id") or "SPEAKER_00") for s in self.segments):
            if speaker_id and speaker != str(speaker_id):
                continue
            mine = sorted((c for c in [*bank._candidates, *bank.external] if str(c["speaker"]) == speaker), key=lambda c: bank._rank_key(speaker, c))
            default = mine[0] if mine else None
            rows = []
            for clip in mine[:self.REFERENCE_CLIPS_SHOWN]:
                seconds = float(clip["end"]) - float(clip["start"])
                try:
                    fluency = round(float(bank._fluency(clip)), 2)
                except Exception:  # noqa: BLE001 - unmeasured
                    fluency = None
                rows.append({"clip_start": round(float(clip["start"]), 2), "seconds": round(seconds, 1), "voice_weight_per_s": sd.voice_pace(str(clip["text"]), seconds, voice_pace.speed_for(bank.clip_pace(clip)) if hasattr(bank, "clip_pace") else 1.0), "fluency": fluency,
                             "says": str(clip["text"])[:70], **({"default": True} if clip is default else {}), **({"from_another_recording": True} if clip.get("external") else {})})
            if rows:
                out[speaker] = rows
        return out

    REFERENCE_CLIPS_SHOWN = 10

    def choose_reference(self, speaker_id: str, start_ms: int, end_ms: int, clip_start: float | None = None) -> dict[str, Any]:
        """Set (clip_start from reference_clips) or clear (omit it) the clip the voice is cloned from for this speaker over [start_ms, end_ms]: every measurement, estimate and the render of a unit
        whose middle falls in it follow.  Reports the pace of the voice there before and after."""
        backend = getattr(self, "tts", None)
        if backend is None or not hasattr(backend, "set_unit_reference"):
            return {"error": "this voice has no reference clips to choose from"}
        start_ms, end_ms = int(start_ms), int(end_ms)
        if end_ms <= start_ms:
            return {"error": "end_ms must be after start_ms"}
        speaker_id = str(speaker_id)
        probe = {"speaker_id": speaker_id, "start_ms": start_ms, "end_ms": end_ms}
        before = self._segment_pace(probe)
        if clip_start is not None:
            known = {row["clip_start"] for row in self.reference_clips(speaker_id).get(speaker_id, [])}
            if not any(abs(float(clip_start) - k) < 0.06 for k in known):
                return {"error": f"{clip_start} is not the start of a clip of {speaker_id}: choose one of reference_clips", "clips": self.reference_clips(speaker_id).get(speaker_id, [])}
        backend.set_unit_reference(self.pronunciation_root, speaker_id, start_ms, end_ms, None if clip_start is None else float(clip_start))
        after = self._segment_pace(probe)
        return {"speaker_id": speaker_id, "from_ms": start_ms, "to_ms": end_ms, "clip_start": clip_start if clip_start is None else round(float(clip_start), 2),
                "voice_weight_per_s_before": before.get("voice_weight_per_s"), "voice_weight_per_s_now": after.get("voice_weight_per_s"),
                "weight_to_fill_at_voice_pace_now": after.get("weight_to_fill_at_voice_pace"),
                "note": "every unit of this speaker whose middle falls in this window is now measured and spoken from this clip; measure again before you rely on an earlier length"}

    def _add_fit_hint(self, result: dict[str, Any]) -> None:
        """to_fit on a measurement that carries its weight (length_gap puts them there, so this is called again after it)."""
        if result.get("to_fit"):
            return
        hint = self._fit_hint(result.get("window_ms"), result.get("measured_ms"), result.get("weight"))
        if hint:
            if not self.__dict__.get("_fit_note_given"):
                self.__dict__["_fit_note_given"] = True                    # said once: every measurement result is re-read on every later turn
                hint["note"] = self.FIT_NOTE
            result["to_fit"] = hint

    @staticmethod
    def _verdict(result: dict[str, Any]) -> str | None:
        """What a measurement means, in one sentence, from the numbers it carries.  The agent spent turns 9-13 of prod-114 working out why a unit that ended 340 ms past its window reported
        fits_naturally true and overrun_pct 0 (the free silence before the next speech is what is allowed); the answer was in the fields, which were not shown together."""
        measured, window = result.get("measured_ms"), result.get("window_ms")
        if not measured or not window:
            return None
        over = int(measured) - int(window)
        gap, tolerance = result.get("free_gap_after_ms"), result.get("late_tolerance_ms")
        if result.get("direction") == "expand":
            left = result.get("residual_shortfall_pct", result.get("shortfall_pct"))
            return f"ends {-over} ms before its window ends" + (f"; {left}% of the window is left as dead air after the renderer's own padding" if left else "")
        if over <= 0:
            return f"fits: ends {-over} ms inside its window"
        allowed = int(tolerance if tolerance is not None else (gap or 0))
        if float(result.get("required_speed_percent") or result.get("overrun_pct") or 0.0) == 0.0:
            return (f"runs {over} ms past its window end into the {gap if gap is not None else allowed} ms of free silence before the next speech: allowed, it collides with nothing")
        return f"runs {over} ms past its window end; only {allowed} ms of that is allowed (the free silence before the next speech), so it overruns by {over - allowed} ms and would collide"

    def _english_speaking(self, start_ms: Any, end_ms: Any) -> list[tuple[float, float]] | None:
        """The seconds, on a window's own timeline, in which the source speaker is talking (his word times, a pause of 0.4 s or more between two words breaking it): where thin Zulu leaves the viewer watching
        lips move over silence.  None when the clip has no word times or the window is unknown."""
        try:
            start, end = int(start_ms), int(end_ms)
            if end <= start:
                return None
            words = [w for w in self._source_word_timings(self._episode()["clip_id"]) if start / 1000.0 - 0.5 <= float(w["start"]) <= end / 1000.0]
        except Exception:  # noqa: BLE001 - a display: never a failed measurement
            return None
        runs: list[list[float]] = []
        for w in words:
            a, b = float(w["start"]) - start / 1000.0, float(w["end"]) - start / 1000.0
            if runs and a - runs[-1][1] < 0.4:
                runs[-1][1] = max(runs[-1][1], b)
            else:
                runs.append([a, b])
        return [(a, b) for a, b in runs] or None

    def _present(self, result: dict[str, Any], start_ms: Any = None) -> dict[str, Any]:
        """Show timing the way this episode's speed policy sees it.

        Under "natural" there is no speed-up to lean on, so the agent is shown an overrun,
        not a "required speed", and none of the speed-rescue bookkeeping."""
        audio_path = result.pop("audio_path", None)
        timing = self._measured_sentences(audio_path)
        acronyms = self._acronym_check(audio_path)
        if acronyms:
            if self.__dict__.get("_acronym_note_given"):
                acronyms.pop("note", None)
            else:
                self.__dict__["_acronym_note_given"] = True
            result["acronym_check"] = acronyms
        if audio_path and os.environ.get("MATHULA_SPEECH_BREAKS", "1") != "0":
            try:
                from . import draw_defects

                found = self._speech_breaks_of(audio_path)
                if found:
                    result["speech_breaks"] = {"breaks": draw_defects.lines(found[:6])}
                    if not self.__dict__.get("_speech_breaks_measure_note_given"):
                        self.__dict__["_speech_breaks_measure_note_given"] = True
                        result["speech_breaks"]["note"] = self.SPEECH_BREAKS_NOTE
            except Exception:  # noqa: BLE001 - a display: never a failed measurement
                pass
        window_ms = result.get("window_ms")
        english = self._english_speaking(start_ms, int(start_ms) + int(window_ms)) if start_ms is not None and window_ms else None
        density = self._density_check(audio_path, result.get("measured_ms"), english)
        if density:
            if self.__dict__.get("_density_note_given"):
                density.pop("note", None)
            else:
                self.__dict__["_density_note_given"] = True
            if self.__dict__.get("_fill_note_given"):
                density.pop("fill_note", None)
            elif density.get("fill_note"):
                self.__dict__["_fill_note_given"] = True
            result["speech_density"] = density
        if timing:
            if self.__dict__.get("_sentence_note_given"):
                timing.pop("note", None)                                  # said once: the agent has it, and every measurement result is re-read on every later turn
            else:
                self.__dict__["_sentence_note_given"] = True
            result["sentence_timing"] = timing
        verdict = self._verdict(result)
        if verdict:
            result["verdict"] = verdict
        self._add_fit_hint(result)
        if self._episode().get("speed_policy") == "natural":
            result["overrun_pct"] = result.pop("required_speed_percent", 0.0)
            # The pipeline's fit flag forgives a speed-up of up to ~10%. Here nothing is forgiven:
            # it fits only if it needs no speed-up and is not undersized.
            result["fits_naturally"] = result["overrun_pct"] == 0 and result.get("direction") != "expand"
            result.pop("speed_fit_mode", None)
            result.pop("rank", None)
            # Fields the agent never needs: the voice is fixed, the ms duplicates the pct, the tolerance
            # is already folded into overrun_pct.
            for key in ("voice", "late_tolerance_ms", "shortfall_ms", "residual_shortfall_ms"):
                result.pop(key, None)
        return result

    # -- tools --------------------------------------------------------------------
    def list_clips(self) -> dict[str, Any]:
        corpus = self.store.load_corpus()["clips"]
        return {"clips": [
            {"clip_id": cid, **{k: v[k] for k in ("duration_s", "segment_count", "notes")}}
            for cid, v in corpus.items()
        ]}

    def open_clip(
        self, clip_id: str, run_id: str, repeat: int = 1, tts_budget: int | None = None,
        speed_policy: str = "natural",
    ) -> dict[str, Any]:
        if clip_id not in self.store.load_corpus()["clips"]:
            raise ValueError(f"unknown clip {clip_id!r}; call list_clips")
        native = self.store.clip_dir(clip_id) / "native_dub"
        directory = self.store.repeat_dir(run_id, clip_id, repeat)
        if self.subdir:
            directory = directory / "turns" / self.subdir
        directory.mkdir(parents=True, exist_ok=True)
        previous = read_json(directory / "episode.json") if (directory / "episode.json").is_file() else {}
        budget = int(tts_budget or os.getenv("MATHULA_DUB_TTS_BUDGET", DEFAULT_TTS_BUDGET))
        self.episode = {
            "clip_id": clip_id, "run_id": run_id, "repeat": int(repeat), "dir": str(directory),
            "native": str(native), "tts_budget": budget, "tts_used": int(previous.get("tts_used", 0)),
            "submissions": int(previous.get("submissions", 0)), "speed_policy": speed_policy,
        }
        if not self.store.read_run(run_id):
            self.store.write_run(run_id, parameters={"approach": "agent", "tts_budget": budget, "speed_policy": speed_policy})
        saved = directory / "decisions.json"
        if not self.decisions:          # a resumed run keeps its own; a repair run starts with the earlier run's
            try:
                loaded = read_json(saved).get("decisions") if saved.is_file() else None
            except (OSError, ValueError):
                loaded = None
            for entry in (loaded or list(self.seed_decisions.values())):
                if isinstance(entry, dict) and entry.get("english") and entry.get("zulu"):
                    self.decisions[str(entry["english"]).casefold()] = dict(entry)
        pass1 = read_json(native / "pass1_restored_transcript.json")
        self.segments = list(pass1["segments"])
        if not self.voices:
            self.voices = load_clip_voices(self.store, clip_id)
        # The renderer applies the job's pronunciation dictionary; measure with the same one so what is measured
        # is what is rendered.
        try:        # the clip's lexicon carries what the memory holds now, not what an earlier run left in it (a reading switched off must stop counting as known)
            from .pronunciation_memory import apply_to_lexicon, memory_path as _memory_path

            first_voice = next((v.get("selected_voice") for v in self.voices.values() if v.get("selected_voice")), None)
            clip_lexicon = Path(self.store.clip_dir(clip_id)) / "native_dub" / "pronunciation_names.json"
            if clip_lexicon.is_file():
                apply_to_lexicon(clip_lexicon, _memory_path(Path(self.store.root).parent), first_voice, skip=self._ordinary_zulu, per_voice=True)
        except Exception:
            pass
        self.pronunciation_root = register_clip_pronunciation(self.store, clip_id)
        glossary_doc = read_json(native / "zulu_terminology_glossary.json")
        from .english_prefix import fix_glossary

        if isinstance(glossary_doc.get("zulu_terminology_glossary"), dict):          # a form like maFighter never reaches the agent, whatever the file says
            glossary_doc["zulu_terminology_glossary"], self.glossary_corrections = fix_glossary(glossary_doc["zulu_terminology_glossary"])
        ledger_doc = read_json(native / "context_ledger.json")
        office_holders: list[dict[str, Any]] = []
        if os.getenv("MATHULA_ROLE_HOLDERS", "0") == "1" and (os.getenv("MATHULA_AI_PROVIDER") or "azure").strip().lower() == "gemini":          # off in tests; the service turns it on
            try:        # the offices the speaker names without a name (a recogniser that cannot catch a name leaves "the MMC quarters"): a Gemini search once per clip, kept beside the clip and in the ledger (role_holders)
                from . import role_holders
                from .gemini_web_research import create_web_research_provider

                found = role_holders.load_or_search(native, pass1["segments"], create_web_research_provider)
                if found.get("holders"):
                    office_holders = role_holders.view(found)
                    ledger_doc = role_holders.add_to_ledger(ledger_doc, found)
                    (native / "context_ledger.json").write_text(json.dumps(ledger_doc, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception:  # noqa: BLE001 - the clip opens as it was
                office_holders = []
        mine = set(self.scope["segment_ids"]) if self.scope else None
        corrections_path = native / "source_corrections.json"
        self.source_corrections = (read_json(corrections_path).get("corrections") or []) if corrections_path.is_file() else []
        previous_path = native / "previous_glossary.json"
        self.glossary_changes = (glossary_changes(read_json(previous_path), glossary_doc)
                                 if previous_path.is_file() else [])
        clip_ms = max([int(s["end_ms"]) for s in pass1["segments"]] or [1])
        from . import english_view          # the English is shown without the commas of the English speaker's own phrasing (see english_view)
        from . import english_remaster          # when the stage has run (MATHULA_REMASTER_ENGLISH=1) the English is the speaker's finished thought, checked against his words (see english_remaster)

        remastered = english_remaster.load(native) if english_remaster.enabled() else {}

        opened = {
            "clip_id": clip_id,
            "segments": [
                {"segment_id": s["segment_id"], "speaker_id": s.get("speaker_id"), "start_ms": s["start_ms"],
                 "end_ms": s["end_ms"], "share_of_clip_pct": round((int(s["end_ms"]) - int(s["start_ms"])) / clip_ms * 100.0, 2), "english": english_view.plain(english_remaster.view(str(s.get("restored_text") or s.get("source_text") or ""), remastered.get(str(s["segment_id"])))),
                 **self._segment_budget(s), **self._segment_pace(s), **({"source_pace": self._source_pace(s["start_ms"], s["end_ms"])} if self._source_pace(s["start_ms"], s["end_ms"]) else {}),
                 **({"murmur_in_the_english": murmurs(s.get("restored_text") or s.get("source_text"))} if murmurs(s.get("restored_text") or s.get("source_text")) else {}),
                 **({"yours": s["segment_id"] in mine} if mine is not None else {})}
                for s in pass1["segments"]
            ],
            "context_ledger": ledger_doc.get("context_ledger", ledger_doc),
            "glossary": glossary_doc.get("zulu_terminology_glossary", glossary_doc),
            "tts_budget_remaining": budget - self.episode["tts_used"],
            # Measurements use each speaker's assigned voice, the one the renderer will use.
            "voices": {sid: v.get("selected_voice") for sid, v in self.voices.items()},
        }
        try:
            from . import source_audio_spans

            kept = source_audio_spans.load(Path(native).parent)
        except Exception:                                             # noqa: BLE001 - an advisory view must never fail an open
            kept = []
        if kept:
            opened["source_audio_stretches"] = kept
            opened["source_audio_note"] = ("These stretches of the video are in a language the recogniser cannot write (the speaker mixes it in) and are NOT dubbed: the speaker's own audio plays there, untouched, and no unit covers them. "
                                           "They are not in the segments. End the unit before a stretch on a complete clause (never a dangling 'ukuthi' or 'ngoba' that the listener then hears answered in another language), "
                                           "begin the unit after it as a fresh sentence, and do not try to close the stretch with words: the silence of the dub there is the speaker's own voice in the finished video.")
        if office_holders:
            opened["office_holders"] = office_holders
            opened["office_holders_note"] = ("People the speaker names only by their office (the recogniser wrote a title, or a garbled name), found by a Google Search for the day of the clip: the office, what the recogniser wrote, the "
                                             "name and the page. Say them the way the speaker does, title then surname (u-MMC Coutriers, u-Chief Jaca), spelled as the page spells them; if the speaker's own audio shows another spelling "
                                             "keep the audio's. They are also in the context ledger, so check_text knows them. A name the search could not settle is not here: say the title as before.")
        opened["share_note"] = ("share_of_clip_pct is a segment's window as a share of the whole clip. The bar counts dead air over the whole clip, so a short segment can cost the bar little "
                                "however far it is off: weigh your effort by it.")
        if any(s.get("murmur_in_the_english") for s in opened["segments"]):
            opened["murmur_note"] = MURMUR_NOTE
        opened["length_guide"] = (
            "weight_budget_about is the text weight (a letter 1, a space 0.2, a punctuation mark 0.5, a digit 3.5) that fills a segment's window at the pace of its own voice (its reference clip), less the breath a unit "
            "keeps (a tenth of the window, 0.3 to 1.5 s: the render puts that time between its sentences). window_weight_max fills the whole window: past it the unit runs long. The voice never speaks faster than its "
            "clip, so more text makes it longer, never faster. Write for the budget; when the facts do not fit it, leave out the least important (never change one: see News editing) and take the rest of the time as "
            "breath. Every measurement and every submit gives the unit's exact weight (you do not count it reliably), its weight a second, and cut_about_weight or add_about_weight only when the unit is past its window "
            "or has room beyond its breath. Padding with additions fails the restatement and fabrication gates.")
        if os.environ.get("MATHULA_AGENT_HINTS", "0").strip().lower() in {"1", "on", "true", "yes"}:
            hints = self._pairs_db().hints([(str(s["segment_id"]), str(s["english"] or "")) for s in opened["segments"] if s.get("yours", True)])
            if hints:
                opened["human_translation_hints"] = hints
                opened["human_translation_note"] = (
                    "How professional translators wrote phrases that occur in this clip (Umsuka news pairs, Autshumato government text): evidence to weigh, not answers. The pairs are "
                    "sometimes shifted by a line, the government text is older and formal, and a phrase can have several good renderings. Ask human_translations(phrase) for more pairs.")
        if mine is not None:
            opened["your_scope"] = (
                "You dub ONLY the segments marked yours:true (one speaker turn). The rest of the clip is "
                "context so your retelling fits the whole story. submit_dub covers just your segments; "
                f"the next speech after your turn starts at {self.scope.get('next_start_ms')} ms."
            )
        clips = self.reference_clips()
        if any(len(rows) > 1 for rows in clips.values()):
            opened["reference_clips"] = clips
            opened["reference_clips_note"] = (
                "Each speaker's voice is cloned from one clip, and copies its pace and pauses. reference_clips lists the clips you can choose from (voice_weight_per_s is the pace each gives the Zulu; fluency is how steady "
                "it is, lower means hesitation the voice copies; default is the clip used unless you choose). When one speaker's voice runs much faster than the other's in the same exchange (the host against the guest), "
                "choose_reference gives that speaker's turn a clip of a pace nearer the other's.")
        self._add_phrasing(opened, clip_id)
        self._add_dialogue(opened, clip_id, ledger_doc.get("context_ledger", ledger_doc))
        self._add_listener_answers(opened, clip_id)
        self._add_video(opened, clip_id)
        if self.source_corrections:
            opened["source_corrections"] = {
                "note": ("The English below was corrected against the speaker's audio: the transcript had misheard these "
                         "words. The segments' english already carries the correction; translate that meaning, never the "
                         "misheard word."),
                "corrections": [{"segment_id": c["segment_id"], "transcript_had": c["token"],
                                 "speaker_said": c["replacement"] or "(nothing: he broke the sentence off and started again; it is not part of the speech)",
                                 "why": c.get("reason", "")} for c in self.source_corrections],
            }
        self._add_fit_targets(opened)
        return opened

    def _fit(self):
        from . import fit_loop

        if getattr(self, "_fit_loop_state", None) is None:
            self._fit_loop_state = fit_loop.FitLoop(self)
        return self._fit_loop_state

    def _add_fit_targets(self, opened: dict[str, Any]) -> None:
        """MATHULA_FIT_LOOP=1: every sentence with the weight its Zulu should have, in place of the weight budgets (two units for one thing was one too many)."""
        from . import fit_loop

        if not self._is_omnivoice():
            return
        if not fit_loop.enabled():
            self._add_sentence_slots(opened)
            return
        try:
            sentences = self._fit().targets()
        except Exception as exc:                                      # noqa: BLE001 - the clip still opens, with the budgets it had
            opened["sentences_error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
            return
        if not sentences:
            return
        mine = set(self.scope["segment_ids"]) if self.scope else None
        opened["sentences"] = [{k: v for k, v in s.items() if k not in ("start_ms", "end_ms")} | {"at_s": [round(s["start_ms"] / 1000, 2), round(s["end_ms"] / 1000, 2)]}
                               for s in sentences if mine is None or mine & set(s["segment_ids"])]
        for segment in opened["segments"]:
            for key in ("weight_budget_about", "window_weight_max", "weight_to_fill_at_voice_pace"):
                segment.pop(key, None)
        opened.pop("length_guide", None)
        try:          # the draft the agent starts from: translated, weighed, run through the grammar tools and read for meaning before it gets the clip
            found = self._fit().discover(opened["segments"], opened.get("glossary"))
        except Exception as exc:                                      # noqa: BLE001 - said in the answer and the log: the agent then drafts itself
            opened["draft_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
            print("[fit] DISCOVERY DRAFT FAILED:", opened["draft_error"], flush=True)
            return
        if found.get("talking_points"):
            opened["talking_points"] = found["talking_points"]
        for sentence in opened["sentences"]:
            if (found.get("talking_point") or {}).get(sentence["id"]):
                sentence["talking_point"] = found["talking_point"][sentence["id"]]
            if sentence["id"] in found["drafts"]:
                sentence["draft"] = found["drafts"][sentence["id"]]
        if found["word_forms"]:
            opened["word_forms"] = found["word_forms"]
        if found.get("zulu_in_real_text"):
            opened["zulu_in_real_text"] = found["zulu_in_real_text"]
        drafts = found["drafts"].values()
        print(f"[fit] discovery draft: {len(found['drafts'])} of {len(opened['sentences'])} sentences | fit {sum(bool(d.get('fits')) for d in drafts)} | short of their time {sum('room_left' in d for d in drafts)} | with grammar findings "
              f"{sum(bool(d.get('grammar')) for d in drafts)} | meaning lost {sum(bool(d.get('meaning_lost')) for d in drafts)} | words with other forms {len(found['word_forms'])}", flush=True)

    SENTENCE_SLOTS_NOTE = ("`sentences` is every sentence the speaker says, with when it is said (at_s) and window_weight, the text weight this voice takes exactly that long to say (the length formula, counted by Python). "
                           "Write to it sentence by sentence: each Zulu sentence near the window_weight of what it says (where one Zulu sentence says two English ones, their weights added), so a unit's total comes to about the "
                           "sum of its sentences. A sentence far over runs into the next; far under leaves silence while the speaker talks. Before the first submit_dub, send every unit to check_texts with its start_ms and "
                           "end_ms: it gives the exact weight against the window, free.")

    def _add_sentence_slots(self, opened: dict[str, Any]) -> None:
        """The room of every sentence the speaker says, at the start (user, 2026-12-24).  A segment had ONE figure however long it was: an 85 s answer's was 1090, the unit was written 85 over its budget and the
        writer found out by submitting, a round that the length formula could have saved."""
        try:
            sentences = self._fit().targets(facts=False)
        except Exception as exc:                                      # noqa: BLE001 - the clip still opens, with the budgets it had
            opened["sentences_error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
            return
        mine = set(self.scope["segment_ids"]) if self.scope else None
        listed = [{"id": s["id"], "speaker_id": s["speaker_id"], "segment_ids": s["segment_ids"], "at_s": [round(s["start_ms"] / 1000, 2), round(s["end_ms"] / 1000, 2)], "english": s["english"], "window_weight": round(s["window_weight"])}
                  for s in sentences if mine is None or mine & set(s["segment_ids"])]
        if listed:
            opened["sentences"] = listed
            opened["sentences_note"] = self.SENTENCE_SLOTS_NOTE

    def fit_sentences(self, items: list[dict[str, Any]], note: str = "") -> dict[str, Any]:
        """Free of speech: each sentence's exact weight against its target, the earlier tries with their reasons, the forms real Zulu writes, and the agent's notes (see fit_loop)."""
        if not self._is_omnivoice():
            return {"error": "this voice has no length formula to fit against"}
        return self._fit().fit([dict(i) for i in items or []], note)

    def _source_word_timings(self, clip_id: str) -> list[dict[str, Any]]:
        """The source audio's word timings for this clip's job (read once)."""
        if getattr(self, "_source_words", None) is None:
            from .comma_check import load_words

            entry = self.store.load_corpus()["clips"][clip_id]
            self._source_words = load_words(Path(self.store.root).parent / "jobs" / str(entry["job_id"]))
        return self._source_words

    def _english_shown(self) -> list[tuple[str, str]]:
        """(segment id, the English the agent is shown) for every segment in order: the remastered English when the stage ran and its checks passed, else the speaker's own words."""
        from . import english_remaster

        remastered = english_remaster.load(Path(self._episode()["native"])) if english_remaster.enabled() else {}
        return [(str(s["segment_id"]), english_remaster.view(str(s.get("restored_text") or s.get("source_text") or ""), remastered.get(str(s["segment_id"])))) for s in self.segments]

    def _english_left_out(self, segment_ids: list[Any], start_ms: int | None = None, end_ms: int | None = None) -> dict[str, Any] | None:
        """The speaker's words (and their seconds) that the English shown for these segments leaves out (see dropped_words); None when nothing is missing or the segments are unknown."""
        from . import dropped_words

        by_id = {str(s["segment_id"]): s for s in self.segments}
        ids = [str(i) for i in segment_ids if str(i) in by_id]
        if not ids:
            return None
        shown = dict(self._english_shown())
        start = int(start_ms) if start_ms is not None else int(by_id[ids[0]]["start_ms"])
        end = int(end_ms) if end_ms is not None else int(by_id[ids[-1]]["end_ms"])
        return dropped_words.left_out(self._source_word_timings(self._episode()["clip_id"]), " ".join(shown[i] for i in ids), start, end)

    def _english_left_out_for_text(self, unit: dict[str, Any]) -> dict[str, Any] | None:
        """For check_texts: the unit is named by the English the agent copied (its words match a run of segments exactly) or, failing that, by its item_id in the last submission."""
        from . import dropped_words

        ids = dropped_words.segments_for(str(unit.get("source_text") or ""), self._english_shown())
        if ids:
            return self._english_left_out(ids)
        last = next((i for i in self.last_items if str(i.get("item_id")) == str(unit.get("item_id"))), None) if unit.get("item_id") else None
        return self._english_left_out(last.get("source_segment_ids") or [], last.get("start_ms"), last.get("end_ms")) if last else None

    SCORE_WITH_FINAL_DRAWS = (os.environ.get("MATHULA_SCORE_FINAL_DRAWS") or "1").strip().lower() not in {"0", "false", "no", "off"}          # submit_dub scores the take the render keeps (see there); measure_tts stays one take

    UNIT_HOLE_MS = 1500         # a unit whose speech ends this much before its window, after the render has put its share of the time between its sentences, leaves the speaker talking over silence the viewer sees (3:14 of prod-w6: 2.0 s, "not acceptable"; 1.0 s until 2026-12-05, when the breath a unit keeps became 1.5 s at most)

    def _units_ending_early(self, card: dict[str, Any]) -> list[dict[str, Any]]:
        """The units whose Zulu ends more than UNIT_HOLE_MS before the speaker's window does, longest first, the time the render spreads between the unit's own sentences taken out (it is a pause the speaker also
        makes, not the unit stopping).  It is what the finish gate (dub_agent.unmet_targets) holds the agent to: the bar's percentage of dead air over the whole clip cannot see a 2 s hole in a 7-minute video
        (prod-w6, w7, w8 all finished with holes of 2 s or more and 1.3-1.9% residual)."""
        def early(g: dict[str, Any]) -> int:
            return max(0, int(g.get("shortfall_ms") or 0))          # no credit for the time the render spreads between sentences: a translation leaves facts out, so a window is never short of speech to fill it (the user, 2026-12-17: job e323ddc4 r58 left 5.6 s of silence at the end of a turn that the spread was credited with closing)

        holes = [{"item_id": str(g["group_id"]), "ends_early_ms": early(g)} for g in card.get("groups") or [] if early(g) > self.UNIT_HOLE_MS]
        return sorted(holes, key=lambda h: -h["ends_early_ms"])

    def _built_detail(self, items: list[dict[str, Any]], choice_points: Any = None, approach_notes: Any = "") -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """On every submit, apart from the text checks: (the built words left in any unit with how often writers write them and how real text leads into and goes on after the noun, the rare ones the agent has
        not said why it keeps).  A built word is a noun under a stack of verb prefixes ("useyiphini", see built_forms); the agent kept one through six sightings in prod-w9 and again in w10 while the flag sat
        among the other checks.  A word counts as explained once a choice point or the approach notes name it with a reason, in this submission or an earlier one of the run."""
        try:
            from . import built_forms

            if not hasattr(self, "_ngram_index"):
                from .naturalness import NgramIndex, directory

                self._ngram_index = NgramIndex.load(directory(Path(self.store.root).parent))
            if not hasattr(self, "_built_explained"):
                self._built_explained = set()
            shown, unexplained = [], []
            for item in items:
                details = built_forms.find_detailed(str(item.get("zulu_text") or ""), self._resources(), index=self._ngram_index)
                if details:
                    shown.append({"item_id": str(item.get("item_id")), "words": [d["line"] for d in details]})
                for d in details:
                    if built_forms.accounted(d["word"], choice_points, approach_notes):
                        self._built_explained.add(d["word"])
                    if d["written"] < built_forms.RARE_BUILT and d["word"] not in self._built_explained:
                        unexplained.append({"item_id": str(item.get("item_id")), "word": d["word"], "written": d["written"], "noun": d["noun"], "noun_written": d["noun_written"]})
            return shown, unexplained
        except Exception:                                             # noqa: BLE001 - an advisory view must never fail a submission
            return [], []

    @staticmethod
    def _left_out_literals(card: dict[str, Any]) -> list[dict[str, Any]]:
        """On every submit: the names, figures and dates of a unit's English that its Zulu does not carry (a news dub leaves facts out for the story and the time).  Evidence for the editor, never a gate."""
        rows = []
        for group in card.get("groups", []):
            left = (group.get("gates", {}).get("required_literals") or {}).get("left_out") or []
            if left:
                rows.append({"unit": group.get("group_id"), "left_out": [str(e)[:GATE_EVIDENCE_CHARS] for e in left[:6]]})
        return rows

    def _english_left_out_units(self, items: list[dict[str, Any]], card: dict[str, Any]) -> list[dict[str, Any]]:
        """On every submit: for each unit that ends early, the speaker's words its English leaves out and how long he spent on them (see dropped_words).  Free, soft evidence, never a gate."""
        try:
            early = {str(g["group_id"]): int(g.get("shortfall_ms") or 0) for g in card["groups"]}
            found = []
            for item in items:
                short = early.get(str(item.get("item_id")), 0)
                if short <= 0:
                    continue
                left = self._english_left_out(item.get("source_segment_ids") or [], item.get("start_ms"), item.get("end_ms"))
                if left:
                    found.append({"item_id": str(item.get("item_id")), "ends_early_s": round(short / 1000.0, 2), "english_leaves_out_s": left["seconds"],
                                  "stretches": left["stretches"], **({"more_stretches": left["more_stretches"]} if left.get("more_stretches") else {})})
            found.sort(key=lambda f: -f["ends_early_s"])
            return found
        except Exception:                                             # noqa: BLE001 - an advisory view must never fail a submission
            return []

    VIDEO_NOTE = ("What the uploader wrote about this video: its title, channel and description (and chapter titles when it has them). A human wrote it, so it spells the names of the story "
                  "(people, parties, places, events) and says what the report is about; the transcript and the captions are machine readings. Use it to settle a garbled name or a doubtful "
                  "word, and to know the setting, never as a source of facts the speaker did not say, and never to put a name where the speaker said something else.")

    def _add_video(self, opened: dict[str, Any], clip_id: str) -> None:
        """The video's own title, channel and description, from ``input/youtube_source.json``; nothing for a job that did not come from YouTube."""
        from .youtube_captions import video_context

        try:
            entry = self.store.load_corpus()["clips"][clip_id]
            video = video_context(Path(self.store.root).parent / "jobs" / str(entry["job_id"]))
        except Exception:                                             # noqa: BLE001 - context for the agent must never stop a run
            return
        if video:
            opened["video"] = {**video, "note": self.VIDEO_NOTE}

    def _add_listener_answers(self, opened: dict[str, Any], clip_id: str) -> None:
        """What the listener answered to this video's earlier missing-evidence questions (console, "What the agent could not find out"): the words that were really said where the
        transcript and the captions were both garbled.  Tied to what the agent asked for, not to a unit id, because the units are cut afresh in every run.  Opened with the clip, so
        compaction keeps it."""
        from .language_questions import notes_for_agent

        try:
            entry = self.store.load_corpus()["clips"][clip_id]
            answers = notes_for_agent(Path(self.store.root).parent / "jobs" / str(entry["job_id"]))
        except Exception:                                             # noqa: BLE001 - an advisory view must never fail opening a clip
            return
        if answers:
            opened["listener_answers"] = answers
            opened["listener_answers_note"] = ("The listener heard the source audio and answered what you said you needed (missing_evidence) in an earlier run on this video. Where an answer "
                                               "covers a stretch of your English, it replaces both machine readings of that stretch: translate it, and say so in a choice point.")

    def _add_dialogue(self, opened: dict[str, Any], clip_id: str, ledger: dict[str, Any]) -> None:
        """The clip as a conversation (see dialogue_view): turns in order, the question each answers, and the murmurs of other people inside a turn, from the segments and YouTube's speaker
        marks.  Opened with the clip, so compaction keeps it.  Evidence, never a gate; a clip with one speaker has none."""
        from . import youtube_captions
        from .dialogue_view import NOTE, build

        try:
            if len({str(s.get("speaker_id") or "") for s in opened["segments"]}) < 2:
                return
            entry = self.store.load_corpus()["clips"][clip_id]
            lines: list[tuple[float, float, str]] = []
            found = youtube_captions.find(Path(self.store.root).parent / "jobs" / str(entry["job_id"]))
            if found:
                lines = youtube_captions.events(found[0])
            roles = {}
            for role in ledger.get("speaker_roles") or []:
                if isinstance(role, dict) and role.get("speaker_id"):
                    roles[str(role["speaker_id"])] = str(role.get("name") or role.get("identified_name") or role.get("role") or "")[:60]
            from .dialogue_view import people_from_ledger

            turns = build(opened["segments"], lines, roles, people_from_ledger(ledger))
            if turns:
                opened["dialogue"] = turns
                opened["dialogue_note"] = NOTE
        except Exception:                                             # noqa: BLE001 - an advisory view must never fail opening a clip
            return

    def _add_phrasing(self, opened: dict[str, Any], clip_id: str) -> None:
        """Who talks to whom, in what order (see comma_check.conversation).  The speakers' own pauses are not put in front of the agent any more: the voice clones the speaker, so the Zulu is
        written for fluency and for being understood, not to imitate the speaker's breathing.  Evidence, never a gate."""
        from .comma_check import conversation

        try:
            talk = conversation(opened["segments"])
            if talk:
                opened["conversation"] = talk
        except Exception:                                             # noqa: BLE001 - an advisory view must never stop a clip from opening
            return
        try:
            from . import speaker_pacing

            entry = self.store.load_corpus()["clips"][clip_id]
            pacing = speaker_pacing.source_profiles(Path(self.store.root).parent / "jobs" / str(entry["job_id"]))
            if pacing:
                opened["speaker_pacing"] = pacing
                opened["speaker_pacing_note"] = ("Each speaker's own English pacing, read from the audio: pauses of a quarter second or more per 60 seconds of speech (and per 100 syllables), their median and longest length, and the pace over three-second windows. A speaker who rarely pauses talks in long flowing stretches; "
                                                  "the voice holds a comma for 0.3 to 0.45 s, so write that speaker's Zulu with commas only where the grammar needs them. Evidence of the speaker's character, never a pause to copy.")
        except Exception:                                             # noqa: BLE001 - an advisory view must never stop a clip from opening
            return
        try:          # the inputs of OmniVoice's length formula (omnivoice_duration), so the agent works the length of a wording out itself: each speaker's reference clip and its pace
            formula = self._length_formula_inputs()
            if formula:
                opened["length_formula"] = formula
        except Exception:                                             # noqa: BLE001 - an advisory view must never stop a clip from opening
            pass

    LENGTH_FORMULA_NOTE = ("The inputs of the length formula in your instructions (how the voice fixes a length), per speaker: the reference clip the voice is cloned from (its text, its seconds) and seconds_per_weight, the clip's pace. "
                           "length of a text = weight(text) * seconds_per_weight, times (1 + speech_stretch_percent / 100) for the speech, then the short-output lift, the 0.93 factor and 0.2 s of padding as the instructions say; typical Zulu runs 0.9 weight a character. "
                           "Work it out yourself for each wording, counting letters, spaces, punctuation marks and digits one by one: it is exact arithmetic, and a count that is off by a few percent moves a unit by seconds. A unit's reference can change if you choose another one (choose_reference): the pace then changes with it.")

    def _estimating(self) -> bool:
        """Whether this workbench computes the voice's lengths instead of voicing them (voice_estimator)."""
        try:
            return getattr(getattr(self.tts, "client", None), "estimator", False) is True
        except Exception:  # noqa: BLE001 - a voice that cannot be built computes nothing either
            return False

    def _voice_pace(self, speaker_id: str, start_ms: int, end_ms: int) -> float | None:
        """Seconds a point of text for this window's reference clip; None without one."""
        from . import omnivoice_duration as od
        from .dub_fit import _group

        try:
            reference = self.tts.reference_for(_group(item_id="estimate", speaker_id=speaker_id, start_ms=start_ms, end_ms=end_ms, source_text=""), self.pronunciation_root)
            return od.seconds_per_weight(reference.text, reference.seconds)
        except Exception:  # noqa: BLE001 - no clip, no estimate
            return None

    def _speaker_stretch(self, text: str, speaker_id: str, start_ms: int, end_ms: int) -> float:
        """How much longer than its own draw this text's speech is asked for (the speaker's percentage, or the text's own ~stretchN); 1.0 when the voice has no such setting."""
        from .dub_fit import _group

        try:
            group = _group(item_id="estimate", speaker_id=speaker_id, start_ms=start_ms, end_ms=end_ms, source_text="")
            group["parts"] = [{"type": "text", "segment_id": "s", "text": str(text)}]
            return float(self.tts._unit_stretch(group))
        except Exception:  # noqa: BLE001 - a voice with no such setting stretches nothing
            return 1.0

    def _computed_ms(self, text: str, speaker_id: str, start_ms: int, end_ms: int) -> int | None:
        """A unit's length computed from its text, its sentences joined as the voice leaves them."""
        from . import omnivoice_duration as od
        from . import voice_estimator
        from .omnivoice_tts import SPAN_END

        pace = self._voice_pace(speaker_id, start_ms, end_ms)
        sentences = [s for s in SPAN_END.split(" ".join(str(text or "").split())) if s]
        if pace is None or not sentences:
            return None
        speech = sum(voice_estimator.sentence_seconds(sentences, pace)) * self._speaker_stretch(text, speaker_id, start_ms, end_ms)
        return int(round((speech + od.NATURAL_GAP_S * (len(sentences) - 1) + od.EDGE_PAD_S) * 1000))

    def _length_formula_inputs(self) -> dict[str, Any] | None:
        """Per speaker, the reference clip of that speaker's first window and its pace (seconds of speech per unit of text weight), the inputs of OmniVoice's length formula; None when the voice is not OmniVoice."""
        backend = self.tts
        if not hasattr(backend, "reference_for") or self._estimating():          # computed for the writer: it has no sums to do
            return None
        from . import omnivoice_duration as od
        from .dub_fit import _group

        speakers: dict[str, Any] = {}
        for segment in sorted(self.segments, key=lambda x: int(x["start_ms"])):
            who = str(segment.get("speaker_id") or "SPEAKER_00")
            if who in speakers:
                continue
            group = _group(item_id="formula", speaker_id=who, start_ms=int(segment["start_ms"]), end_ms=int(segment["end_ms"]), source_text="")
            reference = backend.reference_for(group, self.pronunciation_root)
            speakers[who] = {"reference_text": reference.text, "reference_seconds": round(float(reference.seconds), 2), "reference_text_weight": round(od.weight(reference.text), 1),
                             "seconds_per_weight": round(od.seconds_per_weight(reference.text, reference.seconds), 4), "speech_stretch_percent": float((getattr(backend, "speaker_pace", None) or {}).get(who) or 0.0)}
        return {"speakers": speakers, "note": self.LENGTH_FORMULA_NOTE} if speakers else None

    def _speaker_pauses(self, clip_id: str) -> dict[str, int]:
        """segment id -> milliseconds of held pauses (0.3 s or more) the source speaker took inside it, from the delivery sheet: the silence a dub of that segment may leave without it being dead air."""
        try:
            sheet = self._delivery_sheet(clip_id) or {}
        except Exception:  # noqa: BLE001 - no sheet just means no allowance
            return {}
        return {str(sid): sum(int(p.get("ms") or 0) for p in (row.get("pauses") or [])) for sid, row in (sheet.get("segments") or {}).items()}

    def _delivery_sheet(self, clip_id: str) -> dict[str, Any] | None:
        """How the clip's speakers deliver (see delivery): read from the job, where prepare_agent_inputs writes it."""
        from .delivery import SHEET_NAME, load_sheet

        entry = self.store.load_corpus()["clips"][clip_id]
        return load_sheet(Path(self.store.root).parent / "jobs" / str(entry["job_id"]) / "native_dub" / SHEET_NAME)

    # -- pronunciation lab (see pronunciation_lab) ----------------------------------
    def _lab(self) -> Any:
        """The clip's pronunciation lab: the speaker's sounds for a word, and the Zulu voice's sounds for a spelling."""
        if self._pronunciation_lab is None:
            from .pronunciation_lab import PronunciationLab

            episode = self._episode()
            entry = self.store.load_corpus()["clips"][episode["clip_id"]]
            voice = next((v.get("selected_voice") for v in self.voices.values() if v.get("selected_voice")), "zu-ZA-ThembaNeural")
            self._pronunciation_lab = PronunciationLab(
                Path(self.store.root).parent / "jobs" / str(entry["job_id"]), voice=voice, key=os.environ["AZURE_SPEECH_KEY"],
                region=os.environ["AZURE_SPEECH_REGION"].strip().lower(), work_dir=Path(episode["dir"]) / "pronunciation_lab")
        return self._pronunciation_lab

    def _memory_entries(self, voice: str | None) -> list[dict[str, Any]]:
        """The shared memory's enabled readings for ``voice`` that may be applied: not an ordinary Zulu word (eNkandla), which the Zulu voice reads
        natively and which a reading saved by an earlier run must not respell."""
        from .pronunciation_memory import entries_for, memory_path

        return [e for e in entries_for(memory_path(Path(self.store.root).parent), voice) if not self._ordinary_zulu(str(e.get("display_text") or ""))]

    def _sync_lab_context(self) -> None:
        """Give the lab the Zulu as written now and the readings already chosen, so a word is also heard in the sentence it is spoken in."""
        lab = self._lab()
        submission = Path(self._episode()["dir"]) / "submission.json"
        items = read_json(submission).get("items", []) if submission.is_file() else []
        lab.sentences = [str(i.get("zulu_text") or "") for i in items]
        self._lab_item_ids = [str(i.get("item_id") or "") for i in items]
        readings: dict[str, str] = {}
        lexicon = Path(self.store.clip_dir(self._episode()["clip_id"])) / "native_dub" / "pronunciation_names.json"
        if lexicon.is_file():
            readings.update({str(e["display_text"]): str((e.get("tts_text_by_voice") or {}).get(lab.voice) or e["tts_text"])         # this voice's reading, else the shared one
                             for e in read_json(lexicon).get("entries", []) if e.get("display_text") and e.get("tts_text")})
        for entry in self._memory_entries(lab.voice):
            if entry.get("display_text") and entry.get("tts_text") and not entry.get("disabled"):
                readings.setdefault(str(entry["display_text"]), str(entry["tts_text"]))
        lab.readings = readings

    def _known_readings(self) -> set[str]:
        """Texts that already have a reading (the clip's lexicon and the shared memory): the lab does not need to look at them."""
        from .pronunciation_lab import failing_readings

        self._sync_lab_context()
        known: set[str] = set()
        lexicon = Path(self.store.clip_dir(self._episode()["clip_id"])) / "native_dub" / "pronunciation_names.json"
        if lexicon.is_file():
            known |= {str(e["display_text"]).casefold() for e in read_json(lexicon).get("entries", [])}
        saved = self._memory_entries(self._lab().voice)
        known |= {str(e["display_text"]).casefold() for e in saved}
        known -= failing_readings(self._lab(), saved)          # a saved reading an English listener does not understand is back on the list
        return known

    def pronunciation_check_pending(self) -> list[str]:
        """The English words that still need a look, for the harness's one reminder; empty when there is no need (or the agent already listed them).

        It runs the same sweep as ``list_foreign_words`` (the model's reading of the Zulu is cached, so the agent's own call costs nothing more)
        and leaves out words that already have a reading an English listener understands.  A failure means no reminder, never a blocked run."""
        if self.foreign_words_listed or not hasattr(self, "list_foreign_words"):
            return []
        try:
            return [str(entry["word"]) for entry in self._foreign_candidates()["words"]]
        except Exception:
            return []

    def _restore_written_words(self, items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
        """Units whose text carries a chosen respelling instead of the word get the word back (see ``restore_written_words``)."""
        from .pronunciation_memory import load, memory_path, restore_written_words

        try:
            entries = list(load(memory_path(Path(self.store.root).parent))["entries"].values())
        except Exception:
            return items, []
        return restore_written_words(items, entries)

    def pronunciation_evidence(self, words: list[str]) -> list[dict[str, Any]]:
        """What the lab measures for each of these words as the Zulu writes them now, for the harness's reminder: no tries are spent, and a
        word that cannot be measured is left out."""
        found: list[dict[str, Any]] = []
        try:
            self._sync_lab_context()
        except Exception:
            return found
        for word in words[:6]:
            try:
                measured = self._lab().as_written(word)
            except Exception:
                measured = None
            if measured:
                measured["units"] = self._lab().units_with(word, getattr(self, "_lab_item_ids", ()))
                found.append(measured)
                from .pronunciation_ledger import problems_of

                self._ledger("shown", measured["word"], "measured as written, in the reminder", closeness=measured.get("closeness"), problems=problems_of(measured))
        return found

    def saved_readings_evidence(self) -> list[dict[str, Any]]:
        """How the readings the shared memory already holds measure now, in the sentences of this text, for the harness's reminder.  Only
        readings of English words that this text has; no tries are spent, nothing is scored or cut off, and one that cannot be measured is left out."""
        rows: list[dict[str, Any]] = []
        try:
            self._sync_lab_context()
            lab = self._lab()
            saved = [e for e in self._memory_entries(lab.voice) if e.get("kind") == "english_code_switch"]
        except Exception:
            return rows
        for entry in saved:
            word, spelling = str(entry["display_text"]), str(entry["tts_text"])
            if lab._context(word) is None:
                continue
            try:
                measured = lab.as_written(word, spelling)
            except Exception:
                measured = None
            if measured:
                measured["units"] = lab.units_with(word, getattr(self, "_lab_item_ids", ()))
                rows.append(measured)
                from .pronunciation_ledger import problems_of

                self._ledger("shown", word, "saved reading, in the reminder", closeness=measured.get("closeness"), problems=problems_of(measured))
            if len(rows) >= SAVED_READINGS_MEASURED:
                break
        # readings with something named wrong come first, then by closeness: a missing final s costs the score almost nothing but is heard at once
        return sorted(rows, key=lambda row: (0 if (row.get("differences") or row.get("ending") or row.get("lost_in_its_sentence")) else 1, row["closeness"]))

    def loanwords(self) -> list[dict[str, str]]:
        """English common nouns the Zulu text keeps ({"written", "english", "zulu"}), from a model's reading of the Zulu text.  ``zulu`` is the everyday
        Zulu word for it, or the form created for it in an earlier clip, or "" when Zulu has none (then one can be created).  Every such word is
        listed, whether or not a pronunciation was already chosen for it.  Empty when it cannot be asked."""
        submission = Path(self._episode()["dir"]) / "submission.json"
        if self.judge is None or not hasattr(self.judge, "foreign_words") or not submission.is_file():
            return []
        try:
            from .pronunciation_lab import _stem

            spoken = {_stem(str(w.get("text") or "")) for w in self._lab().transcript}          # only English the speaker really says in the source audio
            texts = [str(i.get("zulu_text") or "") for i in read_json(submission).get("items", [])]
            from .created_loanwords import path_for, zulu_for

            created = path_for(Path(self.store.root).parent)
            found = [{"written": w["written"], "english": w["english"],
                      "zulu": next((z for z in (zulu_for(created, w["english"]), w.get("zulu")) if z and self._attested(z)), "")}      # a form real text never writes is not offered
                     for w in self.judge.foreign_words(texts)
                     if w.get("kind") != "name" and len(_stem(w["english"])) >= 4 and _stem(w["english"]) in spoken]
            return list({(item["english"].casefold()): item for item in found}.values())          # one entry per English word, whatever prefix it carries
        except Exception:
            return []

    def _ledger(self, method: str, *args: Any, **kwargs: Any) -> None:
        """Record in the ledger; a recording problem never touches the run."""
        try:
            getattr(self.ledger, method)(*args, **kwargs)
        except Exception:
            pass

    def note_pronunciation(self, word: str, decision: str, why: str) -> dict[str, Any]:
        """The agent's own reason for a word it checked and left or changed (decision: kept_as_is, changed or not_a_problem)."""
        return self.ledger.note(word, decision, why)

    def ledger_unexamined(self) -> list[dict[str, Any]]:
        return self.ledger.unexamined()

    def ledger_untried_far(self) -> list[dict[str, Any]]:
        return self.ledger.untried_far()

    def ledger_summary(self) -> dict[str, Any]:
        return self.ledger.summary()

    def write_pronunciation_ledger(self, directory: Path) -> Path:
        path = Path(directory) / "pronunciation_ledger.json"
        path.write_text(json.dumps(self.ledger.to_dict(), indent=1, ensure_ascii=False), encoding="utf-8")
        return path

    def _resources(self) -> Any:
        from . import attestation

        return attestation.load(Path(self.store.root).parent)

    def _ordinary_zulu(self, token: str) -> bool:
        if getattr(self, "_zulu_guard", None) is None:
            from . import attestation

            self._zulu_guard = attestation.zulu_guard(Path(self.store.root).parent)
        return self._zulu_guard(token)

    def _attested(self, form: str) -> bool:
        """Whether real text writes this Zulu form; True when the resources are not installed (nothing can be judged, so nothing is dropped)."""
        resources = self._resources()
        return True if resources is None else resources.attested(form)

    def _pairs_db(self):
        if getattr(self, "_human_pairs", None) is None:
            from .human_translations import PairsDB

            self._human_pairs = PairsDB(Path(self.store.root).parent / "resources" / "grammar" / "human_pairs.sqlite")
        return self._human_pairs

    def human_translations(self, phrase: str, limit: int = 5) -> dict[str, Any]:
        """How professional translators wrote an English word or phrase: the English-isiZulu pairs (Umsuka news, Autshumato government text) whose English contains it, the shortest
        first, with where each came from and how many pairs there are in all.  Free: no try, no model.  Evidence to weigh, never an answer picked for the agent."""
        return self._pairs_db().lookup(str(phrase), limit=max(1, min(int(limit or 5), 8)))

    def source_readings(self, segment_id: str = "", phrase: str = "") -> dict[str, Any]:
        """What the pipeline heard at one moment of the source (see source_readings.py): the recogniser's text and what pass 1 changed, its per-word confidence, YouTube's caption for the same
        moment and where the two differ, and the sentences either side.  Free: no model, no speech.  Evidence to weigh, never an answer picked for the agent."""
        import json as _json

        from . import source_readings, youtube_captions

        episode = self._episode()
        entry = self.store.load_corpus()["clips"][episode["clip_id"]]
        job_root = Path(self.store.root).parent / "jobs" / str(entry["job_id"])
        if getattr(self, "_raw_words", None) is None:
            try:
                self._raw_words = _json.loads((job_root / "analysis" / "transcript_en_raw.json").read_text(encoding="utf-8")).get("words") or []
            except (OSError, ValueError):
                self._raw_words = []
        files = youtube_captions.find(job_root)
        captions = youtube_captions.events(files[0]) if files else []
        track = files[0].name.split(".")[-2] if files else ""
        return source_readings.build(self.segments, words=self._raw_words, captions=captions, track=track, segment_id=str(segment_id or ""), phrase=str(phrase or ""))

    def say_it(self, text: str, speaker_id: str = "SPEAKER_00") -> dict[str, Any]:
        """The Zulu line as the voice will receive it (see say_it.py): the spoken form, each change the dictionary made, and what stayed as written.  Free: no try, no speech."""
        from .native_dub import _native_dub_pronunciation_dictionary, _NATIVE_DUB_PRONUNCIATION_DICTIONARY_BY_JOB
        from .say_it import say_it

        dictionary = _NATIVE_DUB_PRONUNCIATION_DICTIONARY_BY_JOB.get(str(self.pronunciation_root), None) if self.pronunciation_root else None
        dictionary = dictionary or _native_dub_pronunciation_dictionary()
        voice = None
        try:
            voice = str(pick_voice_info(self.voices, speaker_id, 0, 1, self.segments).get("selected_voice") or "") or None
        except Exception:                                             # noqa: BLE001 - the voice only selects a per-voice spelling; the default is fine
            voice = None
        return say_it(dictionary, str(text), voice)

    def figure_style(self, phrase: str) -> dict[str, Any]:
        """How professional translators wrote a figure in isiZulu (the prefix before the digits, the unit word, or the number in words), from the pairs whose English has the same
        shape: "31 percent", "20 years", "in 2006", "11 municipalities".  Free: no try, no model.  Evidence to weigh, never an answer picked for the agent."""
        from .zulu_figures import figure_style

        return figure_style(self._pairs_db().db, str(phrase))

    def attested_zulu(self, word: str, zulu_forms: list[str] | None = None) -> dict[str, Any]:
        """What real written isiZulu does with an English word, and how often forms the agent is thinking of have been written (see attestation).  No try
        is spent and no model is asked."""
        from . import attestation

        resources = attestation.load(Path(self.store.root).parent)
        if resources is None:
            return {"error": "the attestation resources are not installed on this machine; decide as you would without them and keep an English word as the speaker says it"}
        answer = attestation.lookup(resources, word, [str(f) for f in zulu_forms or []])
        spoken = Workbench._spoken_zulu(self)
        if spoken is not None:                                  # what people SAY, from human-transcribed speech, beside the formal written evidence above
            answer["spoken"] = spoken.lookup(word, [str(f) for f in zulu_forms or []])
        return answer

    def punctuation_examples(self, phrase: str, limit: int = 4) -> dict[str, Any]:
        """Real Zulu news sentences in which a word follows a comma and others in which it does not (see attestation.punctuation_examples).  Free, no model."""
        from . import attestation

        return attestation.punctuation_examples(Path(self.store.root).parent, phrase, limit)

    def compare_wordings(self, variants: list[str]) -> dict[str, Any]:
        """For several wordings of one sentence, how real Zulu (news, speech, translated text) holds each pair of neighbouring words and each comma (see arrangement).  Free, no model."""
        from . import arrangement

        return arrangement.compare_wordings(Path(self.store.root).parent, [str(v) for v in variants or []])

    def construction_search(self, pattern: str = "", text: str = "", limit: int = 4, corpus: str = "news") -> dict[str, Any]:
        """Real Zulu news sentences found by CONSTRUCTION (tags and classes, so every inflection counts), and the tags of the agent's own text (see constructions).  Free, no model."""
        from . import constructions

        return constructions.construction_search(Path(self.store.root).parent, str(pattern or ""), str(text or ""), limit, corpus)

    def real_sentences(self, parts: list[str], limit: int = 4) -> dict[str, Any]:
        """Real Zulu news and speech sentences that carry given word parts, in their writers' order and punctuation (see arrangement).  Free, no model."""
        from . import arrangement

        return arrangement.real_sentences(Path(self.store.root).parent, [str(p) for p in parts or []], limit)

    def _spoken_zulu(self):
        from . import spoken_zulu

        path = Path(self.store.root).parent / "resources" / "spoken"
        cache = Workbench._spoken_cache
        if str(path) not in cache:
            try:
                cache[str(path)] = spoken_zulu.SpokenZulu.from_directory(path)
            except Exception:
                cache[str(path)] = None                            # unreadable transcripts must not stop a lookup
        return cache[str(path)]

    def glued_class_prefix_words(self) -> list[dict[str, str]]:
        """English words that the Zulu text carries with a noun-class prefix glued straight on ("MaFighter") although the speaker says the English
        word as it is ("Fighters").  Found in the text itself: the candidate list for the lab leaves out names, the model reads "Fighters" as a form of
        address, and words that already have a saved reading, and MaFighter was all three.  A hyphenated particle (ne-, ye-), a locative e-, the u- / o- of
        a personal name (uMalema) and a word that has an everyday Zulu word (the loanword note covers it) are ordinary Zulu and are not listed."""
        import re

        from .pronunciation_lab import _stem

        try:
            submission = Path(self._episode()["dir"]) / "submission.json"
            texts = [str(i.get("zulu_text") or "") for i in read_json(submission).get("items", [])] if submission.is_file() else []
            spoken = {_stem(str(w.get("text") or "")): str(w.get("text")) for w in self._lab().transcript}
        except Exception:
            return []
        prefix = re.compile(r"(?<![A-Za-z])((?i:ma|ama|isi|izi|aba|abe|imi|izin|i))(?=[A-Z][a-z]{3,})([A-Za-z]+)")
        found: dict[str, dict[str, str]] = {}
        for text in texts:
            for match in prefix.finditer(text):
                stem = _stem(match.group(2))
                if len(stem) >= 4 and stem in spoken and match.group(0) not in found:
                    found[match.group(0)] = {"written": match.group(0), "speaker_says": re.sub(r"[^A-Za-z']", "", spoken[stem]), "_stem": stem}
        try:
            has_zulu = {_stem(str(item.get("english") or "")) for item in self.loanwords() if item.get("zulu")}
        except Exception:
            has_zulu = set()
        return [{k: v for k, v in item.items() if k != "_stem"} for item in found.values() if item["_stem"] not in has_zulu]

    @staticmethod
    def _wording_key(text: Any) -> str:
        return hashlib.sha1(" ".join(str(text or "").split()).encode("utf-8")).hexdigest()

    def grammar_stale(self, items: list[dict[str, Any]] | None = None) -> list[str]:
        """The units of the current submission whose wording the grammar reviewer has not read as it stands (after the first reading: every unit written or rewritten since).  Free; empty before the first reading, when
        the agent has not been asked yet (the first reading is its own step)."""
        if not self.grammar_reviews or self.grammar_reviews >= GRAMMAR_REVIEW_CEILING:          # before the first reading nobody is behind; after the last one allowed there is nothing the agent can still ask for (job b710f23c: three refused calls after the ceiling)
            return []
        rows = items if items is not None else list(getattr(self, "last_items", None) or [])
        return [str(i.get("item_id")) for i in rows if self._grammar_read.get(str(i.get("item_id"))) != self._wording_key(i.get("zulu_text"))]

    def grammar_review(self, item_ids: list[str] | None = None) -> dict[str, Any]:
        """A second reader of the current Zulu: per unit, the phrases a model finds ungrammatical or too fused to say in one breath, each with a suggested rewrite.  It is an opinion, not a gate: an English-speaking
        model cannot judge all of isiZulu, so the writer decides; it costs no TTS measurement."""
        reviewer = self.grammar_reviewer if self.grammar_reviewer is not None else self.judge
        if reviewer is None or not hasattr(reviewer, "grammar"):
            return {"error": "no reviewer is configured for this run; read your own text for phrases that run together or do not parse, and use check_text"}
        submission = Path(self._episode()["dir"]) / "submission.json"
        if not submission.is_file():
            raise ValueError("submit a dub first: there is no Zulu text to review yet")
        wanted = {str(i) for i in item_ids} if item_ids else None
        asked = [i for i in read_json(submission).get("items", []) if wanted is None or str(i.get("item_id")) in wanted]
        unchanged = [str(i.get("item_id")) for i in asked if self._grammar_read.get(str(i.get("item_id"))) == self._wording_key(i.get("zulu_text"))]
        if asked and len(unchanged) == len(asked):          # every wording asked for has been read as it stands: no second reading of identical text (a sampled reviewer flags other phrases each time)
            return {"units": [], "reviewed": [], "unchanged_since_reading": unchanged, "note": "Nothing to read: the wording of these units has not changed since the reviewer read it."}
        if self.grammar_reviews >= GRAMMAR_REVIEW_CEILING:
            return {"error": f"grammar_review has answered {GRAMMAR_REVIEW_CEILING} times in this run, which is all it gives (the reviewer is a sampled model, so more readings move the target without improving the text); keep what you have"}
        self.grammar_reviews += 1
        current = {str(s["segment_id"]): str(s.get("restored_text") or s.get("source_text") or "") for s in getattr(self, "segments", None) or []}
        from .grammar_inspect import job_glossary

        native = self._episode().get("native")
        glossary = job_glossary(Path(native)) if native else {}
        units = [{"id": str(i.get("item_id")), "english": " ".join(current.get(str(x), "") for x in i.get("source_segment_ids") or []), "zulu": str(i.get("zulu_text") or ""), **({"glossary": glossary} if glossary else {})}
                 for i in asked if str(i.get("item_id")) not in unchanged]          # only the wording the reviewer has not read as it stands
        try:
            issues = reviewer.grammar(units)
            register = reviewer.register(units) if hasattr(reviewer, "register") else {}          # the same call: where the Zulu is softer than the English (quote -> reported, "you" -> impersonal, a blunt sentence dropped)
        except Exception as exc:                                              # noqa: BLE001 - an outage of the reviewer never stops the run
            return {"error": f"the reviewer could not be reached ({type(exc).__name__}); read your own text instead"}
        for u in units:
            self._grammar_read[u["id"]] = self._wording_key(u["zulu"])
        return {"units": [{"item_id": u["id"], "issues": issues.get(u["id"], []), **({"register": register[u["id"]]} if register.get(u["id"]) else {})} for u in units if issues.get(u["id"]) or register.get(u["id"])],
                "reviewed": [u["id"] for u in units],
                **({"unchanged_since_reading": unchanged} if unchanged else {}),
                "note": "Phrases a model found ungrammatical (grammar) or too fused to say in one breath (fused), with a suggested fix. 'register' lists where your Zulu is SOFTER than the English the speaker said "
                        "(shift: quote = a quotation reported, person = 'you' made impersonal, punch = a blunt sentence dropped or joined, hedge = a softener added) with the English words and a firmer way to write them: "
                        "keep the speaker's force when you fit the window, cut other content first. Apply a fix only where the listener would otherwise take a different message or lose the thread: another way of saying the same thing is no reason to change yours; 'zulu_in_real_text' on an issue counts the words it takes out and puts in, "
                        "so do not trade a form real news writes often for one it hardly writes; keep every "
                        "name, number and date as written; then check_text and re-measure the unit. A unit not listed had nothing to polish."}

    TAG_TEXT_MAX_UNITS = 6
    TAG_TEXT_MAX_SENTENCES = 12

    def tag_text(self, item_ids: list[str] | None = None, sentences: list[str] | None = None, detail: str = "alerts") -> dict[str, Any]:
        """The structure of the Zulu you wrote, read from the ZulMorph tags (zulu_tags): per sentence the alerts (who a relative clause describes, a chain of possessives, words the analyser does not read, a capital
        locative) and, with ``detail="words"``, every word's tags.  Free: no TTS.  The units come from the current submission with the English they carry, so the Zulu can be read back against it; ``sentences`` tags
        loose candidate sentences instead."""
        from . import zulu_tags

        if detail not in {"alerts", "words"}:
            detail = "alerts"
        out: dict[str, Any] = {"reading_note": zulu_tags.READING_NOTE}
        if sentences:
            if len(sentences) > self.TAG_TEXT_MAX_SENTENCES:
                return {"error": f"send at most {self.TAG_TEXT_MAX_SENTENCES} sentences in one call"}
            out["sentences"] = [r for s in sentences for r in zulu_tags.tag_text(str(s), detail=detail)]
            return out
        submission = Path(self._episode()["dir"]) / "submission.json"
        if not submission.is_file():
            raise ValueError("submit a dub first, or send sentences: there is no Zulu text to tag yet")
        items = read_json(submission).get("items", [])
        current = {str(s["segment_id"]): str(s.get("restored_text") or s.get("source_text") or "") for s in getattr(self, "segments", None) or []}
        wanted = [str(i) for i in item_ids] if item_ids else None
        chosen = [i for i in items if wanted is None or str(i.get("item_id")) in wanted]
        if len(chosen) > self.TAG_TEXT_MAX_UNITS:
            return {"error": f"name at most {self.TAG_TEXT_MAX_UNITS} units in item_ids (tags are long): tag the units you are changing"}
        units = []
        for item in chosen:
            tagged = zulu_tags.tag_text(str(item.get("zulu_text") or ""), detail=detail)
            units.append({"item_id": str(item.get("item_id")), "english": " ".join(current.get(str(x), "") for x in item.get("source_segment_ids") or []),
                          "sentences": tagged if detail == "words" else [t for t in tagged if t["alerts"]], "sentence_count": len(tagged)})
        out["units"] = units
        out["note"] = ("Alerts only (sentences with none are left out); ask for detail=\"words\" with item_ids for the tags of every word. Read each Zulu sentence back into English from the tags and compare "
                       "it with the unit's English: a clause the English does not have, or a relative clause on the wrong noun, is a defect even when every word parses.")
        return out

    def list_foreign_words(self) -> dict[str, Any]:
        """English words that the current Zulu keeps and that the speaker says in the source audio: the ones worth checking."""
        self.foreign_words_listed = True
        result = self._foreign_candidates()
        for item in result.get("words", []):
            self._ledger("shown", item["word"], "listed by list_foreign_words")
        return result

    def _foreign_candidates(self, *, with_known: bool = False) -> dict[str, Any]:
        from .pronunciation_lab import GUARANTEED_TRIES_PER_WORD, candidate_words
        from .pronunciation_search import looks_isizulu

        submission = Path(self._episode()["dir"]) / "submission.json"
        if not submission.is_file():
            raise ValueError("submit a dub first: there is no Zulu text to look through yet")
        texts = [str(i.get("zulu_text") or "") for i in read_json(submission).get("items", [])]
        named: list[dict[str, str]] = []
        if self.judge is not None and hasattr(self.judge, "foreign_words"):
            try:
                named = self.judge.foreign_words(texts)          # the English words a model reads out of the Zulu, whatever their spelling
            except Exception:                                    # an outage leaves the rule-based sweep, never an empty list
                named = []
        found = candidate_words(texts, self._lab().transcript, looks_isizulu=looks_isizulu, exclude=set() if with_known else self._known_readings(), named=named,
                                ordinary_zulu=self._ordinary_zulu)
        found = self._measured_weakest_first(found)
        return {"words": found, "note": "Loanwords first: an entry with zulu_word has an everyday Zulu word; write that word in the text instead of keeping the "
                                         "English one, unless it would change what the speaker said. Check with the lab only the English words you keep. "
                                         "Never glue a Zulu prefix onto an English word the speaker says as it is. Names and initialisms (is_name) are "
                                         "here too: the speaker's sounds are the reading to match. as_written is how close the voice is now, weakest first; "
                                         "a name already close (an isiZulu name, say) needs nothing.",
                "tries_per_word": f"every word can be tried {GUARANTEED_TRIES_PER_WORD} times; a 4th and 5th come from a shared pool, {self._lab().shared_extra_tries_left} left",
                "shared_extra_tries_left": self._lab().shared_extra_tries_left}

    def _measured_weakest_first(self, found: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Every word the lab may be asked about, measured as the Zulu writes it against the speaker's sounds in the source audio, weakest first.

        The speaker's audio is the baseline: ``as_written`` is how far the voice's reading is from it.  Until now only the six words the reminder showed
        were measured, in list order, so a name that sat late in the list ("Heidi", "Western Cape High Court") was never looked at, and names and
        initialisms were not listed at all.  One clip of the voice per word (no try is spent), at most WORDS_MEASURED of them; a word that cannot
        be measured goes last, never missing."""
        from .pronunciation_ledger import problems_of

        for entry in found[:WORDS_MEASURED]:
            try:
                measured = self._lab().as_written(entry["word"])
            except Exception:
                measured = None
            if measured and measured.get("reference_warning"):
                entry["as_written"] = {"closeness": None, "reference_unreliable": measured["reference_warning"]}          # a score against the wrong sounds says nothing
                self._ledger("shown", entry["word"], "measured as written, in the word list: the speaker's sounds do not fit the word")
            elif measured:
                entry["as_written"] = {"closeness": measured.get("closeness"), "problems": problems_of(measured),
                                       **({"reference": "a standard South African English voice, not the speaker (their audio was too fast to decode)"} if measured.get("reference_note") else {})}
                self._ledger("shown", entry["word"], "measured as written, in the word list", closeness=measured.get("closeness"), problems=problems_of(measured))
        return sorted(found, key=lambda e: (e.get("as_written", {}).get("closeness") is None, (e.get("as_written") or {}).get("closeness") or 0))

    def try_pronunciation(self, word: str, spellings: list[str]) -> dict[str, Any]:
        """Hear what the Zulu voice does with up to three spellings of ``word`` and how they differ from the speaker's sounds."""
        from .pronunciation_lab import PronunciationBudgetExhausted

        try:
            self._sync_lab_context()
            result = self._lab().try_spellings(word, spellings)
            self._ledger("tried", word, spellings)
            return result
        except PronunciationBudgetExhausted as exc:
            raise BudgetExhausted(str(exc)) from exc

    def suggest_spellings(self, word: str) -> dict[str, Any]:
        """Spellings of ``word`` worked out from the speaker's sounds and what this voice turns letters into (counts as one try)."""
        from .pronunciation_lab import PronunciationBudgetExhausted

        try:
            self._sync_lab_context()
            result = self._lab().suggest_spellings(word)
            self._ledger("tried", word, ["suggest_spellings"])
            return result
        except PronunciationBudgetExhausted as exc:
            raise BudgetExhausted(str(exc)) from exc

    def _loan_phones(self, word: str) -> list[str]:
        """The dictionary's sounds for the English part of ``word`` (CMUdict, then the guesser for a word it lacks): the same sounds the pronunciation rules start from.
        Empty when there are none.  No recogniser and no voice is asked."""
        from .english_sounds import EnglishSounds, g2p_guesser
        from .interpreter import Interpreter
        from .pronunciation_lab import without_prefix, written_prefix

        if getattr(self, "_loan_interpreter", None) is None:
            sounds = EnglishSounds.load(Path(self.store.root).parent / "resources" / "cmudict" / "cmudict.dict")
            if sounds is None:                                        # no dictionary on this machine: no sounds
                return []
            sounds.guesser = g2p_guesser()
            self._loan_interpreter = Interpreter(sounds, {}, None, {})
        stem = without_prefix(word.split("-")[-1], written_prefix(word))
        reading = self._loan_interpreter.main_reading(stem)
        return list(reading["phones"]) if reading else []

    def create_loanword(self, word: str) -> dict[str, Any]:
        """Zulu words made for an English word that has none, by the loan rules (``loan_adapt``: each English sound to the letters Zulu writes it with, open syllables,
        a vowel inserted where Zulu has no cluster and at the end) from the dictionary's sounds, the way the pronunciation rules work.  Nothing is listened to, spoken
        or scored: the forms come back with what each changes from the most typical, and the agent chooses."""
        from . import loan_adapt

        phones = self._loan_phones(word)
        if not phones:
            return {"word": word, "error": "the dictionary has no sounds for this word, so there is nothing to build a Zulu word from: keep the English word as the speaker says it"}
        rows = [{"zulu_word": c["stem"], "with_i": c["with_i"], "syllables": c["syllables"], "changes_from_the_most_typical": c["choices"]}
                for c in loan_adapt.adapt(phones, limit=5)]
        made = self.__dict__.setdefault("_loans", {})
        for row in rows:
            made.setdefault(word, set()).add(row["zulu_word"])
        return {"word": word, "dictionary_sounds": " ".join(phones), "zulu_words": rows,
                "how_these_were_made": "the dictionary's sounds rebuilt in Zulu syllables: English p/t/k/b written ph/th/kh/bh, vowels reduced to a e i o u, a vowel "
                                       "inserted where Zulu has no cluster (u after a labial or velar, i after the others) and at the end of the word; the first "
                                       "is the most typical, the others change one choice each (see changes_from_the_most_typical)",
                "next": "choose one, write it in the Zulu text where the English word stands, with the noun prefix the sentence needs (i-, isi-, ama-, u-), "
                        "then call use_loanword so later clips use the same word"}

    def use_loanword(self, word: str, zulu_word: str) -> dict[str, Any]:
        """Remember the Zulu word chosen for an English word, for every later clip.  The agent writes it in the Zulu text itself."""
        from .created_loanwords import path_for, remember

        episode = self._episode()
        made = self.__dict__.setdefault("_loans", {}).get(word, set())
        if zulu_word not in made:
            # the form with its noun prefix (iphurovideni, isayensi) is the word made (phurovideni, sayensi): the prefix is the sentence's
            stem = next((m for m in made if zulu_word.casefold().endswith(m.casefold()) and 0 < len(zulu_word) - len(m) <= 4), None)
            if stem is None:
                raise ValueError(f"create {zulu_word!r} for {word!r} with create_loanword before using it")
            zulu_word = stem
        entry = self.store.load_corpus()["clips"][episode["clip_id"]]
        if not self._attested(zulu_word):                      # the default for a word nobody writes is to keep the English as the speaker says it
            self._ledger("used", word, zulu_word)
            return {"ok": True, "remembered": False, "word": word, "zulu_word": zulu_word,
                    "note": f"{zulu_word!r} is not written anywhere in real isiZulu text (corpus_count 0), so it is not remembered for later clips. Keep {word!r} as the "
                            "speaker says it unless you find an attested form with attested_zulu."}
        remember(path_for(Path(self.store.root).parent), word, zulu_word, job_id=str(entry["job_id"]),
                 note=f"made by the loan rules from the dictionary's sounds {' '.join(self._loan_phones(word))}")
        self._ledger("used", word, zulu_word)
        return {"ok": True, "word": word, "zulu_word": zulu_word,
                "note": f"remembered for later clips. Write {zulu_word!r} in the Zulu text where {word!r} stands, with the noun prefix the sentence needs "
                        "(i-, isi-, ama-, u-), then re-measure and resubmit the units you change. A created word is Zulu text: the captions show it and the "
                        "voice reads it as Zulu, so it needs no respelling."}

    def _refuse_unsound_choice(self, lab: Any, word: str, spelling: str, tried: dict[str, Any]) -> None:
        """A closeness score can reward a reading that is plainly worse: prod-56 chose "Nyuz" for News (the voice then says only "n"), "E" for AI (the voice
        says nothing), "Rhamaphosa" for Ramaphosa (the voice says "hamaposa") and "Ey En Si" for ANC at 0.683 against 0.70 as written, and saved them for later clips.
        A reading is refused when the voice says less than 60% of the reference's sounds, or does not beat the word as it is written."""
        reference, said = list(lab.source(word).get("phones") or []), str(tried.get("voice_sounds") or "").split()
        if reference and len(said) < 0.6 * len(reference):
            raise ValueError(f"with {spelling!r} the voice says only [{' '.join(said)}] of the reference [{' '.join(reference)}]: it loses sounds, so it is not a reading of "
                             f"{word!r}. Choose a spelling that keeps them, or leave the word as it is written (note_pronunciation kept_as_is).")
        try:
            written = lab.as_written(word)
        except Exception:
            written = None
        if (spelling.casefold() != word.casefold() and written and written.get("closeness") is not None
                and float(tried["closeness"]) <= float(written["closeness"])):
            raise ValueError(f"{spelling!r} measures {tried['closeness']}, no closer than {word!r} as it is written ({written['closeness']}): leave the word as it is "
                             "written (note_pronunciation kept_as_is, citing the tries) or find a spelling that is closer.")

    def use_pronunciation(self, word: str, spelling: str) -> dict[str, Any]:
        """Make ``spelling`` the way ``word`` is spoken: in your own measurements now, in the render, and in the shared memory for later clips."""
        from . import dub_pronunciation
        from .pronunciation_memory import memory_path, remember

        lab, episode = self._lab(), self._episode()
        if self._ordinary_zulu(word):
            raise ValueError(f"{word!r} is ordinary isiZulu (real Zulu text writes it this way): the Zulu voice reads it natively, so it is not respelled to sound like "
                             "English. Leave it as it is written (note_pronunciation kept_as_is).")
        tried = lab.tried.get(word, {}).get(spelling)
        if tried is None:
            raise ValueError(f"try {spelling!r} for {word!r} with try_pronunciation before using it")
        self._refuse_unsound_choice(lab, word, spelling, tried)
        if tried.get("lost_in_its_sentence") and (word, spelling) not in self._lost_sound_warned:
            self._lost_sound_warned.add((word, spelling))       # said once: choosing it again after this is the agent's decision
            raise ValueError(
                f"in the sentence {word!r} is spoken in, the voice loses {' '.join(tried['lost_in_its_sentence'])} with {spelling!r} (it says "
                f"{tried.get('said_in_its_sentence')!r}; the speaker says {' '.join(lab.source(word)['phones'])!r}), so it will sound different in the video "
                "than in the lab. Try letters that keep the sound, then choose; if you still want this spelling, call use_pronunciation again.")
        # A reading respells the English word, not the Zulu grammar around it: the prefix glued on in the text ("we" of "weScience", the possessive
        # that makes "minister of science") stays on the spoken form even when the spelling tried was only the English part.
        from .pronunciation_lab import written_prefix

        prefix, tried_spelling = written_prefix(word), spelling
        if prefix and not spelling.casefold().startswith(prefix.casefold()):
            spelling = prefix + spelling
        if lab.source(word).get("reference_warning"):
            raise ValueError(
                f"{lab.source(word)['reference_warning']}. Keep {word!r} as the Zulu writes it (note_pronunciation kept_as_is, citing this); a reading "
                "matched to those sounds would not make it sound right and would be saved for later clips.")
        from .pronunciation_memory import beaten_by_saved, saved as saved_reading

        held = saved_reading(memory_path(Path(self.store.root).parent), word, lab.voice)
        if beaten_by_saved(held, spelling, float(tried["closeness"])):
            raise ValueError(
                f"the shared memory already holds {held['tts_text']!r} for {word!r}, which measured closer to the speaker (closeness {held['closeness']}; "
                f"{tried_spelling!r} measures {tried['closeness']}), and the render uses saved readings. Measure {held['tts_text']!r} here with "
                f"try_pronunciation and choose between them, or find a spelling that beats it.")
        clip_dir = Path(self.store.clip_dir(episode["clip_id"]))
        lexicon_path = clip_dir / "native_dub" / "pronunciation_names.json"
        lexicon = read_json(lexicon_path) if lexicon_path.is_file() else {"schema": "mathula-names-lexicon-v1", "voice": lab.voice, "entries": []}
        lexicon["entries"] = [e for e in lexicon.get("entries", []) if str(e.get("display_text", "")).casefold() != word.casefold()]
        lexicon["entries"].append({"display_text": word, "tts_text": spelling, "kind": "english_code_switch", "confidence": 0.7,
                                   "source": "agent-pronunciation", "closeness": tried["closeness"]})
        lexicon_path.parent.mkdir(parents=True, exist_ok=True)
        lexicon_path.write_text(json.dumps(lexicon, ensure_ascii=False, indent=1), encoding="utf-8")
        dub_pronunciation._REGISTERED.discard(str(clip_dir))                 # measure from now on with the new reading
        self.pronunciation_root = dub_pronunciation.register_clip_pronunciation(self.store, episode["clip_id"])
        self._readings_changed += 1
        entry = self.store.load_corpus()["clips"][episode["clip_id"]]
        remember(memory_path(Path(self.store.root).parent), word, spelling, source="agent", voice=lab.voice, job_id=str(entry["job_id"]),
                 kind="english_code_switch", note=f"chosen by the agent with the lab; closeness {tried['closeness']}; voice sounds {tried['voice_sounds']}",
                 closeness=float(tried["closeness"]))
        choice = {"word": word, "spelling": spelling, "closeness": tried["closeness"], "speaker_sounds": " ".join(lab.source(word)["phones"]),
                  "voice_sounds": tried["voice_sounds"]}
        self.pronunciation_choices = [c for c in self.pronunciation_choices if c["word"] != word] + [choice]
        self._ledger("used", word, spelling, tried["closeness"])
        kept = f" The Zulu prefix {prefix!r} stays on it: the spoken form is {spelling!r}." if spelling != tried_spelling else ""
        return {"ok": True, **choice, "note": "your measurements and the render now use this reading wherever the word is written." + kept + " Keep the WORD in the text: never type the spelling into it (the voice respells the word when it speaks it, and the text is what the captions show). Re-measure any unit that contains the word."}

    def measure_tts(
        self, text: str, start_ms: int, end_ms: int, next_start_ms: int | None = None,
        speaker_id: str = "SPEAKER_00", source_text: str = "",
    ) -> dict[str, Any]:
        remaining = self._spend(1)
        result = measure_text_fit(
            self.tts, text=text, start_ms=start_ms, end_ms=end_ms, next_start_ms=next_start_ms,
            speaker_id=speaker_id, source_text=source_text,
            output_root=self._measure_dir(),
            voice_info=pick_voice_info(self.voices, speaker_id, start_ms, end_ms, self.segments),
            pronunciation_root=self.pronunciation_root,
        )
        result = self._present(result, start_ms=start_ms)
        result.update(length_gap(text, result))
        self._add_fit_hint(result)
        self._add_pace_vs_source(text, start_ms, end_ms, result)
        self._add_fit_plan(text, start_ms, end_ms, result)
        result["tts_budget_remaining"] = remaining
        self._learn_duration(text, pick_voice_info(self.voices, speaker_id, start_ms, end_ms, self.segments), result)
        self._show_omnivoice_estimate(text, speaker_id, start_ms, end_ms, result)
        return result

    # -- the duration model: a free estimate of how long the voice takes, learned from every measurement -----------------------------------------------------------
    ESTIMATE_NOTE = ("an estimate from the text alone (for the OmniVoice voice: the text's weight at the pace of the unit's own reference clip; otherwise per voice, learned from every duration "
                     "measured so far): it is not a measurement and it cannot confirm a fit (the bar is tighter than its error). Use it to leave out the candidates that are far from their window "
                     "and to send the rest to measure_tts_batch.")
    ESTIMATE_MAX = 40
    RUN_CORRECTION_MIN_SAMPLES = 3         # measurements of one voice in this run before its estimates are corrected by how this run's measurements compare

    def _duration_state(self) -> dict[str, Any]:
        if "_duration" not in self.__dict__:
            from . import duration_model

            work = Path(self.store.root).parent
            try:
                model = duration_model.load(work)
            except Exception:  # noqa: BLE001 - a missing or unreadable model means no estimates, never a failed run
                model = {}
            self.__dict__["_duration"] = {"work": work, "model": model, "ratios": {}, "seen": 0}
        return self.__dict__["_duration"]

    def _voice_of(self, voice_info: Any) -> tuple[str, float]:
        from . import duration_model

        voice = str((voice_info or {}).get("selected_voice") or getattr(self.tts, "default_voice", "") or "")
        return voice, duration_model.rate_of(voice_info)

    def _estimate_ms(self, voice_info: Any, text: str) -> dict[str, Any] | None:
        """The model's estimate for a text, corrected by this run's own measurements of the voice once there are RUN_CORRECTION_MIN_SAMPLES of them."""
        from . import duration_model

        state = self._duration_state()
        voice, rate = self._voice_of(voice_info)
        if not state["model"] or not voice:
            return None
        found = duration_model.predict(state["model"], voice=voice, text=text, rate_pct=rate)
        if not found:
            return None
        ratios = sorted(state["ratios"].get(voice, []))
        if len(ratios) >= self.RUN_CORRECTION_MIN_SAMPLES:
            factor = min(1.25, max(0.8, ratios[len(ratios) // 2]))
            found["run_correction"] = round(factor, 3)
            found["predicted_ms"] = int(round(found["predicted_ms"] * factor))
        return found

    OMNIVOICE_BAND_PCT = 10.0          # the PRIOR for the estimate's error band, used until OMNIVOICE_BAND_MIN_PAIRS real pairs exist; after that the band is learned (see _omnivoice_band_pct)
    OMNIVOICE_BAND_MIN_PAIRS = 20
    OMNIVOICE_BAND_WINDOW = 300        # the most recent pairs the band is read from, so it follows the estimator as the reference clips and the model change
    OMNIVOICE_BAND_FLOOR_PCT = 3.0
    OMNIVOICE_PAIRS = "omnivoice_estimates.jsonl"

    def _omnivoice_guide(self, segments: list[dict[str, Any]]) -> dict[str, int]:
        """segment_id -> the Zulu length (characters, to the nearest 5) that fills the segment's window at the pace of its own reference clip; empty when the voice is not OmniVoice."""
        try:
            backend = self.tts
        except Exception:  # noqa: BLE001 - a voice that cannot be built yet (no credentials) just means no OmniVoice guide: open_clip must not fail on it
            return {}
        if not hasattr(backend, "reference_for"):
            return {}
        from . import omnivoice_duration as od

        guide: dict[str, int] = {}
        for s in segments:
            try:
                seg_group = {"speaker_id": s.get("speaker_id"), "start_ms": s["start_ms"], "source_end_ms": s["end_ms"]}
                reference = backend.reference_for(seg_group, self.pronunciation_root)
                speed = backend.unit_speed(seg_group, self.pronunciation_root) if hasattr(backend, "unit_speed") else backend.speed
                seconds = (int(s["end_ms"]) - int(s["start_ms"])) / 1000
                guide[str(s["segment_id"])] = max(5, int(round(od.chars_to_fill(seconds, reference.text, reference.seconds, speed) / 5)) * 5)
            except Exception:  # noqa: BLE001 - a segment with no usable reference just gets no guide
                continue
        return guide

    def _omnivoice_pairs_path(self) -> Path:
        return Path(self.store.root).parent / self.OMNIVOICE_PAIRS

    def _record_estimate_pair(self, estimated_ms: int, measured_ms: int, **context: Any) -> None:
        """One real measurement beside the RAW free estimate made for the same text (omnivoice_calibration corrects it when it is read, so a better fit improves every pair already recorded), with what
        a later fit can condition on (the job, the window, the characters).  Best effort, never a failed measurement."""
        try:
            path = self._omnivoice_pairs_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"estimated_ms": int(estimated_ms), "measured_ms": int(measured_ms), **{k: v for k, v in context.items() if v is not None}}) + "\n")
        except Exception:  # noqa: BLE001
            return

    def _job_key(self) -> str | None:
        """The clip this workbench has open: the pairs of one clip are what its own line is fitted on."""
        episode = getattr(self, "episode", None)
        return str(episode.get("clip_id")) if isinstance(episode, dict) and episode.get("clip_id") else None

    def _calibration_state(self) -> tuple[Any, dict[str, float]]:
        """(the correction for this job's raw estimates, its error band) from the ledger of pairs, read again only when the ledger has grown."""
        from . import omnivoice_calibration as cal

        try:
            path = self._omnivoice_pairs_path()
            size = path.stat().st_size if path.exists() else 0
        except Exception:  # noqa: BLE001 - no store, no ledger: the prior
            path, size = None, -1
        cache = self.__dict__.get("_calibration_cache")
        key = (str(path), size, self._job_key())
        if cache and cache[0] == key:
            return cache[1], cache[2]
        pairs = cal.read_pairs(path, cal.WINDOW * 4) if path is not None and size > 0 else []
        calibration = cal.fit(pairs, self._job_key())
        bands = cal.band(calibration, pairs, self._job_key())
        self.__dict__["_calibration_cache"] = (key, calibration, bands)
        return calibration, bands

    def _omnivoice_band_pct(self, window_ms: int | float | None = None) -> float:
        """The band nine in ten corrected estimates fall inside (omnivoice_calibration.band), as a percent of the window: a unit under five seconds has its band in seconds (half a second is half of a
        one-second unit and nothing of a minute-long one).  With no window, the percent of the longer units.  The priors until there are pairs."""
        from . import omnivoice_calibration as cal

        _, bands = self._calibration_state()
        if window_ms is None or window_ms <= 0:
            return float(bands["long_pct"])
        return round(cal.band_ms(bands, window_ms) / window_ms * 100.0, 1)

    def _omnivoice_ms(self, text: str, speaker_id: str, start_ms: int, end_ms: int) -> int | None:
        """OmniVoice's free estimate of this text's length: the formula from its reference clip's pace (omnivoice_duration), corrected by the line fitted on the measurements so far (omnivoice_calibration);
        None when the voice is not OmniVoice."""
        raw = self._omnivoice_raw_ms(text, speaker_id, start_ms, end_ms)
        if raw is None:
            return None
        return self._calibration_state()[0].ms(raw)

    def _omnivoice_raw_ms(self, text: str, speaker_id: str, start_ms: int, end_ms: int) -> int | None:
        """The formula's own estimate of this text's natural length, from the pace of its reference clip (see omnivoice_duration), before any correction; None when the voice is not OmniVoice."""
        estimator = getattr(self.tts, "estimate_seconds", None)
        if estimator is None:
            return None
        from .dub_fit import _group

        group = _group(item_id="estimate", speaker_id=speaker_id, start_ms=start_ms, end_ms=end_ms, source_text="")
        group["parts"] = [{"type": "text", "segment_id": "estimate_seg", "text": text}]
        info = pick_voice_info(self.voices, speaker_id, start_ms, end_ms, self.segments) or {"selected_voice": getattr(self.tts, "default_voice", "")}
        try:
            return int(round(estimator(group, info, self.pronunciation_root) * 1000))
        except Exception:  # noqa: BLE001 - no reference clip or an unreadable corpus means no estimate, never a failed measurement
            return None

    def _show_omnivoice_estimate(self, text: str, speaker_id: str, start_ms: int, end_ms: int, result: dict[str, Any]) -> None:
        """A real OmniVoice measurement is kept beside what the formula said (the pair calibrates check_texts and timeline_fit); the agent is not shown the estimate: it works the length out itself (open_clip: length_formula)."""
        raw = self._omnivoice_raw_ms(text, speaker_id, start_ms, end_ms)
        measured = int(result.get("measured_ms") or 0)
        if raw and measured > 0 and not self._estimating():          # a computed length teaches the calibration nothing
            calibration, _ = self._calibration_state()
            estimated = calibration.ms(raw)
            self._record_estimate_pair(raw, measured, job=self._job_key(), window_ms=int(end_ms) - int(start_ms), chars=len(str(text or "")), speaker=str(speaker_id or ""))

    def _learn_duration(self, text: str, voice_info: Any, result: dict[str, Any]) -> None:
        """A real measurement: show the agent how its estimate did, keep it in the ledger for the next fit, and let this run's estimates lean on it."""
        from . import duration_model

        if hasattr(self.tts, "estimate_seconds"):          # OmniVoice: its estimate is a formula of the reference's pace, not a model fitted to Azure measurements
            return
        try:
            measured = int(result.get("measured_ms") or 0)
            voice, rate = self._voice_of(voice_info)
            if measured <= 0 or not voice:
                return
            state = self._duration_state()
            raw = duration_model.predict(state["model"], voice=voice, text=text, rate_pct=rate) if state["model"] else None
            if raw and raw["predicted_ms"] > 0:
                state["ratios"].setdefault(voice, []).append(measured / raw["predicted_ms"])
                result["estimated_ms"] = raw["predicted_ms"]
                result["estimate_off_pct"] = round((raw["predicted_ms"] - measured) / measured * 100.0, 1)
            duration_model.record(state["work"], voice=voice, text=text, measured_ms=measured, rate_pct=rate, source="measure")
        except Exception:  # noqa: BLE001 - learning must never fail a measurement
            return

    def estimate_fit(self, requests: list[dict[str, Any]]) -> dict[str, Any]:
        """Free (no TTS, no budget): for up to 40 candidate texts, the voice's estimated duration against the source window, with the error band of the estimate."""
        if not 1 <= len(requests) <= self.ESTIMATE_MAX:
            raise ValueError(f"send between 1 and {self.ESTIMATE_MAX} requests (you sent {len(requests)})")
        results = []
        for request in requests:
            start, end = int(request["start_ms"]), int(request["end_ms"])
            if end <= start:
                raise ValueError("end_ms must be greater than start_ms")
            omni = self._omnivoice_ms(str(request.get("text") or ""), str(request.get("speaker_id") or "SPEAKER_00"), start, end)
            if omni is not None:                          # OmniVoice: the formula from the reference clip's pace, with the band it showed on a whole job
                window = end - start
                gap = (omni - window) / window * 100.0
                band = self._omnivoice_band_pct(window)
                row = {"estimated_ms": omni, "window_ms": window, "estimated_gap_pct": round(gap, 1), "band_pct": band,
                       "reading": ("inside the estimate's error band: worth a measurement" if abs(gap) <= band
                                   else f"probably {'over' if gap > 0 else 'short of'} the window by more than the band")}
                planned = {"measured_ms": omni}                      # the free estimate stands in for a measurement: the agent iterates on estimates, so the pace and the plan must be here too
                self._add_pace_vs_source(str(request.get("text") or ""), start, end, planned)
                self._add_fit_plan(str(request.get("text") or ""), start, end, planned)
                row.update({k: planned[k] for k in ("pace_vs_source", "fit_plan") if k in planned})
                results.append(row)
                continue
            info = pick_voice_info(self.voices, request.get("speaker_id"), start, end, self.segments)
            found = self._estimate_ms(info, str(request.get("text") or ""))
            if not found:
                results.append({"available": False, "note": "no duration model is fitted yet for this voice: measure it"})
                continue
            window = end - start
            gap = (found["predicted_ms"] - window) / window * 100.0
            band = float(found["band_pct"])
            reading = ("inside the estimate's error band: worth a measurement" if abs(gap) <= band
                       else f"probably {'over' if gap > 0 else 'short of'} the window by more than the band")
            results.append({"estimated_ms": found["predicted_ms"], "window_ms": window, "estimated_gap_pct": round(gap, 1), "band_pct": band,
                            "reading": reading, **({"run_correction": found["run_correction"]} if "run_correction" in found else {})})
        return {"results": results, "typical_error_pct": next((r.get("band_pct") for r in results if r.get("band_pct")), None), "note": self.ESTIMATE_NOTE}

    TIMELINE_MAX = 60
    TIMELINE_MIN_GAP_MS = 300          # the least silence between two units that run into each other (as the renderer keeps)
    TIMELINE_LATE_MS = 400             # a sentence starting this much after its source onset is late enough to matter

    def _measured_ms(self, text: str, speaker_id: str, start_ms: int, end_ms: int) -> int | None:
        """The length of the take of this text that the voice already has (the finish's own cache: the same text, reference, pace and seeds), in ms, or None.  Not a new measurement: when the take is not
        in the cache the voice would speak it, so the call is only made where a finish has just made the unit (a repair run's own units)."""
        speak = getattr(self.tts, "speak", None)
        plan = getattr(self.tts, "plan", None)
        if speak is None or plan is None:
            return None
        from .dub_fit import _group

        group = _group(item_id="measure", speaker_id=speaker_id, start_ms=start_ms, end_ms=end_ms, source_text="")
        group["parts"] = [{"type": "text", "segment_id": "measure_seg", "text": text}]
        info = pick_voice_info(self.voices, speaker_id, start_ms, end_ms, self.segments) or {"selected_voice": getattr(self.tts, "default_voice", "")}
        try:
            from .voice_estimator import real_voice

            with real_voice(self.tts):          # the take the finish made, not a computed length
                spans, gaps = plan(group, info, self.pronunciation_root)
                audio, rate, *_ = speak(group, spans, gaps, self.pronunciation_root)
            return int(round(len(audio) / rate * 1000))
        except Exception:  # noqa: BLE001 - no take, no voice, no reference: the formula answers
            return None

    def _text_ms(self, text: str, speaker_id: str, start_ms: int, end_ms: int) -> tuple[int | None, float | None]:
        """The free estimate of a text's length and its error band: OmniVoice's formula when that is the voice, else the Azure duration model; (None, None) when there is none."""
        omni = self._omnivoice_ms(text, speaker_id, start_ms, end_ms)
        if omni is not None:
            return omni, self._omnivoice_band_pct(end_ms - start_ms)
        found = self._estimate_ms(pick_voice_info(self.voices, speaker_id, start_ms, end_ms, self.segments), text)
        return (found["predicted_ms"], float(found["band_pct"])) if found else (None, None)

    WEIGHT_CHECK_NOTE = ("Your own count of each unit's weight (a letter 1.0, a space 0.2, a punctuation mark 0.5, a digit 3.5) against what the voice's rule gives that text, so a miscount shows before it moves a unit by seconds: "
                         "the reading says whether your count is within 1% and, if not, which way it is off and roughly how far (1-3%, 3-10%, more). The true weight is not given: count that wording again, letter by letter. It checks your arithmetic; it does not choose your words, and the length is still worked from your count.")

    def _is_omnivoice(self) -> bool:
        """Whether the voice is OmniVoice (it has the length formula); False when no voice is loaded."""
        try:
            return getattr(self.tts, "estimate_seconds", None) is not None
        except Exception:  # noqa: BLE001 - no voice, no formula
            return False

    def _weight_row(self, label: str, text: Any, count: Any) -> dict[str, Any]:
        """One unit's count against the true weight of its text (omnivoice_duration.weight): the check on the agent's own arithmetic."""
        from . import omnivoice_duration as od

        actual = od.weight(str(text or ""))
        try:
            counted = float(count)
        except (TypeError, ValueError):
            return {"unit": label, "problem": "weight_count must be a number"}
        if actual <= 0:
            return {"unit": label, "problem": "the text has no weight"}
        off = (counted - actual) / actual * 100.0
        size = abs(off)
        if size <= 1.0:
            reading = "counted right (within 1%)"
        else:                      # direction and a coarse size only: the true weight is never given back, or the agent would copy it instead of counting
            band = "1-3%" if size <= 3.0 else "3-10%" if size <= 10.0 else "more than 10%"
            reading = f"counted too {'high' if off > 0 else 'low'} by {band}: count that wording again, letter by letter"
        return {"unit": label, "your_count": round(counted, 1), "within_1pct": size <= 1.0, "reading": reading}

    def _weight_check(self, items: list[dict[str, Any]], counts: dict[str, Any], sent_ids: list[str]) -> dict[str, Any]:
        """The weight counts the agent sent with the units of this submit, against the true weights; the units it sent without a count are named.  Empty when the voice is not OmniVoice."""
        if not self._is_omnivoice():
            return {}
        rows: list[dict[str, Any]] = []
        missing: list[str] = []
        for item in items:
            label = str(item.get("item_id"))
            if label not in sent_ids:
                continue
            if label in counts:
                rows.append(self._weight_row(label, item.get("zulu_text"), counts[label]))
            else:
                missing.append(label)
        found: dict[str, Any] = {}
        if rows:
            found["units"] = rows
        if missing:
            found["no_count"] = missing
        if found:
            found["note"] = self.WEIGHT_CHECK_NOTE
        return found

    def _ms_from_weight(self, count: Any, speaker_id: str, start_ms: int, end_ms: int) -> int | None:
        """The length the voice's formula gives for the agent's own weight count (omnivoice_duration: the reference's pace, the short-output lift, the 0.93 of the dub's speech, 0.2 s of padding, the speaker's stretch); None without a count or a reference."""
        from . import omnivoice_duration as od
        from .dub_fit import _group

        try:
            counted = float(count)
            if counted <= 0:
                return None
            if self._estimating() and (rate := self._voice_rate(speaker_id, start_ms, end_ms)):          # the same rate the computed lengths use
                return int(round((counted / rate + od.EDGE_PAD_S) * 1000))
            group = _group(item_id="estimate", speaker_id=speaker_id, start_ms=start_ms, end_ms=end_ms, source_text="")
            reference = self.tts.reference_for(group, self.pronunciation_root)
            speed = self.tts.unit_speed(group, self.pronunciation_root)
            pace = od.seconds_per_weight(reference.text, reference.seconds)
            tokens = counted * pace / (speed if speed > 0 else 1.0) * od.FPS
            if 0 < tokens < od.LOW_TOKENS:
                tokens = od.LOW_TOKENS * (tokens / od.LOW_TOKENS) ** od.ALPHA
            seconds = od.SPEECH_FACTOR * tokens / od.FPS + od.EDGE_PAD_S
            stretch = self.tts._unit_stretch(group)
            if stretch != 1.0:
                seconds += (seconds - od.EDGE_PAD_S) * (stretch - 1.0)
            return int(round(seconds * 1000))
        except Exception:  # noqa: BLE001 - no reference clip or an unreadable count means no layout for this item, never a failed call
            return None

    SENTENCE_PLAN_UNITS = 12
    SENTENCE_PLAN_NOTE = ("Each unit laid out the way the render places it, from YOUR weight count of each sentence (no synthesis): a sentence starts where the English phrase it answers begins (at its earliest 0.45 s after the "
                          "sentence before it ends, and at most 1.4 s after it), so a sentence that ends early leaves a silence over the speaker's talking (dead_air, with the weight to add to that sentence) and one that ends late pushes "
                          "the next one late (late, with the weight to cut). Settle every sentence here before you measure; the measurement then confirms the unit once.")

    def _speech_seconds_from_weight(self, count: Any, speaker_id: str, start_ms: int, end_ms: int) -> float | None:
        """The seconds of speech the voice's formula gives for a weight count (_ms_from_weight without its 0.2 s edge padding); None without a count or a reference."""
        from . import omnivoice_duration as od

        ms = self._ms_from_weight(count, speaker_id, start_ms, end_ms)
        return None if ms is None else max(0.05, ms / 1000.0 - od.EDGE_PAD_S)

    def sentence_plan(self, units: list[dict[str, Any]]) -> dict[str, Any]:
        """Free (no TTS): the placed view of a draft before it is spoken.  Each unit is {item_id?, start_ms, end_ms, speaker_id?, sentences: [{text, weight_count}]}; the sentences are laid out as the render places them
        (block_sync: a sentence starts where the English phrase it answers begins) with lengths from the agent's own weight counts, and the dead air over the English speaker's talking and the late sentences are named
        with the weight to add or cut.  Shown, never a gate."""
        if not self._is_omnivoice() or not hasattr(self.tts, "block_targets"):
            return {"error": "this voice does not place sentences by the English phrases"}
        if not 1 <= len(units) <= self.SENTENCE_PLAN_UNITS:
            raise ValueError(f"send between 1 and {self.SENTENCE_PLAN_UNITS} units (you sent {len(units)})")
        from . import placed_view
        from . import speech_density as sd
        from .comma_check import _window
        from .dub_fit import _group

        refined = self.tts.bank_for(self.pronunciation_root).refined_words()
        ordered = sorted(self.segments, key=lambda s: int(s["start_ms"]))
        rows: list[dict[str, Any]] = []
        for unit in units:
            start, end = int(unit["start_ms"]), int(unit["end_ms"])
            if end <= start:
                raise ValueError("end_ms must be greater than start_ms")
            covering = next((s for s in ordered if int(s["start_ms"]) <= start < int(s["end_ms"])), None)
            speaker = str(unit.get("speaker_id") or (covering or {}).get("speaker_id") or "SPEAKER_00")
            sentences = [dict(s) for s in unit.get("sentences") or []]
            label = str(unit.get("item_id") or f"{start}-{end}")
            if not 1 <= len(sentences) <= 30:
                raise ValueError("send between 1 and 30 sentences per unit")
            texts = [str(s.get("text") or "") for s in sentences]
            pace = self._voice_pace(speaker, start, end) if self._estimating() else None
            if pace is not None:          # exact counts and computed lengths: whatever counts were sent are not needed
                from . import omnivoice_duration as od
                from . import voice_estimator

                for s, text in zip(sentences, texts):
                    s["weight_count"] = od.weight(text)
                stretch = self._speaker_stretch(" ".join(texts), speaker, start, end)
                lengths = [seconds * stretch for seconds in voice_estimator.sentence_seconds(texts, pace)]
            else:
                lengths = [self._speech_seconds_from_weight(s.get("weight_count"), speaker, start, end) for s in sentences]
            if any(x is None for x in lengths):
                rows.append({"unit": label, "available": False, "note": "every sentence needs a weight_count (your own count of that sentence's weight); the plan is worked from your counts"})
                continue
            group = _group(item_id=label, speaker_id=speaker, start_ms=start, end_ms=end, source_text="")
            targets, room = self.tts.block_targets(group, texts, self.pronunciation_root) if len(texts) > 1 else ([], 0.0)
            floor = float(getattr(self.tts, "anchor_blocks", 0) or 450) / 1000.0
            cap, natural_gap = 1.4, 0.28
            placed: list[tuple[float, float]] = []
            changes: list[float] = []
            late: list[dict[str, Any]] = []
            clock = 0.0
            for k, length in enumerate(lengths):
                if k == 0:
                    at = 0.0
                else:
                    target = targets[k - 1] if k - 1 < len(targets) else None
                    natural = clock + natural_gap
                    if target is None or float(target) < 0:
                        at = natural
                    else:
                        at = max(clock + floor, min(float(target), clock + cap))
                        if at - float(target) > 0.3:
                            late.append({"sentence": k + 1, "starts_late_s": round(at - float(target), 2), "cut_weight_from_sentence": k,
                                         "about": max(1, int(round((at - float(target)) / (lengths[k - 1] / float(sentences[k - 1]["weight_count"])))))})
                    changes.append(at - natural)
                placed.append((at, at + length))
                clock = at + length
            english = _window(refined, start, end)
            found = placed_view.view([{"span": k, "start_s": a, "end_s": b} for k, (a, b) in enumerate(placed)], texts, changes, targets, english, end / 1000.0, sd.text_weight(" ".join(texts)))
            row: dict[str, Any] = {"unit": label, "unit_speech_ends_s": round(placed[-1][1], 2), "unit_room_s": round(room, 2) if room else None}
            if room and placed[-1][1] > room + 0.2:
                row["over_the_window_s"] = round(placed[-1][1] - room, 2)
            if found:
                dead = []
                for entry in found.get("dead_air") or []:
                    n = entry["after_sentence"]
                    item = dict(entry)
                    item.pop("weight_to_add_to_sentence", None)
                    if isinstance(n, int) and 1 <= n <= len(lengths):
                        per_weight = lengths[n - 1] / float(sentences[n - 1]["weight_count"])
                        item["weight_to_add_to_sentence"] = {"n": n, "about": max(1, int(round(float(entry["over_speech_s"]) / per_weight)))}
                    else:                      # the last sentence against the window's end
                        per_weight = lengths[-1] / float(sentences[-1]["weight_count"])
                        item["weight_to_add_to_sentence"] = {"n": len(lengths), "about": max(1, int(round(float(entry["over_speech_s"]) / per_weight)))}
                    dead.append(item)
                row["sentences"] = found["sentences"]
                row["dead_air_total_s"] = found["dead_air_total_s"]
                if dead:
                    row["dead_air"] = dead
            if late:
                row["late"] = late
            rows.append(row)
        return {"units": rows, "note": self.SENTENCE_PLAN_NOTE}

    def timeline_fit(self, items: list[dict[str, Any]]) -> dict[str, Any]:
        """Free: a draft laid out on the timeline the way a person would watch it, sentence by sentence.  Each item is one source segment and the Zulu you would say for it.
        A sentence starts where its source starts, or after the previous one ends (plus the least gap) when that one ran long; the lateness it carries is what every later sentence
        inherits.  Returns, per sentence, its estimated start and end against its source's, how late it is, what it would overrun into, and, where lateness begins, which earlier
        sentences of the run are over their windows and could give the time back."""
        if not 1 <= len(items) <= self.TIMELINE_MAX:
            raise ValueError(f"send between 1 and {self.TIMELINE_MAX} items (you sent {len(items)})")
        ordered = sorted(self.segments, key=lambda s: (int(s["start_ms"]), str(s["segment_id"])))
        index = {str(s["segment_id"]): i for i, s in enumerate(ordered)}
        windows: list[dict[str, Any]] = []
        for item in items:                                        # an item is one source segment (segment_id) or one of the agent's own units (start_ms and end_ms, which may span several segments)
            if item.get("segment_id") is not None and (item.get("start_ms") is None or item.get("end_ms") is None):
                sid = str(item["segment_id"])
                if sid not in index:
                    raise ValueError(f"unknown segment_id {sid!r}: use the ids from open_clip")
                segment = ordered[index[sid]]
                windows.append({"label": sid, "start": int(segment["start_ms"]), "end": int(segment["end_ms"]), "speaker": str(segment.get("speaker_id") or "SPEAKER_00"), "text": item.get("text"), "weight_count": item.get("weight_count")})
            elif item.get("start_ms") is not None and item.get("end_ms") is not None:
                start, end = int(item["start_ms"]), int(item["end_ms"])
                if end <= start:
                    raise ValueError("end_ms must be greater than start_ms")
                covering = next((s for s in ordered if int(s["start_ms"]) <= start < int(s["end_ms"])), None)
                windows.append({"label": str(item.get("item_id") or f"{start}-{end}"), "start": start, "end": end,
                                "speaker": str(item.get("speaker_id") or (covering or {}).get("speaker_id") or "SPEAKER_00"), "text": item.get("text"), "weight_count": item.get("weight_count")})
            else:
                raise ValueError("each item needs a segment_id, or a start_ms and an end_ms")
        rows: list[dict[str, Any]] = []
        previous_end: int | None = None
        for window in sorted(windows, key=lambda w: (w["start"], w["end"])):
            sid, start, end, speaker = window["label"], window["start"], window["end"], window["speaker"]
            omni = self._is_omnivoice()
            weight_row = None
            computed = self._computed_ms(window.get("text"), speaker, start, end) if omni and window.get("text") and self._estimating() else None
            if computed is not None:          # counted and laid out from the text by Python: the writer counts nothing
                estimated, band = computed, self._omnivoice_band_pct(end - start)
            elif omni:            # OmniVoice: the layout stands on the agent's OWN count of the text's weight (the formula in its instructions); no estimate of ours is shown beside it
                count = window.get("weight_count")
                estimated = self._ms_from_weight(count, speaker, start, end) if count is not None else None
                band = self._omnivoice_band_pct(end - start)
                if count is not None and window.get("text"):
                    weight_row = self._weight_row(sid, window.get("text"), count)
                if estimated is None:
                    rows.append({"segment_id": sid, "available": False, "note": "give weight_count: your own count of this text's weight (the length formula in your instructions); the layout is worked from your count"})
                    previous_end = None
                    continue
            else:
                estimated, band = self._text_ms(str(window.get("text") or ""), speaker, start, end)
            if estimated is None:
                rows.append({"segment_id": sid, "available": False, "note": "no estimate for this voice yet: measure it"})
                previous_end = None
                continue
            placed = start if previous_end is None else max(start, previous_end + self.TIMELINE_MIN_GAP_MS)
            placed_end = placed + estimated
            following = next((s for s in ordered if int(s["start_ms"]) >= end - 50 and int(s["start_ms"]) > start), None)          # the first speech that starts after this window
            next_start = int(following["start_ms"]) if following else None
            other = bool(following and str(following.get("speaker_id") or "") != str(speaker))
            rows.append({
                "segment_id": sid, "speaker_id": speaker, "source_start_ms": start, "source_end_ms": end, "window_ms": end - start, "estimated_ms": estimated,
                "starts_ms": placed, "ends_ms": placed_end, "late_by_ms": placed - start, "over_window_by_ms": placed_end - end,
                "free_gap_after_ms": (next_start - end) if next_start is not None else None,
                "runs_into_next_speaker_ms": max(0, placed_end - next_start) if (other and next_start is not None) else 0,
                "band_pct": band, **({"weight_check": weight_row} if weight_row else {})})
            previous_end = placed_end
        usable = [r for r in rows if r.get("available", True)]
        late = [r for r in usable if r["late_by_ms"] > self.TIMELINE_LATE_MS]
        hints: list[dict[str, Any]] = []
        for position, row in enumerate(usable):
            if row["late_by_ms"] <= self.TIMELINE_LATE_MS or (position and usable[position - 1]["late_by_ms"] > self.TIMELINE_LATE_MS):
                continue                                              # only where lateness BEGINS: the rows after it only inherit it
            chain_start = position
            while chain_start > 0 and usable[chain_start - 1]["ends_ms"] + self.TIMELINE_MIN_GAP_MS >= usable[chain_start]["source_start_ms"] and usable[chain_start - 1]["over_window_by_ms"] > 0:
                chain_start -= 1
            givers = [r for r in usable[chain_start:position + 1] if r["over_window_by_ms"] > 0]
            hints.append({"late_from": row["segment_id"], "late_by_ms": row["late_by_ms"],
                          "shorten_these": [{"segment_id": r["segment_id"], "over_window_by_ms": r["over_window_by_ms"]} for r in sorted(givers, key=lambda r: -r["over_window_by_ms"])[:4]],
                          "reading": "the time is lost in the sentences listed (they run past their own windows): shortening one of them brings this sentence, and every one after it, back"})
        return {"sentences": rows, "late_sentences": [r["segment_id"] for r in late], "lateness_at_end_ms": usable[-1]["late_by_ms"] if usable else 0,
                "runs_into_another_speaker": [r["segment_id"] for r in usable if r["runs_into_next_speaker_ms"] > 0], "where_to_look": hints,
                "note": "an estimate, not a measurement: lateness here is how far each sentence would start after the speaker's, so the earlier a sentence is over its window the more it costs the ones after it."}

    def measure_tts_batch(self, requests: list[dict[str, Any]]) -> dict[str, Any]:
        if not 1 <= len(requests) <= MAX_MEASURE_BATCH:
            raise ValueError(f"send between 1 and {MAX_MEASURE_BATCH} requests (you sent {len(requests)})")
        remaining = self._spend(len(requests))
        root = self._measure_dir()
        tts = self.tts

        def _one(request: dict[str, Any]) -> dict[str, Any]:
            out = measure_text_fit(
                tts, text=request["text"], start_ms=request["start_ms"], end_ms=request["end_ms"],
                next_start_ms=request.get("next_start_ms"), speaker_id=request.get("speaker_id", "SPEAKER_00"),
                source_text=request.get("source_text", ""), output_root=root,
                voice_info=pick_voice_info(self.voices, request.get("speaker_id"), request["start_ms"],
                                           request["end_ms"], self.segments),
                pronunciation_root=self.pronunciation_root, lead_in=request.get("lead_in"),
            )
            return out

        with ThreadPoolExecutor(max_workers=min(6, len(requests))) as pool:
            measured = list(pool.map(_one, requests))
        placed = [self._placed_view(r.get("audio_path"), request.get("item_id"), request.get("speaker_id"), request["start_ms"], request["end_ms"]) for request, r in zip(requests, measured)]          # before _present takes the audio's path out
        results = [self._present(r, start_ms=request["start_ms"]) for request, r in zip(requests, measured)]
        for result, view in zip(results, placed):
            if not view:
                continue
            result["placed_dead_air_s"] = view["dead_air_total_s"]          # 0.0 says it was looked at: the unit's silences over the speaker's talking, as the render lays the unit out
            if view.get("dead_air"):
                if self.__dict__.get("_placed_note_given"):
                    view.pop("note", None)
                else:
                    self.__dict__["_placed_note_given"] = True
                    view["note"] = PLACED_VIEW_NOTE
                result["placed_sentences"] = view
        for request, result in zip(requests, results):
            result.update(length_gap(request["text"], result))
            self._add_fit_hint(result)
            self._add_pace_vs_source(request["text"], request["start_ms"], request["end_ms"], result)
            self._add_fit_plan(request["text"], request["start_ms"], request["end_ms"], result)
            self._learn_duration(request["text"], pick_voice_info(self.voices, request.get("speaker_id"), request["start_ms"], request["end_ms"], self.segments), result)
            self._show_omnivoice_estimate(request["text"], str(request.get("speaker_id") or "SPEAKER_00"), request["start_ms"], request["end_ms"], result)
        return {"results": results, "tts_budget_remaining": remaining}

    def measure_units(self, edits: list[dict[str, Any]]) -> dict[str, Any]:
        """measure_tts_batch for units of the CURRENT submission, by item_id: the window, the next unit's start, the speaker and the English come from the submission, so a round over every open unit is
        one short call ({item_id, zulu_text} each; the same item_id may be given several times, the renderings measured side by side).  The same measurement and fields as measure_tts, plus the item_id.
        (The fitting loop of a 39-unit clip made 40 calls, one or two units each, because every request of measure_tts_batch carries its whole window.)"""
        if not self.last_items:
            return {"error": "not_available_yet", "detail": "submit a complete dub first: measure_units measures new wordings of the units of your current submission"}
        ordered = sorted(self.last_items, key=lambda u: int(u.get("start_ms") or 0))
        by_id = {str(u["item_id"]): (i, u) for i, u in enumerate(ordered)}
        english = {str(s["segment_id"]): str(s.get("restored_text") or s.get("source_text") or "") for s in getattr(self, "segments", None) or []}
        requests: list[dict[str, Any]] = []
        labels: list[str] = []
        unknown: list[str] = []
        for edit in edits or []:
            key = str((edit or {}).get("item_id"))
            text = str((edit or {}).get("zulu_text") or (edit or {}).get("text") or "").strip()
            if key not in by_id or not text:
                unknown.append(key)
                continue
            position, unit = by_id[key]
            following = ordered[position + 1] if position + 1 < len(ordered) else None
            before = ordered[position - 1] if position else None          # the unit before, as it stands in the submission: the finish speaks its last sentence in front of this unit's first (dub_fit.lead_in_after)
            lead_in = lead_in_after(self.tts, before, voice_info=pick_voice_info(self.voices, before.get("speaker_id"), int(before["start_ms"]), int(before["end_ms"]), self.segments), pronunciation_root=self.pronunciation_root) if before else None
            requests.append({"item_id": key, "text": text, "lead_in": lead_in, "start_ms": int(unit["start_ms"]), "end_ms": int(unit["end_ms"]),
                             "next_start_ms": int(following["start_ms"]) if following else None, "speaker_id": unit.get("speaker_id") or "SPEAKER_00",
                             "source_text": " ".join(english.get(str(x), "") for x in unit.get("source_segment_ids") or [])})
            labels.append(key)
        if not requests:
            return {"error": "no_units", "detail": f"none of these item_ids is a unit of your current submission: {unknown}; see get_submission"}
        answer = self.measure_tts_batch(requests)
        for label, result in zip(labels, answer["results"]):
            result["item_id"] = label
        if unknown:
            answer["unknown_item_ids"] = unknown
        return answer

    def hear_draws(self, item_id: str, sentence: int, retakes: list[int] | None = None) -> dict[str, Any]:
        """The draws of one sentence of a unit of your current submission, heard against the English speaker's own delivery (draw_tools.hear_draws).  Costs speech and listening, not a measurement; ceilings apply."""
        from . import draw_tools

        return draw_tools.hear_draws(self, item_id, sentence, retakes)

    def choose_draw(self, item_id: str, sentence: int, retake: int, why: str = "") -> dict[str, Any]:
        """Record the draw (retake 0-9) the render is to use for one sentence of a unit (draw_tools.choose_draw); the listener sees it, tagged as the agent's, in the Studio's Draws tab."""
        from . import draw_tools

        return draw_tools.choose_draw(self, item_id, sentence, retake, why)

    def preview_turn_padding(
        self, members: list[dict[str, Any]], last_free_gap_ms: int = 0,
    ) -> dict[str, Any]:
        """Free arithmetic: if a speaker turn of these units finishes early, how much silence does the
        renderer add, and how much is left as dead air? members: {start_ms, end_ms, measured_ms}."""
        from .dub_padding import plan_turn_padding

        if not members:
            raise ValueError("members is empty")
        ordered = sorted(members, key=lambda m: int(m["start_ms"]))
        from .episode_scoring import turn_window_ms

        window = turn_window_ms(ordered) if self._is_omnivoice() else max(int(m["end_ms"]) for m in ordered) - int(ordered[0]["start_ms"])          # OmniVoice places each unit at its own window: the speaker's pauses between units are not speech to fill
        measured = sum(int(m["measured_ms"]) for m in ordered)
        plan = plan_turn_padding(ordered, shortfall_ms=max(0, window - measured), last_free_gap_ms=int(last_free_gap_ms))
        plan.update(window_ms=window, measured_ms=measured)
        return plan

    def _source_explains(self):
        """``explains(token, source_text)`` for the fabricated-entity gate: does real parallel text write this Zulu word where the English has a word of the source (attestation.translates)?
        None when the resources are not installed (the gate then behaves as it always did)."""
        if not hasattr(self, "_explains_hook"):
            from . import attestation

            try:
                resources = attestation.load(Path(self.store.root).parent)
            except Exception:                                             # noqa: BLE001 - an optional resource must never stop a check
                resources = None
            self._explains_hook = (lambda token, source: bool(resources.translates(token, source))) if resources is not None else None
        return self._explains_hook

    def check_text(self, zulu_text: str, source_text: str) -> dict[str, Any]:
        from .native_dub import _missing_required_literals

        native = Path(self._episode()["native"])
        glossary_doc = read_json(native / "zulu_terminology_glossary.json")
        ledger_doc = read_json(native / "context_ledger.json")
        known = _known_entity_tokens(
            source_text, glossary_doc.get("zulu_terminology_glossary", glossary_doc),
            ledger_doc.get("context_ledger", ledger_doc),
        )
        missing = _missing_required_literals(source_text=source_text, candidate_text=zulu_text)
        from .delivery import strip_pauses

        spoken = strip_pauses(zulu_text)          # the scorer reads the text without its ~pauseN markers; a capital after one is a sentence start, not a name
        hook = self._source_explains()
        restated = find_restated_references(spoken)
        fabricated = find_fabricated_entities(spoken, known, (lambda token: hook(token, source_text)) if hook else None)
        problems: list[dict[str, Any]] = []
        if missing:          # a news dub leaves facts out for the story and the time: evidence for the editor, not a gate
            problems.append({"flag": "names_and_figures_left_out", "evidence": [describe_missing_literal(m, zulu_text) for m in missing],
                             "note": "Not a gate. Fine when you left the whole fact out (say so in approach_notes); wrong when you kept the fact and lost its name or figure."})
        from . import settled_words

        unwanted = settled_words.never_written(zulu_text)
        if unwanted:
            problems.append({"gate": "word_we_do_not_use", "evidence": unwanted, "note": "settled in earlier videos"})
        native_money = money_said_in_zulu(zulu_text, source_text)
        if native_money:
            problems.append({"gate": "money_in_zulu", "evidence": native_money,
                             "note": "money is said in English: write the amount as digits with R, and English million or billion, after the Zulu prefix (u-R8 million, imali engaphezu kuka-R8 million), never in isiZulu number or unit words"})
        changed = find_numbers_not_in_english(zulu_text, source_text)
        if changed:
            problems.append({"flag": "number_not_in_the_english", "evidence": changed,
                             "note": "A figure your Zulu says that the English does not (written as digits). If it is the English's number said another way (4.5 million as 4,500,000, a spelled-out number), leave it; if it is a different number, it is a changed fact."})
        if restated:
            problems.append({"gate": "restated_reference", "evidence": [f"{h['first']} / {h['second']}" for h in restated]})
        if fabricated:
            problems.append({"gate": "fabricated_entity", "evidence": fabricated})
        from .english_prefix import find_prefixed_english

        prefixed = find_prefixed_english(zulu_text, source_text)
        if prefixed:
            problems.append({"gate": "english_with_class_prefix", "evidence": prefixed})
        from .english_prefix import find_soft_prefixed_english

        soft_prefixed = find_soft_prefixed_english(zulu_text, source_text)
        if soft_prefixed:
            problems.append({"flag": "english_word_with_noun_prefix", "evidence": soft_prefixed})
        from .english_prefix import find_unattested_prefixed

        unattested = find_unattested_prefixed(zulu_text, source_text, self._resources())
        if unattested:
            problems.append({"flag": "prefix_forms_to_compare_with_the_corpus", "evidence": unattested})
        doubled = find_unsupported_doubling(zulu_text, source_text)
        if doubled:
            problems.append({"flag": "unsupported_doubling", "evidence": doubled})
        from .zulu_tags import _CAPITAL_LOCATIVE as capital_locative

        capitals = capital_locative.findall(spoken)
        if capitals:
            problems.append({"flag": "capital_locative", "evidence": capitals, "note": "write the locative prefix in lower case before a name (eJohannesburg, not EJohannesburg): the voice reads a capital E as an English word"})
        if re.search(r"\bak(?:u[a-z]|w)ona\b", spoken, re.IGNORECASE):          # a negative copula (akusona, akulona, akuyona ...): read its class against the noun it is about (zulu_tags, ZulMorph tags); only asked for when the text has one
            try:
                from . import zulu_tags

                for sentence in zulu_tags.tag_text(spoken):
                    for alert in sentence["alerts"]:
                        if alert.get("flag") == "copula_class_mismatch":
                            problems.append({"flag": "copula_class_mismatch", "evidence": [" ".join(alert["words"])], "note": alert["note"]})
            except Exception:  # noqa: BLE001 - the analyser may be absent: no reading, no flag
                pass
        from .zulu_punctuation import check as punctuation_check

        for found in punctuation_check(spoken):          # a comma against what real news does, with its count (a signal: the ear and the grammar reviewer decide)
            problems.append(found)
        from .zulu_word_notes import weekday_notes

        weekdays = weekday_notes(zulu_text)
        if weekdays:
            problems.append({"flag": "english_weekday", "evidence": weekdays})
        if english_leakage(zulu_text) >= 0.2:
            problems.append({"flag": "english_leakage"})
        from .listening_load import figures_run_together, long_runs

        together = figures_run_together(zulu_text)
        if together:
            problems.append({"flag": "figures_run_together", "evidence": together})          # a listener needs a breath to take a figure in
        runs = long_runs(zulu_text)
        if runs:
            problems.append({"flag": "long_run_without_breath", "evidence": runs})
        from .voice_limits import find as voice_limit_lines

        limits = voice_limit_lines(zulu_text)
        if limits:
            problems.append({"flag": "word_the_voice_stumbles_on", "evidence": limits, "note": "a listener heard this word stutter; a different word is better than a respelling"})
        try:        # a noun with a verb-like stack in front (useyiphini), with how often it and the noun alone are written (built_forms): evidence, never a gate
            from . import built_forms

            if not hasattr(self, "_ngram_index"):
                from .naturalness import NgramIndex, directory

                self._ngram_index = NgramIndex.load(directory(Path(self.store.root).parent))
            built = built_forms.find(zulu_text, self._resources(), index=self._ngram_index)
            if built:
                problems.append({"flag": "built_word_to_compare_with_the_noun", "evidence": built, "note": built_forms.NOTE})
        except Exception:        # noqa: BLE001 - evidence that cannot be built is not a reason a check fails
            pass
        try:        # an English word the Zulu text spells the Zulu way, which no real text does (the voice reads the letters): evidence, never a gate
            from . import respelled_english

            respelt = respelled_english.find(zulu_text, source_text, self._attested)
            if respelt:
                problems.append({"flag": "english_word_respelled_in_zulu", "evidence": respelt})
        except Exception:        # noqa: BLE001 - evidence that cannot be built is not a reason a check fails
            pass
        try:        # a sentence that ends on a spelled acronym (the voice trims its last letter): a place to look, never a gate
            from . import final_acronym

            ended = final_acronym.check(spoken)
            if ended:
                problems.append(ended)
            weak = final_acronym.weak_prefix_check(spoken)          # a party name that begins with a vowel after a prefix that was not heard to work (se-EFF, ze-EFF)
            if weak:
                problems.append(weak)
        except Exception:        # noqa: BLE001 - evidence that cannot be built is not a reason a check fails
            pass
        try:        # an English lead-in that is a filler of unscripted speech ("Well,"): a reminder to leave it out and open on what the speaker means, never a gate
            from . import openers

            filler = openers.check(source_text)
            if filler:
                problems.append(filler)
        except Exception:        # noqa: BLE001 - evidence that cannot be built is not a reason a check fails
            pass
        try:        # what was measured of this voice at the commas of this text (voice_breaks): a fact the agent reads with the other flags, never a gate
            from . import voice_breaks

            breaks = voice_breaks.check(Path(self.store.root).parent, zulu_text)
            if breaks:
                problems.append(breaks)
        except Exception:        # noqa: BLE001 - evidence that cannot be built is not a reason a check fails
            pass
        return {"ok": not any("gate" in p for p in problems), "problems": problems, "gates_checked": list(GATE_NAMES)}

    CHECK_TEXTS_MAX = 40

    def check_texts(self, units: list[dict[str, Any]]) -> dict[str, Any]:
        """check_text over many units in one call (up to CHECK_TEXTS_MAX): [{item_id?, zulu_text, source_text}] -> {results: [{item_id, ok, problems}]}.  One call instead of one turn per unit (prod-y1 made 38
        single check_text calls, each a turn that re-sent the whole conversation)."""
        if not 1 <= len(units) <= self.CHECK_TEXTS_MAX:
            raise ValueError(f"send between 1 and {self.CHECK_TEXTS_MAX} units (you sent {len(units)})")
        results = []
        for unit in units:
            found = self.check_text(str(unit.get("zulu_text") or ""), str(unit.get("source_text") or ""))
            problems = found["problems"]
            try:        # the speaker's words the English leaves out (dropped_words): evidence about the unit's window, whatever the Zulu says
                from . import dropped_words

                left = self._english_left_out_for_text(unit)
                if left:
                    problems = [*problems, {"flag": "english_left_out", "evidence": left, "note": dropped_words.NOTE}]
            except Exception:        # noqa: BLE001 - evidence that cannot be built is not a reason a check fails
                pass
            results.append({"item_id": unit.get("item_id"), "ok": found["ok"], "problems": problems, **self._weight_view(unit)})
        return {"results": results, "gates_checked": list(GATE_NAMES)}

    WEIGHT_VIEW_NOTE = ("exact text weight as the voice reads it (a letter 1, a space 0.2, a punctuation mark 0.5, a digit 3.5): by sentence, and for the unit against the budget of its window when it is known "
                        "(item_id of a submitted unit, or start_ms and end_ms). Read this before you measure: you do not count it reliably while writing.")

    def _weight_view(self, unit: dict[str, Any]) -> dict[str, Any]:
        """{"weight": {"total", "sentences": [{"starts", "weight"}], "budget": ...}} for a unit's text: its exact weight, by sentence, and against the budget of its window."""
        from . import speech_density as sd

        try:
            text = str(unit.get("zulu_text") or "")
            total = sd.text_weight(text)
            if not total:
                return {}
            window_ms = start_ms = None
            found = unit if unit.get("start_ms") is not None and unit.get("end_ms") is not None else next((i for i in (self.last_items or []) if str(i.get("item_id")) == str(unit.get("item_id"))), None) if unit.get("item_id") else None
            if found and found.get("start_ms") is not None and found.get("end_ms") is not None:
                start_ms, window_ms = int(found["start_ms"]), int(found["end_ms"]) - int(found["start_ms"])
            view: dict[str, Any] = {"total": total, "sentences": sd.sentence_weights(text)}
            if window_ms and window_ms > 0:
                view["budget"] = sd.reading(total, window_ms / 1000.0, self._voice_rate(str(found.get("speaker_id") or "SPEAKER_00"), start_ms, start_ms + window_ms))
            if not self.__dict__.get("_weight_view_note_given"):
                self.__dict__["_weight_view_note_given"] = True
                view["note"] = self.WEIGHT_VIEW_NOTE
            return {"weight": view}
        except Exception:  # noqa: BLE001 - a display: never a failed check
            return {}

    TEXT_CHECK_ALREADY_SHOWN = ("figures_run_together", "long_run_without_breath")          # reported apart on every submit (listening_load)

    def _text_checks(self, items: list[dict[str, Any]], segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """check_text for every unit of a submission, on every submit, so the agent does not ask for it one unit at a time: only the units that have something to say, and not what listening_load already says."""
        current = {str(s["segment_id"]): str(s.get("restored_text") or s.get("source_text") or "") for s in segments}
        found = []
        for item in items:
            try:
                source = " ".join(current.get(str(i), "") for i in item.get("source_segment_ids") or [])
                result = self.check_text(str(item.get("zulu_text") or ""), source)
            except Exception:        # noqa: BLE001 - a check that cannot run is not a reason a submission fails
                continue
            problems = [p for p in result["problems"] if p.get("flag") not in self.TEXT_CHECK_ALREADY_SHOWN]
            if problems:
                found.append({"item_id": item.get("item_id"), "ok": not any("gate" in p for p in problems), "problems": problems})
        return found

    def recall_lessons(self, limit: int = 25) -> dict[str, Any]:
        lessons: list[dict[str, Any]] = []
        for clip_id in self.store.clip_ids():
            for label in self.store.load_labels(clip_id):
                if label.get("verdict") == "bad":
                    lessons.append({k: label.get(k) for k in (
                        "clip_id", "tags", "english", "zulu", "bad_substring", "corrected_zulu", "note")})
        lessons.sort(key=lambda item: item.get("clip_id") or "")
        from . import ear_lessons

        answer = {"count": len(lessons), "lessons": lessons[-int(limit):], "ear_lessons": ear_lessons.for_agent(Path(self.store.root).parent)}
        from . import fit_loop

        if fit_loop.enabled():
            found = self._fit().earlier_lessons()
            if found:
                answer["fitting_lessons"] = found
        return answer

    def get_submission(self, unit_ids: list[str] | None = None) -> dict[str, Any]:
        """The current accepted units (all, or just ``unit_ids``), with any timing/gate flags from the last score."""
        if not self.last_items:
            return {"units": [], "count": 0, "note": "nothing has been accepted yet"}
        flags = {f["item_id"]: {"gates": f.get("gates"), "flags": f.get("flags")}
                 for f in (self.last_submit or {}).get("flagged_units", [])}
        wanted = set(unit_ids) if unit_ids else None
        units = [
            {k: u.get(k) for k in ("item_id", "start_ms", "end_ms", "speaker_id", "zulu_text", "source_segment_ids")}
            | ({"flagged": flags[str(u["item_id"])]} if str(u["item_id"]) in flags else {})
            for u in self.last_items if wanted is None or str(u["item_id"]) in wanted
        ]
        return {"units": units, "count": len(units)}

    def _judge_meaning(self, card: dict[str, Any], directory: Path, items: list[dict[str, Any]] | None = None) -> dict[str, Any] | None:
        """Ask the independent judge whether each unit keeps the English meaning (only changed units cost tokens).

        Units it scores 0-1 are material meaning loss: they are counted in the scorecard headline so the harness can
        hold the agent to them. A judge failure never blocks a submission; the headline simply carries no count.
        """
        if self.judge is None:
            return None
        units = [{"id": str(g["group_id"]), "source": g["source_text"], "dub": g["spoken_text"]}
                 for g in card["groups"] if g.get("source_text") and g.get("spoken_text")]
        try:
            verdicts = self.judge.judge(units)
        except Exception as exc:                      # a model outage must not lose the agent's work
            return {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}
        from .dub_judge import summarise

        loss = [v for v in verdicts if v["meaning_preserved"] is not None and v["meaning_preserved"] <= 1]
        card["headline"]["meaning_loss_units"] = len(loss)
        atomic_write_json(directory / "judge.json", {"verdicts": verdicts, "summary": summarise(verdicts),
                                                      "usage": dict(self.judge.usage)})
        return {"loss": [{"item_id": v["id"], "issues": [i["detail"] for i in v["issues"]][:3],
                          "reads_back_as": (v.get("back_translation") or "")[:300]} for v in loss],
                "claims": self._claims_to_check(verdicts, {v["id"] for v in loss}, units, items or []),
                "unjudged": sum(1 for v in verdicts if v["meaning_preserved"] is None)}

    def _claims_to_check(self, verdicts: list[dict[str, Any]], already_shown_as_loss: set[str], units: list[dict[str, str]],
                         items: list[dict[str, Any]] = ()) -> list[dict[str, Any]]:
        """Units whose Zulu an independent reader thinks says something the English does not (an addition or a distortion), apart from
        the ones that lose meaning outright.  Seven runs of one clip carried 7 to 12 additions each: the agent fills a window with
        claims the speaker never made, and the submit result showed it only the units scoring 0-1.  Information, not a bar: the judge
        is noisy, so the agent weighs each against the English.  Each unit is shown once per text (an edit shows it again), and at
        most CLAIMS_PER_SUBMIT at a time, the lowest scores first, so this can never become an open-ended repair loop.

        Each claim carries the unit's weight and the budget of its window (weight_budget_about): taking an addition out shortens the unit, and a
        unit left short beyond its breath is dead air, which the timing ratchet rejects when the unit had fitted (4 to 8 of the 10 to 19 submissions of two of
        three runs were rejected that way, against one per run before the flag)."""
        from . import speech_density as sd

        spoken = {u["id"]: u["dub"] for u in units}
        seconds = {str(s["segment_id"]): (int(s["end_ms"]) - int(s["start_ms"])) / 1000.0 for s in self.segments if s.get("segment_id") is not None and s.get("end_ms") is not None and s.get("start_ms") is not None}
        by_item = {str(i["item_id"]): i for i in items}
        found = []
        for v in verdicts:
            issues = [i for i in v.get("issues", []) if i.get("kind") in ("addition", "distortion")]
            key = (str(v["id"]), spoken.get(v["id"], ""))
            if not issues or v["id"] in already_shown_as_loss or key in self.claims_shown:
                continue
            score = v["meaning_preserved"] if v["meaning_preserved"] is not None else 3
            window = sum(seconds.get(str(sid), 0.0) for sid in (by_item.get(str(v["id"])) or {}).get("source_segment_ids", ()))
            found.append((score, key, {"item_id": v["id"], "kinds": sorted({i["kind"] for i in issues}),
                                       "issues": [i["detail"] for i in issues][:2],
                                       "reads_back_as": (v.get("back_translation") or "")[:300],
                                       "weight_now": sd.text_weight(spoken.get(v["id"], "")),
                                       "zulu_text": (lambda t: t if len(t) <= UNIT_TEXT_CHARS else t[:UNIT_TEXT_CHARS] + "…")(spoken.get(v["id"], "")),
                                       **({"weight_budget_about": sd.budget(window)["about"]} if window else {})}))
        found.sort(key=lambda f: f[0])
        shown = found[:CLAIMS_PER_SUBMIT]
        self.claims_shown.update(key for _, key, _ in shown)
        return [claim for _, _, claim in shown]

    def _source_sentences(self) -> list[dict[str, Any]] | None:
        """The source's sentence records exactly as the renderer will see them (dub_render.prepare_render_root): the job's pass1_sentences.json, else built from pass 1's segments.  Read once; None where
        they cannot be had (no job on disk: a test, a clip with no corpus entry), and then nothing is checked against them."""
        if hasattr(self, "_sentence_cache"):
            return self._sentence_cache
        records: list[dict[str, Any]] | None = None
        try:
            episode = self._episode()
            entry = self.store.load_corpus()["clips"][episode["clip_id"]]
            job_root = Path(self.store.root).parent / "jobs" / str(entry["job_id"])
            path = job_root / "native_dub" / "pass1_sentences.json"
            if path.is_file():
                records = list(read_json(path).get("records") or [])
            else:
                from .native_dub import _build_pass1_sentence_records

                records = _build_pass1_sentence_records(list(read_json(Path(episode["native"]) / "pass1_restored_transcript.json")["segments"]), job_root=job_root)
        except Exception:  # noqa: BLE001 - the check is a safeguard: where the sentences cannot be had the render finds the problem as before
            records = None
        self._sentence_cache = records or None
        return self._sentence_cache

    def submit_dub(
        self, items: list[dict[str, Any]], approach_notes: str = "", partial: bool = False,
        remove: list[str] | None = None, decisions: list[dict[str, Any]] | None = None,
        choice_points: list[dict[str, Any]] | None = None, unit_strategies: list[dict[str, Any]] | None = None, missing_evidence: list[dict[str, Any]] | None = None,
        _reverted: list[str] | None = None,
    ) -> dict[str, Any]:
        replaced: list[str] = []
        sent = len(items)
        items = [dict(i) for i in items]
        counts: dict[str, Any] = {}                                   # the agent's own count of each unit's weight (weight_count): checked against the true weight, never stored in the submission
        for unit in items:
            value = unit.pop("weight_count", None)
            if value is not None:
                counts[str(unit.get("item_id"))] = value
        sent_ids = [str(unit.get("item_id")) for unit in items]
        items, restored_words = self._restore_written_words(items)
        if partial:
            if not self.last_items:
                return {"accepted": False, "errors": [
                    "partial=true updates your last accepted submission, but none has been accepted yet: send the "
                    "full set of units first (partial is false)."]}
            unknown = sorted({str(r) for r in remove or []} - {str(u["item_id"]) for u in self.last_items})
            if unknown:
                return {"accepted": False, "errors": [f"remove: no current unit(s) {unknown}; see get_submission"]}
            items, replaced = merge_partial(self.last_items, items, remove or ())
        from .dub_submission import snap_small_overlaps

        items, snapped = snap_small_overlaps(items)
        episode = self._episode()
        native = Path(episode["native"])
        segments = read_json(native / "pass1_restored_transcript.json")["segments"]
        if self.scope:
            mine = set(self.scope["segment_ids"])
            segments = [s for s in segments if s["segment_id"] in mine]
        submission = {"clip_id": episode["clip_id"], "run_id": episode["run_id"], "repeat": episode["repeat"],
                      "approach_notes": approach_notes, "items": items}
        errors, warnings = validate_submission(submission, segments)
        warnings = [*warnings, *restored_words, *snapped]
        if errors:
            if partial:
                errors = [*errors, f"(partial update: it replaced your current unit(s) {replaced or 'none'} by item_id; "
                                   "units are replaced only by the same item_id or listed in remove. To change how "
                                   "units are split, send the new units and put the old ids in remove.)"]
            return {"accepted": False, "errors": errors, "warnings": warnings}
        if not self.scope:                                  # the whole clip: the units must be ones the renderer can take (it refused a run whose three units shared one 56 s sentence, after the voice had been paid for)
            from .dub_render import unit_sentence_problem

            sentences = self._source_sentences()
            problem = unit_sentence_problem(items, sentences) if sentences else None
            if problem:
                return {"accepted": False, "errors": [problem], "warnings": warnings}
        directory = Path(episode["dir"])
        final_draws = hasattr(self.tts, "name_draws") and self.SCORE_WITH_FINAL_DRAWS
        was_drawing = getattr(self.tts, "name_draws", False)
        if final_draws:
            self.tts.name_draws = True          # the score is of the take the render keeps (the voice draws a unit's names three times and keeps the clearest), not of the one take measure_tts makes: that take is 0.6-2.5 s longer than the kept one for some units, and the dead air the viewer saw was invisible to the bar (job ec0b819e)
        try:
            with voiced_as_finished(self.tts):
                card = score_submission_dir(
                    native, submission, tts=self.tts, measure_root=self._measure_dir(),
                    labels=self.store.load_labels(episode["clip_id"]),
                    usage={"tts_measurements": episode["tts_used"]},
                    speed_policy=episode.get("speed_policy", "pipeline"),
                    segments=segments if self.scope else None,
                    next_start_after_ms=self.scope.get("next_start_ms") if self.scope else None,
                    voices=self.voices, pronunciation_root=self.pronunciation_root, source_explains=self._source_explains(),
                    speaker_pauses=self._speaker_pauses(episode["clip_id"]),
                )
        finally:
            if final_draws:
                self.tts.name_draws = was_drawing
        status = segment_timing_status(card, items)
        regressions = ratchet_regressions(self.locked_segments, status) if self.timing_ratchet else []
        key = timing_key(card["headline"])
        if regressions:
            # A submission that breaks segments which had fitted is rejected -- unless it is clearly better
            # overall (fewer collisions, then overruns). A strict ratchet can freeze a bad first draft: a rewrite
            # that repairs many units but breaks a few is a step forward, not something to block.
            previous = timing_key((self.last_submit or {}).get("headline") or {})
            if self.last_submit is None or key >= previous:
                kept_back = self._revert_regressing_units(items, regressions) if (self.AUTO_REVERT and self.last_submit is not None and _reverted is None) else None
                if kept_back:                                           # the units that broke a fitted neighbour go back to their accepted wording and the rest is scored again (units already measured are cached): five of fifteen submits of job 697457bd were rejected whole for one unit's overrun
                    again = self.submit_dub(kept_back[0], approach_notes, False, None, decisions, choice_points, unit_strategies, missing_evidence, _reverted=kept_back[1])
                    if again.get("accepted"):
                        again["auto_reverted"] = (f"{', '.join(kept_back[1])} went back to the wording of your last accepted submission, because the new wording broke segments that had fitted (" +
                                                  "; ".join(f"{r['unit']}: {', '.join(r['now'])}" for r in regressions[:4]) + "). Everything else you sent is in. Work on those units again, one at a time.")
                    return again
                return {
                    "accepted": False,
                    "errors": [
                        f"timing regression: {len(regressions)} segment(s) fitted their time frame in your previous "
                        "submission but no longer do, and this submission is not better overall, so it was not "
                        "accepted. Fix these and resubmit (the earlier submission still stands)."
                    ],
                    "regressions": regressions[:12],
                    "this_submission": _timing_summary(card["headline"]),
                    "previous_submission": _timing_summary((self.last_submit or {}).get("headline") or {}),
                }
        meaning = self._judge_meaning(card, directory, items)
        write_submission(directory / "submission.json", submission)
        episode["submissions"] += 1
        self.locked_segments = {sid for sid, entry in status.items() if entry["ok"]}
        atomic_write_json(directory / "scorecard.json", card)
        self.last_items = [dict(i) for i in items]
        self._keep_decisions(decisions, directory)
        self._log_thinking(choice_points, unit_strategies, items, directory, int(episode["submissions"]), missing_evidence)
        built_words, built_unexplained = self._built_detail(items, choice_points, approach_notes)
        whole_speech_view = self._whole_speech(items, card)
        flagged_ids = frozenset(str(g["group_id"]) for g in card["groups"] if g["flags"] or any(v["failed"] for v in g["gates"].values()))
        self.last_submit = {
            "accepted": True, "warnings": warnings, "headline": card["headline"], "gates": card["gates"],
            **({"merged": {"sent": sent, "replaced": replaced, "units_now": len(items)}} if partial else {}),
            **({"regressions_accepted": regressions[:12],
                "note": "This submission broke segments that had fitted before but is better overall, so it was "
                        "accepted; fix those segments next."} if regressions else {}),
            **({"meaning": meaning} if meaning else {}),
            "timing_lock": {"fitting_segments": len(self.locked_segments), "total_segments": len(segments)},
            **({"measured_with": "the take the render keeps: the voice says a unit's names three times and keeps the clearest, so a unit's measured_ms here can be up to ~1.5 s different from the one take measure_tts made; "
                                 "this number is the one that counts, and a unit that ends early here is early in the video"} if final_draws else {}),
            "turn_padding": [
                {"turn_id": t["turn_id"], "units": t["group_ids"], "shortfall_ms": t["shortfall_ms"],
                 "mechanism": t["padding"]["mechanism"], "padded_ms": t["padding"]["padded_ms"],
                 "residual_ms": t["padding"]["residual_ms"]}
                for t in card["turns"] if t["shortfall_ms"]
            ],
            "flagged_units": self._with_texts([self._flagged_entry(g) for g in card["groups"] if g["flags"] or any(v["failed"] for v in g["gates"].values())]
                                              + [{**self._flagged_entry(g), "flags": [*g["flags"], "dead_air_residual"], "ends_early_ms": g["_early_ms"]} for g in dead_air_units(card, flagged_ids)], items),
            "listening_load": self._listening_load(items),
            **self._script_checks(items),
            "text_checks": self._text_checks(items, segments),
            **({} if self._estimating() else {"weight_check": self._weight_check(items, counts, sent_ids)}),
            "grammar_stale": self.grammar_stale(items),
            "spoken_form_gaps": self._spoken_form_gaps(items),
            "sentence_timing": self._sentence_timing(items, card),
            "placed_dead_air": self._placed_dead_air(items, card),
            "speech_density": self._speech_density(items, card),
            "english_left_out": self._english_left_out_units(items, card),
            "left_out_literals": self._left_out_literals(card),
            "units_ending_early": self._units_ending_early(card),
            **({"whole_speech": whole_speech_view} if whole_speech_view else {}),
            "speech_breaks": self._speech_breaks(items, card),
            "built_words": built_words,
            "built_words_unexplained": built_unexplained,
            "voice_limit_words": self._voice_limit_words(items),
            "held_pauses": self._held_pauses(items),
            "figures_as_spoken": self._figures_as_spoken(items),
            "decisions_so_far": self._decisions_view(items),
            "settled_units": [u for u in settled_units(card) if u not in {b["item_id"] for b in built_unexplained} | {str(g["group_id"]) for g in dead_air_units(card, flagged_ids)}],          # a unit with a built word kept without a reason is open, whatever its timing
            "units_overview": units_overview(card),
            "naturalness": self._naturalness(items),
            "speaker_rates_chars_per_s": speaker_rates(card),
        }
        return self.last_submit

    def _script_checks(self, items: list[dict[str, Any]]) -> dict[str, Any]:
        """On every submit: a full stop where the speaker's sentence carries on into the next unit, and a phrase said three times or more (script_checks).  Free, never a gate."""
        try:
            from . import script_checks

            return script_checks.for_submit(items, self._english_of_item)
        except Exception:                                             # noqa: BLE001 - an advisory view must never fail a submission
            return {}

    def _english_of_item(self, item: dict[str, Any]) -> str:
        english = {str(s["segment_id"]): str(s.get("restored_text") or s.get("source_text") or "") for s in getattr(self, "segments", None) or []}
        return " ".join(english.get(str(x), "") for x in item.get("source_segment_ids") or [])

    def _whole_speech(self, items: list[dict[str, Any]], card: dict[str, Any]) -> dict[str, Any] | None:
        """On every submit: the runs of units of one speaker that follow each other, with where their time is and which neighbour can take a clause (whole_speech).  Also kept for the ``neighbours`` tool.  Free, never a gate."""
        try:
            from . import whole_speech

            rows = whole_speech.unit_rows(card.get("groups") or [], items, self._english_of_item)
            self.last_unit_rows = rows
            return whole_speech.view(rows)
        except Exception:                                             # noqa: BLE001 - an advisory view must never fail a submission
            return None

    def neighbours(self, item_id: str, reach: int = 1) -> dict[str, Any]:
        """The units of the same speaker just before and after a unit of the current submission: their English, Zulu, how far each runs over or ends early, and the boundary between (whole_speech)."""
        rows = getattr(self, "last_unit_rows", None)
        if not rows:
            return {"error": "not_available_yet", "detail": "submit a complete dub first: neighbours reads the units of your current submission"}
        from . import whole_speech

        return whole_speech.neighbours(rows, str(item_id), max(1, min(3, int(reach or 1))))

    SPEECH_BREAKS_NOTE = ("Where the voice's speech breaks inside a unit's sentence: a hole inside a word, a long silence mid-sentence, or a pause (unmarked_pause) with no comma or full stop under it. The voice breaks "
                          "where the text gives it no place to breathe, and a comma moves the pause to where you chose: if the English speaker breathes there, write the comma (job ec94dc84: 'sibhekene ngqo nalobu bugebengu' broke "
                          "between 'nalobu' and 'bugebengu'; the comma belonged after 'ngqo'); if not, reword the phrase. Read from the word times of the take the render keeps; evidence, never a gate.")

    @staticmethod
    def _speech_breaks_of(audio_path: Any) -> list[dict[str, Any]]:
        """The breaks in the speech of one measured unit (draw_defects.speech_breaks), from its audio and the word times the voice wrote beside it."""
        import soundfile as sf

        from . import draw_defects

        manifest = json.loads(Path(str(audio_path)).with_suffix(".omnivoice.json").read_text(encoding="utf-8"))
        words = [w for w in (manifest.get("natural") or {}).get("words") or [] if isinstance(w, dict) and w.get("text") is not None]
        if len(words) < 3:
            return []
        audio, rate = sf.read(str(audio_path), dtype="float32", always_2d=True)
        return draw_defects.speech_breaks(audio.mean(axis=1), rate, words)

    def _speech_breaks(self, items: list[dict[str, Any]], card: dict[str, Any]) -> list[dict[str, Any]]:
        """On every submit: the units of this submission whose speech breaks where the text does not say so, read from the audio each unit was measured on.  Free, never a gate; off with MATHULA_SPEECH_BREAKS=0."""
        if os.environ.get("MATHULA_SPEECH_BREAKS", "1") == "0":
            return []
        from . import draw_defects

        out: list[dict[str, Any]] = []
        for item in items:
            path = (card.get("audio_paths") or {}).get(str(item.get("item_id")))
            if not path:
                continue
            try:
                found = self._speech_breaks_of(path)
            except Exception:                                         # noqa: BLE001 - an advisory view must never fail a submission
                continue
            if found:
                out.append({"unit": str(item.get("item_id")), "breaks": [{"at_unit_s": d["at_s"], "kind": d["kind"], "after_word": d["word"], "seconds": d["seconds"]} for d in found[:6]],
                            "lines": draw_defects.lines(found[:6])})
        if out and not self.__dict__.get("_speech_breaks_note_given"):
            self.__dict__["_speech_breaks_note_given"] = True
            out[0]["note"] = self.SPEECH_BREAKS_NOTE
        return out

    AUTO_REVERT = (os.environ.get("MATHULA_AUTO_REVERT") or "1").strip().lower() not in {"0", "false", "no", "off"}

    def _revert_regressing_units(self, items: list[dict[str, Any]], regressions: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]] | None:
        """(the submission with the culprits put back, their ids), or None when there is nothing to put back.  A culprit is a unit whose wording changed in this submission and that either regressed or is the
        unit a regressed one now collides with or overruns into (a unit that ran long takes its neighbour's time).  Only wording that was accepted before can come back: a new unit has none."""
        before = {str(u["item_id"]): u for u in self.last_items or []}
        changed = {str(i["item_id"]) for i in items if str(i["item_id"]) in before and (str(i.get("zulu_text") or "") != str(before[str(i["item_id"])].get("zulu_text") or "") or i.get("start_ms") != before[str(i["item_id"])].get("start_ms") or i.get("end_ms") != before[str(i["item_id"])].get("end_ms"))}
        culprits: set[str] = set()
        for r in regressions:
            if str(r.get("unit")) in changed:
                culprits.add(str(r["unit"]))
            for why in r.get("now") or []:
                culprits.update(u for u in re.findall(r"\b(?:unit|u)-[\w-]+", str(why)) if u in changed)
        if not culprits:
            return None
        return [dict(before[str(i["item_id"])]) if str(i["item_id"]) in culprits else i for i in items], sorted(culprits)

    def _naturalness(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """How natural the units are against real Zulu (see naturalness and cadence): word pairs that never meet in the corpora although two common words would, and units chopped into sentences
        shorter than almost any real speaker's.  Evidence on every submit, free, never a gate; the pair check needs the index built by scripts/naturalness_eval.py --final (the cadence check does not)."""
        from .cadence import cadence_line
        from .naturalness import NgramIndex, check, directory, register_check

        try:
            if not hasattr(self, "_ngram_index"):
                self._ngram_index = NgramIndex.load(directory(Path(self.store.root).parent))
            found = []
            for item in items:
                entry: dict[str, Any] = {}
                if self._ngram_index is not None:
                    pairs = check(self._ngram_index, str(item.get("zulu_text") or ""), expected_min=PAIR_EXPECTED_MIN)["unseen_pairs"][:2]
                    if pairs:
                        entry["pairs_that_never_meet_in_real_zulu"] = pairs
                    register = register_check(self._ngram_index, str(item.get("zulu_text") or ""))
                    if register:
                        entry["reads_like_translated_government_zulu"] = (
                            f"{register['above']} of {register['sentences']} sentences score like translated government text and not like native speech or news (only about 5% of native sentences score this high; "
                            + (f"words pulling it: {', '.join(register['pulling'])}, which may be right for this subject). " if register["pulling"] else "). ")
                            + "Say it the way a speaker would, in native word order and wording, unless the wording is exactly what the English needs.")
                line = cadence_line(item)
                if line:
                    entry["cadence"] = line
                if entry:
                    found.append({"item_id": str(item.get("item_id")), **entry})
            return found[:UNIT_TEXTS_SHOWN]
        except Exception:                                             # noqa: BLE001 - an advisory view must never fail a submission
            return []

    def _keep_decisions(self, decisions: list[dict[str, Any]] | None, directory: Path) -> None:
        """The terms the agent says it settled (english, zulu, note), merged by the English; saved beside the submission so a resumed or repair run starts with them."""
        for entry in decisions or []:
            if not isinstance(entry, dict):
                continue
            english, zulu = " ".join(str(entry.get("english") or "").split())[:60], " ".join(str(entry.get("zulu") or "").split())[:80]
            if english and zulu and (english.casefold() in self.decisions or len(self.decisions) < MAX_DECISIONS):
                self.decisions[english.casefold()] = {"english": english, "zulu": zulu, "note": " ".join(str(entry.get("note") or "").split())[:120]}
        try:
            atomic_write_json(directory / "decisions.json", {"decisions": list(self.decisions.values())})
        except OSError:
            pass

    @staticmethod
    def _stem_analyses(terms: list[str], items: list[dict[str, Any]]) -> dict[str, list[str]]:
        """ZulMorph analyses (zulu_stems) for the words of the terms and for the words of the units that could hold one of their stems.  The letters only choose which words are worth
        analysing (a stem is part of every form that holds it); the morphology decides whether they are the word."""
        from . import zulu_stems

        wanted = {w for term in terms for w in zulu_stems.words_of(term)}
        analyses = dict(zulu_stems.analyse(sorted(wanted)))
        known = set(wanted)
        for word in wanted:
            known |= zulu_stems.extract_stems(analyses.get(word) or ())
        candidates = {w for item in items for w in zulu_stems.words_of(str(item.get("zulu_text") or "")) if any(stem in w for stem in known)}
        analyses.update(zulu_stems.analyse(sorted(candidates)))
        return analyses

    def _decisions_view(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Each settled term with the units that still use it.  "Still uses it" is decided by stem (zulu_stems: ZulMorph reads isu, amasu and ngamasu as one word), not by the letters; when
        the analyser cannot be reached the comparison is of the plain forms and the message says so, so the agent is not told a term drifted when only its prefix changed."""
        from . import zulu_stems

        if not self.decisions:
            return []
        analyses = self._stem_analyses([entry["zulu"] for entry in self.decisions.values()], items)
        view = []
        for entry in self.decisions.values():
            units = [str(i["item_id"]) for i in items if zulu_stems.holds(entry["zulu"], str(i.get("zulu_text") or ""), analyses)]
            gone = ("no unit uses a form of this word" if analyses else "not found as written in any unit (the stem analyser is not available here, so a prefixed form would be missed)")
            view.append({"english": entry["english"], "zulu": entry["zulu"], **({"note": entry["note"]} if entry.get("note") else {}), "in_units": units[:12] if units else gone})
        return view[:MAX_DECISIONS]

    def _log_thinking(self, choice_points: list[dict[str, Any]] | None, unit_strategies: list[dict[str, Any]] | None, items: list[dict[str, Any]], directory: Path, submission: int,
                      missing_evidence: list[dict[str, Any]] | None = None) -> None:
        """Training mode: the agent's choice points and unit strategies, one JSON line each in thinking.jsonl beside the submission.  A choice point is checked against the text it was sent
        with (``chosen_in_text``, by stem), so a record that does not match what was written shows.  Live mode sends none and this does nothing."""
        if not choice_points and not unit_strategies and not missing_evidence:
            return
        from . import zulu_stems

        def clip(value: Any, limit: int = 400) -> str:
            return " ".join(str(value or "").split())[:limit]

        texts = {str(i["item_id"]): str(i.get("zulu_text") or "") for i in items}
        points = [c for c in (choice_points or []) if isinstance(c, dict)][:40]
        try:
            analyses = self._stem_analyses([clip(c.get("zulu"), 120) for c in points], items)
        except Exception:                                             # noqa: BLE001 - a record must never fail a submission
            analyses = {}
        lines = []
        for c in points:
            unit, zulu = clip(c.get("unit"), 20), clip(c.get("zulu"), 120)
            lines.append({"submission": submission, "kind": "choice", "unit": unit, "english": clip(c.get("english")), "zulu": zulu,
                          "alternatives": [clip(a, 160) for a in (c.get("alternatives") or [])[:6]] if isinstance(c.get("alternatives"), list) else [],
                          "why": clip(c.get("why")), "evidence": clip(c.get("evidence")),
                          "chosen_in_text": bool(zulu and unit in texts and zulu_stems.holds(zulu, texts[unit], analyses)), "unit_known": unit in texts})
        for m in [m for m in (missing_evidence or []) if isinstance(m, dict)][:20]:
            lines.append({"submission": submission, "kind": "missing_evidence", "unit": clip(m.get("unit"), 20), "wanted": clip(m.get("wanted"), 300), "why": clip(m.get("why"), 300)})
        for u in [u for u in (unit_strategies or []) if isinstance(u, dict)][:40]:
            lines.append({"submission": submission, "kind": "strategy", "unit": clip(u.get("unit"), 20), "strategy": clip(u.get("strategy"), 300)})
        try:
            with open(directory / "thinking.jsonl", "a", encoding="utf-8") as handle:
                for line in lines:
                    handle.write(json.dumps(line, ensure_ascii=False) + "\n")
        except OSError:
            pass

    @staticmethod
    def _flagged_entry(g: dict[str, Any]) -> dict[str, Any]:
        """One flagged unit as the agent sees it in a submit result: the gates that failed WITH their evidence (which required literal, which name), not only that a gate failed.  prod-98: after a
        hard-gate failure on u08 the agent got the unit id and had to infer which literal ("I inferred it was the source's three officers")."""
        failed = {n: v for n, v in g["gates"].items() if v["failed"]}
        entry: dict[str, Any] = {"item_id": g["group_id"], "gates": list(failed), "flags": g["flags"], "window_ms": g.get("window_ms"), "measured_ms": g.get("measured_ms")}
        evidence = {n: [str(e)[:GATE_EVIDENCE_CHARS] for e in (v.get("evidence") or [])[:3]] for n, v in failed.items() if v.get("evidence")}
        if evidence:
            entry["gate_evidence"] = evidence
        if "dead_air" in g["flags"]:
            entry["ends_early_ms"] = int(g.get("shortfall_ms") or 0) - int(g.get("tail_pad_ms") or 0)
        return entry

    def _held_pauses(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Where the source speaker held the thought (0.8 s or more of silence; a stall on a word is not copied) and the unit's Zulu has nothing there (see comma_check.held_pauses):
        a hold at a sentence boundary is made by the render's join and is not listed; one inside a sentence, or longer than the join can be (0.9 s), needs a ~pauseN.  On every submit, free, never a gate."""
        from .comma_check import COPY_HELD_PAUSES, _window, held_pauses

        found: list[dict[str, Any]] = []
        if not COPY_HELD_PAUSES:
            return found                                             # the speaker's held pauses are not copied (comma_check.COPY_HELD_PAUSES): nothing is listed for the agent to write
        try:
            words = self._source_word_timings(self._episode()["clip_id"])
            aligner = self._word_aligner()
            for item in items:
                if item.get("start_ms") is None or item.get("end_ms") is None:
                    continue
                points = held_pauses(str(item.get("zulu_text") or ""), _window(words, int(item["start_ms"]), int(item["end_ms"])), aligner)
                if points:
                    found.append({"item_id": str(item["item_id"]), "points": points[:3]})
        except Exception:                                             # noqa: BLE001 - an advisory view must never fail a submission
            return []
        return found[:UNIT_TEXTS_SHOWN]

    @staticmethod
    def _voice_limit_words(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Words in the units that the voice cannot say well (see voice_limits): shown on every submit, free, never a gate."""
        from .voice_limits import for_items

        try:
            return for_items(items)[:UNIT_TEXTS_SHOWN]
        except Exception:                                             # noqa: BLE001 - an advisory view must never fail a submission
            return []

    def _sentence_timing(self, items: list[dict[str, Any]], card: dict[str, Any]) -> list[dict[str, Any]]:
        """Where each unit's sentences will land against the source speaker's once the renderer has moved the silence between them (see sentence_timing): the sentences that would still
        start well after the speaker's, and the units whose sentences mostly could not be matched.  On every submit, free, never a gate."""
        from .sentence_timing import check

        try:
            return check(items, card, self._source_word_timings(self._episode()["clip_id"]), speaker_rates(card), self._word_aligner())
        except Exception:                                             # noqa: BLE001 - an advisory view must never fail a submission
            return []

    PHRASE_PLAN_UNITS = 14

    def phrase_plan(self, item_ids: list[str] | None = None, segment_ids: list[str] | None = None) -> dict[str, Any]:
        """Free (no TTS): the English of each unit's window as phrase blocks (phrase_plan): the seconds the speaker takes over each, the pause he takes after it and the syllables the voice speaks in that time at this
        unit's pace.  The units are those of your current submission (item_ids), the source segments (segment_ids), or every segment.  Shown to write to, never a gate."""
        from . import phrase_plan as pp
        from .comma_check import _window

        backend = getattr(self, "tts", None)
        if backend is None or not hasattr(backend, "bank_for"):
            return {"error": "this voice has no word times to read the English phrases from"}
        try:
            refined = backend.bank_for(self.pronunciation_root).refined_words()
        except Exception as exc:  # noqa: BLE001 - a plan is a help: the error is the answer
            return {"error": f"no word times for this clip ({type(exc).__name__})"}
        windows: list[tuple[str, str, int, int]] = []
        if item_ids:
            for item in self.last_items:
                if str(item.get("item_id")) in {str(i) for i in item_ids}:
                    windows.append((str(item["item_id"]), str(item.get("speaker_id") or "SPEAKER_00"), int(item["start_ms"]), int(item["end_ms"])))
        else:
            wanted = {str(i) for i in segment_ids or []}
            for s in self.segments:
                if not wanted or str(s["segment_id"]) in wanted:
                    windows.append((str(s["segment_id"]), str(s.get("speaker_id") or "SPEAKER_00"), int(s["start_ms"]), int(s["end_ms"])))
        units: list[dict[str, Any]] = []
        for name, speaker, start, end in windows[: self.PHRASE_PLAN_UNITS]:
            words = _window(refined, start, end)
            pace = self._voice_rate(speaker, start, end) or 14.0
            found = pp.blocks(words, float(pace), window_end_s=end / 1000.0) if words else []
            if not found:
                continue
            units.append({("item_id" if item_ids else "segment_id"): name, "speaker_id": speaker, "window_s": round((end - start) / 1000.0, 1), "voice_weight_per_s": round(float(pace), 1), "blocks": found,
                          "weight_about_total": sum(b["weight_about"] for b in found)})
        return {"units": units, "note": pp.NOTE, **({"more_units_not_shown": len(windows) - self.PHRASE_PLAN_UNITS} if len(windows) > self.PHRASE_PLAN_UNITS else {})}

    PLACED_UNITS_SHOWN = 10

    def _placed_dead_air(self, items: list[dict[str, Any]], card: dict[str, Any]) -> list[dict[str, Any]]:
        """The units of this submission whose sentences, laid out as the render will lay them (placed_view), leave a silence over the English speaker's talking: where, how long, what he says there and the
        weight to add to the sentence before it.  On every submit, free, never a gate; off with MATHULA_PLACED_VIEW=0."""
        out: list[dict[str, Any]] = []
        try:
            for item in items:
                path = (card.get("audio_paths") or {}).get(str(item.get("item_id")))
                if not path:
                    continue
                found = self._placed_view(path, item.get("item_id"), item.get("speaker_id"), item.get("start_ms"), item.get("end_ms"))
                if found and found.get("dead_air"):
                    out.append({"unit": str(item.get("item_id")), "dead_air_total_s": found["dead_air_total_s"], "dead_air": found["dead_air"], "placed_length_ms": found.get("placed_length_ms")})
        except Exception:  # noqa: BLE001 - an advisory view must never fail a submission
            return out
        out.sort(key=lambda e: -float(e["dead_air_total_s"]))
        return out[:self.PLACED_UNITS_SHOWN]

    def _speech_density(self, items: list[dict[str, Any]], card: dict[str, Any]) -> list[dict[str, Any]]:
        """The units of this submission with a stretch packed well above real spoken Zulu (speech_density), read from the audio each unit was measured on.  On every submit, free, never a gate."""
        if os.environ.get("MATHULA_SPEECH_DENSITY", "1") == "0":
            return []
        out: list[dict[str, Any]] = []
        try:
            import soundfile as sf

            from . import speech_density as sd

            for item in items:
                path = (card.get("audio_paths") or {}).get(str(item.get("item_id")))
                if not path:
                    continue
                seconds = sf.info(str(path)).duration
                window_ms = int(item.get("end_ms") or 0) - int(item.get("start_ms") or 0)
                found = self._density_check(path, int(seconds * 1000), self._english_speaking(item.get("start_ms"), item.get("end_ms"))) or {}
                found.pop("note", None)
                found.pop("fill_note", None)                       # said when a measurement first showed a sparse stretch, and in the system prompt
                counted = sd.text_weight(str(item.get("zulu_text") or ""))
                budget = sd.reading(counted, window_ms / 1000.0, self._voice_rate(str(item.get("speaker_id") or "SPEAKER_00"), int(item.get("start_ms") or 0), int(item.get("end_ms") or 0))) if window_ms > 0 and counted else None
                if found.get("sparse") or (budget and counted > budget["dense_from"]):
                    out.append({"unit": str(item.get("item_id")), **found, **({"weight": budget} if budget else {})})
        except Exception:  # noqa: BLE001 - an advisory view must never fail a submission
            return out
        return out

    def _word_aligner(self):
        """The aligner that says which Zulu word says what an English word said (word_alignment, from the parallel corpus), so a held pause is looked for where its words are and not at the
        same fraction of the sentence; None when the corpus is not installed (the check then uses the position alone)."""
        if not hasattr(self, "_aligner_hook"):
            from . import attestation, word_alignment

            try:
                resources = attestation.load(Path(self.store.root).parent)
            except Exception:                                             # noqa: BLE001 - an optional resource must never stop a check
                resources = None
            self._aligner_hook = word_alignment.make_aligner(resources.translation_forms) if resources is not None else None
        return self._aligner_hook

    def _spoken_form_gaps(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Units whose text still holds digits, an abbreviation or capitals that no rule converted (see say_it): shown on every submit, so the agent sees what the voice will guess at
        without having to ask.  Free, and never blocks a submission."""
        found = []
        for item in items:
            try:
                gaps = self.say_it(str(item.get("zulu_text") or ""), str(item.get("speaker_id") or "SPEAKER_00")).get("still_as_written")
            except Exception:                                             # noqa: BLE001 - an advisory view must never fail a submission
                continue
            if gaps:
                found.append({"item_id": str(item["item_id"]), "still_as_written": gaps})
        return found[:UNIT_TEXTS_SHOWN]

    def _figures_as_spoken(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Each figure, year, time or number the units write, and the words the voice is given for it (see say_it): shown on every submit so the agent reads its own numbers as a
        listener will hear them ("ngo-9.30" -> "ngo-nayn thethi") without having to ask.  Free, bounded, and never blocks a submission."""
        found, total = [], 0
        for item in items:
            try:
                changes = self.say_it(str(item.get("zulu_text") or ""), str(item.get("speaker_id") or "SPEAKER_00")).get("changes") or []
            except Exception:                                             # noqa: BLE001 - an advisory view must never fail a submission
                continue
            said = [f"{c['was']} -> {c['now']}" for c in changes if any(ch.isdigit() for ch in str(c.get("was") or ""))]
            if said:
                found.append({"item_id": str(item["item_id"]), "spoken": said[:6]})
                total += len(said[:6])
            if total >= FIGURES_SHOWN:
                break
        return found

    @staticmethod
    def _listening_load(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Units whose text runs figures together or goes on too long without a breath (see listening_load): soft evidence the agent sees on every submit, whether or not it calls check_text."""
        from .listening_load import figures_run_together, long_runs

        found = []
        for item in items:
            text = str(item.get("zulu_text") or "")
            together, runs = figures_run_together(text), long_runs(text, limit=1)
            if together or runs:
                found.append({"item_id": str(item["item_id"]), **({"figures_run_together": together} if together else {}), **({"long_run_without_breath": runs} if runs else {})})
        return found[:UNIT_TEXTS_SHOWN]

    @staticmethod
    def _with_texts(entries: list[dict[str, Any]], items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """The first UNIT_TEXTS_SHOWN entries carry the unit's current Zulu text.  In lenfix-2, 14 of 75 turns were get_submission calls made right after a
        submit only to read the text of the units it flagged; each such turn re-sends the whole 22,000-token context."""
        texts = {str(i["item_id"]): str(i.get("zulu_text") or "") for i in items}
        from . import speech_density as sd

        for entry in entries:                                          # the gap to the window, in text weight at the unit's own measured pace (to_fit, as in a measurement)
            hint = Workbench._fit_hint(entry.pop("window_ms", None), entry.pop("measured_ms", None), sd.text_weight(texts.get(str(entry["item_id"]), "")))
            if hint:
                entry["to_fit"] = hint
        for entry in entries[:UNIT_TEXTS_SHOWN]:
            text = texts.get(str(entry["item_id"]), "")
            entry["zulu_text"] = text if len(text) <= UNIT_TEXT_CHARS else text[:UNIT_TEXT_CHARS] + "…"
        return entries
