"""Dub one real clip end to end, and learn from the run without touching the live playbook.

    job (through Pass 1) -> freeze inputs -> agent dubs it once (harness-verified bar, independent meaning check)
        -> plain dubbed video -> one cheap reflection on this single run -> lessons go to a QUEUE

This is the production counterpart of the experiment loop in ``dub_improve``. The experiment loop owns the
decision to change the playbook (repeat runs, a fair trial, a gate). A single production run cannot support that
decision, so here the reflector's output is only *hypotheses*: each is checked by the playbook linter, recorded
with its evidence in ``playbooks/queue.jsonl`` and left there. Nothing in this module edits the live playbook.

Every run leaves ``production_report.json`` in its run directory: what happened, whether it met the bar, what it
cost, where the video is, and which lessons were queued.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

from .atomic_io import atomic_write_json
from .dub_reflect import digest_run, reflect
from .playbook import apply_edits, current_playbook, load_playbook, playbook_dir

SINGLE_RUN_NOTE = (
    "This is ONE production run of a new clip, so there is no contrast between runs and no way to tell luck from "
    "strategy. Propose a note only if the digest shows a clear, general, avoidable cost (wasted turns, a repeated "
    "mistake, a rejection that better method would have prevented). Otherwise propose no edits. Your edits are "
    "hypotheses that will be tested on later clips, not applied now."
)


def queue_path(store: Any) -> Path:
    return playbook_dir(store) / "queue.jsonl"


def load_queue(store: Any) -> list[dict[str, Any]]:
    path = queue_path(store)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def queue_lessons(store: Any, *, run_id: str, clip_id: str, playbook: Mapping[str, Any],
                  reflection: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Validate the reflector's edits with the playbook linter and append the valid ones to the queue.

    The edits are applied to a throwaway copy only to learn which ones the curator would accept; the live playbook
    and its history are never written here.
    """
    _, applied, rejected = apply_edits(playbook, list(reflection.get("edits") or []), note=f"queued from {run_id}")
    entries = []
    for edit in applied:
        entries.append({
            "at": datetime.now(timezone.utc).isoformat(), "run": run_id, "clip": clip_id,
            "against_playbook": playbook["version"], "edit": edit, "status": "queued",
        })
    if entries:
        path = queue_path(store)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            for entry in entries:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entries


CLONED_VOICE = "omnivoice-zu"


def reference_voice_assignments(job_root: Path, job_id: str, segments: Any, *, progress: Any = print) -> Path:
    """The voices of a job whose voice is cloned from the speaker's own reference clip: each speaker is heard as themselves, so there is nothing to resolve.
    No voice-family classifier, no model asked, no voice map: every speaker of Pass 1 gets the one cloned-voice id (the key the duration estimator learns under) and the file the
    rest of the pipeline reads (``direct_dub/voice_resolution.json``).  A job that already has the file keeps it, so its frozen clip and its estimates stay as they were."""
    path = Path(job_root) / "direct_dub" / "voice_resolution.json"
    if path.is_file():
        return path
    speakers = sorted({str(s.get("speaker_id")) for s in segments if s.get("speaker_id")})
    rows = [{"speaker_id": sp, "selected_voice": CLONED_VOICE, "status": "resolved", "resolution_status": "cloned_from_reference", "voice_family": None,
             "base_prosody": {"rate_percent": 0, "pitch_percent": 0, "volume_percent": 0}} for sp in speakers]
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, {"schema_version": "mathula-cloned-voice-resolution-v1", "job_id": job_id, "assignments": {r["speaker_id"]: r for r in rows}, "speakers": rows,
                             "unresolved_speakers": [], "completed_at": datetime.now(timezone.utc).isoformat()})
    progress(f"[prepare] voices: {len(rows)} speaker(s) cloned from their own reference clips (no voice resolution)")
    return path


def prepare_agent_inputs(settings: Any, job_id: str, *, progress: Any = print) -> dict[str, Any]:
    """Produce the inputs the agent and the renderer need that Pass 1 does not: glossary, pronunciation research,
    speaker prosody modes and the per-speaker voices.

    These come from the existing pipeline's own functions (same prompts, same checksum caches), so a clip prepared
    here is measured and rendered exactly as the pipeline would. None of them translates anything: the old
    candidate-pool translation stage is not run. Each step is cached; calling this twice costs nothing.
    """
    from .atomic_io import read_json
    from .cli import create_native_gpt_backend
    from .native_dub import (
        _ensure_native_pronunciation_research, _ensure_zulu_glossary,
        _load_existing_context_ledger, native_dub_paths,
    )

    job_root = Path(settings.work_dir) / "jobs" / job_id
    paths = native_dub_paths(job_root)
    if not paths.pass1.is_file():
        raise FileNotFoundError("run `native-translate --pass 1` first: pass1_restored_transcript.json is missing")
    pass1 = read_json(paths.pass1)
    segments = list(pass1.get("segments") or [])
    provider = create_native_gpt_backend(None, progress=progress)

    ledger, _ = _load_existing_context_ledger(job_root=job_root, pass1=pass1, segments=segments, progress=progress)
    if ledger is None:
        raise FileNotFoundError("the context ledger is missing; Pass 1 should have written it")
    import time as _time
    from concurrent.futures import ThreadPoolExecutor

    began = _time.time()

    def lap(label: str) -> None:
        progress(f"[prepare] {label}: {_time.time() - began:.0f} s into the preparation")

    pool = ThreadPoolExecutor(max_workers=1)
    voices_future = pool.submit(reference_voice_assignments, job_root, job_id, segments, progress=progress)          # the voices come from the speakers' own audio: nothing below waits for them until the personas
    glossary, _ = _ensure_zulu_glossary(job_root=job_root, provider=provider, pass1=pass1, segments=segments,
                                        context_ledger=ledger, progress=progress)
    lap("glossary")
    # Pronunciation is the dictionary's sounds through the rules (job_pronunciations): the web research here only finds the sounds of names. It is not
    # checked by speaking and listening, and no respelling is guessed from the voice (no tts, no speech-to-text, no model for self-supervised guesses).
    _ensure_native_pronunciation_research(
        job_root=job_root, context_ledger=ledger, glossary=glossary, progress=progress, tts=None,
        stt_backend=None, skip_round_trip_verification=True, grok_provider=None,
        pass1_corrections=pass1.get("corrections") or ())
    lap("pronunciation research")
    # No speaker-seriousness classification: it was built for hearing testimony (a witness's every fact may matter) and a news dub edits for the story and the time.
    voices = voices_future.result()
    pool.shutdown(wait=False)
    lap("voices")
    try:        # words the English transcript got wrong, checked against YouTube's captions of the same moment (see source_suspects): no recogniser runs here
        from .source_suspects import run as check_source

        check_source(job_root, provider, progress=progress)
    except Exception as exc:
        progress(f"[prepare] source check skipped: {type(exc).__name__}: {str(exc)[:200]}")
    try:        # a question the transcript ended with a full stop is written as a question (see source_questions): the audio is heard once per segment
        from .source_questions import run as hear_questions

        hear_questions(job_root, progress=progress)
    except Exception as exc:
        progress(f"[prepare] question check skipped: {type(exc).__name__}: {str(exc)[:200]}")
    try:        # a window that starts before its speaker speaks starts where he does (see source_windows): the dub is not laid over a closed mouth
        from .source_windows import run as trim_windows

        trim_windows(job_root, progress=progress)
    except Exception as exc:
        progress(f"[prepare] window trim skipped: {type(exc).__name__}: {str(exc)[:200]}")
    try:        # how each speaker delivers, measured from the audio (see delivery): the agent writes toward it, the renderer nudges the voice
        from .delivery import ensure_sheet

        ensure_sheet(job_root, progress=progress)
    except Exception as exc:
        progress(f"[prepare] delivery sheet skipped: {type(exc).__name__}: {str(exc)[:200]}")
    lap("source checks and delivery sheet")
    try:        # speakers who share a voice differ by pitch: take each speaker's from the sheet where the voice resolution has none (see voice_personas)
        import shutil

        from .delivery import SHEET_NAME, load_sheet
        from .experience_store import ExperienceStore
        from .voice_personas import refresh

        sheet = load_sheet(job_root / "native_dub" / SHEET_NAME)
        changed = refresh(Path(voices), sheet) if sheet else None
        if changed:
            progress("[prepare] voice personas set from the speakers' measured pitch: "
                     + ", ".join(f"{s} {c['pitch_percent_before']:+d}% -> {c['pitch_percent_after']:+d}%" for s, c in changed.items()))
            frozen = ExperienceStore(settings.work_dir).clip_dir(job_id[:8]) / "voice_resolution.json"
            if frozen.is_file():                     # the clip keeps its own copy of the voices; it follows the job's
                shutil.copyfile(Path(voices), frozen)
    except Exception as exc:
        progress(f"[prepare] voice personas not refreshed: {type(exc).__name__}: {str(exc)[:200]}")
    free_memory(progress)
    return {"job_id": job_id, "segments": len(segments), "voice_resolution": str(voices),
            "glossary": paths.zulu_glossary.is_file(), "pronunciation_research": paths.pronunciation_research.is_file()}


_WARMING: dict[str, Any] = {}          # the thread that wakes the voice while the preparation runs (start_warm_voice), joined where the agent's backend is built (wait_warm_voice)


def _source_seconds(settings: Any, job_id: str) -> float:
    """The clip's length in seconds, from its source audio (else from the last segment of Pass 1): what the number of voice copies is worked from (omnivoice_tts.copies_for)."""
    job_root = Path(settings.work_dir) / "jobs" / job_id
    try:
        import soundfile as sf

        for path in sorted((job_root / "input").glob("source_audio.wav")) or sorted(job_root.glob("**/source_audio.wav")):
            info = sf.info(str(path))
            return float(info.frames) / float(info.samplerate)
    except Exception:  # noqa: BLE001 - the segments say it too
        pass
    try:
        from .atomic_io import read_json

        segments = read_json(job_root / "native_dub" / "pass1_restored_transcript.json").get("segments") or []
        return max([int(s.get("end_ms") or 0) for s in segments] or [0]) / 1000.0
    except Exception:  # noqa: BLE001
        return 0.0


def start_warm_voice(settings: Any, job_id: str) -> None:
    """Begin waking the voice now, before the preparation: the copies take a minute or more to load, and the preparation (glossary, research, the source checks) does not need them, so the two overlap
    (job b710f23c: the wait came after the preparation, in front of the agent's first measurement).  The thread is joined by wait_warm_voice; nothing starts when the voice is not OmniVoice."""
    if _WARMING.get("thread") is not None or not (os.environ.get("OMNIVOICE_URL") or "").strip():
        return
    seconds = _source_seconds(settings, job_id)
    if seconds <= 0:
        return

    def work() -> None:
        try:
            from .omnivoice_tts import warm_voice

            warm_voice(seconds)
        except Exception as exc:  # noqa: BLE001 - warming is an optimisation, never a reason a run cannot start
            print(f"[voice] warm-up skipped: {type(exc).__name__}")

    import threading

    thread = threading.Thread(target=work, name="warm-voice")
    _WARMING["thread"] = thread
    thread.start()


def wait_warm_voice(source_seconds: float) -> None:
    """The voice is awake before the agent's first measurement: wait for the early start (start_warm_voice), or wake it now when there was none."""
    thread = _WARMING.get("thread")
    if thread is not None:
        thread.join()
        return
    from .omnivoice_tts import warm_voice

    warm_voice(source_seconds)


def primary_voice(voice_resolution: Path, default: str = "zu-ZA-ThembaNeural") -> str:
    """The first speaker's assigned voice from a job's voice_resolution.json ({"assignments": {speaker: {selected_voice}}})."""
    import json

    try:
        data = json.loads(Path(voice_resolution).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default
    assignments = data.get("assignments", data) if isinstance(data, dict) else data
    entries = assignments.values() if isinstance(assignments, dict) else assignments
    for entry in entries:
        if isinstance(entry, dict) and entry.get("selected_voice"):
            return str(entry["selected_voice"])
    return default


def _pass1_changed(existing: dict[str, Any], native: Path) -> bool:
    """Whether the job's Pass 1 is no longer the one the clip was frozen from.  A clip frozen with its checksum is compared by it; one frozen before checksums were
    kept is stale when the file was written after the clip was frozen.  (A new Pass 1 can give a byte-identical glossary, so the glossary alone cannot tell.)"""
    from datetime import datetime

    from .experience_store import pass1_sha

    path = Path(native) / "pass1_restored_transcript.json"
    if not path.is_file():
        return False
    if existing.get("pass1_sha"):
        return existing["pass1_sha"] != pass1_sha(native)
    try:
        return path.stat().st_mtime > datetime.fromisoformat(str(existing.get("frozen_at"))).timestamp()
    except (TypeError, ValueError):
        return False


def rss_mb() -> int:
    """This process's resident memory in MB (0 where /proc is not there)."""
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    return 0


def free_memory(progress: Callable[[str], None] = print) -> None:
    """Let go of what the preparation loaded (the speaker voice-family model, speechbrain's embeddings, torch's scratch) before the agent's long run: the agent needs none
    of it, and this machine has 6 GB.  The models are loaded again if a later step asks."""
    import gc

    before = rss_mb()
    try:
        from . import voice_family_classifier

        voice_family_classifier._model_cache = None
    except Exception:
        pass
    gc.collect()
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)              # hand the freed pages back to the system
    except Exception:
        pass
    progress(f"[mem] preparation done, models released: {before} MB -> {rss_mb()} MB resident")


def ensure_frozen(store: Any, job_root: Path, clip_id: str) -> dict[str, Any]:
    """Freeze the job's Pass-1 inputs as a clip, once. A new clip has no baseline translation to compare with."""
    from .experience_store import glossary_sha, pass1_sha, source_corrections_sha

    native = Path(job_root) / "native_dub"
    frozen_native = store.clip_dir(clip_id) / "native_dub"
    existing = store.load_corpus()["clips"].get(clip_id)
    frozen_glossary = glossary_sha(frozen_native)          # of the file itself, so clips frozen before checksums were stored still compare
    if (existing and existing.get("source_corrections_sha") == source_corrections_sha(native)
            and frozen_glossary == glossary_sha(native) and not _pass1_changed(existing, native)):
        return {"clip_id": clip_id, **existing, "already_frozen": True}
    # a new clip, or one frozen before its transcript corrections or glossary existed or changed: (re)freeze it. The glossary
    # the clip was dubbed under is kept as previous_glossary.json so a repair run can find the units that use a term that changed.
    old_glossary = frozen_native / "zulu_terminology_glossary.json"
    previous = old_glossary.read_bytes() if existing and old_glossary.is_file() else None
    frozen = store.freeze_clip(job_root, clip_id=clip_id, notes="production", require_baseline=False, overwrite=bool(existing))
    if previous is not None and frozen_glossary != glossary_sha(native):
        (frozen_native / "previous_glossary.json").write_bytes(previous)
    return frozen


def run_production(
    settings: Any, client: Any, *, job_id: str, clip_id: str | None = None, run_id: str | None = None,
    playbook_version: str | None = None, render: bool = True, reflect_after: bool = True, judge_meaning: bool = True,
    max_turns: int | None = None, max_total_tokens: int | None = None, tts_budget: int | None = None, repair_from: str | None = None, focus_units: list[str] | None = None,
    hook: bool = False, audio_only: bool = False, mode: str | None = None, compact: bool = True, budget: str | None = None, resume: bool = False,
    fresh: bool = False, opening_cut: bool = False, focus_reason: str | None = None, spread_slack: bool = False, fit: bool = False, fit_rounds: int | None = None,
) -> dict[str, Any]:
    """``opening_cut``: with the OmniVoice voice the finish (dub_finish) keeps the whole video and adds the footer card; this also cuts the opening to the hook's anchor.  ``fresh``: ignore earlier runs of the job and draft from nothing; by default a job that has been dubbed before starts from its best earlier submission (see warm_start).
    ``focus_reason``: with ``focus_units``, why the listener opened those units (text the agent is given as its whole task, in place of the length brief): a repair that is not about fitting length, such as voices given the wrong words where people talk over each other."""
    if focus_units and (not focus_reason or spread_slack):          # the units this run writes for natural density: their shortfall goes into pauses, in the agent's own score and in the finish (omnivoice_tts spread_slack); a stated reason keeps it only with ``spread_slack`` (a reason about density is not a length brief)
        os.environ["OMNIVOICE_SPREAD_SLACK"] = ",".join(focus_units)
    elif not focus_units and os.environ.get("MATHULA_SPREAD_SLACK", "1").strip().lower() not in {"0", "false", "no", "off"}:          # a whole-clip run: every unit's shortfall beyond what it ends with goes into the pauses between its sentences, not the end of the unit; a repair run keeps its other units as they were
        os.environ.setdefault("OMNIVOICE_SPREAD_SLACK", "all")
    from .cli import create_tts_backend
    from .dub_agent import BUDGET_LIMITS, agent_budget, agent_mode, build_system_prompt, new_chat_client, run_agent
    from .dub_judge import UnitJudge
    from .dub_workbench import Workbench
    from .experience_store import ExperienceStore

    mode = agent_mode(mode)
    budget = agent_budget(budget)
    limits = BUDGET_LIMITS[budget]
    max_turns = max_turns or limits["max_turns"]
    max_total_tokens = max_total_tokens or limits["max_total_tokens"]
    tts_budget = tts_budget or limits["tts_budget"]
    print(f"[budget] {budget}: up to {max_turns} turns, {max_total_tokens:,} tokens, {tts_budget} measurements" + (" (quality first: the bar is a minimum, the agent decides when it is done)" if budget == "free" else ""))
    print(f"[mode] {mode}" + (" (the agent records its choice points; reasoning summaries are kept)" if mode == "training" else "") + ("; history is not compacted" if not compact else ""))
    store = ExperienceStore(settings.work_dir)
    job_root = Path(settings.work_dir) / "jobs" / job_id
    clip_id = clip_id or job_id[:8]
    run_id = run_id or f"prod-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    frozen = ensure_frozen(store, job_root, clip_id)
    from . import english_remaster

    if english_remaster.enabled():          # after the names are settled and the corrections are in the frozen transcript: the finished thought the agent translates from (see english_remaster)
        from .dub_agent import native_client_config, new_agent_client

        import time as _t

        _began = _t.time()
        english_remaster.ensure(store.clip_dir(clip_id) / "native_dub", lambda: new_agent_client(native_client_config()), print)
        print(f"[prepare] english remaster: {_t.time() - _began:.0f} s")
    playbook = load_playbook(store, playbook_version) if playbook_version else current_playbook(store)

    from . import warm_start as ws

    seed_items = None
    start: Any = None
    if resume:
        print(f"[resume] continuing run {run_id} from its checkpoint")
    if repair_from:
        start = ws.from_run(store, repair_from, clip_id)
    elif not resume and not fresh:        # a job already dubbed starts from the best submission any earlier run made, not from nothing (--fresh turns it off)
        start = ws.choose(store, clip_id, exclude=(run_id,))
        print(f"[warm start] {'from ' + start.describe() if start else 'no earlier run of this job: a fresh start'}")
    if start is not None:
        repair_from = start.run_id
    if start is not None and not resume:
        seed_items = start.load_items()
        try:        # an earlier run may have typed a chosen spelling into a unit's text: the word goes back, the render respells it
            from .pronunciation_memory import load as load_memory, memory_path, restore_written_words

            seed_items, restored = restore_written_words(seed_items, list(load_memory(memory_path(Path(settings.work_dir)))["entries"].values()))
            for note in restored:
                print(f"[repair] {note}")
        except Exception as exc:
            print(f"[repair] respellings in the seeded text were not checked: {type(exc).__name__}")
    try:        # the stem analyser (ZulMorph) the decisions list is checked with: say up front whether this run can reach it
        from .zulu_stems import status as stem_status

        reached = stem_status()
        print(f"[stems] ZulMorph {'reached ' + str(reached['via']) if reached['available'] else 'NOT reachable: settled terms are compared by plain form only'}")
    except Exception as exc:        # noqa: BLE001 - never stops a run
        print(f"[stems] analyser check failed: {type(exc).__name__}")
    try:        # the copies of the voice this clip's length needs, running before the first measurement (a copy takes a minute or more to load; nothing is lost by waiting for it)
        wait_warm_voice(float(frozen.get("duration_s") or 0.0))
    except Exception as exc:        # noqa: BLE001 - warming is an optimisation, never a reason a run cannot start
        print(f"[voice] warm-up skipped: {type(exc).__name__}")
    judge = UnitJudge(new_chat_client(client.config)) if judge_meaning and hasattr(client, "config") else None
    workbench = Workbench(store, lambda: create_tts_backend(settings), judge=judge)
    if judge is None and hasattr(client, "config") and (os.environ.get("MATHULA_AGENT_GRAMMAR_REVIEW") or "1").strip().lower() not in {"0", "off", "false", "no"}:
        workbench.grammar_reviewer = UnitJudge(new_chat_client(client.config))        # the grammar reader the agent may call twice; the meaning judge stays off (--no-judge)
    if start is not None:        # the English each unit of the earlier submission was written against
        workbench.seed_unit_texts = start.unit_texts()
        try:        # the terms the earlier run settled (submit_dub decisions), so a repair does not word them again
            saved = start.directory / "decisions.json"
            if saved.is_file():
                workbench.seed_decisions = {str(e["english"]).casefold(): e for e in json.loads(saved.read_text(encoding="utf-8")).get("decisions") or [] if isinstance(e, dict) and e.get("english")}
        except (OSError, ValueError):
            pass
    try:        # the clusters the agent measured with (OMNIVOICE_SPAN_SENTENCES) are the run's own voice setting: the studio and the finish read them from here
        per_span = (os.environ.get("OMNIVOICE_SPAN_SENTENCES") or "").strip().lower()
        if per_span != "fill" and not (per_span.isdigit() and 1 <= int(per_span) <= 4):
            per_span = "1"          # the backend's own default (one sentence per generation) is recorded too: the studio and the finish are built in other processes whose environment may say otherwise (fill), and what the agent measured is what is rendered
        splice_off = (os.environ.get("OMNIVOICE_SPLICE") or "").strip().lower() in {"0", "false", "no", "off"}          # no name is cut from a primed sentence and put in (omnivoice_tts splice_names)
        spread_all = not focus_units and os.environ.get("OMNIVOICE_SPREAD_SLACK", "").strip().lower() == "all"
        spread_units = [] if (focus_reason and not spread_slack) else list(focus_units or [])        # the units the agent writes for natural density: their shortfall goes into pauses between their spans, in the finish and in what the agent is scored on
        speaker_pace: dict[str, float] = {}          # OMNIVOICE_PACE_PERCENT_SPEAKERS="SPEAKER_00=30": ONE percentage per speaker, the agent's measurements and the studio and the finish all use it
        for pair in (os.environ.get("OMNIVOICE_PACE_PERCENT_SPEAKERS") or "").split(","):
            who, _, share = pair.partition("=")
            if who.strip() and share.strip().replace(".", "", 1).isdigit():
                speaker_pace[who.strip()] = float(share)
        if not speaker_pace and start is None and (os.environ.get("OMNIVOICE_PACE_DECIDE") or "0").strip().lower() not in {"0", "off", "false", "no"} and ws.current_voice_provider() == "omnivoice" and hasattr(client, "_headers"):
            try:          # no percentage was set for the job: Gemini listens to each speaker's fastest stretch at each percentage and picks one (pace_decision.py); a decision the job already has is reused
                from . import pace_decision

                import time as _t

                _began = _t.time()
                speaker_pace = pace_decision.load_decision(Path(settings.work_dir) / "jobs" / job_id) or pace_decision.decide_for_job(settings, job_id, client, create_tts_backend(settings))
                print(f"[pace] decision took {_t.time() - _began:.0f} s")
            except Exception as exc:        # noqa: BLE001 - the voice's own pace stays, the run goes on
                print(f"[pace] not decided: {type(exc).__name__}: {str(exc)[:160]}")
        give_pace_to_voice(workbench, speaker_pace)          # the agent measures with the percentage it will be finished with (job b7da2ead: Gemini's +15% reached voice.json only, so the agent's lengths were the voice's own and the finished units came out up to 2.3 s off them)
        tagged: list[str] = []
        if ws.current_voice_provider() == "omnivoice":
            tagged = english_words(Path(settings.work_dir) / "jobs" / job_id, client)
            give_tags_to_voice(workbench, tagged)
        clause = re.fullmatch(r"\s*(\d{1,4})\s*/\s*(\d{1,4})\s*", os.environ.get("OMNIVOICE_CLAUSE_PAUSES") or "")          # "0/740": the least silence after a comma (0 = the voice's own) / a sentence (omnivoice_tts clause_pause_markers)
        anchor_floor = (os.environ.get("OMNIVOICE_ANCHOR_BLOCKS") or "").strip()          # "450": the blocks of a unit are placed where the English phrases begin, no join shorter than 450 ms (block_sync)
        no_follow = (os.environ.get("OMNIVOICE_NO_FOLLOW_AFTER") or "").strip()          # ".?!": nothing is spoken after a sentence that ends with one of these
        if (per_span or splice_off or spread_units or spread_all or speaker_pace or clause or no_follow or anchor_floor.isdigit() or tagged) and ws.current_voice_provider() == "omnivoice":
            voice_file = store.repeat_dir(run_id, clip_id, 1).parent / "voice.json"
            voice_file.parent.mkdir(parents=True, exist_ok=True)
            setting: dict[str, Any] = {}
            if per_span:
                setting["span_sentences"] = "fill" if per_span == "fill" else int(per_span)
            if splice_off:
                setting["splice"] = False
            if no_follow:
                setting["no_follow_after"] = no_follow
            if spread_units or spread_all:
                setting["spread_slack"] = True if spread_all else spread_units
            if speaker_pace:
                setting["pace_percent_speakers"] = speaker_pace
            if tagged:
                setting["tagged_words"] = tagged
            if anchor_floor.isdigit() and 100 <= int(anchor_floor) <= 1000:
                setting["anchor_blocks"] = {"floor_ms": int(anchor_floor)}
                run_on = (os.environ.get("OMNIVOICE_ANCHOR_RUN_ON_BELOW_MS") or "").strip()          # "300": a sentence whose English phrase follows a silence shorter than this follows the one before at once
                if run_on.isdigit() and 100 <= int(run_on) <= 1500:
                    setting["anchor_blocks"]["run_on_below_ms"] = int(run_on)
            if clause:
                setting["clause_pauses"] = {"comma": int(clause.group(1)), "stop": int(clause.group(2))}
            voice_file.write_text(json.dumps(setting), encoding="utf-8")
    except Exception as exc:        # noqa: BLE001 - never stops a run
        print(f"[voice] the run's voice settings were not saved: {type(exc).__name__}")
    if fit:        # stateless rounds in place of the agent loop (fit_dub): one small fresh call per round, the service keeps the state
        from .dub_agent import DEFAULT_MAX_RESIDUAL_DEAD_AIR_PCT
        from .fit_dub import DEFAULT_ROUNDS, run_fit

        lessons: list[str] = []
        try:
            from .fit_lessons import for_prompt

            lessons = for_prompt(Path(settings.work_dir))
        except Exception as exc:        # noqa: BLE001 - lessons are an improvement, never a reason a run cannot start
            print(f"[fit] no lessons read: {type(exc).__name__}")
        summary = run_fit(client, workbench, clip_id=clip_id, run_id=run_id, repeat=1, system_prompt=build_system_prompt(playbook, mode=mode, budget=budget, web=False),
                          max_dead_air_pct=DEFAULT_MAX_RESIDUAL_DEAD_AIR_PCT, rounds=fit_rounds or DEFAULT_ROUNDS, tts_budget=tts_budget,
                          seed_items=seed_items, lessons=lessons)
        try:
            from .fit_lessons import ingest

            print(f"[fit] lessons: {ingest(Path(settings.work_dir), job_id=job_id, run_id=run_id, clip_id=clip_id, directory=store.repeat_dir(run_id, clip_id, 1))}")
        except Exception as exc:        # noqa: BLE001 - never loses a run
            print(f"[fit] lessons not stored: {type(exc).__name__}: {str(exc)[:160]}")
    else:
        summary = run_agent(
            client, workbench, clip_id=clip_id, run_id=run_id, repeat=1, max_turns=max_turns,
            max_total_tokens=max_total_tokens, tts_budget=tts_budget, system_prompt=build_system_prompt(playbook, mode=mode, budget=budget, web=bool(getattr(client, "web_budget", 0))),
            playbook_version=playbook["version"], seed_items=seed_items, mode=mode, free_finish=(budget == "free"), resume=resume,
            dead_air_slack_pct=limits["dead_air_slack_pct"], compact_after_tokens=limits["compact_after_tokens"] if compact else 0,
            focus_growth_tokens=limits.get("focus_growth_tokens", 0) if compact else 0, focus_units=focus_units, focus_reason=focus_reason)
    try:        # the agent has stopped measuring: the copies of the voice held for it are given back now (they cost for as long as they are held; the process exit gives them back too)
        from .omnivoice_tts import release_voice

        release_voice()
    except Exception as exc:        # noqa: BLE001 - never loses a run
        print(f"[voice] release skipped: {type(exc).__name__}")
    run_dir = store.repeat_dir(run_id, clip_id, 1)
    print(f"[mem] agent finished: {rss_mb()} MB resident")
    met_bar = summary.get("stop_reason") in ("agent_finished", "bar_met") and not summary.get("unmet_at_end")          # a run that stopped by itself with the submission still off the bar has not met it
    report: dict[str, Any] = {
        "run_id": run_id, "clip_id": clip_id, "job_id": job_id, "playbook": playbook["version"],
        "stop_reason": summary.get("stop_reason"), "met_bar": met_bar, "unmet_at_end": summary.get("unmet_at_end"),
        "turns": summary.get("turns"), "tokens": summary.get("tokens"), "judge_tokens": summary.get("judge_tokens"),
        "clip": {k: frozen.get(k) for k in ("duration_s", "segment_count")},
        "voice_provider": ws.current_voice_provider(),
        **({"warm_start": {"from_run": start.run_id, "from_best": start.from_best, "voice_provider": start.voice_provider, "same_voice": start.same_voice, "key": list(start.key)}} if start is not None and not resume else {}),
        "headline": _headline(run_dir),
    }

    if render and (run_dir / "submission.json").is_file() and ws.current_voice_provider() == "omnivoice":
        try:        # the video to post and what to post it with, from the studio's audio (dub_finish); the legacy render below is for the other voices
            from .dub_finish import finish

            report["finish"] = finish(settings, job_id=job_id, run_id=run_id, clip_id=clip_id, opening_cut=opening_cut)
        except Exception as exc:        # a finishing problem must not lose the dub, the report or the lessons
            report["finish_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    elif render and (run_dir / "submission.json").is_file():
        try:
            from .dub_render import render_submission
            from .job_pronunciations import build as build_job_pronunciations

            # How the English words are said is the dictionary's sounds through the rules, written for this run's text: nothing the agent or an earlier job chose
            submission = json.loads((run_dir / "submission.json").read_text(encoding="utf-8"))
            report["pronunciations"] = [{"word": s["word"], "spelling": s["spelling"], "reading": s["reading"]}
                                        for s in build_job_pronunciations(job_root, [str(i.get("zulu_text") or "") for i in submission.get("items", [])], progress=lambda _m: None)]

            report["render"] = render_submission(settings, run_id=run_id, clip_id=clip_id, repeat=1, hook=hook, audio_only=audio_only)
            if hook and not audio_only:
                from .dub_publish import publish_handoff

                report["handoff"] = publish_handoff(Path(settings.work_dir), job_id=job_id, run_id=run_id, clip_id=clip_id)
        except Exception as exc:        # a render problem must not lose the dub, the report or the lessons
            report["render_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"

    if reflect_after and (run_dir / "trace.jsonl").is_file():
        try:
            reflection = reflect(client, playbook, {"r1": digest_run(run_dir)}, clip_note=SINGLE_RUN_NOTE)
            queued = queue_lessons(store, run_id=run_id, clip_id=clip_id, playbook=playbook, reflection=reflection)
            report["reflection"] = {"tokens": reflection.get("usage"), "diagnosis": reflection.get("diagnosis"),
                                    "queued": [q["edit"] for q in queued]}
        except Exception as exc:
            report["reflection_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"

    if mode == "training":        # what the agent recorded about its own decisions goes into the shared ledger (experience_ledger), so later jobs can learn from it
        try:
            from .experience_ledger import ingest_run

            report["experience_ledger"] = ingest_run(Path(settings.work_dir), job_id=job_id, run_id=run_id, clip_id=clip_id)
            print(f"[ledger] {report['experience_ledger']}")
        except Exception as exc:        # noqa: BLE001 - the ledger must never lose a run
            report["experience_ledger_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    atomic_write_json(run_dir / "production_report.json", report)
    return report


def _headline(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "scorecard.json"
    if not path.is_file():
        return {}
    headline = json.loads(path.read_text(encoding="utf-8")).get("headline") or {}
    keep = ("group_count", "groups_rushed", "collisions", "cross_speaker_collisions", "gate_failures",
            "residual_dead_air_pct", "meaning_loss_units", "tts_measurements")
    return {k: headline[k] for k in keep if k in headline}


def english_words(job_dir: Path, client: Any) -> list[str]:
    """This clip's words to be said the English way (spoken_english.classify), asked once per job and kept in native_dub/spoken_english.json; [] when the question could not be asked (the run goes on)."""
    from . import spoken_english

    kept = job_dir / "native_dub" / "spoken_english.json"
    try:
        if kept.is_file():
            return [str(w) for w in json.loads(kept.read_text(encoding="utf-8")).get("words") or []]
        if not hasattr(client, "_headers"):
            return []
        from .pace_decision import make_asker

        words = json.loads((job_dir / "analysis" / "transcript_en_raw.json").read_text(encoding="utf-8")).get("words") or []
        found = spoken_english.classify(" ".join(str(w.get("text") or "") for w in words), make_asker(client, max_tokens=8192))
        kept.parent.mkdir(parents=True, exist_ok=True)
        kept.write_text(json.dumps({"words": found}, ensure_ascii=False), encoding="utf-8")
        print(f"[voice] said the English way in this clip: {', '.join(found) or 'nothing'}")
        return found
    except Exception as exc:        # noqa: BLE001 - the words stay as the voice reads them
        print(f"[voice] the English words were not listed: {type(exc).__name__}: {str(exc)[:120]}")
        return []


def give_tags_to_voice(workbench: Any, words: list[str]) -> None:
    """The clip's English words go to the voice the agent measures with (the studio and the finish read them from the run's voice.json)."""
    if not words:
        return
    os.environ["OMNIVOICE_TAGGED_WORDS"] = ",".join(words)
    built = getattr(workbench, "_tts", None)
    if built is not None and isinstance(getattr(built, "tagged_words", None), dict):
        built.tagged_words.update({w.casefold(): "en" for w in words})


def give_pace_to_voice(workbench: Any, speaker_pace: Mapping[str, float]) -> None:
    """The percentage a job's speakers are spoken at (set by hand or decided by Gemini) goes to the voice the agent measures with: into the environment the voice is built from, and into the voice itself when
    it exists already.  The studio and the finish read it from the run's voice.json; without this the agent's measurements were made at the voice's own pace."""
    if not speaker_pace:
        return
    os.environ["OMNIVOICE_PACE_PERCENT_SPEAKERS"] = ",".join(f"{who}={float(share):g}" for who, share in sorted(speaker_pace.items()))
    built = getattr(workbench, "_tts", None)
    if built is not None and isinstance(getattr(built, "speaker_pace", None), dict):
        built.speaker_pace.update({str(who): float(share) for who, share in speaker_pace.items()})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mathula_tv.dub_production")
    parser.add_argument("--job", required=True, help="job id (a job that has been through native-translate --pass 1)")
    parser.add_argument("--clip", default=None, help="clip id (default: first 8 characters of the job id)")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--playbook", default=None, help="playbook version (default: the adopted one)")
    parser.add_argument("--prepare-only", action="store_true",
                        help="make the glossary, pronunciation research, prosody modes and voices, then stop")
    parser.add_argument("--repair-from", default=None, help="run id whose accepted submission to repair instead of dubbing again")
    parser.add_argument("--focus-units", default=None, help="with --repair-from: item ids (u-05,u-13) the run is about; the agent is told to change those units and no other")
    parser.add_argument("--focus-reason", default=None, help="with --focus-units: why those units are open (a text, or @file to read it from a file); the agent is given it as its task in place of the length brief")
    parser.add_argument("--fresh", action="store_true", help="do not start from the job's best earlier submission: draft the whole clip from nothing (the default for a job never dubbed before)")
    parser.add_argument("--hook", action="store_true",
                        help="render the hook edit and footer overlay and write the job-ID-named handoff files for posting")
    parser.add_argument("--no-render", action="store_true", help="skip the finish: with the OmniVoice voice the video with the footer card and the files to post it with (dub_finish)")
    parser.add_argument("--opening-cut", action="store_true", help="OmniVoice finish: also cut the opening to the hook's anchor (default: the whole video, with the footer card)")
    parser.add_argument("--audio-only", action="store_true",
                        help="synthesise, time and mix the dub audio and check it, but encode no video and make no hook (a quick check of a run; not the agent's training mode, see --mode)")
    parser.add_argument("--no-reflect", action="store_true")
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=None, help="token ceiling (default from the budget policy)")
    parser.add_argument("--budget", choices=("free", "lean"), default=None,
                        help="free (default, or MATHULA_AGENT_BUDGET): quality first, no pressure to economise, generous limits, the bar is a minimum and the agent decides when it is done. lean: tight limits, the bar ends the run")
    parser.add_argument("--mode", choices=("live", "training"), default=None,
                        help="live (default, or MATHULA_AGENT_MODE): token-lean, what runs in production. training: the agent also records its choice points and unit strategies, the model's reasoning summaries are kept, and thinking_report.md is written beside the trace")
    parser.add_argument("--resume", action="store_true", help="continue the run --run-id from its checkpoint (every turn saves one): nothing is redone, the conversation is restored whole")
    parser.add_argument("--pause", action="store_true", help="ask the running --run-id to stop at the end of its current turn and save its checkpoint; resume it with --resume")
    parser.add_argument("--web-search", type=int, default=None, help="web lookups (searches and pages opened) the agent may make to settle a name; default 6 in training mode, 0 in live mode (or MATHULA_AGENT_WEB)")
    parser.add_argument("--spread-slack", action="store_true", help="with --focus-units and --focus-reason: the time a focused unit's speech leaves short of its window goes into pauses between its sentences (written for natural density), as without a reason")
    parser.add_argument("--fit", action="store_true", help="fit the dub in stateless rounds (fit_dub): one small fresh model call per round, the service keeps the state, and the run's reports are compacted into lessons (fit_lessons); in place of the agent loop")
    parser.add_argument("--fit-rounds", type=int, default=None, help="with --fit: the most rewrite rounds after the first draft (default 3)")
    parser.add_argument("--no-compact", action="store_true", help="keep the whole conversation in context (no compaction): costs many more input tokens; for training runs")
    args = parser.parse_args(argv)

    from .config import load_settings
    from .dub_agent import native_client_config, new_agent_client, request_pause

    settings = load_settings()
    if args.pause or args.resume:
        if not args.run_id:
            parser.error("--pause and --resume need --run-id")
    if args.pause:
        from .experience_store import ExperienceStore

        folder = ExperienceStore(settings.work_dir).repeat_dir(args.run_id, args.clip or args.job[:8], 1)
        print(f"pause requested: {request_pause(folder)}  (the run stops at the end of its current turn; resume with --resume)")
        return 0
    if not args.prepare_only:
        start_warm_voice(settings, args.job)          # the voice wakes while the preparation runs
    prepared = prepare_agent_inputs(settings, args.job)
    if args.prepare_only:
        print(json.dumps(prepared, indent=2))
        return 0
    client = new_agent_client(native_client_config())
    from .dub_agent import agent_mode

    web = args.web_search if args.web_search is not None else int(os.environ.get("MATHULA_AGENT_WEB") or (6 if agent_mode(args.mode) == "training" else 0))
    client.web_budget = max(0, web)
    if client.web_budget:
        print(f"[web] the agent may make up to {client.web_budget} web lookups to settle a name")
    report = run_production(
        settings, client, job_id=args.job, clip_id=args.clip, run_id=args.run_id, playbook_version=args.playbook,
        render=not args.no_render, reflect_after=not args.no_reflect, judge_meaning=not args.no_judge,
        max_total_tokens=args.max_tokens, repair_from=args.repair_from, focus_units=[u.strip() for u in args.focus_units.split(",") if u.strip()] if args.focus_units else None,
        focus_reason=(Path(args.focus_reason[1:]).read_text(encoding="utf-8") if str(args.focus_reason or "").startswith("@") else args.focus_reason), hook=args.hook, audio_only=args.audio_only,
        mode=args.mode, compact=not args.no_compact, budget=args.budget, resume=args.resume, fresh=args.fresh, opening_cut=args.opening_cut, spread_slack=args.spread_slack, fit=args.fit, fit_rounds=args.fit_rounds)
    print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    return 0 if report["met_bar"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
