"""The agent's draw tools: hear the draws of a sentence, choose one.

The voice says every sentence in ONE draw per seed; a retake (``draws.py``) is another seed at the same pin, and which one sounds like the speaker was the user's call in the Studio's Draws tab.  These two tools
let the agent make it: ``hear_draws`` speaks the unit with each of a few retakes of one sentence and has a listener (``draw_listen``) compare them with the English speaker's own delivery, the sentence in its
place between its neighbours; ``choose_draw`` records the agent's choice in the same marks the Studio reads (tagged as the agent's, with its reason), so the render says the sentence that way and the listener
can see, and change, every pick.  The listener's report is evidence, never a choice: Gemini is unstable between calls, and the report says whether its calls agree.

Ceilings (a repair loop with no ceiling is not allowed here): MAX_SENTENCES sentences may be heard per run, TRIES draws of each, ``draw_listen.CALLS`` listening calls (plus the speaker's profile) per hearing, and a
sentence already heard may be heard again only MAX_HEARINGS times.  A mark belongs to the exact sentence text and the reference clip, so the tools are for a final text: change the wording and the mark is stale.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

MAX_SENTENCES = 12              # sentences of a run the agent may hear draws of
TRIES = 4                       # draws (retakes) heard of one sentence
MAX_HEARINGS = 2                # hearings of one sentence
CONTEXT_NOTE = ("the whole unit is spoken with each retake of this sentence and the listener hears the sentence in its place between its neighbours; the voice is the run's own (its pace pin and reference clip); "
                "the listener is Gemini and varies between calls: weigh calls_agree_on_best, never take the ranking as the answer")


def _state(wb: Any) -> dict[str, Any]:
    return wb.__dict__.setdefault("_draw_state", {"heard": {}, "chosen": {}})


def _unit(wb: Any, item_id: str, sentence: int) -> dict[str, Any]:
    """The unit, its sentences as the voice is given them, the reference clip and the corpus folder; raises ValueError with what the agent needs to correct the call."""
    from .dub_voices import pick_voice_info

    backend = wb.tts
    if not (hasattr(backend, "plan") and hasattr(backend, "speak") and hasattr(backend, "reference_for")):
        raise ValueError("draws are a feature of the OmniVoice voice; this run speaks with another")
    items = getattr(wb, "last_items", None)
    if not items:
        raise ValueError("submit a complete dub first: draws are heard on the units of your current submission")
    unit = next((u for u in items if str(u.get("item_id")) == str(item_id)), None)
    if unit is None:
        raise ValueError(f"no unit {item_id!r} in your current submission: {[str(u.get('item_id')) for u in items][:12]}")
    corpus = Path(str(wb.pronunciation_root)) if getattr(wb, "pronunciation_root", None) else None
    if corpus is None:
        raise ValueError("this run has no corpus folder for the clip: open the clip first")
    speaker = str(unit.get("speaker_id") or "SPEAKER_00")
    start, end = int(unit.get("start_ms") or 0), int(unit.get("end_ms") or 0)
    group = {"group_id": str(unit.get("item_id")), "speaker_id": speaker, "start_ms": start, "source_end_ms": end, "source_span_ms": end - start,
             "parts": [{"type": "text", "segment_id": "s", "text": str(unit.get("zulu_text") or "")}]}
    info = pick_voice_info(wb.voices, speaker, start, end, wb.segments) or {}
    voice = {"selected_voice": str(info.get("selected_voice") or getattr(backend, "default_voice", "") or "")}
    spans, gaps = backend.plan(group, voice, corpus)
    spans = [str(s) for s in spans]
    if not 1 <= int(sentence) <= len(spans):
        raise ValueError(f"unit {item_id} has {len(spans)} sentence(s) as the voice is given them (1-{len(spans)}): {[s[:40] for s in spans]}")
    return {"unit": unit, "group": group, "spans": spans, "gaps": list(gaps), "k": int(sentence) - 1, "corpus": corpus, "backend": backend, "ref": backend.reference_for(group, corpus)}


def _source_wav(wb: Any, start_ms: int, end_ms: int) -> bytes:
    import numpy as np
    import soundfile as sf

    from .pace_decision import wav_bytes

    entry = wb.store.load_corpus()["clips"][wb._episode()["clip_id"]]
    path = Path(wb.store.root).parent / "jobs" / str(entry["job_id"]) / "audio" / "analysis_mono.wav"
    audio, rate = sf.read(str(path), dtype="float32")
    audio = audio.mean(axis=1) if audio.ndim > 1 else audio
    return wav_bytes(np.asarray(audio[int(start_ms / 1000.0 * rate):int(end_ms / 1000.0 * rate)]), int(rate))


def _ask() -> Any:
    import os

    from .dub_service_mcp import load_env
    from .gemini_client import GeminiClient, gemini_config_from_environment
    from .pace_decision import make_asker

    env = {**os.environ, **load_env()}
    return make_asker(GeminiClient(gemini_config_from_environment(env)), max_tokens=24000)


def hear_draws(wb: Any, item_id: str, sentence: int, retakes: list[int] | None = None, ask: Any = None) -> dict[str, Any]:
    from . import draw_listen, draws
    from .pace_decision import wav_bytes
    from .voice_estimator import real_voice

    state = _state(wb)
    key = f"{item_id}#{int(sentence)}"
    if key not in state["heard"] and len(state["heard"]) >= MAX_SENTENCES:
        return {"error": "ceiling", "detail": f"draws were heard of {MAX_SENTENCES} sentences already in this run: choose among them or leave the rest as the voice made them"}
    if state["heard"].get(key, {}).get("hearings", 0) >= MAX_HEARINGS:
        return {"error": "ceiling", "detail": f"this sentence was heard {MAX_HEARINGS} times already: choose among the draws you have, or leave it"}
    try:
        u = _unit(wb, item_id, sentence)
    except ValueError as exc:
        return {"error": "bad_request", "detail": str(exc)}
    k, spans, corpus, ref, backend = u["k"], u["spans"], u["corpus"], u["ref"], u["backend"]
    store = draws.load(corpus)
    current = draws.retake_for(store, spans[k], ref.start_s, ref.end_s)
    seed = draws.seed_for(store, spans[k], ref.start_s, ref.end_s)          # a draw kept as its seed is not a retake number: it is heard as "marked", as the render says it
    wanted: list[Any] = ["marked"] if seed is not None else []
    for n in [current, *(retakes or []), *range(draws.MAX_RETAKE + 1)]:
        if isinstance(n, int) and not isinstance(n, bool) and 0 <= n <= draws.MAX_RETAKE and n not in wanted:
            wanted.append(n)
        if len(wanted) >= TRIES:
            break
    folder = Path(wb._episode()["dir"]) / "draws"
    folder.mkdir(parents=True, exist_ok=True)
    candidates: list[tuple[Any, bytes]] = []
    files: dict[Any, str] = {}
    import soundfile as sf

    for n in wanted:
        with real_voice(backend):          # draws are heard: the computed stand-in has nothing to hear
            audio, rate, _answer, _report, _ref = backend.speak(u["group"], spans, u["gaps"], corpus, retakes=None if n == "marked" else {k: n})
        candidates.append((n, wav_bytes(audio, rate)))
        path = folder / f"{item_id}_s{k + 1}_r{n}.wav"
        sf.write(str(path), audio, int(rate))
        files[n] = str(path)
    asker = ask or _ask()
    words = spans[k].split()
    report = draw_listen.hear(asker, _source_wav(wb, int(u["unit"]["start_ms"]), int(u["unit"]["end_ms"])), candidates, " ".join(words[:5]))
    state["heard"][key] = {"hearings": state["heard"].get(key, {}).get("hearings", 0) + 1, "retakes": wanted}
    return {"item_id": str(item_id), "sentence": int(sentence), "text": spans[k], "current_retake": current, **({"marked_seed": seed, "note_marked": "the draw now marked (heard as 'marked') is a seed picked by hand; choosing a retake replaces it"} if seed is not None else {}),
            "retakes_heard": wanted, **report, "files": files,
            "sentences_heard_this_run": len(state["heard"]), "ceiling_sentences": MAX_SENTENCES, "note": CONTEXT_NOTE}


def choose_draw(wb: Any, item_id: str, sentence: int, retake: int, why: str = "") -> dict[str, Any]:
    from . import draws

    if not isinstance(retake, int) or isinstance(retake, bool) or not 0 <= retake <= draws.MAX_RETAKE:
        return {"error": "bad_request", "detail": f"a draw is a whole number from 0 to {draws.MAX_RETAKE}"}
    try:
        u = _unit(wb, item_id, sentence)
    except ValueError as exc:
        return {"error": "bad_request", "detail": str(exc)}
    mark = draws.commit(u["corpus"], u["spans"][u["k"]], u["ref"].start_s, u["ref"].end_s, retake, unit=str(item_id), note=f"agent: {str(why).strip()}"[:300])
    _state(wb)["chosen"][f"{item_id}#{int(sentence)}"] = {"retake": retake, "why": str(why).strip()[:300]}
    return {"ok": True, "item_id": str(item_id), "sentence": int(sentence), "retake": retake, "ref": mark["ref"], "note": "recorded in the draw marks the Studio reads (tagged as yours); the render says this sentence in that draw. "
            "The mark belongs to this exact text and reference clip: change the wording and it no longer applies."}
