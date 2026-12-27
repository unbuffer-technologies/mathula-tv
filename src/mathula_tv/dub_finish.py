"""Finish a dub: the video to post, and everything to post it with, from the run's Studio audio.

    python -m mathula_tv.dub_finish --job <job id> --run <run id> [--opening-cut] [--new-hook]

The listener hears the dub in the Studio (every unit made once, with the draws that were picked); this makes the video from that same audio:

1. the Studio's whole dub (built now if it is not, with the run's own voice settings: ``<run>/<clip>/voice.json``),
2. the dubbed master: the original picture, never retimed or re-encoded, with the dub as its sound,
3. the publication step: the footer hook card over the picture and the editorial package (hook, caption, hashtags, search keywords) from one Gemini call; the whole video is kept unless
   ``opening_cut`` asks for the opening to be cut (a clip of a minute or two has nothing to cut; the editorial call is saved, so a second finish keeps the same hook unless ``new_hook``),
4. the hand-over: ``<job>/output/final_dubbed_<job>.mp4``, ``dubbed_master_<job>.mp4`` and the paste-ready ``tiktok_caption_zu_<job>.txt`` (caption, a blank line, the hashtags), hashtags, cover,
   search keywords and SEO files (dub_publish).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Callable


def _duration(video: Path) -> float:
    out = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video)])
    return float(out.decode().strip())


def mux_master(source_video: Path, dub_track: Path, output: Path) -> Path:
    """The source picture, copied as it is, with the dub as its sound (stereo AAC at 48 kHz), padded with silence to the picture's length."""
    length = _duration(Path(source_video))
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(source_video), "-i", str(dub_track), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
                    "-af", f"apad=whole_dur={length},aformat=channel_layouts=stereo", "-t", str(length), "-movflags", "+faststart", str(output)], check=True)
    return Path(output)


def master_loudness(source_video: Path, dub_track: Path, output: Path, *, progress: Callable[[str], None] = print) -> dict[str, Any]:
    """The master's integrated loudness brought to the feed's -14 LUFS (loudness): measured on the finished master, one gain for all of it, a limiter at -3 dB above it, measured again.  The master is made
    again from the same picture and track with the gain in its audio filter (the picture is copied again, never re-encoded).  The master as it was when it cannot be measured; never a reason a finish fails."""
    try:
        from . import loudness

        before = loudness.measure(output)
        if not before:
            progress("[finish] loudness: the master could not be measured; left as it is")
            return loudness.result(None, None, 0.0)
        gain = loudness.gain_to(before["lufs"])
        if abs(gain) < 0.2:
            progress(f"[finish] loudness: {before['lufs']:.1f} LUFS, already at the target")
            return loudness.result(before, before, 0.0)
        length = _duration(Path(source_video))
        louder = Path(output).with_name(Path(output).stem + ".loud.mp4")

        def render(gain_db: float) -> dict[str, float] | None:
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(source_video), "-i", str(dub_track), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
                            "-af", f"apad=whole_dur={length},aformat=channel_layouts=stereo,{loudness.audio_filter(gain_db)}", "-t", str(length), "-movflags", "+faststart", str(louder)], check=True)
            return loudness.measure(louder)

        after = render(gain)
        if after and loudness.TARGET_LUFS - after["lufs"] > 0.4:           # the limiter held peaks the gain pushed over the ceiling, so the loudness fell short: one more gain for what is missing
            progress(f"[finish] loudness: {after['lufs']:.1f} LUFS after {gain:+.1f} dB (the limiter held the peaks); adding {loudness.TARGET_LUFS - after['lufs']:.1f} dB")
            gain += min(loudness.TARGET_LUFS - after["lufs"], 4.0)
            after = render(gain) or after
        louder.replace(output)
        progress(f"[finish] loudness: {before['lufs']:.1f} LUFS -> " + (f"{after['lufs']:.1f} LUFS (peak {after['peak_db']:.1f} dBFS)" if after else "not measured") + f" with {gain:+.1f} dB and a limiter at {loudness.CEILING_DB} dB")
        return loudness.result(before, after, gain)
    except Exception as exc:          # noqa: BLE001 - mastering is an improvement, never a reason a finish fails
        progress(f"[finish] loudness stage skipped ({type(exc).__name__}: {exc})")
        return {"skipped": f"{type(exc).__name__}: {exc}"}


def studio_track(console: Any, job_id: str, run_id: str, *, progress: Callable[[str], None] = print, poll_seconds: float = 5.0) -> Path:
    """The whole dub of the run as one audio file (the Studio's), waiting for the units to be made."""
    started = time.time()
    while True:
        answer = console.studio_run(job_id, run_id)
        if answer.get("ready"):
            progress(f"[finish] studio audio ready: {answer['seconds']} s, in {time.time() - started:.0f} s")
            return Path(console.audio_dir) / Path(str(answer["url"])).name
        progress(f"[finish] studio: {answer.get('made')} of {answer.get('total')} units made")
        time.sleep(poll_seconds)


def seam_audit(store: Any, track: Path, run_id: str, clip_id: str, folder: Path, *, progress: Callable[[str], None] = print) -> list[dict[str, Any]]:
    """The places of the dub's audio worth listening to (cut_audit): printed, and kept as ``cut_audit.json`` beside the master.  Never a reason a finish fails."""
    try:
        from .cut_audit import audit_track, report

        items = json.loads((store.repeat_dir(run_id, clip_id, 1) / "submission.json").read_text(encoding="utf-8"))["items"]
        flags = audit_track(track, items)
        Path(folder).mkdir(parents=True, exist_ok=True)
        (Path(folder) / "cut_audit.json").write_text(json.dumps(flags, ensure_ascii=False, indent=2), encoding="utf-8")
        progress(f"[finish] seam audit: {len(flags)} place(s) to listen to" + (":" if flags else ""))
        for line in report(flags):
            progress("[finish]   " + line)
        return flags
    except Exception as exc:          # noqa: BLE001 - an audit is a help, not a gate
        progress(f"[finish] seam audit skipped ({type(exc).__name__}: {exc})")
        return []


def acronym_audit(console: Any, job_id: str, run_id: str, track: Path, folder: Path, *, progress: Callable[[str], None] = print) -> list[dict[str, Any]]:
    """Every spelled acronym of the dub (EFF, ANC, we-EFF) with its seconds and, where its letters can be read, what a phone recogniser heard (acronym_listen): printed where it heard a letter missing or
    repeated, and kept as ``acronym_listen.json`` beside the master.  A reading to listen to, never a gate, and never a reason a finish fails."""
    try:
        from . import acronym_listen

        answer = console.studio_run(job_id, run_id)
        rows = acronym_listen.track_rows(track, answer.get("sentences") or [])
        Path(folder).mkdir(parents=True, exist_ok=True)
        (Path(folder) / "acronym_listen.json").write_text(json.dumps({"note": acronym_listen.CAVEAT, "acronyms": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
        lines = acronym_listen.report(rows)
        progress(f"[finish] acronyms: {len(rows)} in the dub, {len(lines)} to listen to" + (":" if lines else ""))
        for line in lines:
            progress("[finish]   " + line)
        return rows
    except Exception as exc:          # noqa: BLE001 - a listen list is a help, not a gate
        progress(f"[finish] acronym listen list skipped ({type(exc).__name__}: {exc})")
        return []


def defect_audit(console: Any, job_id: str, run_id: str, track: Path, folder: Path, *, progress: Callable[[str], None] = print) -> list[dict[str, Any]]:
    """Where the dub has a word stretched far past its unit's pace or a hole of silence inside a word (draw_defects), per unit, printed and kept as ``draw_defects.json`` beside the master.  A reading to
    listen to, never a gate and never a reason a finish fails."""
    try:
        import soundfile as sf

        from . import draw_defects

        answer = console.studio_run(job_id, run_id)
        audio, rate = sf.read(str(track), dtype="float32")
        audio = audio.mean(axis=1) if audio.ndim > 1 else audio
        found: list[dict[str, Any]] = []
        for unit in answer.get("units") or []:
            first, last = float(unit["start_s"]), float(unit["end_s"])
            words = [{"text": w["text"], "start_s": w["start"] - first, "end_s": w["end"] - first, "span": sentence["index"]}
                     for sentence in answer.get("sentences") or [] if sentence.get("unit") == unit["index"] for w in sentence.get("words") or []]
            here = draw_defects.check_words(audio[int(first * rate):int(last * rate)], rate, words, offset_s=first)
            long_gaps = {(d["word"], d.get("span")) for d in here if d["kind"] == "long_gap_in_sentence"}
            here += [d for d in draw_defects.unmarked_pauses(words, offset_s=first) if (d["word"], d.get("span")) not in long_gaps]          # a pause inside a phrase that the text has no comma for
            for defect in sorted(here, key=lambda d: d["at_s"]):
                found.append({**defect, "unit": unit["index"] + 1})
        found += draw_defects.unit_overlaps(answer.get("units") or [])          # the placed audio, not the measured lengths: a unit that still runs into the next one is listed, never silent
        Path(folder).mkdir(parents=True, exist_ok=True)
        (Path(folder) / "draw_defects.json").write_text(json.dumps({"defects": found}, ensure_ascii=False, indent=2), encoding="utf-8")
        progress(f"[finish] draw defects: {len(found)} to listen to" + (":" if found else ""))
        for defect, line in zip(found, draw_defects.lines(found)):
            progress(f"[finish]   unit {defect['unit']}  {line}")
        return found
    except Exception as exc:          # noqa: BLE001 - a listen list is a help, not a gate
        progress(f"[finish] draw defect list skipped ({type(exc).__name__}: {exc})")
        return []


def original_audio_over_others(console: Any, job_id: str, run_id: str, track: Path, source_video: Path, folder: Path, work_dir: Path, *, progress: Callable[[str], None] = print) -> Path:
    """The dub track with the source's own audio over the stretches the agent left to other voices (``leaves_out``) that no unit speaks (original_audio).  The picture is not cut; the confused part
    is heard as it was said.  The track as it was when there is nothing left to others, or when anything here fails (an improvement, never a reason a finish fails)."""
    try:
        from . import original_audio
        from .comma_check import load_words

        answer = console.studio_run(job_id, run_id)
        _root, items = console._items(job_id, run_id)
        spans = original_audio.left_to_others(load_words(Path(work_dir) / "jobs" / job_id), items, answer.get("units") or [])
        from . import source_audio_spans

        kept = [(s["start_s"], s["end_s"]) for s in source_audio_spans.load(Path(work_dir) / "jobs" / job_id)]          # a language the dub does not translate (Sepedi): the speaker's own audio, whole
        if kept:
            spans = sorted(set(spans) | set(original_audio.outside(kept, [(float(u["start_s"]), float(u["end_s"])) for u in answer.get("units") or []])))
        if not spans:
            return track
        laid = original_audio.lay(track, source_video, spans, answer.get("units") or [], Path(folder) / "dub_with_original_audio.wav")
        progress("[finish] the original audio is played where other voices talk and the dub is silent: " + ", ".join(f"{a:.1f}-{b:.1f} s" for a, b in spans))
        return laid
    except Exception as exc:          # noqa: BLE001 - an improvement, never a gate
        progress(f"[finish] original audio over the other voices skipped ({type(exc).__name__}: {exc})")
        return track


def interjections_over(console: Any, job_id: str, run_id: str, track: Path, folder: Path, work_dir: Path, *, progress: Callable[[str], None] = print) -> Path:
    """The dub track with what another speaker threw in over the one with the floor, in that speaker's voice (cut_ins).  The track as it was when there is none, or when anything here fails (an improvement,
    never a reason a finish fails)."""
    try:
        from . import cut_ins

        if not cut_ins.enabled():
            return track
        _root, items = console._items(job_id, run_id)
        job_dir = Path(work_dir) / "jobs" / job_id

        def ask(parts: list[dict[str, Any]]) -> Any:
            import os

            from .gemini_client import GeminiClient, gemini_config_from_environment
            from .pace_decision import make_asker

            return make_asker(GeminiClient(gemini_config_from_environment(os.environ)), max_tokens=12000)(parts)

        found = cut_ins.find(job_dir, items, ask, progress=progress)
        if not found:
            return track
        backend = console._omni_with(console._run_voice(job_id, run_id))
        corpus = Path(console._store().root) / "corpus" / job_id[:8]

        from .native_dub import _native_dub_rules_only_text          # figures and money written as they are said, as for every sentence of the dub

        def speak(x: dict[str, Any]) -> tuple[Any, int]:
            start, end = int(float(x["start_s"]) * 1000), int(float(x["end_s"]) * 1000)
            group = {"group_id": f"cut-in-{start}", "speaker_id": x["speaker_id"], "start_ms": start, "source_end_ms": end, "source_span_ms": end - start}
            audio, rate, _answer, _report, _ref = backend.speak(group, [_native_dub_rules_only_text(str(x["zulu"]))], [], corpus)
            return audio, rate

        laid = cut_ins.lay(track, found, speak, Path(folder) / "dub_with_cut_ins.wav")
        progress("[finish] said over the speaker who has the floor: " + "; ".join(f"{x['start_s']:.1f} s '{x['zulu']}' ({x['english']})" for x in found))
        return laid
    except Exception as exc:          # noqa: BLE001 - an improvement, never a gate
        progress(f"[finish] interjections skipped ({type(exc).__name__}: {exc})")
        return track


LAST_FINISH = "last_finish.json"          # beside the shipped files: which run they are, and the title words to check


def title_words_not_seen(work_dir: Path, hook: str, dub_texts: Any) -> list[str]:
    """The footer title's words that neither the dub says nor real text writes (hook_spelling.unseen_words): the title is written by a separate call that no other check reads.  Report only; empty
    when the text resources are not installed."""
    try:
        from . import attestation, hook_spelling, zulu_stems

        resources = attestation.load(Path(work_dir))
        if resources is None:
            return []
        return hook_spelling.unseen_words(hook, [str(t) for t in dub_texts], resources.attested, reads=lambda words: {w for w, found in zulu_stems.analyse(words).items() if found})
    except Exception:  # noqa: BLE001 - a second look, never a reason a finish fails
        return []


def record_finish(output: Path, run_id: str, title_words: list[str]) -> None:
    """What the output folder now holds, written by every finish: a later step may finish another run (dub_reword), and whoever reads the wording afterwards must read that one."""
    output.mkdir(parents=True, exist_ok=True)
    (output / LAST_FINISH).write_text(json.dumps({"run": run_id, "title_words": title_words}, ensure_ascii=False), encoding="utf-8")


def finish(settings: Any, *, job_id: str, run_id: str, clip_id: str | None = None, opening_cut: bool = False, new_hook: bool = False,
           progress: Callable[[str], None] = print, console: Any = None, provider: Any = None) -> dict[str, Any]:
    from . import native_dub as nd
    from .dub_publish import publish_handoff
    from .dub_render import prepare_render_root
    from .experience_store import ExperienceStore
    from .orchestrator import Orchestrator

    clip_id = clip_id or job_id[:8]
    work_dir = Path(settings.work_dir)
    store = ExperienceStore(work_dir)
    root, info, _voices = prepare_render_root(store, work_dir, run_id=run_id, clip_id=clip_id, repeat=1)
    job = Orchestrator(settings).jobs.load(info["job_id"])
    paths = nd.native_dub_paths(root)

    if console is None:
        from .console import Console

        console = Console(work_dir)
    track = studio_track(console, job_id, run_id, progress=progress)
    seams = seam_audit(store, track, run_id, clip_id, Path(paths.video).parent, progress=progress)
    acronyms = acronym_audit(console, job_id, run_id, track, Path(paths.video).parent, progress=progress)
    defects = defect_audit(console, job_id, run_id, track, Path(paths.video).parent, progress=progress)
    source = nd.resolve_job_source_video(job, work_dir / "jobs" / job_id)
    track = original_audio_over_others(console, job_id, run_id, track, source, Path(paths.video).parent, work_dir, progress=progress)
    track = interjections_over(console, job_id, run_id, track, Path(paths.video).parent, work_dir, progress=progress)
    master = mux_master(source, track, Path(paths.video))
    mastering = master_loudness(source, track, master, progress=progress)
    progress(f"[finish] dubbed master: {master.name} ({master.stat().st_size / 1e6:.1f} MB)")

    pass2 = nd.read_json(paths.pass2)
    segments = list(nd.read_json(paths.pass1_sentences).get("records") or [])
    if pass2.get("temporal_mask_mode"):
        _groups, translations = nd._temporal_mask_groups_for_render(pass2, segments)
    else:
        translations = {item["segment_id"]: item["spoken_text"] for item in pass2["translations"]}
    if provider is None:
        import os

        from .foundry_grok import create_native_gpt_provider

        provider = create_native_gpt_provider(dict(os.environ), progress=progress)
    publication = nd.render_native_hook_publication(job=job, job_root=root, master_video=master, segments=segments, translations=translations, provider=provider, force=new_hook,
                                                    apply_opening_cut=opening_cut, progress=progress)
    handoff = publish_handoff(work_dir, job_id=job_id, run_id=run_id, clip_id=clip_id)
    selection = json.loads(paths.publication_selection.read_text(encoding="utf-8")).get("selection") or {}
    strange = title_words_not_seen(work_dir, str(selection.get("hook_text") or ""), translations.values())
    if strange:
        progress("[finish] title words that neither the dub nor real text has: " + ", ".join(strange))
    record_finish(Path(work_dir) / "jobs" / job_id / "output", run_id, strange)
    result = {"run": run_id, "job": job_id, "seam_flags": seams, "acronym_flags": [r for r in acronyms if r.get("notes")], "draw_defects": defects, "opening_cut": bool(opening_cut), "loudness": mastering, "hook": selection.get("hook_text"), "hook_spelling_fixes": selection.get("hook_spelling_fixes") or [],
              "hook_words_not_in_real_text": strange, "master": str(master), "publication_video": str(publication["output"]["path"]), "handoff": handoff}
    progress(f"[finish] done: {handoff.get('final_video')}")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mathula_tv.dub_finish")
    parser.add_argument("--job", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--clip", default=None)
    parser.add_argument("--opening-cut", action="store_true", help="also cut the opening to the hook's anchor (default: keep the whole video: the footer card only)")
    parser.add_argument("--new-hook", action="store_true", help="ask the editorial model again instead of keeping the saved hook, caption and hashtags")
    args = parser.parse_args(argv)

    from .config import load_settings

    settings = load_settings()
    print(json.dumps(finish(settings, job_id=args.job, run_id=args.run, clip_id=args.clip, opening_cut=args.opening_cut, new_hook=args.new_hook), indent=2, ensure_ascii=False, default=str))
    from .dub_grammar_fix import record_measured_vs_finished

    record_measured_vs_finished(settings, args.job, args.run)          # the agent's measured length against the finished one, beside the master (it was written by the repair stage, which now runs before the finish)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
