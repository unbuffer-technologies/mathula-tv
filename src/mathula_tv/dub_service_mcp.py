"""MCP service: ONE call dubs a video.  The caller says which video; everything else happens behind the call and the answer is where the dub's audio is.

    python -m mathula_tv.dub_service_mcp            (stdio; run it on the machine that holds the pipeline, e.g. over ssh)

``dub_video(video)``: a YouTube / X link, a local file, or a job id.  The stages run one after the other, each remembered by a marker file so the same call made again resumes where it stopped
(a stage that finished is not done twice, a run in progress is picked up by its checkpoint):

    submit -> upload -> transcribe -> pass 1 (restoration) -> the agent (reasons, estimates, generates, fits the time) -> finish (the audio and video) -> audio

The time fitting is the agent's own loop inside ``dub_production``; this service only starts it and waits.  One dub at a time (a second call while one runs is told so: two agents at once share one model
deployment and one voice service).  ``dub_status(video)`` says which stage a video is in and the end of its log.  Progress is reported while it runs (a heartbeat every 30 s); a dub takes 40-90 minutes, so the
client's tool timeout has to allow that (Claude Code: ``MCP_TOOL_TIMEOUT``), or call again after a timeout: the work goes on in the service and the next call attaches to it.

The standing settings of the Mathula pipeline are the defaults of ``STANDING_ENV`` and can be overridden by the environment of the service.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

try:                                                  # at module level so the tool signatures below resolve (annotations are strings); the tests do not need mcp
    from mcp.server.mcpserver import Context, MCPServer
except ImportError:           # pragma: no cover
    Context = MCPServer = None  # type: ignore[assignment,misc]

ROOT = Path(__file__).resolve().parents[2]
STAGES = ("submit", "upload", "transcribe", "pass1", "agent", "repair", "finish", "reword", "audio")
# several sentences to a generation ("fill"): one rhythm across them.  One sentence to a generation with its own fitting loop (MATHULA_FIT_LOOP) was tried on 2026-12-23/24 and lost by ear: every sentence
# its own speed, "producing a lower quality" (user, 2026-12-24).
STANDING_ENV = {"OMNIVOICE_SPAN_SENTENCES": "1", "OMNIVOICE_NATURAL_PACE": "1", "OMNIVOICE_NO_FOLLOW_AFTER": ".?!", "OMNIVOICE_MIX_REACH_S": "0.10", "OMNIVOICE_ONE_BACKGROUND": "1", "MATHULA_DRAWS_PER_DAY": "300", "MATHULA_REMASTER_ENGLISH": "1", "GEMINI_THINKING": "medium", "MATHULA_ROLE_HOLDERS": "1",
                # placement (job 66b33a83, 801d7c80): the blocks of a unit go where the English phrases begin (block_sync: no join shorter than 450 ms; a sentence whose English phrase follows less than 300 ms of silence follows the one before at once),
                # the least silence after a full stop is 740 ms and after a comma the voice's own.  The agent measures with them (placed_measure) and dub_production writes them to voice.json, so the finish places the unit as the agent measured it.
                "OMNIVOICE_ANCHOR_BLOCKS": "450", "OMNIVOICE_ANCHOR_RUN_ON_BELOW_MS": "300", "OMNIVOICE_CLAUSE_PAUSES": "0/740"}
AGENT_BELOW_BAR = 2             # dub_production's exit code for "finished below the bar": the run still has a submission, not a failure
HEARTBEAT_S = 30
MIN_FREE_TO_START_GB = 3.0      # no stage starts with less than this free (the listener, 2026-12-27)
_JOB_ID = re.compile(r"^[0-9a-f]{8,32}$")
_UPLOAD = ("import sys\nfrom mathula_tv.config import load_settings\nfrom mathula_tv.orchestrator import Orchestrator\napp = Orchestrator(load_settings())\njob = app.jobs.load(sys.argv[1])\n"
           "if 'upload' not in job.completed_stages:\n    app.upload(job)\nprint('state', app.jobs.load(sys.argv[1]).state)\n")


class Busy(RuntimeError):
    pass


def video_key(video: str) -> str:
    """A short stable name for a video: its job id prefix, or a hash of its link or path."""
    text = str(video).strip()
    if _JOB_ID.match(text):
        return text[:8]
    return "v" + hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]


def load_env(root: Path = ROOT) -> dict[str, str]:
    """The service's environment: the process environment, the project's .env, and the standing settings underneath."""
    env = dict(STANDING_ENV)
    path = root / ".env"
    if path.is_file():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip().removeprefix("export ").strip()] = v.strip().strip("'\"")
    env.update(os.environ)
    if env.get("MATHULA_FIT_LOOP") == "1" and env.get("GEMINI_THINKING") == STANDING_ENV["GEMINI_THINKING"]:          # fitting by reasons: more thought per turn, fewer turns
        env["GEMINI_THINKING"] = "high"
    return env


class Pipeline:
    """The stages of one dub.  ``runner(argv, log_path, env) -> exit code`` runs a command (injectable for tests); ``beat(stage, seconds)`` is called while a stage runs."""

    def __init__(self, root: Path = ROOT, *, runner: Callable[..., int] | None = None, python: str | None = None, env: dict[str, str] | None = None) -> None:
        self.root = Path(root)
        self.python = python or sys.executable
        self.env = env if env is not None else load_env(self.root)
        self.runner = runner or self._run
        self.state_root = self.root / "night" / "service"

    # -- plumbing ---------------------------------------------------------------------------------
    def folder(self, video: str) -> Path:
        path = self.state_root / video_key(video)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _run(self, argv: Sequence[str], log: Path, env: dict[str, str], beat: Callable[[float], None] | None = None) -> int:
        started = time.time()
        with open(log, "w", encoding="utf-8") as out:
            proc = subprocess.Popen(list(argv), cwd=str(self.root), env={**os.environ, **env, "PYTHONPATH": str(self.root / "src")}, stdout=out, stderr=subprocess.STDOUT, text=True)
            while True:
                try:
                    return proc.wait(timeout=HEARTBEAT_S)
                except subprocess.TimeoutExpired:
                    if beat:
                        beat(time.time() - started)

    def done(self, folder: Path, stage: str) -> bool:
        return (folder / f"{stage}.ok").is_file()

    def _tail(self, log: Path, n: int = 6) -> str:
        try:
            return "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
        except OSError:
            return ""

    def job_id(self, video: str, folder: Path) -> str | None:
        saved = folder / "job"
        if saved.is_file():
            return saved.read_text().strip() or None
        text = str(video).strip()
        if _JOB_ID.match(text):
            jobs = sorted((self.root / "working" / "jobs").glob(text + "*"))
            if jobs:
                (folder / "job").write_text(jobs[0].name)
                return jobs[0].name
        return None

    def status(self, video: str) -> dict[str, Any]:
        folder = self.folder(video)
        stages = {s: self.done(folder, s) for s in STAGES}
        job = self.job_id(video, folder)
        if job:                                                                      # a job made before this service: what its files already say
            root = self.root / "working" / "jobs" / job
            stages["submit"] = True
            stages["transcribe"] = stages["transcribe"] or (root / "analysis" / "azure_diarization.json").is_file()
            stages["pass1"] = stages["pass1"] or (root / "native_dub" / "pass1_restored_transcript.json").is_file()
            stages["upload"] = stages["upload"] or stages["transcribe"]                                   # a transcript exists, so the job was uploaded
        current = next((s for s in STAGES if not stages[s]), None)
        log = folder / f"{current}.log" if current else folder / "audio.log"
        return {"video": video, "key": video_key(video), "job_id": job, "run_id": (folder / "run").read_text().strip() if (folder / "run").is_file() else None,
                "stages_done": [s for s in STAGES if stages[s]], "next_stage": current, "log_tail": self._tail(log, 8)}

    def _voice_copies(self, folder: Path) -> int:
        """The copies of the voice this video's length needs (omnivoice_tts.copies_for); one while its length is not known."""
        from .omnivoice_tts import copies_for

        try:
            job = (folder / "job").read_text().strip()
            seconds = float(json.loads((self.root / "working" / "jobs" / job / "job.json").read_text(encoding="utf-8")).get("source_duration") or 0.0)
        except (OSError, ValueError):
            return 1
        return copies_for(seconds) if seconds else 1

    # -- the dub ----------------------------------------------------------------------------------
    def dub(self, video: str, run_id: str | None = None, *, fresh: bool = True, progress: Callable[[str, float, str], None] | None = None) -> dict[str, Any]:
        """``_dub`` with the voice kept warm from its first second to its last (voice_keepalive)."""
        from .voice_keepalive import KeepVoiceWarm

        folder = self.folder(video)
        with KeepVoiceWarm(self.env, lambda: self._voice_copies(folder)):
            return self._dub(video, run_id, fresh=fresh, progress=progress)

    def _dub(self, video: str, run_id: str | None = None, *, fresh: bool = True, progress: Callable[[str, float, str], None] | None = None) -> dict[str, Any]:
        """Every stage not yet done, then the answer.  A failed stage ends the call with ``{"ok": False, "stage", "log_tail"}``; the next call resumes there."""
        folder = self.folder(video)
        say = progress or (lambda stage, fraction, message: None)
        py = self.python
        cli = [py, "-m", "mathula_tv.cli"]

        def room(name: str) -> None:
            """Nothing starts on a nearly full disk (the listener, 2026-12-27: at least 3 GB before anything runs)."""
            from .housekeeping import free_gb

            free = free_gb(self.root)
            if free < MIN_FREE_TO_START_GB:
                raise _Failed(name, 4, f"not started: the disk has {free:.1f} GB free, {MIN_FREE_TO_START_GB:.0f} GB is needed")

        def stage(name: str, argv: Sequence[str], *, ok_codes: tuple[int, ...] = (0,)) -> int | None:
            if self.done(folder, name):
                return None
            room(name)
            index = STAGES.index(name)
            say(name, index / len(STAGES), f"{name}: started")
            log = folder / f"{name}.log"
            code = self.runner(list(argv), log, self.env, lambda seconds, n=name, i=index: say(n, i / len(STAGES), f"{n}: {seconds / 60:.0f} min in"))
            if code not in ok_codes:
                raise _Failed(name, code, self._tail(log))
            (folder / f"{name}.ok").write_text(str(code))
            say(name, (index + 1) / len(STAGES), f"{name}: done")
            return code

        try:
            job = self.job_id(video, folder)
            if job is None:                                                          # submit: the link or file becomes a job
                room("submit")
                log = folder / "submit.log"
                code = self.runner(cli + ["submit", str(video).strip()], log, self.env, None)
                last = self._tail(log, 1).strip()
                if code != 0 or not _JOB_ID.match(last):
                    raise _Failed("submit", code, self._tail(log))
                job = last
                (folder / "job").write_text(job)
                (folder / "submit.ok").write_text("0")
            else:
                (folder / "submit.ok").write_text("0")
            stage("upload", [py, "-c", _UPLOAD, job])
            job_root = self.root / "working" / "jobs" / job
            if (job_root / "analysis" / "azure_diarization.json").is_file():
                (folder / "transcribe.ok").write_text("0")
            stage("transcribe", cli + ["transcribe", job, "--live-operation"])
            if (job_root / "native_dub" / "pass1_restored_transcript.json").is_file():
                (folder / "pass1.ok").write_text("0")
            stage("pass1", cli + ["native-translate", job, "--pass", "1", "--live-operation"])
            from . import restored_numbers

            for line in restored_numbers.check(job_root, fix=True):          # a figure the recogniser heard is not restoration's to change (job 4b7fdb87: 2026 became 2024)
                print(f"[numbers] {line}", file=sys.stderr, flush=True)
            if not (folder / "run").is_file():
                (folder / "run").write_text(run_id or "svc-" + time.strftime("%m%d-%H%M"))
            run = (folder / "run").read_text().strip()
            agent = [py, "-u", "-m", "mathula_tv.dub_production", "--job", job, "--run-id", run, "--mode", "live", "--no-reflect", "--no-judge", "--no-render"]
            checkpoint = self.root / "working" / "experience" / "runs" / run / job[:8] / "r1" / "agent_state.json"
            if checkpoint.is_file() and not self.done(folder, "agent"):
                agent.append("--resume")                                             # a run that was cut off continues from its checkpoint: every turn saves one
            elif fresh:
                agent.append("--fresh")
            below = stage("agent", agent, ok_codes=(0, AGENT_BELOW_BAR)) == AGENT_BELOW_BAR
            kept = self.root / "working" / "jobs" / job / "output" / "repaired_run.txt"
            agent_repair = str(self.env.get("MATHULA_SERVICE_REPAIR") or "") == "1"
            if not agent_repair:          # the language is repaired on the text BEFORE the finish, so nothing is voiced twice (language_repair: agreement, meaning, cut sentences, repeats; two rounds at most)
                stage("repair", [py, "-u", "-m", "mathula_tv.language_repair", "--job", job, "--run", run])
                if kept.is_file():
                    run = kept.read_text(encoding="utf-8").strip() or run                  # the run the finish makes: the agent's, or its copy with the fixes in
            stage("finish", [py, "-u", "-m", "mathula_tv.dub_finish", "--job", job, "--run", run])
            if agent_repair:          # the agent repair of holes is off unless asked for (job 132740c8: 6 minutes, no better audio, and it cut a clause): the holes are read and the text edited by hand
                stage("repair", [py, "-u", "-m", "mathula_tv.dub_hole_repair", "--job", job, "--run", run])          # one agent repair of the units that end short with the English still speaking, run over a join, or have a grammar finding the agent agrees with; the better of the two renders stays
            if kept.is_file():
                run = kept.read_text(encoding="utf-8").strip() or run                      # the run whose audio is in the output now: the next stage continues from it
            stage("reword", [py, "-u", "-m", "mathula_tv.dub_reword", "--job", job, "--run", run])          # one agent repair of the units still left with a swallowed syllable, then the finish again; nothing when none is
            out = self.root / "working" / "jobs" / job / "output"
            master = out / f"dubbed_master_{job}.mp4"
            audio = out / f"dubbed_audio_{job}.wav"
            stage("audio", [shutil.which("ffmpeg") or "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(master), "-vn", "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", str(audio)])
        except _Failed as failure:
            return {"ok": False, "stage": failure.stage, "exit_code": failure.code, "log_tail": failure.tail, "resume": "call dub_video again with the same video: finished stages are skipped"}
        title_words: list[str] = []
        try:          # the reword step may have finished another run (dub_reword): what is read from here on is what was shipped
            shipped = json.loads((out / "last_finish.json").read_text(encoding="utf-8"))
            run, title_words = str(shipped.get("run") or run), [str(w) for w in shipped.get("title_words") or []]
        except (OSError, ValueError):
            pass
        doubts = self._meaning_read(folder, out, job, run, say)
        listen: list[str] = []
        try:
            from . import draw_defects

            found = json.loads((out / "draw_defects.json").read_text(encoding="utf-8")).get("defects") or []
            listen = draw_defects.lines(found)
        except Exception:                                                            # noqa: BLE001 - a listen list is a help
            pass
        language: dict[str, Any] = {}
        try:          # what the repair could not mend, and where the restored English is not what was heard: for a person
            made = json.loads((out / "language_repair.json").read_text(encoding="utf-8"))
            left = [f"{unit}: {f['kind']}: {f['where']} - {f['what']}" for unit, found in (made.get("left") or {}).items() for f in found]
            language = {**({"language_faults_left": left} if left else {}), **({"restoration_changed_a_word": made["restoration_changed_a_word"]} if made.get("restoration_changed_a_word") else {})}
        except (OSError, ValueError, KeyError, TypeError):
            pass
        tiktok = {p.name.split("_zu_")[0].replace("tiktok_", ""): str(p) for p in sorted(out.glob("tiktok_*_zu_*")) if p.suffix == ".txt"}
        return {"ok": True, "audio": str(audio), "video_nohook": str(master), "video_final": str(out / f"final_dubbed_{job}.mp4"), "job_id": job, "run_id": run,
                **({"below_the_bar": True} if below else {}), "tiktok_files": tiktok, "places_to_listen": listen, **({"meaning_notes": doubts} if doubts else {}), **({"title_words_to_check": title_words} if title_words else {}), **language}

    def _meaning_read(self, folder: Path, out: Path, job: str, run: str, say: Callable[[str, float, str], None]) -> list[str]:
        """The shipped wording read once against the English (meaning_read), report only: what it doubts, for a person to weigh.  It changes nothing, and a reading that fails leaves the dub as it is."""
        from . import meaning_read

        report = out / meaning_read.REPORT
        try:
            made = json.loads(report.read_text(encoding="utf-8")) if report.is_file() else {}
            if made.get("run") != run:
                say("meaning", 1.0, "meaning: read against the English")
                self.runner([self.python, "-u", "-m", "mathula_tv.meaning_read", "--job", job, "--run", run], folder / "meaning.log", self.env, None)
                made = json.loads(report.read_text(encoding="utf-8"))
            return [str(line) for line in made.get("notes") or []] if made.get("run") == run else []
        except Exception:                                                            # noqa: BLE001 - a second opinion, never a reason a dub fails
            return []


class _Failed(Exception):
    def __init__(self, stage: str, code: int | None, tail: str) -> None:
        super().__init__(f"{stage} failed")
        self.stage, self.code, self.tail = stage, code, tail


_LOCK_PATH = ROOT / "night" / "service" / "dub.lock"


def _acquire() -> Any:
    import fcntl

    _LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    handle = open(_LOCK_PATH, "w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise Busy("another dub is running in this service; one at a time (call dub_status for it, or wait)") from None
    return handle


def build_server() -> Any:
    if MCPServer is None:
        raise RuntimeError("the mcp package is not installed: pip install -e .[agent]")
    server = MCPServer("mathula-dub", instructions=(
        "Dub a video into isiZulu with ONE call: dub_video(video). Everything (download, transcription, restoration, the agent that reasons, estimates, generates and fits the time, the finish) happens behind "
        "the call; it takes 40-90 minutes and reports progress. Answer the user with the 'audio' path it returns (and the places_to_listen and meaning_notes if any: meaning_notes are a model's doubts about what the Zulu says, to weigh, not verdicts; title_words_to_check are words in the video's title that look made up or broken: tell the user; language_faults_left are faults the repair could not mend; restoration_changed_a_word is where the English the dub was written from is not what was heard: tell the user to listen there). Call dub_status(video) to see where a video is."))
    pipeline = Pipeline()

    @server.tool()
    async def dub_video(video: str, ctx: Context, run_id: str | None = None, fresh: bool = True) -> dict[str, Any]:
        """Dub `video` (a YouTube or X link, a local file path, or an existing job id) into isiZulu. Returns {ok, audio (the full dubbed audio, wav), video_nohook, video_final, job_id, run_id,
        tiktok_files, places_to_listen}, or {ok: false, stage, log_tail} when a stage failed (call again to resume). Long-running: reports progress."""
        try:
            lock = _acquire()
        except Busy as exc:
            return {"ok": False, "busy": str(exc)}
        loop = asyncio.get_running_loop()

        def progress(stage: str, fraction: float, message: str) -> None:
            asyncio.run_coroutine_threadsafe(ctx.report_progress(fraction, 1.0, message), loop)

        try:
            return await asyncio.to_thread(pipeline.dub, video, run_id, fresh=fresh, progress=progress)
        finally:
            lock.close()

    @server.tool()
    def dub_status(video: str) -> dict[str, Any]:
        """Which stage `video` is in, its job and run ids, and the end of the current stage's log."""
        return pipeline.status(video)

    return server


def main() -> None:
    build_server().run(transport="stdio")


if __name__ == "__main__":
    main()
