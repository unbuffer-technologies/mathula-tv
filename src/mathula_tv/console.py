"""The pronunciation console: the listener's place to decide how English words are said in the Zulu dubs.

    python -m mathula_tv.console set-password      # once, on the server: asks for the password and stores only its hash
    python -m mathula_tv.console serve             # 127.0.0.1:8765, behind nginx at https://ai.bakgethwa.com

The workflow is the listener's: the dictionary's sounds go through the rules and make a spelling; the console plays it in its real sentence in each voice; the listener says
correct (the spelling is committed to the pronunciation book and every job uses it) or not correct (alternatives from the same rules are played, or the listener types
a spelling of their own, and that is committed instead).  There are no exceptions: a spelling that differs from the rules' is kept as a lesson for the rules (what the
dictionary heard, how the rules built theirs, what was written instead), the Rules page shows the patterns across words, and the model can be asked why.
Nothing here scores anything.

The source speakers are here too: ``source_words`` finds where a word is said in a job's English transcript (word timings) and ``source_audio`` cuts that word, or the
phrase around it, out of the job's own source audio, so the listener hears how the speaker said it before deciding how the Zulu voice should.

A recogniser appears on this page and nowhere else: ``source_hear`` shows the phones a phoneme recogniser hears in a source clip and the word a letter recogniser reads
there, only for the listener's ear to compare.  Nothing in the pipeline or the agent uses it, and nothing here chooses or scores with it.

``Console.handle`` takes a request and returns a response, so the whole thing is tested without a socket; ``serve`` only carries bytes to it.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import queue
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.parse import parse_qs, urlsplit

from . import abbreviations, draw_defects, draws, ear_clips, language_questions as language, phrase_pairs, pronunciation_book as book, reference_library, room_tone, speech_level, youtube_captions, zulu_rules as rules
from .job_pronunciations import VOICES, Prepared, refresh_lexicons, spell, with_committed_words

SESSION_SECONDS = 365 * 24 * 3600          # a sign-in lasts twelve months (the cookie's Max-Age is 31,536,000 s, under the 400 days browsers allow)
LOGIN_FAILURES = 5
LOGIN_WINDOW_SECONDS = 600
MAX_BODY = 64 * 1024
OVERRUN_GAP_S = 0.25          # the breath between a unit that ran past its window and the next unit of the same speaker
OVERRUN_PUSH_S = 2.5          # the most a unit waits: it begins no later than this after its own window opens
MAX_AUDIO_PER_DAY = 800                 # new syntheses a day (a clip made ahead counts too): the console can spend Azure credit, so it has a ceiling
JOB_ID = re.compile(r"^[0-9a-f]{32}$")
RUN_ID = re.compile(r"^[A-Za-z0-9._-]{1,40}$")
AUDIO_NAME = re.compile(r"^[0-9a-f]{32}\.wav$")
SEGMENT_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,60}$")
PBKDF = {"n": 2 ** 14, "r": 8, "p": 1}



class ConsoleError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status, self.message = status, message


def _clean_word(value: Any) -> str:
    word = str(value or "").strip()
    if not word or len(word) > 80 or re.search(r"[\x00-\x1f<>\"`]", word):
        raise ConsoleError(400, "a word is required")
    return word


class Console:
    def __init__(self, work_dir: Path, *, synthesize: Callable[..., Path] | None = None, clock: Callable[[], float] = time.time, max_audio_per_day: int = MAX_AUDIO_PER_DAY,
                 analyse: Callable[[dict[str, Any]], dict[str, Any]] | None = None, cut: Callable[[Path, float, float, Path], None] | None = None,
                 recognise: Callable[[Path], dict[str, str]] | None = None, omni: Callable[[], Any] | None = None, llm: Callable[[], Any] | None = None) -> None:
        self.work_dir = Path(work_dir)
        self.dir = self.work_dir / "console"
        self.audio_dir = self.dir / "audio"
        self.book_path = self.work_dir / "pronunciation_book.json"
        self.clock = clock
        self.max_audio_per_day = max_audio_per_day
        self._synthesize = synthesize
        self._lock = threading.Lock()
        self._failures: list[float] = []
        self._prepared: dict[str, Prepared] = {}
        self._tts: Any = None
        self._analyse = analyse
        self._cut = cut or self._ffmpeg_cut
        self._recognise = recognise or self._recognise_local
        self._omni_factory = omni
        self._llm_factory = llm
        self._llm_client: Any = None
        self._omni_backend: Any = None
        self._draw_running: set[str] = set()
        self._studio_running: set[str] = set()
        self._studio_queue: list[tuple[Any, ...]] = []
        self._studio_worker_on = False
        self._draw_errors: dict[str, str] = {}
        self._recognisers: tuple[Any, Any] | None = None
        self._unload_timer: threading.Timer | None = None
        self._recognise_lock = threading.Lock()
        self._sources: dict[str, tuple[float, list[dict[str, Any]], Path, str]] = {}
        self._ahead: queue.Queue[tuple[str, str, str, str, str]] = queue.Queue()          # clips to make before they are asked for
        self._queued: set[str] = set()
        self._worker: threading.Thread | None = None
        self.dir.mkdir(parents=True, exist_ok=True)
        self.audio_dir.mkdir(parents=True, exist_ok=True)
        self._secret = self._load_secret()

    # -- login -------------------------------------------------------------------------------------------------------------------------------
    def _load_secret(self) -> bytes:
        path = self.dir / "secret.key"
        if not path.is_file():
            path.write_bytes(secrets.token_bytes(32))
            try:
                path.chmod(0o600)
            except OSError:
                pass
        return path.read_bytes()

    def set_password(self, password: str) -> None:
        if len(password) < 10:
            raise ValueError("the password needs at least 10 characters")
        salt = secrets.token_bytes(16)
        digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, **PBKDF, dklen=32)
        path = self.dir / "auth.json"
        path.write_text(json.dumps({"salt": salt.hex(), "hash": digest.hex(), **PBKDF}), encoding="utf-8")
        try:
            path.chmod(0o600)
        except OSError:
            pass

    def _password_ok(self, password: str) -> bool:
        try:
            stored = json.loads((self.dir / "auth.json").read_text(encoding="utf-8"))
            digest = hashlib.scrypt(password.encode("utf-8"), salt=bytes.fromhex(stored["salt"]), n=int(stored["n"]), r=int(stored["r"]), p=int(stored["p"]), dklen=32)
            return hmac.compare_digest(digest.hex(), stored["hash"])
        except (OSError, ValueError, KeyError):
            return False

    def login(self, password: str) -> str:
        now = self.clock()
        self._failures = [t for t in self._failures if now - t < LOGIN_WINDOW_SECONDS]
        if len(self._failures) >= LOGIN_FAILURES:
            raise ConsoleError(429, "too many wrong passwords; wait ten minutes")
        if not self._password_ok(password):
            self._failures.append(now)
            time.sleep(0.5)
            raise ConsoleError(401, "wrong password")
        self._failures.clear()
        expires = int(now) + SESSION_SECONDS
        body = f"{expires}.{secrets.token_hex(8)}"
        return f"{body}.{hmac.new(self._secret, body.encode(), hashlib.sha256).hexdigest()}"

    def session_ok(self, cookie: str | None) -> bool:
        try:
            expires, nonce, signature = (cookie or "").split(".")
            expected = hmac.new(self._secret, f"{expires}.{nonce}".encode(), hashlib.sha256).hexdigest()
            return hmac.compare_digest(signature, expected) and int(expires) > self.clock()
        except ValueError:
            return False

    # -- what there is to review -----------------------------------------------------------------------------------------------------------------
    def _store(self) -> Any:
        from .experience_store import ExperienceStore

        return ExperienceStore(self.work_dir)

    def jobs(self) -> list[dict[str, Any]]:
        store = self._store()
        found: dict[str, dict[str, Any]] = {}
        for clip, info in (store.load_corpus().get("clips") or {}).items():
            job = str(info.get("job_id") or "")
            runs = []
            for run_dir in (self.work_dir / "experience" / "runs").glob(f"*/{clip}/r1/submission.json"):
                runs.append({"run": run_dir.parents[2].name, "at": datetime.fromtimestamp(run_dir.stat().st_mtime, timezone.utc).isoformat(timespec="minutes")})
            if not runs or not JOB_ID.match(job):
                continue
            try:
                manifest = json.loads((self.work_dir / "jobs" / job / "manifest.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                manifest = {}
            found[job] = {"job": job, "clip": clip, "name": manifest.get("source_filename") or clip, "created": str(manifest.get("created_at") or "")[:16],
                          "runs": sorted(runs, key=lambda r: r["at"], reverse=True)}
        return sorted(found.values(), key=lambda j: j["runs"][0]["at"], reverse=True)

    def _items(self, job: str, run: str) -> tuple[Path, list[dict[str, Any]]]:
        if not JOB_ID.match(job) or not RUN_ID.match(run):
            raise ConsoleError(400, "unknown job or run")
        job_root = self.work_dir / "jobs" / job
        clip = job[:8]
        path = self.work_dir / "experience" / "runs" / run / clip / "r1" / "submission.json"
        try:
            items = json.loads(path.read_text(encoding="utf-8"))["items"]
        except (OSError, ValueError, KeyError):
            raise ConsoleError(404, "no dub text for that run")
        return job_root, items

    def _prepared_for(self, job_root: Path) -> Prepared:
        key = str(job_root)
        if key not in self._prepared:
            self._prepared[key] = Prepared(job_root)
        return self._prepared[key]

    def _spelled(self, job: str, run: str) -> tuple[Path, list[dict[str, Any]], list[dict[str, Any]], Prepared]:
        job_root, items = self._items(job, run)
        prepared = self._prepared_for(job_root)
        texts = [str(i.get("zulu_text") or "") for i in items]
        spelled = spell(prepared, texts, progress=lambda _m: None)
        have = {str(s["word"]).casefold() for s in spelled}
        for pinned in self._pinned_words():          # words the listener wants to hear and decide before any text holds them (a swap the agent will write: ama-details)
            if pinned.casefold() not in have:
                found = prepared.interpreter.rules_spelling(pinned)
                if found is not None:
                    spelled.append({"word": pinned, **found})
        return job_root, items, with_committed_words(spelled, book.load(self.book_path)["entries"], texts), prepared

    def _pinned_words(self) -> list[str]:
        """``pinned_words.json`` in the work directory: words always offered in every job's list."""
        try:
            return [str(w) for w in json.loads((self.work_dir / "pinned_words.json").read_text(encoding="utf-8")) if str(w).strip()]
        except (OSError, ValueError):
            return []

    def words(self, job: str, run: str) -> list[dict[str, Any]]:
        _, items, spelled, _ = self._spelled(job, run)
        joined = " ".join(str(i.get("zulu_text") or "") for i in items)
        rows = []
        for item in spelled:
            decision = item.get("decision")
            rows.append({"word": item["word"], "rules": item.get("rule_spelling") or item["spelling"] if not decision else item.get("rule_spelling", ""),
                         "spelling": (item.get("by_voice") or {}).get(VOICES[0]) or item["spelling"], "status": decision or "unreviewed", "reading": item["reading"],
                         "times": len(ear_clips.word_pattern(item["word"]).findall(joined))})
        order = {"unreviewed": 0, "custom": 1, "approved": 2}
        return sorted(rows, key=lambda r: (order.get(r["status"], 0), -r["times"], r["word"].casefold()))

    def word(self, job: str, run: str, word: str) -> dict[str, Any]:
        job_root, items, spelled, prepared = self._spelled(job, run)
        voices = self._voices(job_root)
        mine = next((s for s in spelled if s["word"].casefold() == word.casefold()), None)
        if mine is None:
            raise ConsoleError(404, "that word is not in this dub")
        listed = self._listed(prepared, mine["word"]) if mine["reading"] != "number" else []
        samples = ear_clips.pick(items, [mine["word"]], voices, per_word=2)
        entry = book.load(self.book_path)["entries"].get(book.key_of(mine["word"]))
        return {"word": mine["word"], "reading": mine["reading"], "english": " ".join(mine.get("english") or []), "rules": (mine.get("rule_spelling") or mine["spelling"]) if mine.get("decision") else mine["spelling"],
                "derivation": mine["derivation"], "committed": entry, "alternatives": listed,
                "samples": [{"voice": s["voice"], "unit": s["unit"], "text": s["text"]} for s in samples], "voices": list(VOICES)}

    @staticmethod
    def _listed(prepared: Prepared, word: str) -> list[dict[str, Any]]:
        """The rules' main spelling and their next ones, each with the open choices that separate it from the main one."""
        options = prepared.interpreter.alternatives(word, limit=8)
        main = options[0]["choice"] if options else None
        return [{"spelling": o["spelling"], "derivation": o["derivation"],
                 "differences": rules.choice_differences(main, o["choice"]) if main is not None and o["choice"] is not None else []} for o in options]

    def _voices(self, job_root: Path) -> dict[str, str]:
        try:
            resolution = json.loads((job_root / "direct_dub" / "voice_resolution.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        assignments = resolution.get("assignments", resolution)
        return {speaker: str(a.get("selected_voice") or "") for speaker, a in assignments.items() if isinstance(a, Mapping)}

    # -- hearing it -------------------------------------------------------------------------------------------------------------------------
    def _budget(self) -> tuple[Path, dict[str, Any]]:
        path = self.dir / "budget.json"
        today = datetime.fromtimestamp(self.clock(), timezone.utc).strftime("%Y-%m-%d")
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            state = {}
        if state.get("date") != today:
            state = {"date": today, "count": 0}
        return path, state

    def _clip(self, job: str, run: str, word: str, spelling: str, voice: str, sample: int | None = None) -> tuple[Path, str, str, str]:
        """What would be spoken for this spelling of the word in this voice: (job_root, speaker, text, file name).  The sentence is the first one that holds the word
        for this voice, else the first one that holds it; with no sentence at all the spelling is said alone."""
        if voice not in VOICES:
            raise ConsoleError(400, "unknown voice")
        try:
            spelling = book._valid_spelling(spelling)
        except ValueError as exc:
            raise ConsoleError(400, str(exc))
        job_root, items = self._items(job, run)
        voices = self._voices(job_root)
        rows = ear_clips.pick(items, [word], voices, per_word=2)
        if sample is None:
            sample = next((i for i, row in enumerate(rows) if row["voice"] == voice), 0)
        sentence = rows[min(max(int(sample), 0), len(rows) - 1)]["text"] if rows else word
        speaker = next((row["speaker_id"] for row in rows if row["voice"] == voice), None) or next((s for s, v in voices.items() if v == voice), None) or "SPEAKER_00"
        text = ear_clips.substitute(sentence, word, spelling) if rows else spelling
        return job_root, speaker, text, hashlib.sha256(f"{job}|{voice}|{text}".encode("utf-8")).hexdigest()[:32] + ".wav"

    def audio(self, job: str, run: str, word: str, spelling: str, voice: str, sample: int | None = None) -> dict[str, Any]:
        job_root, speaker, text, name = self._clip(job, run, word, spelling, voice, sample)
        self._ensure(name, job_root, speaker, voice, text)
        return {"url": f"/audio/{name}", "text": text, "voice": voice}

    def _ensure(self, name: str, job_root: Path, speaker: str, voice: str, text: str) -> None:
        target = self.audio_dir / name
        if not target.is_file():                                          # a clip made ahead is answered at once; only a synthesis holds the lock
            with self._lock:
                if not target.is_file():
                    path, state = self._budget()
                    if state["count"] >= self.max_audio_per_day:
                        raise ConsoleError(429, f"today's limit of {self.max_audio_per_day} new clips is used; hearing a clip again is free")
                    self._speak(job_root, speaker, voice, text, target)
                    state["count"] += 1
                    path.write_text(json.dumps(state), encoding="utf-8")

    # -- the source speakers: how the word was said in the English audio ---------------------------------------------------------------------------
    SOURCE_CONTEXT = 5                 # words either side of the one asked for, for the phrase clip
    SOURCE_MAX_PHRASE = 8.0            # seconds
    SOURCE_MIN_WORD = 0.7              # seconds: the shortest word clip
    SOURCE_PAUSE = 0.8                 # seconds of silence that end a phrase

    def _source(self, job: str) -> tuple[list[dict[str, Any]], Path, str] | None:
        """A job's English words with their times, its source audio, and its name; None when the job has no transcript or no audio."""
        if not JOB_ID.match(job):
            raise ConsoleError(400, "unknown job")
        root = self.work_dir / "jobs" / job
        transcript = next((root / "analysis" / n for n in ("corrected_transcript.json", "transcript_en.json") if (root / "analysis" / n).is_file()), None)
        audio = next((root / "audio" / n for n in ("analysis_mono.wav", "mix_source_stereo.wav") if (root / "audio" / n).is_file()), None)
        if transcript is None or audio is None:
            return None
        stamp = transcript.stat().st_mtime
        known = self._sources.get(job)
        if known is None or known[0] != stamp:
            try:
                words = [w for w in json.loads(transcript.read_text(encoding="utf-8")).get("words", []) if isinstance(w, Mapping) and w.get("start") is not None and w.get("end") is not None]
            except (OSError, ValueError):
                return None
            try:
                name = str(json.loads((root / "manifest.json").read_text(encoding="utf-8")).get("source_filename") or job[:8])
            except (OSError, ValueError):
                name = job[:8]
            known = self._sources[job] = (stamp, words, audio, name)
        return known[1], known[2], known[3]

    @staticmethod
    def _plain(text: Any) -> str:
        return re.sub(r"(?:['’]s)?[^\w]*$", "", re.sub(r"^[^\w]+", "", str(text or ""))).casefold()

    def source_words(self, word: str, job: str | None = None, limit: int = 5) -> list[dict[str, Any]]:
        """Where ``word`` is said in the source audio: in the order it is said, at least eight seconds apart, at most three to a job when looking across jobs.  Nothing
        is scored or ranked: the listener's ear decides.  Each has the words around it (``pre``, ``word``, ``post``), the time, and the ``index`` that ``source_audio`` takes."""
        word = _clean_word(word)
        key = self._plain(word)
        if not key:
            return []
        if job:
            jobs = [job]
        else:
            folder = self.work_dir / "jobs"
            jobs = sorted((d.name for d in folder.iterdir() if JOB_ID.match(d.name)), key=lambda n: (folder / n).stat().st_mtime, reverse=True) if folder.is_dir() else []
        found: list[dict[str, Any]] = []
        for one in jobs:
            source = self._source(one)
            if source is None:
                continue
            words, _, name = source
            hits = [i for i, w in enumerate(words) if self._plain(w.get("text")) == key]
            chosen: list[int] = []
            for i in hits:
                if all(abs(float(words[i]["start"]) - float(words[j]["start"])) >= 8 for j in chosen) and len(chosen) < (limit if job else 3):
                    chosen.append(i)
            for i in chosen:
                w = words[i]
                seconds = int(float(w["start"]))
                found.append({"job": one, "job_name": name, "index": i, "at": f"{seconds // 60}:{seconds % 60:02d}", "speaker": str(w.get("speaker") or ""),
                              "pre": " ".join(str(x.get("text")) for x in words[max(0, i - 6):i]), "word": str(w.get("text")),
                              "post": " ".join(str(x.get("text")) for x in words[i + 1:i + 7])})
        return found[:limit]

    def source_audio(self, job: str, index: int, mode: str) -> dict[str, Any]:
        """The source audio of one word (``mode`` "word") or of the phrase around it ("phrase"), cut from the job's own audio.  Local and free: no voice is asked."""
        if mode not in ("word", "phrase"):
            raise ConsoleError(400, "mode is word or phrase")
        source = self._source(job)
        if source is None:
            raise ConsoleError(404, "this job has no source audio here")
        words, audio, _ = source
        if not isinstance(index, int) or not 0 <= index < len(words):
            raise ConsoleError(400, "no such word")
        if mode == "word":
            start, end = float(words[index]["start"]) - 0.12, float(words[index]["end"]) + 0.12
            if end - start < self.SOURCE_MIN_WORD:                         # a word the recogniser timed at a fifth of a second is too short to hear: the same centre, wider
                middle = (start + end) / 2
                start, end = middle - self.SOURCE_MIN_WORD / 2, middle + self.SOURCE_MIN_WORD / 2
        else:
            lo = hi = index
            for _ in range(self.SOURCE_CONTEXT):                      # a few words either side, stopping at a pause (the phrase ends there) or at the longest clip
                if lo > 0 and float(words[lo]["start"]) - float(words[lo - 1]["end"]) <= self.SOURCE_PAUSE and float(words[hi]["end"]) - float(words[lo - 1]["start"]) <= self.SOURCE_MAX_PHRASE:
                    lo -= 1
                if hi < len(words) - 1 and float(words[hi + 1]["start"]) - float(words[hi]["end"]) <= self.SOURCE_PAUSE and float(words[hi + 1]["end"]) - float(words[lo]["start"]) <= self.SOURCE_MAX_PHRASE:
                    hi += 1
            start, end = float(words[lo]["start"]) - 0.1, float(words[hi]["end"]) + 0.1
        start = max(0.0, start)
        name = hashlib.sha256(f"source|{job}|{start:.3f}|{end:.3f}".encode("utf-8")).hexdigest()[:32] + ".wav"
        target = self.audio_dir / name
        if not target.is_file():
            self._cut(audio, start, max(0.2, end - start), target)
        return {"url": f"/audio/{name}", "start": round(start, 2), "end": round(end, 2), "mode": mode}

    def source_hear(self, job: str, index: int, mode: str) -> dict[str, Any]:
        """What a recogniser hears in this source clip, to compare with the ear: ``phones`` (a phoneme recogniser's IPA for the stretch) and ``reads_as`` (what an English
        letter recogniser writes for it, an alternative reading of the word).  Computed on request, once per clip, on this machine; shown and never used."""
        clip = self.source_audio(job, index, mode)
        name = clip["url"].rsplit("/", 1)[-1]
        cache = self.dir / "heard" / (name[:-4] + ".json")
        try:
            heard = json.loads(cache.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            with self._recognise_lock:                                  # one clip at a time: the models are big and this machine is small
                heard = {k: str(v) for k, v in self._recognise(self.audio_dir / name).items()}
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(heard, ensure_ascii=False), encoding="utf-8")
        return {"mode": mode, "url": clip["url"], **heard}

    RECOGNISER_IDLE_SECONDS = 300      # the two models take about 1.7 GB of this machine's 6: they are let go this long after the last clip

    def _recognise_local(self, wav: Path) -> dict[str, str]:
        if self._recognisers is None:
            from .english_listener import EnglishListener
            from .pronunciation_assess import LocalGop

            self._recognisers = (LocalGop(), EnglishListener())
        phones, letters = self._recognisers
        try:
            return {"phones": " ".join(phones.decode(wav)), "reads_as": " ".join(letters.transcribe(wav).split())}
        finally:
            if self._unload_timer is not None:
                self._unload_timer.cancel()
            self._unload_timer = threading.Timer(self.RECOGNISER_IDLE_SECONDS, self.unload_recognisers)
            self._unload_timer.daemon = True
            self._unload_timer.start()

    def unload_recognisers(self) -> bool:
        """Let go of the recogniser models (they load again on the next request).  True when there was something to let go of."""
        with self._recognise_lock:
            had = self._recognisers is not None
            self._recognisers = None
        if had:
            import gc

            gc.collect()
            try:
                import ctypes

                ctypes.CDLL("libc.so.6").malloc_trim(0)
            except Exception:
                pass
        return had

    @staticmethod
    def _ffmpeg_cut(audio: Path, start: float, duration: float, target: Path) -> None:
        if shutil.which("ffmpeg") is None:
            raise ConsoleError(503, "ffmpeg is not installed here, so the source audio cannot be cut")
        tmp = target.with_suffix(".part.wav")
        fade = min(0.015, duration / 4)
        result = subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(audio), "-ac", "1", "-ar", "24000",
                                 "-af", f"afade=t=in:d={fade:.3f},afade=t=out:st={max(0.0, duration - fade):.3f}:d={fade:.3f}", "-c:a", "pcm_s16le", str(tmp)],
                                capture_output=True, timeout=60)
        if result.returncode != 0 or not tmp.is_file():
            tmp.unlink(missing_ok=True)
            raise ConsoleError(500, "the source audio could not be cut")
        tmp.replace(target)

    # -- questions: what was said and in which language, asked where the pipeline cannot settle it -----------------------------------------------
    SEGMENT_AUDIO_MAX = 30.0           # seconds of a stretch played: the first part of a long one

    @staticmethod
    def _around(text: str, pattern: "re.Pattern[str]", width: int = 110) -> str:
        found = pattern.search(text)
        if not found:
            return text[:2 * width]
        start, end = max(0, found.start() - width), min(len(text), found.end() + width)
        return ("…" if start else "") + text[start:end].strip() + ("…" if end < len(text) else "")

    def questions(self, job: str, run: str) -> dict[str, Any]:
        """What the pipeline could not settle about this dub, for the listener: words of the Zulu dub that nobody said (``words``, with their sentence and the English of
        that moment), words that earlier answers settled by themselves (``resolved``, so they can be taken back), the answers already given (``answered``), and stretches
        where the restored text and the captions still differ (``stretches``).  ``open`` counts what has no answer."""
        job_root, items = self._items(job, run)
        prepared = self._prepared_for(job_root)
        prepared.refresh_lessons()
        spell(prepared, [str(i.get("zulu_text") or "") for i in items], progress=lambda _m: None)          # fills prepared.unsure and prepared.resolved

        reader = youtube_captions.reading(job_root)
        voices = self._voices(job_root)
        found_captions = youtube_captions.find(job_root)
        track = found_captions[0].name.split(".")[-2] if found_captions else ""

        def hear(index: int | None) -> dict[str, Any]:
            """What the listener can play and read for a question about the dub item ``index``: its source audio window, YouTube's caption for it, and the dub as the voice reads it."""
            if index is None:
                return {}
            item = items[index]
            start, end = item.get("start_ms"), item.get("end_ms")
            span = {"start_ms": int(start), "end_ms": int(end)} if isinstance(start, (int, float)) and isinstance(end, (int, float)) and end > start else {}
            caption = reader(span["start_ms"] / 1000, span["end_ms"] / 1000) if reader and span else ""
            return {**span, "item": index, "caption": caption[:600], "track": track, "voice": voices.get(str(item.get("speaker_id") or ""), VOICES[0]), "tts_text": self._raw_text(item)[:self.RAW_TEXT_MAX]}

        def place(word: str) -> dict[str, Any]:
            pattern = ear_clips.word_pattern(word)
            index = next((n for n, i in enumerate(items) if pattern.search(str(i.get("zulu_text") or ""))), None)
            if index is None:
                return {"dub": "", "source": ""}
            return {"dub": self._around(str(items[index].get("zulu_text") or ""), pattern), "source": str(items[index].get("source_text") or "")[:400], **hear(index)}

        answered = prepared.lessons["words"]
        said = lambda key: str((answered.get(key) or {}).get("comment") or "")
        rows = [{"kind": "word", "id": language.key_of(u["word"]), "word": u["word"], **place(u["word"]), "answer": None, "comment": said(language.key_of(u["word"]))} for u in prepared.unsure]
        done = [{"kind": "word", "id": key, "word": e["word"], **place(e["word"]), "answer": {"language": e["language"]}, "comment": said(key)} for key, e in answered.items()
                if e.get("language") and any(ear_clips.word_pattern(e["word"]).search(str(i.get("zulu_text") or "")) for i in items)]
        settled = [{"kind": "word", "id": language.key_of(r["word"]), "word": r["word"], **place(r["word"]), "answer": {"language": r["language"], "by_itself": True},
                    "comment": said(language.key_of(r["word"]))} for r in prepared.resolved]
        stretches = language.stretch_questions(job_root)
        for s in stretches:                                                  # the dub item that was made from this stretch of the source
            index = next((n for n, i in enumerate(items) if s["id"] in (i.get("source_segment_ids") or [])), None)
            own = {k: s[k] for k in ("start_ms", "end_ms", "caption", "track")}          # the stretch's own window and caption, not the whole dub item's
            s.update({**hear(index), **own, "dub": str(items[index].get("zulu_text") or "")[:self.RAW_TEXT_MAX] if index is not None else ""})
        evidence = self._evidence(job_root, run, items, reader, track, voices)
        return {"words": rows, "answered": done, "resolved": settled, "stretches": stretches, "evidence": evidence, "known": {k: e["language"] for k, e in answered.items() if e.get("language")},
                "open": len(rows) + sum(1 for s in stretches if not s["answer"]) + sum(1 for e in evidence if not e["answer"]), "languages": list(language.LANGUAGES)}

    def _evidence(self, job_root: Path, run: str, items: list[dict[str, Any]], reader: Any, track: str, voices: Mapping[str, str]) -> list[dict[str, Any]]:
        """The agent's own missing-evidence notes for this run, as questions (see language_questions.evidence_questions): the source audio window, the recogniser's words and YouTube's caption there."""
        from .comma_check import load_words

        run_dir = self.work_dir / "experience" / "runs" / run / job_root.name[:8] / "r1"
        try:
            rows = language.evidence_questions(job_root, run_dir, items, load_words(job_root))
        except Exception:                                             # noqa: BLE001 - a question list must never break the console
            return []
        for row in rows:
            if row.get("start_ms") is not None and reader:
                row["caption"], row["track"] = reader(row["start_ms"] / 1000, row["end_ms"] / 1000)[:600], track
            row["item"] = None                                          # the unit is far longer than the stretch asked about: no raw-dub button
        return rows

    RAW_TEXT_MAX = 600                 # characters of a dub item read raw: the first part of a long one

    @staticmethod
    def _raw_text(item: Mapping[str, Any]) -> str:
        """The dub item's Zulu exactly as written, with only the pause markers (``~pause800``) turned into spaces: no respelling of any word."""
        return " ".join(re.sub(r"~pause\d+", " ", str(item.get("zulu_text") or "")).split())

    def raw_audio(self, job: str, run: str, item: int) -> dict[str, Any]:
        """The dub item read by its speaker's voice with nothing applied to it: not this job's lexicon, not the book, so the listener hears how the voice says the Zulu as it is written."""
        job_root, items = self._items(job, run)
        if not isinstance(item, int) or not 0 <= item < len(items):
            raise ConsoleError(400, "no such dub text")
        text = self._raw_text(items[item])[:self.RAW_TEXT_MAX]
        if not text:
            raise ConsoleError(404, "this dub text is empty")
        voice = self._voices(job_root).get(str(items[item].get("speaker_id") or ""), VOICES[0])
        name = hashlib.sha256(f"raw|{voice}|{text}".encode("utf-8")).hexdigest()[:32] + ".wav"
        self._ensure(name, self.work_dir / "jobs" / self.SMITH_JOB, "SPEAKER_00", voice, text)          # a job root with nothing in it: no lexicon
        return {"url": f"/audio/{name}", "text": text, "voice": voice}

    # -- draws: which draw of a sentence the listener approves --------------------------------------------------------------------------------
    DRAWS_PER_DAY = int(os.environ.get("MATHULA_DRAWS_PER_DAY") or 80)          # new draws a day (a run raises it for itself with MATHULA_DRAWS_PER_DAY; the default is the owner's guard): each is a real synthesis of up to three sentences on the GPU

    def _run_voice(self, job: str, run: str, unit_id: Any = None) -> dict[str, Any] | None:
        """The voice settings a run asks for (``experience/runs/<run>/<clip>/voice.json``): {"generation": {"position_temperature": 1.0}} for the model's decoding settings and/or
        {"span_sentences": 2} (or "fill") for how many sentences one generation speaks; None for the defaults.  An experiment is a run of the same text with one setting changed, so that the Studio can play it
        beside the others."""
        try:
            data = json.loads((self.work_dir / "experience" / "runs" / run / job[:8] / "voice.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        voice: dict[str, Any] = {}
        knobs = {str(k): float(v) for k, v in (data.get("generation") or {}).items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
        if knobs:
            voice["generation"] = knobs
        per_span = data.get("span_sentences")
        if isinstance(per_span, int) and not isinstance(per_span, bool) and 1 <= per_span <= 4:          # 1 is a setting too: a run measured one sentence per generation renders that way whatever the environment of the process that builds it says
            voice["span_sentences"] = per_span
        elif per_span == "fill":
            voice["span_sentences"] = 99          # omnivoice_tts.FILL_SENTENCES: as many sentences as fit the time budget
        by_unit = data.get("span_sentences_units")          # {"unit-00001": 1}: a unit that is spoken another way than the run (job 66b33a83: the first unit one sentence at a time, the question rising, the rest in fill)
        if unit_id is not None and isinstance(by_unit, dict) and str(unit_id) in by_unit:
            own = by_unit[str(unit_id)]
            if own == "fill":
                voice["span_sentences"] = 99
            elif isinstance(own, int) and not isinstance(own, bool) and 1 <= own <= 4:
                voice["span_sentences"] = own
        if data.get("follow_word") is False:
            voice["follow_word"] = False
        if data.get("no_follow_cut") is True:          # a span a ~pauseN cut out of a sentence has no follow word (omnivoice_tts no_follow_cut)
            voice["no_follow_cut"] = True
        marks = data.get("no_follow_after")          # ".?": a sentence that ends with one of these marks is spoken with no follow word (omnivoice_tts no_follow_after); "..." keeps its follow word
        if isinstance(marks, str) and marks and all(m in ".?!" for m in marks):
            voice["no_follow_after"] = marks
        if data.get("question_follow") is False:          # a sentence that ends with "?" is spoken with no follow word, and a fill cluster ends at it (omnivoice_tts question_follow)
            voice["question_follow"] = False
        shares = data.get("pace_percent_speakers")          # {speaker: percent}: the one adjustment of a speaker in this job (omnivoice_tts speaker_pace); that speaker's units are drawn with no pace ceiling
        if isinstance(shares, dict) and shares and all(isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= float(v) <= 100 for k, v in shares.items()):
            voice["pace_percent_speakers"] = {k: float(v) for k, v in sorted(shares.items())}
        clause = data.get("clause_pauses")          # {"comma": 580, "stop": 740}: the least silence at a clause end, from real isiZulu (omnivoice_tts clause_pause_markers); needs span_sentences 1
        if isinstance(clause, dict) and all(isinstance(clause.get(k), int) and not isinstance(clause.get(k), bool) and (200 <= clause[k] <= 1500 or (k == "comma" and clause[k] == 0)) for k in ("comma", "stop")):
            voice["clause_pauses"] = {"comma": int(clause["comma"]), "stop": int(clause["stop"])}
        anchor = data.get("anchor_blocks")          # {"floor_ms": 450}: the blocks of a unit are placed where the English phrases begin (block_sync), no join shorter than this
        if isinstance(anchor, dict) and isinstance(anchor.get("floor_ms"), int) and not isinstance(anchor.get("floor_ms"), bool) and 100 <= anchor["floor_ms"] <= 1000:
            voice["anchor_blocks"] = {"floor_ms": int(anchor["floor_ms"])}
            run_on = anchor.get("run_on_below_ms")          # 300: a sentence whose English phrase follows a silence shorter than this follows the one before at once (block_sync.RUN_ON)
            if isinstance(run_on, int) and not isinstance(run_on, bool) and 100 <= run_on <= 1500:
                voice["anchor_blocks"]["run_on_below_ms"] = run_on
        if data.get("phrase_pairs") is True:          # the listener's pairing of the dub's sentences with the English phrases (phrase_pairs.py) places the blocks the aligned words cannot
            voice["phrase_pairs"] = True
        match = data.get("primer_syllables")
        if isinstance(match, (int, float)) and not isinstance(match, bool) and 1.0 < float(match) <= 3.0:
            voice["primer_syllables"] = float(match)          # the names put in front of the reference are slowed toward its syllable speed, at most this many times longer
        if data.get("primer_align") is False:
            voice["primer_align"] = False          # the primer is cut at the recogniser's word edges, as before the aligner
        if data.get("splice_sync") is False:
            voice["splice_sync"] = False          # the joins of a mix are not lined up first
        floor = data.get("source_clarity_min")
        if isinstance(floor, (int, float)) and not isinstance(floor, bool) and 0.0 <= float(floor) <= 1.0:
            voice["source_clarity_min"] = float(floor)          # the clarity a name must have in the speaker's own saying to be primed from it (0 primes them all)
        if data.get("reference_per_unit") is True:
            voice["reference_per_unit"] = True          # each unit is cloned from the clip that matches its own delivery
        if data.get("name_alone") is False:
            voice["name_alone"] = False          # one primer carries every name of a span, as before each name was primed alone
        if data.get("splice_mix") is False:
            voice["splice_mix"] = False          # names are cut in at their words' edges, as before the mix
        if data.get("primer_usual_pace") is False:
            voice["primer_usual_pace"] = False          # the primer keeps the speaker's own saying of a name even when they drew it out (a splice takes only the name)
        for flag in ("host_spaced", "host_per_draw", "splice_refine", "splice_phrases", "splice_inside_prefix"):
            if data.get(flag) is True:
                voice[flag] = True          # a better splice: cuts where the two generations look alike, name at its host's level; stretches widened to real pauses
        if data.get("name_language") is True:
            voice["name_language"] = True          # names are not taken from the speaker's audio: the plain reference, and the model's language tag of each name's own language
            if isinstance(data.get("name_languages"), dict):
                voice["name_languages"] = {str(k): str(v) for k, v in data["name_languages"].items()}
            if isinstance(data.get("name_language_default"), str):
                voice["name_language_default"] = data["name_language_default"]
        if isinstance(data.get("tagged_words"), (dict, list)):          # the words of this clip said the English way (spoken_english.classify)
            tagged = data["tagged_words"]
            voice["tagged_words"] = {str(k): str(v) for k, v in tagged.items()} if isinstance(tagged, dict) else {str(k): "en" for k in tagged}
        if isinstance(data.get("timbre_match"), bool):
            voice["timbre_match"] = data["timbre_match"]          # true: the voices are matched to the source speaker's tone; the standard is to keep the colour they were made in (user, 2026-12-24, by ear)
        if data.get("priming") is False:
            voice["priming"] = False          # the reference clip only: names are read from their spelling (the pronunciation dictionary and the respelling rules)
        if data.get("pin_to_reference") is True:
            voice["pin_to_reference"] = True          # a primed sentence takes the length the plain reference clip gives it
        if data.get("splice") is False:
            voice["splice_names"] = False          # no name is cut from a primed sentence and put in: the whole span is spoken primed (every name of it in front of the reference) and used as it is
        onsets = data.get("block_onsets")          # {"unit-00002": [7.5, 9.3, ...]}: where each sentence after the first starts (seconds after the speaker's first word of the unit), set by hand where the word matching is wrong
        if isinstance(onsets, dict):
            kept = {str(k): [float(x) for x in v] for k, v in onsets.items() if isinstance(v, list) and v and all(isinstance(x, (int, float)) and not isinstance(x, bool) and x >= 0 for x in v)}
            if kept:
                voice["block_onsets"] = kept
        return voice or None

    def _omni_with(self, voice: dict[str, Any] | None) -> Any:
        """The voice backend that makes a run's audio: the shared one, or its own copy carrying the run's voice settings."""
        base = self._omni()
        if not voice:
            return base
        key = json.dumps(voice, sort_keys=True)
        copies = self.__dict__.setdefault("_omni_copies", {})
        if key not in copies:
            if self._omni_factory is not None:
                copy = self._omni_factory()
            else:
                from .omnivoice_tts import OmniVoiceTTSBackend

                copy = OmniVoiceTTSBackend.from_environment()          # its sentence_gaps stay on: the Studio plans a unit's spans and joins as the production render does (the speaker's pauses and holds)
            copy.generation = dict(voice["generation"]) if voice.get("generation") else None          # on top of the client's own defaults (64 steps)
            copy.span_sentences = int(voice.get("span_sentences") or 1)
            copy.follow_word = voice.get("follow_word") is not False
            copy.no_follow_after = str(voice.get("no_follow_after") or "")
            copy.no_follow_cut = voice.get("no_follow_cut") is True
            copy.question_follow = voice.get("question_follow") is not False
            copy.splice_names = voice.get("splice_names") is not False
            copy.match_primer_pace = float(voice.get("primer_syllables") or 0.0)
            copy.pin_to_reference = voice.get("pin_to_reference") is True
            copy.priming = voice.get("priming") is not False
            copy.name_language = voice.get("name_language") is True
            copy.name_languages = {str(k).lower(): str(v) for k, v in (voice.get("name_languages") or {}).items()}
            if voice.get("tagged_words"):
                copy.tagged_words = {**getattr(copy, "tagged_words", {}), **{str(k).casefold(): str(v) for k, v in voice["tagged_words"].items()}}
            copy.name_language_default = str(voice.get("name_language_default") or "zu")
            copy.primer_usual_pace = voice.get("primer_usual_pace") is not False
            copy.splice_mix = voice.get("splice_mix") is not False
            copy.primer_align = voice.get("primer_align") is not False
            copy.splice_sync = voice.get("splice_sync") is not False
            copy.name_alone = voice.get("name_alone") is not False
            copy.reference_per_unit = voice.get("reference_per_unit") is True
            spread = voice.get("spread_slack")                  # the time a unit's speech leaves short of its window goes into the pauses between its sentences: for every unit (true) or the units named (a list)
            copy.spread_slack = True if spread is True else (frozenset(str(x) for x in spread) if isinstance(spread, list) else False)
            if isinstance(voice.get("source_clarity_min"), (int, float)):
                copy.source_clarity_min = float(voice["source_clarity_min"])
            copy.host_spaced = voice.get("host_spaced") is True
            copy.host_per_draw = voice.get("host_per_draw") is True
            copy.splice_refine = voice.get("splice_refine") is True
            copy.splice_phrases = voice.get("splice_phrases") is True
            copy.splice_inside_prefix = voice.get("splice_inside_prefix") is True
            if isinstance(voice.get("pace_percent_speakers"), dict):
                copy.speaker_pace = dict(voice["pace_percent_speakers"])
            if isinstance(voice.get("anchor_blocks"), dict):
                copy.anchor_blocks = int(voice["anchor_blocks"]["floor_ms"])
                copy.anchor_run_on_ms = voice["anchor_blocks"].get("run_on_below_ms")
            copy.phrase_pairs = voice.get("phrase_pairs") is True
            copy.hand_onsets = dict(voice.get("block_onsets") or {})
            if isinstance(voice.get("clause_pauses"), dict):
                copy.clause_pauses = (int(voice["clause_pauses"]["comma"]), int(voice["clause_pauses"]["stop"]))
            copies[key] = copy
        return copies[key]

    def _omni(self) -> Any:
        if self._omni_backend is None:
            if self._omni_factory is not None:
                self._omni_backend = self._omni_factory()
            else:
                from .omnivoice_tts import OmniVoiceTTSBackend

                try:        # copies of the voice left held by a run that died are put back (omnivoice_scale); nothing happens when a live run holds them
                    from . import omnivoice_scale

                    omnivoice_scale.release_if_stale(self.work_dir, progress=lambda _m: None)
                except Exception:        # noqa: BLE001 - never stops the studio
                    pass
                backend = OmniVoiceTTSBackend.from_environment()          # its sentence_gaps stay on (they were switched off here for speed, which made the Studio plan different spans and joins than a render)
                self._omni_backend = backend
        return self._omni_backend

    def _draw_unit(self, job: str, run: str, unit: Any) -> tuple[Path, dict[str, Any], list[str], list[int], Any]:
        """(the job's corpus folder, the group, its sentences as the voice is given them, the gaps, the reference clip) of one dub text: what the render of it works from."""
        _, items = self._items(job, run)
        if not isinstance(unit, int) or isinstance(unit, bool) or not 0 <= unit < len(items):
            raise ConsoleError(400, "no such dub text")
        item = items[unit]
        store = self._store()
        corpus = Path(store.root) / "corpus" / job[:8]
        backend = self._omni_with(self._run_voice(job, run, item.get("item_id")))
        try:
            from .dub_pronunciation import register_clip_pronunciation

            register_clip_pronunciation(store, job[:8])          # the research of this job's names, as the render registers it
        except Exception:
            pass
        try:
            assignments = json.loads((corpus / "voice_resolution.json").read_text(encoding="utf-8")).get("assignments") or {}
        except (OSError, ValueError):
            assignments = {}
        speaker = str(item.get("speaker_id") or "SPEAKER_00")
        voice = {"selected_voice": (assignments.get(speaker) or {}).get("selected_voice") or backend.default_voice}
        start_ms = int(item.get("start_ms") or 0)
        end_ms = int(item.get("end_ms") or start_ms)
        group = {"group_id": str(item.get("item_id") or unit), "speaker_id": speaker, "start_ms": start_ms, "source_end_ms": end_ms,
                 "source_span_ms": end_ms - start_ms, "parts": [{"type": "text", "segment_id": "s", "text": str(item.get("zulu_text") or "")}]}
        spans, gaps = backend.plan(group, voice, corpus)
        return corpus, group, list(spans), list(gaps), backend.reference_for(group, corpus)

    def draws_view(self, job: str, run: str) -> dict[str, Any]:
        _, items = self._items(job, run)
        units = []
        for index, item in enumerate(items):
            corpus, group, spans, _gaps, ref = self._draw_unit(job, run, index)
            store = draws.load(corpus)
            rows = []
            for k, text in enumerate(spans):
                stale = draws.is_stale(store, text, ref.start_s, ref.end_s)
                marked = draws.span_key(text) in store["marks"] and not stale
                rows.append({"index": k, "text": text, "retake": draws.retake_for(store, text, ref.start_s, ref.end_s), "marked": marked, "stale": stale})
            units.append({"index": index, "id": group["group_id"], "speaker": group["speaker_id"], "start_ms": group["start_ms"], "spans": rows})
        return {"units": units, "per_day": self.DRAWS_PER_DAY}

    @staticmethod
    def _retake(value: Any) -> int:
        if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= draws.MAX_RETAKE:
            raise ConsoleError(400, f"a draw is a whole number from 0 to {draws.MAX_RETAKE}")
        return value

    def draw_hear(self, job: str, run: str, unit: Any, span: Any, retake: Any) -> dict[str, Any]:
        """One draw of one sentence, made by the same call the render makes (with the sentence before it and the first word after it, so it is the same generation).  A draw takes a minute, so the
        answer is {"pending": true} until it exists and the page asks again; a draw heard before is answered at once."""
        retake = self._retake(retake)
        corpus, group, spans, gaps, ref = self._draw_unit(job, run, unit)
        if not isinstance(span, int) or isinstance(span, bool) or not 0 <= span < len(spans):
            raise ConsoleError(400, "no such sentence")
        name = hashlib.sha256(f"draw|{job}|{unit}|{spans[span]}|{retake}|{ref.start_s:.2f}-{ref.end_s:.2f}".encode("utf-8")).hexdigest()[:32] + ".wav"
        target = self.audio_dir / name
        if target.is_file():
            return {"ready": True, "url": f"/audio/{name}", "text": spans[span], "retake": retake}
        with self._lock:
            error = self._draw_errors.pop(name, None)
            if error:
                raise ConsoleError(502, error)
            if name in self._draw_running:
                return {"pending": True}
            path, state = self._budget()
            if int(state.get("draws") or 0) >= self.DRAWS_PER_DAY:
                raise ConsoleError(429, f"today's limit of {self.DRAWS_PER_DAY} new draws is used; a draw heard before is free")
            state["draws"] = int(state.get("draws") or 0) + 1
            path.write_text(json.dumps(state), encoding="utf-8")
            self._draw_running.add(name)
        threading.Thread(target=self._draw_make, args=(name, target, corpus, group, spans, gaps, span, retake), daemon=True).start()
        return {"pending": True}

    def _draw_make(self, name: str, target: Path, corpus: Path, group: dict[str, Any], spans: list[str], gaps: list[int], span: int, retake: int) -> None:
        try:
            lo, hi = max(0, span - 1), min(len(spans), span + 2)
            audio, rate, answer, _report, _ref = self._omni().speak(group, spans[lo:hi], gaps[lo:hi - 1], corpus, retakes={span - lo: retake})
            starts = answer.get("span_starts_s") or []
            k = span - lo
            a = int(float(starts[k]) * rate) if k < len(starts) else 0
            z = int(float(starts[k + 1]) * rate) if k + 1 < len(starts) else len(audio)
            import soundfile as sf

            sf.write(str(target), audio[a:z], rate)
        except Exception as exc:                                          # noqa: BLE001 - the page is told, the server goes on
            sys.stderr.write(f"console draw error: {type(exc).__name__}: {exc}\n")
            with self._lock:
                self._draw_errors[name] = f"the voice could not make that draw ({type(exc).__name__}); try again in a moment"
        finally:
            with self._lock:
                self._draw_running.discard(name)

    # -- the pace audition (pace_audition.py): a speaker's fastest stretch, heard as the natural draw and 5 to 50% longer ------------------------------------------
    def _pace_path(self) -> Path:
        from . import pace_audition

        return self.work_dir / pace_audition.STORE_NAME

    def _pace_spot(self, job: str, run: str, speaker: str) -> dict[str, Any] | None:
        """One speaker's audition: their fastest 4 seconds of English, and the sentence of the dub that covers that place in its unit."""
        from . import pace_audition as pa
        from . import speaker_pacing as sp

        job_root, items = self._items(job, run)
        mine = [(i, it) for i, it in enumerate(items) if str(it.get("speaker_id") or "") == speaker]
        if not mine:
            return None
        turns = [(int(it.get("start_ms") or 0) / 1000.0, int(it.get("end_ms") or 0) / 1000.0) for _, it in mine]
        words = [w for w in sp.source_words(job_root) if any(a - 0.05 <= w["start"] and w["end"] <= b + 0.05 for a, b in turns)]
        region = pa.fastest_region(words, turns)
        if region is None:
            return None
        mid = (region["start"] + region["end"]) / 2.0
        index, item = min(mine, key=lambda p: 0 if int(p[1].get("start_ms") or 0) / 1000.0 <= mid <= int(p[1].get("end_ms") or 0) / 1000.0 else 1)
        start, end = int(item.get("start_ms") or 0) / 1000.0, int(item.get("end_ms") or 0) / 1000.0
        _corpus, _group, spans, _gaps, ref = self._draw_unit(job, run, index)
        span = pa.choose_span(spans, (mid - start) / max(end - start, 0.1))
        return {"speaker": speaker, "region": region, "unit": index, "span": span, "text": spans[span], "reference": f"{ref.start_s:.2f}-{ref.end_s:.2f}"}

    @staticmethod
    def _pace_name(job: str, spot: dict[str, Any], percent: int) -> str:
        return hashlib.sha256(f"pace|{job}|{spot['unit']}|{spot['text']}|{percent}|{spot['reference']}".encode("utf-8")).hexdigest()[:32] + ".wav"

    def _pace_meta(self, name: str) -> dict[str, Any]:
        try:
            return json.loads((self.audio_dir / (name[:-4] + ".json")).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def pace_view(self, job: str, run: str) -> dict[str, Any]:
        from . import pace_audition as pa

        _, items = self._items(job, run)
        store = pa.load(self._pace_path())
        speakers = []
        for speaker in sorted({str(i.get("speaker_id") or "") for i in items if i.get("speaker_id")}):
            spot = self._pace_spot(job, run, speaker)
            if spot is None:
                speakers.append({"speaker": speaker, "none": "there is no stretch of four seconds of this speaker to audition"})
                continue
            clip = self.segment_audio(job, None, int(spot["region"]["start"] * 1000), int(spot["region"]["end"] * 1000))
            rungs = []
            for percent in pa.LADDER:
                name = self._pace_name(job, spot, percent)
                meta = self._pace_meta(name)
                rungs.append({"percent": percent, "url": f"/audio/{name}" if (self.audio_dir / name).is_file() else None, "seconds": meta.get("seconds"), "rate": meta.get("rate")})
            kept = next((r for r in store["people"].values() if r.get("job") == job and r.get("speaker") == speaker), None) or store["people"].get(speaker)
            speakers.append({**spot, "english_url": clip["url"], "rungs": rungs, "kept": kept, "stale": pa.needs_reaudition(kept, spot["region"])})
        return {"speakers": speakers, "ladder": list(pa.LADDER), "per_day": self.DRAWS_PER_DAY}

    def pace_hear(self, job: str, run: str, speaker: Any, percent: Any) -> dict[str, Any]:
        """One rung of a speaker's ladder, made through the production path (the same call as a draw) with no pace ceiling and the sentence asked for ``percent`` longer: {"pending": true} until it exists."""
        from . import pace_audition as pa

        if percent not in pa.LADDER:
            raise ConsoleError(400, "that is not a step of the ladder")
        spot = self._pace_spot(job, run, str(speaker))
        if spot is None:
            raise ConsoleError(404, "no stretch to audition for that speaker")
        name = self._pace_name(job, spot, percent)
        if (self.audio_dir / name).is_file():
            return {"ready": True, "url": f"/audio/{name}", "percent": percent}
        running = self.__dict__.setdefault("_pace_running", set())
        errors = self.__dict__.setdefault("_pace_errors", {})
        with self._lock:
            error = errors.pop(name, None)
            if error:
                raise ConsoleError(502, error)
            if name in running:
                return {"pending": True}
            path, state = self._budget()
            if int(state.get("draws") or 0) >= self.DRAWS_PER_DAY:
                raise ConsoleError(429, f"today's limit of {self.DRAWS_PER_DAY} new draws is used; a version heard before is free")
            state["draws"] = int(state.get("draws") or 0) + 1
            path.write_text(json.dumps(state), encoding="utf-8")
            running.add(name)
        threading.Thread(target=self._pace_make, args=(job, run, spot, percent, name), daemon=True).start()
        return {"pending": True}

    def _pace_make(self, job: str, run: str, spot: dict[str, Any], percent: int, name: str) -> None:
        from . import omnivoice_duration as od

        try:
            corpus, group, spans, gaps, _ref = self._draw_unit(job, run, spot["unit"])
            backend = self._omni_with(self._run_voice(job, run) or {})
            asked = dict(group)
            asked["stretch_override"] = 1.0 + percent / 100.0
            span = spot["span"]
            lo, hi = max(0, span - 1), min(len(spans), span + 2)
            audio, rate, answer, _report, _r = backend.speak(asked, spans[lo:hi], gaps[lo:hi - 1], corpus, retakes={span - lo: 0})
            starts = answer.get("span_starts_s") or []
            k = span - lo
            a = int(float(starts[k]) * rate) if k < len(starts) else 0
            z = int(float(starts[k + 1]) * rate) if k + 1 < len(starts) else len(audio)
            import soundfile as sf

            piece = audio[a:z]
            sf.write(str(self.audio_dir / name), piece, rate)
            seconds = len(piece) / float(rate)
            (self.audio_dir / (name[:-4] + ".json")).write_text(json.dumps({"seconds": round(seconds, 2), "rate": round(od.weight(spot["text"]) / seconds, 2) if seconds > 0 else None,
                                                                               "percent": percent}), encoding="utf-8")
            try:                                          # the words of this version, read now so that the Words view of the ladder is free later
                self._pace_rows(name, spot["text"])
            except Exception:                             # noqa: BLE001 - the version is made; its words are read when asked for
                pass
        except Exception as exc:                                          # noqa: BLE001 - the page is told, the server goes on
            sys.stderr.write(f"console pace error: {type(exc).__name__}: {exc}\n")
            self.__dict__.setdefault("_pace_errors", {})[name] = f"the voice could not make that version ({type(exc).__name__}); try again in a moment"
        finally:
            with self._lock:
                self.__dict__.setdefault("_pace_running", set()).discard(name)

    def _pace_rows(self, name: str, text: str) -> list[dict[str, Any]]:
        """The words of one version of a pace sentence (word_response.word_rows), read once and kept in the version's own file."""
        from . import delivery, word_align, word_response

        meta_path = self.audio_dir / (name[:-4] + ".json")
        meta = self._pace_meta(name)
        if isinstance(meta.get("words"), list):
            return meta["words"]
        import soundfile as sf

        audio, rate = sf.read(str(self.audio_dir / name), dtype="float32", always_2d=True)
        aligner = self.__dict__.get("_pace_aligner")
        if aligner is None:
            aligner = self.__dict__["_pace_aligner"] = word_align.load("cpu")
        rows = word_response.word_rows(text, audio.mean(axis=1), int(rate), aligner, delivery.track)
        meta["words"] = rows
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        return rows

    def pace_words(self, job: str, run: str, speaker: Any) -> dict[str, Any]:
        """Which words of the speaker's audition sentence open up when it is made longer, from the versions heard so far (word_response.response)."""
        from . import pace_audition as pa
        from . import word_response

        spot = self._pace_spot(job, run, str(speaker))
        if spot is None:
            raise ConsoleError(404, "no stretch to audition for that speaker")
        versions = []
        for percent in pa.LADDER:
            name = self._pace_name(job, spot, percent)
            if (self.audio_dir / name).is_file():
                versions.append({"percent": percent, "words": self._pace_rows(name, spot["text"])})
        answer = word_response.response(versions)
        answer["speaker"], answer["text"] = str(speaker), spot["text"]
        if len(versions) < 2:
            answer["note"] = "Hear the natural draw and at least one longer version first. " + answer.get("note", "")
        return answer

    def pace_commit(self, job: str, run: str, speaker: Any, person: Any, percent: Any, note: str = "") -> dict[str, Any]:
        """Keep the step the listener chose as the first that is not rushed, for this person's future jobs (pace_audition.commit)."""
        from . import pace_audition as pa

        if percent not in pa.LADDER:
            raise ConsoleError(400, "that is not a step of the ladder")
        person = str(person or "").strip() or str(speaker)
        spot = self._pace_spot(job, run, str(speaker))
        if spot is None:
            raise ConsoleError(404, "no stretch to audition for that speaker")
        natural = self._pace_meta(self._pace_name(job, spot, 0)).get("rate")
        chosen = self._pace_meta(self._pace_name(job, spot, int(percent)))
        if not natural or not chosen:
            raise ConsoleError(409, "hear the natural draw and the step you commit first")
        pa.commit(self._pace_path(), pa.record(person=person, job=job, speaker=str(speaker), english=spot["region"], zulu_text=spot["text"], natural_rate=float(natural), percent=int(percent), rate_ok=chosen.get("rate"), note=note))
        return self.pace_view(job, run)

    def _studio_worker(self) -> None:
        """The units of the studio are made one after another: the voice is one GPU, and one unit at a time is what it answers fastest."""
        while True:
            with self._lock:
                if not self._studio_queue:
                    self._studio_worker_on = False
                    return
                job = self._studio_queue.pop(0)
            self._studio_make(*job)

    def _absorbed_name(self, generation: dict[str, Any], corpus: Path, group: dict[str, Any]) -> bool:
        """Whether this unit's speaker says, in its window, a name the recogniser heard as two words that pass 1 corrected: the unit's primers (so its audio) changed when those were first matched."""
        try:
            bank = self._omni_with(generation).bank_for(corpus)
            return bank.absorbed_between(str(group.get("speaker_id") or ""), int(group.get("start_ms") or 0) / 1000.0, int(group.get("source_end_ms") or 0) / 1000.0)
        except Exception:                      # noqa: BLE001 - a marker only; never stops the studio
            return False

    @staticmethod
    def _stretch_tag(group: dict[str, Any]) -> str:
        """The unit's ~stretchN in its name: the spans are the text without the marker, and a stretched unit is not the same unit."""
        from .omnivoice_tts import unit_stretch

        stretch = unit_stretch(group)
        return f"|stretch{round((stretch - 1.0) * 100)}" if stretch != 1.0 else ""

    def _speed_tag(self, group: dict[str, Any], corpus: Any) -> str:
        """The speed the unit is voiced at, in its name when it is not 1.0 (omnivoice_tts unit_speed)."""
        unit_speed = getattr(self._omni(), "unit_speed", None)
        try:
            speed = float(unit_speed(group, corpus)) if unit_speed else 1.0
        except Exception:          # noqa: BLE001
            speed = 1.0
        return f"|speed{speed:g}" if speed != 1.0 else ""

    def _voice_tag(self, group: dict[str, Any], spans: Any) -> str:
        """What changes a unit's audio beyond its text: the one pace per speaker (one_pace) and its words said the English way (spoken_english)."""
        from . import one_pace, spoken_english

        listed = spoken_english.in_text(" ".join(spans), getattr(self._omni(), "tagged_words", None) or spoken_english.global_words())
        return ("|natural-v1" if getattr(self._omni(), "natural_pace", False) else "") + ("|one-pace-v4" if one_pace.enabled() else "") + (f"|tagged-v1={','.join(sorted(w.casefold() for w in listed))}" if listed else "")

    def studio_run(self, job: str, run: str, *, make: bool = True) -> dict[str, Any]:
        """The whole dub of a run as ONE audio on its real timeline, with every word's time, so the listener can work through it from start to finish.  Each unit is made (or found, when its text, draws
        and reference clip are unchanged) and the units are laid at their start like the render does.  {"pending": true, "ready": n, "total": N} until all of them exist."""
        from . import omnivoice_tts

        _, items = self._items(job, run)
        prepared = []
        previous_spans: list[str] = []
        for index in range(len(items)):
            corpus, group, spans, gaps, ref = self._draw_unit(job, run, index)
            from . import voice_takes as _vt

            prior = _vt.lead_sentence(previous_spans[-1]) if previous_spans else None          # the unit before ends in this sentence: it is spoken in front of this unit's first span and cut away, so the voice is warm when the unit begins
            previous_spans = list(spans)
            store = draws.load(corpus)
            retakes = [draws.retake_for(store, text, ref.start_s, ref.end_s) for text in spans]
            seeds = [draws.seed_for(store, text, ref.start_s, ref.end_s) for text in spans]
            if any(seed is not None for seed in seeds):          # a draw kept as its seed is another sentence than the same retake: the audio kept for the unit must not be the one made without it
                retakes = [f"{retake}/seed{seed}" if seed is not None else retake for retake, seed in zip(retakes, seeds)]
            pins = [draws.take_for(store, text, ref.start_s, ref.end_s) for text in spans]
            generation = self._run_voice(job, run, group.get("group_id") or group.get("item_id"))
            steps = json.dumps(getattr(getattr(self._omni(), "client", None), "default_generation", None), sort_keys=True)
            name = hashlib.sha256((f"studio2|level1|tone{room_tone.VERSION}|steps{steps}|{job}|{index}|{spans}|{retakes}|{pins}|{ref.start_s:.2f}-{ref.end_s:.2f}|lead={prior}|endbreath9|cut2" + (f"|opens{ref.opens_s:.2f}" if getattr(ref, "opens_s", 0) else "") + (f"|runon{generation['anchor_blocks']['run_on_below_ms']}" if isinstance(generation, dict) and isinstance(generation.get("anchor_blocks"), dict) and generation["anchor_blocks"].get("run_on_below_ms") else "") + ("|money2" if any(re.search(r"(?<![\d,.])[1-9][0-9]{2}(?![\d,.])", text) for text in spans) else "") + (f"|voice={json.dumps(generation, sort_keys=True)}" if generation else "") + ("|names-from-primed-sentence-longest-name-picked-stretch-guard-by-word-prefixed-words-whole-word-glued-in-sentence-spaced-in-primed-trailing-follow-connector-names-restored-everywhere-mixed-in-at-quiet-points-synced-clear-of-the-name-clarity-draws-commits-found-by-clip-edges-letters-must-agree-primer-cut-by-aligner-each-name-primed-alone-figures-primed-unheard-sayings-respelled-leaked-onset-trimmed-tail-cut-from-the-signal-room-tone-between-units-stray-sounds-removed-reference-by-fidelity-per-unit-option-pace-from-match-reference-old-score-slowest-above-12-slack-in-pauses-vowel-initial-next-word-is-not-the-follow-word-breath-after-the-last-word-is-cut-take-chosen-without-holes-in-words-reference-is-the-best-clip-under-the-pace-ceiling-a-zulu-word-does-not-take-a-restored-name-by-a-lowered-bar-names-are-the-english-phases-list" if generation and generation.get("span_sentences") else "") + ("|title-with-any-glued-prefix-is-written-out-v1" if generation and generation.get("span_sentences") and abbreviations.glued_titles(" ".join(spans)) else "") + ("|name-with-its-figure-is-written-out-v1" if generation and generation.get("span_sentences") and abbreviations.name_figures(" ".join(spans)) else "") + ("|figures-in-plain-english-v1" if generation and generation.get("span_sentences") and re.search(r"\d", " ".join(spans)) else "") + ("|english-months-are-not-primed-as-names-v1" if generation and generation.get("span_sentences") and re.search(r"(?i)\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\b", " ".join(spans)) else "") + ("|a-year-after-a-month-is-spoken-in-groups-v1" if generation and generation.get("span_sentences") and abbreviations.bare_figures(" ".join(spans)) else "") + ("|a-swallowed-doubled-syllable-is-mended-by-more-takes-v1" if generation and generation.get("span_sentences") and any(draw_defects.doubled_syllable_word(w) for w in " ".join(spans).split()) else "") + (f"|spoken-spellings-v1={json.dumps(spelling_state, sort_keys=True)}" if generation and generation.get("span_sentences") and (spelling_state := omnivoice_tts.respelling_state(" ".join(spans))) else "") + ("|an-acronym-said-as-a-word-is-written-in-title-case-v1" if generation and generation.get("span_sentences") and omnivoice_tts.word_case_acronyms(" ".join(spans)) != " ".join(spans) else "") + ("|a-capital-i-prefix-is-written-in-lower-case-v1" if generation and generation.get("span_sentences") and re.search(r"\bI-[A-Za-z]", " ".join(spans)) else "") + ("|a-three-letter-english-word-after-a-prefix-is-primed-v2" if generation and generation.get("span_sentences") and re.search(r"[A-Za-z]+-[a-z]{3}(?![A-Za-z])", " ".join(spans)) else "") + ("|takes-with-a-splice-gap-lose-and-an-end-click-is-dropped-v2" if generation and generation.get("span_sentences") else "") + ("|a-name-ends-into-the-hosts-pause-v1" if generation and generation.get("span_sentences") else "") + ("|a-break-in-a-word-is-mended-by-more-takes-and-picked-before-the-splice-marks-and-a-closure-inside-the-last-word-is-not-its-pause-v2" if generation and generation.get("span_sentences") else "") + ("|name-heard-as-two-words-is-restored-whole-v1" if generation and self._absorbed_name(generation, corpus, group) else "") + ("|a-hole-of-silence-inside-a-word-is-cut-to-a-closure-the-take-is-picked-before-it-v2" if getattr(self._omni(), "close_word_holes", False) else "") + ("|the-voices-pause-at-a-comma-is-lengthened-to-the-speakers-hold-v28-held-opener-gets-an-exclamation-mark" if generation and generation.get("anchor_blocks") else "") + self._stretch_tag(group) + self._speed_tag(group, corpus) + self._voice_tag(group, spans) + (("|phrase-pairs-" + phrase_pairs.stamp(corpus)) if generation and generation.get("phrase_pairs") else "")).encode("utf-8")).hexdigest()[:32]          # a cluster's names are taken from the primed sentence and put in (omnivoice_tts speak)
            self._lead_ins = getattr(self, "_lead_ins", {})
            self._lead_ins[name] = prior
            prepared.append((name, corpus, group, spans, gaps, pins, store, ref, generation))
        missing = [p for p in prepared if not ((self.audio_dir / f"{p[0]}.wav").is_file() and (self.audio_dir / f"{p[0]}.json").is_file())]
        if missing and not make:                      # only reading: nothing is queued and no GPU is spent
            return {"pending": True, "made": len(prepared) - len(missing), "total": len(prepared)}
        if missing:
            with self._lock:
                for name, corpus, group, spans, gaps, _retakes, _store, _ref, generation in missing:
                    error = self._draw_errors.pop(name, None)
                    if error:
                        raise ConsoleError(502, error)
                    if name in self._studio_running:
                        continue
                    path, state = self._budget()
                    if int(state.get("draws") or 0) >= self.DRAWS_PER_DAY:
                        raise ConsoleError(429, f"today's limit of {self.DRAWS_PER_DAY} new draws is used; units made before are free")
                    state["draws"] = int(state.get("draws") or 0) + 1
                    path.write_text(json.dumps(state), encoding="utf-8")
                    self._studio_running.add(name)
                    self._studio_queue.append((name, self.audio_dir / f"{name}.wav", self.audio_dir / f"{name}.json", corpus, group, spans, gaps, generation))
                if not self._studio_worker_on:
                    self._studio_worker_on = True
                    threading.Thread(target=self._studio_worker, daemon=True).start()
            return {"pending": True, "made": len(prepared) - len(missing), "total": len(prepared)}
        import numpy as np
        import soundfile as sf

        pieces, sentences, units, rate = [], [], [], 24000
        previous_end, previous_speaker = 0.0, ""
        for index, (name, _corpus, group, spans, _gaps, pins, store, ref, _generation) in enumerate(prepared):
            data = json.loads((self.audio_dir / f"{name}.json").read_text(encoding="utf-8"))
            audio, rate = sf.read(str(self.audio_dir / f"{name}.wav"), dtype="float32")
            audio = audio.mean(axis=1) if audio.ndim > 1 else audio
            offset = int(group["start_ms"]) / 1000.0
            hold_made = 0.0
            if _generation and _generation.get("anchor_blocks"):          # the voice's own gap after a lone opening word ("manje....") is lengthened to the speaker's hold, the word keeping its own ending (block_sync.insert_holds)
                from . import block_sync

                backend = self._omni_with(_generation)
                hold = backend.opener_hold(group, spans, _corpus)
                if hold and data.get("words"):
                    try:
                        tone, delta = backend.bank_for(_corpus).room_tone()
                        live = np.abs(audio) > 1e-6
                        speech_db = 20.0 * float(np.log10(np.sqrt((audio[live] ** 2).mean()) + 1e-9)) if live.any() else -30.0
                        fill = lambda n, tone=tone, delta=delta, speech_db=speech_db: room_tone.fill(n, tone, delta, speech_db)
                    except Exception:                      # noqa: BLE001 - without the tone the silence is exact and the finishing lays the floor into it
                        fill = None
                    audio, moved, added = block_sync.insert_holds(audio, rate, data["words"], [(0, hold)], fill)
                    if added[0]:
                        data["words"], hold_made = moved, added[0]
            if _generation and _generation.get("anchor_blocks"):          # a window opened on a word the recogniser timed inside a silence: the unit begins where the speaker's mouth does (block_sync.late_start_shift)
                from . import block_sync

                early = self._omni_with(_generation).opener_early_shift(group, spans, _corpus)
                if early and not hold_made:
                    early = 0.0          # the unit starts on his "now" only when its gap after the opener was lengthened to his hold
                heard = None if early else self._omni_with(_generation).speech_window(group, _corpus)
                if heard and not early:          # the English phrase the unit's first sentence answers may begin later than his first word (his aside before it): the unit begins there (phrase_pairs, best effort)
                    paired = self._omni_with(_generation).pair_start(group, spans, _corpus)
                    if paired is not None and paired > heard[0]:
                        heard = (paired, heard[1])
                if early:
                    offset += early          # its lone opening word ("Now") was said before the window opens, then he held a silence: the unit begins on it
                elif heard:
                    offset += block_sync.late_start_shift(offset, heard[0], heard[1], offset + len(audio) / rate)
            lead = min((float(w["start_s"]) for w in data["words"]), default=0.18)          # the voice keeps about 0.18 s before a unit's first word (its 100 ms edge pad and the word's own start): the unit is put that much earlier so its first word begins where the speaker's does (a unit's window starts at his first word), never into the unit before it
            offset = min(offset, max(offset - lead, (previous_end + 0.02) if pieces else 0.0, 0.0))
            if pieces and previous_speaker == str(group.get("speaker_id") or ""):          # the speaker's last unit runs on past this unit's window: this one waits for it (a short breath after it) instead of beginning on top of its last words, where its first word was heard as a shout over them (job b7da2ead, "manje" 0:27 and "futhi" 0:48: units 1.8-1.9 s longer than their windows).  Bounded: never more than OVERRUN_PUSH_S after its own window.
                offset = max(offset, min(previous_end + OVERRUN_GAP_S, int(group["start_ms"]) / 1000.0 + OVERRUN_PUSH_S))
            previous_speaker = str(group.get("speaker_id") or "")
            previous_end = offset + len(audio) / rate
            pieces.append((int(offset * rate), audio))
            units.append({"index": index, "id": group["group_id"], "start_s": round(offset, 2), "end_s": round(offset + len(audio) / rate, 2)})
            by_span: dict[int, list[dict[str, Any]]] = {}
            for word in data["words"]:
                by_span.setdefault(int(word["span"]), []).append({"text": word["text"], "start": round(offset + word["start_s"], 2), "end": round(offset + word["end_s"], 2)})
            for k, text in enumerate(spans):
                words = by_span.get(k, [])
                sentences.append({"unit": index, "index": k, "text": text, "words": words, "flagged": [f["word"] for f in self._flags(job, run) if f.get("unit_id") == group["group_id"] and f.get("span") == k], "committed": pins[k], "picked": (data.get("picked") or [0] * len(spans))[k],
                                  "draws": [f"/audio/{f}" for f in (data.get("takes") or {}).get(str(k), [])],
                                  "primed": [[{"url": f"/audio/{x['file']}", "text": x["text"], "names": x.get("names") or [], "stretched": bool(x.get("stretched"))} for x in ((data.get("primed") or {}).get(str(k)) or {}).get(str(t), [])] for t in range(3)],
                                  "marked": pins[k] is not None,
                                  "start": words[0]["start"] if words else offset, "end": words[-1]["end"] if words else offset})
        timbre_on = any(isinstance(p[8], dict) and p[8].get("timbre_match") is True for p in prepared)          # voice.json "timbre_match": true asks for it: the tone filter pushed bass and treble by its full 6 dB and was heard as a bad filter (job 3f34bfbf)
        one_background = (os.environ.get("OMNIVOICE_ONE_BACKGROUND") or "").strip().lower() in {"1", "true", "yes", "on"}
        key = hashlib.sha256((("one-background-v1|" if one_background else "") + "|".join(p[0] for p in prepared) + "|speech-level-matched-v3-quiet-stretches|first-word-at-window-start|begins-where-the-speakers-mouth-does-v2-opener-before-the-window|room-tone-under-fades-v1|unit-waits-for-the-speakers-last-unit-v1|sags-raised-v1|" + ("|timbre-v1" if timbre_on else "") + room_tone.FLOOR_TAG + ("" if room_tone.MIN_DELTA_DB == 40.0 else f"|bed{room_tone.MIN_DELTA_DB:g}")).encode("utf-8")).hexdigest()[:32]
        target = self.audio_dir / f"{key}.wav"
        if not target.is_file():
            voices = [a for _, a in pieces]
            if one_background:          # a cloned voice carries the noise of its reference clip: take it off each, so two speakers do not sound recorded in two places
                from .sentence_dub import clean

                voices = [clean(a, rate) for a in voices]
            leveled = speech_level.match(voices, rate)          # every unit at one speech level: a quiet reference clip no longer makes a quiet voice
            if timbre_on:
                try:                                                       # every speaker in the tone of the same speaker in the source: one microphone, no jump in colour at a change of speaker (timbre_match)
                    from . import timbre_match

                    source_path = self._omni_with(prepared[0][8]).bank_for(prepared[0][1]).audio_path
                    source_audio, source_rate = sf.read(str(source_path), dtype="float32", always_2d=True)
                    windows: dict[str, list[tuple[float, float]]] = {}
                    for p in prepared:
                        g = p[2]
                        windows.setdefault(str(g.get("speaker_id") or ""), []).append((int(g.get("start_ms") or 0) / 1000.0, int(g.get("source_end_ms") or (int(g.get("start_ms") or 0) + int(g.get("source_span_ms") or 0))) / 1000.0))
                    leveled, self.last_timbre = timbre_match.match(leveled, [str(p[2].get("speaker_id") or "") for p in prepared], rate, source_audio.mean(axis=1), int(source_rate), windows)
                except Exception:                                          # noqa: BLE001 - an improvement, never a reason the dub cannot be made
                    pass
            pieces = [(at, a) for (at, _), a in zip(pieces, leveled)]
            track = np.zeros(max(at + len(a) for at, a in pieces), dtype=np.float32)
            for at, a in pieces:
                track[at:at + len(a)] += a
            try:                                                           # no step in loudness across a pause, inside a unit as well as between two
                track, _moved = speech_level.level_phrases(track, rate)
            except Exception:                                              # noqa: BLE001 - an improvement, never a reason the dub cannot be made
                pass
            try:                                                           # and no sag inside a phrase: where the voice falls away with no pause to step at, it is raised (speech_level.lift_sags)
                track, _raised = speech_level.lift_sags(track, rate)
            except Exception:                                              # noqa: BLE001 - an improvement, never a reason the dub cannot be made
                pass
            steady = None
            if one_background:          # one bed at one level under everything, laid after the level is set; no per-unit tone and no voice haze on top of it
                try:
                    from .sentence_dub import background

                    steady = background(self.work_dir, {"job": job}, len(track))
                except Exception:          # noqa: BLE001 - without it the job's own room tone is laid as before
                    steady = None
            if steady is None:
                try:                                                           # between the units the dub is exact zero: the job's own room tone goes under all of it
                    tone, delta = self._omni_with(prepared[0][8]).bank_for(prepared[0][1]).room_tone()
                    track, _filled = room_tone.bed(track, rate, tone, delta)
                except Exception:                                              # noqa: BLE001 - a bed is an improvement, never a reason the dub cannot be made
                    pass
                try:                                                           # the voice's own haze goes on through every pause (it stopped dead at each one: job 379b79a7, speaker 1)
                    track, _laid = room_tone.voice_floor(track, rate)
                except Exception:                                              # noqa: BLE001 - an improvement, never a reason the dub cannot be made
                    pass
            track = (track / (float(np.abs(track).max()) or 1.0) * 0.9).astype(np.float32)
            if steady is not None:
                track = track + steady
            sf.write(str(target), track, rate, subtype="PCM_16")
        return {"ready": True, "url": f"/audio/{key}.wav", "seconds": round(sf.info(str(target)).duration, 2), "units": units, "sentences": sentences}

    def _remove_strays(self, generation: dict[str, Any] | None, corpus: Path, spans: list[str], audio: Any, rate: int) -> tuple[Any, list[dict[str, float]]]:
        """The unit with the sounds the voice added between two of its words taken out (voice_takes.find_stray_sounds): the text is laid on the finished audio by the forced aligner, and a sound of 0.08-0.6 s
        that is 0.2 s from every word and has quiet either side is replaced by the room's quiet.  [{at_s, length_s}] of what was taken out, kept with the unit.  Off with ``"stray_repair": false`` in a run's
        voice.json; never a reason a unit cannot be made (no aligner, a text it cannot lay on the audio: the unit is kept as it is)."""
        if isinstance(generation, dict) and generation.get("stray_repair") is False:
            return audio, []
        try:
            from . import voice_takes as vt

            aligner = self._omni_with(generation).bank_for(corpus).aligner
            text = " ".join(spans)
            if aligner is None:
                return audio, []
            found = aligner(text, audio, rate)
            if os.environ.get("MATHULA_DEBUG_STRAYS"):
                print(f"[strays] aligned {len(found) if isinstance(found, list) else found!r} of {len(text.split())} words, {len(audio) / rate:.1f} s: {text[:60]!r}", flush=True)
            if not isinstance(found, list) or len(found) != len(text.split()):
                return audio, []
            word_spans = [(float(w["start"]), float(w["end"])) for w in found if w]
            ranges = vt.find_stray_sounds(audio, rate, word_spans)
            if os.environ.get("OMNIVOICE_END_BREATH_CUT", "1").strip().lower() not in {"0", "false", "no", "off"}:          # the soft exhale after a word that is not a word's tail (job 66b33a83 0:12)
                breaths = vt.find_breaths(audio, rate, word_spans)
                if os.environ.get("MATHULA_DEBUG_STRAYS"):
                    words = text.split()
                    for a, b in breaths:
                        before = max((k for k, (ws, we) in enumerate(word_spans) if we <= a / rate + 0.005), default=None)
                        after = next((k for k, (ws, we) in enumerate(word_spans) if ws >= b / rate - 0.005), None)
                        print(f"[strays] breath {a / rate:.2f}-{b / rate:.2f} s after {words[before] if before is not None else None!r} (ends {word_spans[before][1] if before is not None else None}) before {words[after] if after is not None else None!r} (starts {word_spans[after][0] if after is not None else None})", flush=True)
            else:
                breaths = []
            if not ranges and not breaths:
                return audio, []
            cleaned = vt.silence_over(vt.quiet_over(audio, rate, ranges) if ranges else audio, rate, breaths) if breaths else vt.quiet_over(audio, rate, ranges)          # a stray sound is replaced by the quiet around it; a breath goes to silence, and the room tone fills it
            return cleaned, [{"at_s": round(a / rate, 2), "length_s": round((b - a) / rate, 2)} for a, b in sorted(set(ranges) | set(breaths))]
        except Exception:                                                  # noqa: BLE001 - a repair is an improvement, never a reason the unit cannot be made
            return audio, []

    def _studio_make(self, name: str, wav: Path, meta: Path, corpus: Path, group: dict[str, Any], spans: list[str], gaps: list[int], generation: dict[str, Any] | None = None) -> None:
        try:
            takes_out: list[Any] = []
            raw_out: list[dict[str, Any]] = []
            drawn = generation
            backend = self._omni_with(drawn)
            audio, rate, _answer, report, _ref = backend.speak(group, spans, gaps, corpus, takes_out=takes_out, all_takes=True, raw_out=raw_out, lead_in=getattr(self, "_lead_ins", {}).get(name))
            import soundfile as sf

            audio, strays = self._remove_strays(generation, corpus, spans, audio, rate)
            if getattr(backend, "anchor_blocks", None) and len(spans) > 1:          # the blocks go where the English phrases begin (block_sync): only the silence at the joins changes
                from . import block_sync

                targets, room = backend.block_targets(group, spans, corpus)
                if any(t is not None for t in targets):
                    audio, moved, changes = block_sync.retime(audio, rate, report.get("words") or [], targets, room, floor_s=backend.anchor_blocks / 1000.0)
                    report = {**report, "words": moved, "block_changes_s": changes}

            files: dict[str, list[str]] = {}
            for k, takes in enumerate(takes_out):                          # the three draws of every sentence, kept so that they can be played at once
                files[str(k)] = []
                for t, core in enumerate(takes):
                    fname = hashlib.sha256(f"{name}|{k}|{t}".encode("utf-8")).hexdigest()[:32] + ".wav"
                    sf.write(str(self.audio_dir / fname), core, rate)
                    files[str(k)].append(fname)
            primed: dict[str, dict[str, list[dict[str, str]]]] = {}          # per sentence and draw: the primed sentences its names were cut from, as the voice made them
            for k, note in enumerate(raw_out):
                fname = hashlib.sha256(f"{name}|primed|{k}".encode("utf-8")).hexdigest()[:32] + ".wav"
                sf.write(str(self.audio_dir / fname), note["audio"], int(note["rate"]))
                primed.setdefault(str(note["span"]), {}).setdefault(str(note["take"]), []).append({"file": fname, "text": str(note["text"]), "names": note.get("names") or [], "source": note.get("source") or [], "stretched": bool(note.get("stretched"))})
            sf.write(str(wav), audio, rate)
            made_from = self._made_from(corpus, group, spans, _ref, drawn)          # what this generation was made from, kept beside what came out: the clue to why the voice did what it did
            meta.write_text(json.dumps({"seconds": round(len(audio) / rate, 2), "words": report.get("words") or [], "takes": files, "picked": report.get("picked"), "primed": primed, "strays_removed": strays, "pace": report.get("pace"), **made_from}), encoding="utf-8")
        except Exception as exc:                                          # noqa: BLE001 - the page is told, the server goes on
            sys.stderr.write(f"console studio error: {type(exc).__name__}: {exc}\n")
            with self._lock:
                self._draw_errors[name] = f"the voice could not make that unit ({type(exc).__name__}); try again in a moment"
        finally:
            with self._lock:
                self._studio_running.discard(name)

    @staticmethod
    def _made_from(corpus: Path, group: dict[str, Any], spans: list[str], reference: Any, generation: Any) -> dict[str, Any]:
        """{"job", "speaker", "spans", "reference": {start_s, end_s, seconds, text}, "settings"} of one voiced unit; what cannot be read is left out."""
        try:
            out: dict[str, Any] = {"job": Path(corpus).name, "speaker": str(group.get("speaker_id") or ""), "spans": list(spans), "settings": dict(generation or {})}
            if reference is not None:
                out["reference"] = {k: getattr(reference, k, None) for k in ("start_s", "end_s", "seconds", "text")}
            json.dumps(out)
            return out
        except (TypeError, ValueError):
            return {}

    FLAGS_FILE = "ear_flags.json"

    def _flags(self, job: str, run: str) -> list[dict[str, Any]]:
        """The words the listener has flagged by ear as rushed or clipped in this run (ear_flags.json in the work directory)."""
        try:
            data = json.loads((self.work_dir / self.FLAGS_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        return [f for f in data.get("flags") or [] if f.get("job") == job and f.get("run") == run]

    def studio_flag(self, job: str, run: str, unit: Any, span: Any, word: Any, flagged: Any, note: str = "") -> dict[str, Any]:
        """Record what the listener's ear says: this word is rushed or clipped (or take the flag back).  Nothing is inferred and no model is asked: the flag keeps the sentence, the next one, the word and the draw
        that was in the audio, exactly as heard.  The flags are the labelled set the voice is studied with: what the cases that fail have in common is what a writing principle can be built on."""
        data = self.studio_run(job, run, make=False)
        if not data.get("ready"):
            raise ConsoleError(409, "the studio of this run is not made yet: open it first")
        rows = data["sentences"]
        at = next((i for i, r in enumerate(rows) if r["unit"] == unit and r["index"] == span), None)
        if at is None or not isinstance(word, str) or not any(w["text"] == word for w in rows[at]["words"]) or not isinstance(flagged, bool):
            raise ConsoleError(400, "no such sentence or word")
        row, after = rows[at], rows[at + 1] if at + 1 < len(rows) else None
        unit_id = data["units"][row["unit"]]["id"]
        path = self.work_dir / self.FLAGS_FILE
        try:
            store = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            store = {}
        flags = [f for f in store.get("flags") or [] if not (f.get("job") == job and f.get("run") == run and f.get("unit_id") == unit_id and f.get("span") == span and f.get("word") == word)]
        if flagged:
            hit = next(w for w in row["words"] if w["text"] == word)
            flags.append({"at": datetime.fromtimestamp(self.clock(), timezone.utc).isoformat(timespec="seconds"), "job": job, "run": run, "unit_id": unit_id, "span": span, "word": word,
                          "sentence": row["text"], "next_sentence": after["text"] if after else "", "in_audio_draw": row["picked"], "committed_draw": row["committed"],
                          "word_start_s": hit["start"], "word_end_s": hit["end"], "note": str(note)[:300]})
        store = {"schema": "mathula-ear-flags-v1", "flags": flags}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(store, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(path)
        return {"ok": True, "flagged": flagged, "flags_in_this_run": len([f for f in flags if f.get("job") == job and f.get("run") == run])}

    def _llm(self) -> Any:
        if self._llm_client is None:
            if self._llm_factory is not None:
                self._llm_client = self._llm_factory()
            else:
                from .dub_agent import native_client_config, new_chat_client

                self._llm_client = new_chat_client(native_client_config())
        return self._llm_client

    def studio_investigate(self, job: str, run: str, unit: Any, span: Any, word: Any) -> dict[str, Any]:
        """Repair, for the word the listener pressed: send its span and the next one to a model to say why the voice rushes or clips it.  An opinion the listener asked for: nothing is kept, nothing is made, and
        nothing here changes a text.  What the ear decides is recorded with studio_flag."""
        import re

        import numpy as np

        from . import ear_lessons, rush_lessons

        data = self.studio_run(job, run, make=False)
        if not data.get("ready"):
            raise ConsoleError(409, "the studio of this run is not made yet: open it first")
        rows = data["sentences"]
        at = next((i for i, r in enumerate(rows) if r["unit"] == unit and r["index"] == span), None)
        if at is None or not isinstance(word, str) or not word.strip():
            raise ConsoleError(400, "no such sentence or word")
        row = rows[at]
        after = rows[at + 1] if at + 1 < len(rows) else None
        words = row["words"]
        hit = next((i for i, w in enumerate(words) if w["text"] == word), None)
        if hit is None:
            raise ConsoleError(400, "that word is not in the sentence")
        phrase = " ".join(w["text"] for w in words[max(0, hit - 4):hit + 3])
        clean = word.strip(".,;:?!")
        finding = rush_lessons.investigate(self._llm(), sentence=row["text"], next_sentence=after["text"] if after else "", word=clean, phrase=phrase)
        clip = self._word_clip(data["url"], words[hit])                        # the word alone, to be played: the ear is the instrument
        return {**finding, "word": word, "sentence": row["text"], "next_sentence": after["text"] if after else "", **clip}

    def _word_clip(self, studio_url: str, word: Mapping[str, Any]) -> dict[str, Any]:
        """The pressed word cut out of the studio audio (a little before and after it), so that it can be played alone.  A recogniser's reading of it was tried and dropped: an English-trained model gave 3 vowel
        sounds for the 2 syllables of "kahle", 6 for the 4 of "nentatheli" and 4 for the 5 of "ngemisebenzi" (which the listener called fine), so counting syllables with it only misleads."""
        import soundfile as sf

        try:
            source = self.audio_dir / studio_url.rsplit("/", 1)[-1]
            info = sf.info(str(source))
            lo, hi = max(0.0, float(word["start"]) - 0.08), float(word["end"]) + 0.08
            audio, rate = sf.read(str(source), start=int(lo * info.samplerate), stop=int(hi * info.samplerate), dtype="float32")
            name = hashlib.sha256(f"word|{source.name}|{lo:.2f}|{hi:.2f}".encode("utf-8")).hexdigest()[:32] + ".wav"
            if not (self.audio_dir / name).is_file():
                sf.write(str(self.audio_dir / name), audio, rate)
        except Exception:                                                   # noqa: BLE001 - the clip is help for the ear: the investigation does not depend on it
            return {}
        return {"word_clip_url": f"/audio/{name}"}

    def studio_commit(self, job: str, run: str, unit: Any, span: Any, take: Any, note: str = "") -> dict[str, Any]:
        """Keep draw ``take`` (0, 1 or 2) of a sentence: the render uses that take of the sentence from now on, for this exact text and reference clip."""
        if not isinstance(take, int) or isinstance(take, bool) or not 0 <= take <= 2:
            raise ConsoleError(400, "a draw is 0, 1 or 2")
        corpus, group, spans, _gaps, ref = self._draw_unit(job, run, unit)
        if not isinstance(span, int) or isinstance(span, bool) or not 0 <= span < len(spans):
            raise ConsoleError(400, "no such sentence")
        return {"ok": True, "mark": draws.commit(corpus, spans[span], ref.start_s, ref.end_s, 0, unit=group["group_id"], note=note, take=take)}

    def draw_commit(self, job: str, run: str, unit: Any, span: Any, retake: Any, note: str = "") -> dict[str, Any]:
        retake = self._retake(retake)
        corpus, group, spans, _gaps, ref = self._draw_unit(job, run, unit)
        if not isinstance(span, int) or isinstance(span, bool) or not 0 <= span < len(spans):
            raise ConsoleError(400, "no such sentence")
        mark = draws.commit(corpus, spans[span], ref.start_s, ref.end_s, retake, unit=group["group_id"], note=note)
        return {"ok": True, "mark": mark}

    # -- voices: the clip each speaker is cloned from, pinned for good, and the clips bookmarked for the speaker --------------------------------------
    CANDIDATES_SHOWN = 14

    def _reference_files(self, corpus: Path) -> tuple[Path, Path]:
        """(the pins file, the bookmarks file): the pins are the file the voice reads when it opens a job (omnivoice_tts bank_for: work/reference_overrides.json, {corpus id: {speaker: the clip's start second}})."""
        base = Path(corpus).parents[2]
        return base / "reference_overrides.json", base / "reference_bookmarks.json"

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    @staticmethod
    def _write_json(path: Path, data: Mapping[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + ".tmp")
        temp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
        temp.replace(path)

    def _speaker_banks(self, corpus: Path) -> list[Any]:
        """Every voice copy this console holds that has already opened the job: a pin changes them at once (a new process reads the file when it opens the job)."""
        backends = [b for b in (self._omni_backend, *self.__dict__.get("_omni_copies", {}).values()) if b is not None]
        return [bank for backend in backends for key, bank in getattr(backend, "_banks", {}).items() if str(key) == str(corpus)]

    def _clip_pace(self, bank: Any, clip: Mapping[str, Any]) -> dict[str, Any]:
        """What a listener needs to judge a clip before pinning it: its length, its pace over the whole clip and over its speech alone (the voice copies the pace of the speech and the pauses between), and how much of it is quiet."""
        import io

        import numpy as np
        import soundfile as sf

        letters = sum(ch.isalpha() for ch in str(clip["text"]))
        seconds = float(clip["end"]) - float(clip["start"])
        row = {"start": round(float(clip["start"]), 2), "end": round(float(clip["end"]), 2), "seconds": round(seconds, 1), "text": str(clip["text"]), "letters_a_second": round(letters / max(seconds, 0.1), 1),
               "fluency": round(float(bank._fluency(clip)), 2), "confidence": round(float(clip.get("confidence") or 0.0), 2)}
        try:          # the pace this clip gives the Zulu: syllables a second of the voice cloned from it (the agent's budget for the window follows it), so a slower clip is chosen knowing what it costs
            from . import speech_density

            pace = speech_density.voice_pace(str(clip["text"]), seconds)
            if pace:
                row["zulu_syllables_a_second"] = pace
        except Exception:  # noqa: BLE001 - a display
            pass
        try:
            audio, rate = sf.read(io.BytesIO(bank._clip(float(clip["start"]), float(clip["end"]))), dtype="float32")
            audio = audio.mean(axis=1) if audio.ndim > 1 else audio
            rms, peak = float(np.sqrt((audio ** 2).mean())) + 1e-9, float(np.abs(audio).max())
            row.update({"rms_db": round(20 * float(np.log10(rms)), 1), "peak_db": round(20 * float(np.log10(peak + 1e-9)), 1),
                        "voice_peak": round(peak * (0.1 / rms if rms < 0.1 else 1.0), 2)})                 # OmniVoice brings a reference quieter than rms 0.1 up to 0.1: its peak must still be inside full scale (1.0) afterwards
            step = max(1, rate // 50)
            level = np.array([20 * np.log10(np.sqrt(float((audio[i:i + step] ** 2).mean())) + 1e-9) for i in range(0, len(audio) - step, step)])
            voiced = level > level.max() - 30
            first, last = int(np.argmax(voiced)), len(voiced) - int(np.argmax(voiced[::-1]))
            quiet, run = 0.0, 0
            for v in voiced[first:last]:
                if v:
                    quiet += run * 0.02 if run * 0.02 >= 0.1 else 0.0
                    run = 0
                else:
                    run += 1
            speech = max(0.1, (last - first) * 0.02 - quiet)
            row["speech_letters_a_second"] = round(letters / speech, 1)
            row["quiet_share"] = round(1.0 - speech / max(seconds, 0.1), 2)
        except Exception:                                                  # noqa: BLE001 - a measure that cannot be made is left out
            pass
        return row

    def references_view(self, job: str, run: str) -> dict[str, Any]:
        """For each speaker of a run: the clip their voice is cloned from now, whether it is pinned, the best candidate clips in the order the render prefers them (with their pace), and the clips bookmarked for them."""
        finding = self._find_state(job)                                  # read first: a search that is "done" here has bookmarked its clips before the list below is made
        _, items = self._items(job, run)
        corpus, _group, _spans, _gaps, _ref = self._draw_unit(job, run, 0)
        bank = self._omni_with(self._run_voice(job, run)).bank_for(corpus)
        self._load_library(corpus, bank)
        pins_path, marks_path = self._reference_files(corpus)
        pins = (self._read_json(pins_path).get(corpus.name) or {})
        marks = (self._read_json(marks_path).get(corpus.name) or {})
        speakers: list[dict[str, Any]] = []
        for speaker in dict.fromkeys(str(i.get("speaker_id") or "SPEAKER_00") for i in items):
            mine = sorted((c for c in bank._candidates if c["speaker"] == speaker), key=lambda c: bank._rank_key(speaker, c))
            pinned = pins.get(speaker)
            booked = {round(float(m["start"]), 2): m for m in marks.get(speaker) or [] if isinstance(m, dict) and "start" in m}
            shown = list(mine[:self.CANDIDATES_SHOWN])
            for start in booked:                                          # a bookmarked clip is always listed, wherever it ranks
                clip = next((c for c in mine if round(float(c["start"]), 2) == start), None)
                if clip is not None and clip not in shown:
                    shown.append(clip)
            for clip in bank.external:                                       # a clip fetched from another recording of the speaker is listed while it is bookmarked or pinned
                if clip.get("speaker") == speaker and (round(float(clip["start"]), 2) in booked or (pinned is not None and abs(float(clip["start"]) - float(pinned)) < 0.06)):
                    shown.append(clip)
            rows = []
            for clip in shown:
                row = self._clip_pace(bank, clip)
                row["rank"] = mine.index(clip) + 1 if clip in mine else None
                row["pinned"] = pinned is not None and abs(float(clip["start"]) - float(pinned)) < 0.06
                row["bookmarked"] = row["start"] in booked
                row["note"] = str((booked.get(row["start"]) or {}).get("note") or "")
                if clip.get("external"):
                    row.update({"external": True, "source": str(clip.get("title") or ""), "url": str(clip.get("url") or ""), "match": clip.get("match"), "video_start": clip.get("video_start")})
                rows.append(row)
            speakers.append({"speaker": speaker, "units": sum(1 for i in items if str(i.get("speaker_id") or "SPEAKER_00") == speaker), "pinned": pinned,
                             "current_start": round(float(mine[0]["start"]), 2) if mine else None, "clips": rows})
        return {"speakers": speakers, "finding": finding}

    @staticmethod
    def _load_library(corpus: Path, bank: Any) -> None:
        """The clips fetched from other recordings, as the library holds them now (a search may have added some since the bank opened the job)."""
        bank.external, bank.library_folder = reference_library.load(corpus), reference_library.library_dir(corpus)

    HEAR_RMS_DB = -26.0

    @classmethod
    def _level_matched(cls, wav: bytes) -> bytes:
        """The clip at the one loudness every clip is heard at (its rms at HEAR_RMS_DB, less where its peak would pass -1 dB): a quiet clip is not judged worse for being quiet.  Only what is heard; the voice gets the clip as it is."""
        import io

        import numpy as np
        import soundfile as sf

        audio, rate = sf.read(io.BytesIO(wav), dtype="float32")
        audio = audio.mean(axis=1) if audio.ndim > 1 else audio
        rms, peak = float(np.sqrt((audio ** 2).mean())) + 1e-9, float(np.abs(audio).max()) + 1e-9
        gain = min(10 ** (cls.HEAR_RMS_DB / 20) / rms, 10 ** (-1.0 / 20) / peak)
        out = io.BytesIO()
        sf.write(out, (audio * gain).astype("float32"), rate, format="WAV", subtype="PCM_16")
        return out.getvalue()

    def reference_hear(self, job: str, start: Any, end: Any) -> dict[str, Any]:
        """The clip itself, to listen to before pinning it, at the loudness every clip is heard at."""
        if not JOB_ID.match(job):
            raise ConsoleError(400, "unknown job")
        try:
            start, end = float(start), float(end)
        except (TypeError, ValueError):
            raise ConsoleError(400, "a clip has a start and an end")
        if not 0 <= start < end <= start + 30:
            raise ConsoleError(400, "no such clip")
        corpus = Path(self._store().root) / "corpus" / job[:8]
        name = hashlib.sha256(f"reference-level-matched|{job}|{start:.2f}|{end:.2f}".encode("utf-8")).hexdigest()[:32] + ".wav"
        target = self.audio_dir / name
        if not target.is_file():
            bank = self._omni().bank_for(corpus)
            self._load_library(corpus, bank)
            self.audio_dir.mkdir(parents=True, exist_ok=True)
            try:
                target.write_bytes(self._level_matched(bank._clip(start, end)))
            except LookupError:
                raise ConsoleError(400, "no such clip")
        return {"url": f"/audio/{name}"}

    def _candidate_start(self, job: str, run: str, speaker: str, start: Any) -> tuple[Path, float]:
        _, items = self._items(job, run)
        if speaker not in {str(i.get("speaker_id") or "SPEAKER_00") for i in items}:
            raise ConsoleError(400, "no such speaker in this run")
        corpus, _group, _spans, _gaps, _ref = self._draw_unit(job, run, 0)
        bank = self._omni_with(self._run_voice(job, run)).bank_for(corpus)
        try:
            wanted = float(start)
        except (TypeError, ValueError):
            raise ConsoleError(400, "a clip is named by its start second")
        self._load_library(corpus, bank)
        clip = next((c for c in [*bank._candidates, *bank.external] if c["speaker"] == speaker and abs(float(c["start"]) - wanted) < 0.06), None)
        if clip is None:
            raise ConsoleError(400, "that is not one of this speaker's clips")
        return corpus, round(float(clip["start"]), 2)

    def reference_pin(self, job: str, run: str, speaker: Any, start: Any) -> dict[str, Any]:
        """Pin this clip as the one the speaker's voice is cloned from: for this job, every run, finish and re-speak, until it is unpinned.  Units of that speaker are spoken again the next time they are made (the clip is part of their key)."""
        corpus, at = self._candidate_start(job, run, str(speaker), start)
        pins_path, _ = self._reference_files(corpus)
        with self._lock:
            data = self._read_json(pins_path)
            data.setdefault(corpus.name, {})[str(speaker)] = at
            self._write_json(pins_path, data)
        for bank in self._speaker_banks(corpus):
            bank.reference_overrides = {str(k): float(v) for k, v in data[corpus.name].items()}
            self._load_library(corpus, bank)
        promoted = None
        try:                                          # a pin is the listener's ear: when the speaker is a saved person, this clip becomes the one every later job of theirs is pinned to
            from . import reference_library

            promoted = reference_library.promote(corpus, str(speaker), at, self._omni_with(self._run_voice(job, run)).bank_for(corpus))
        except Exception:                             # noqa: BLE001 - the pin itself is done; keeping it for the person is an improvement
            promoted = None
        view = self.references_view(job, run)
        if promoted:
            view["promoted"] = promoted
        return view

    def reference_unpin(self, job: str, run: str, speaker: Any) -> dict[str, Any]:
        corpus, _group, _spans, _gaps, _ref = self._draw_unit(job, run, 0)
        pins_path, _ = self._reference_files(corpus)
        with self._lock:
            data = self._read_json(pins_path)
            (data.get(corpus.name) or {}).pop(str(speaker), None)
            if not data.get(corpus.name):
                data.pop(corpus.name, None)
            self._write_json(pins_path, data)
        for bank in self._speaker_banks(corpus):
            bank.reference_overrides = {str(k): float(v) for k, v in (data.get(corpus.name) or {}).items()}
            self._load_library(corpus, bank)
        return self.references_view(job, run)

    def _set_bookmark(self, corpus: Path, speaker: str, at: float, on: bool, note: str = "") -> None:
        _, marks_path = self._reference_files(corpus)
        with self._lock:
            data = self._read_json(marks_path)
            mine = [m for m in (data.setdefault(corpus.name, {}).get(speaker) or []) if isinstance(m, dict) and abs(float(m.get("start", -1)) - at) >= 0.06]
            if on:
                mine.append({"start": at, "note": note[:300], "at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
            if mine:
                data[corpus.name][speaker] = sorted(mine, key=lambda m: float(m["start"]))
            else:
                data[corpus.name].pop(speaker, None)
            if not data[corpus.name]:
                data.pop(corpus.name, None)
            self._write_json(marks_path, data)

    def reference_bookmark(self, job: str, run: str, speaker: Any, start: Any, on: Any = True, note: str = "") -> dict[str, Any]:
        """Keep a clip on the speaker's shortlist (or take it off): a place to collect the clips worth comparing, pinned or not."""
        corpus, at = self._candidate_start(job, run, str(speaker), start)
        self._set_bookmark(corpus, str(speaker), at, on is not False, note)
        return self.references_view(job, run)

    # -- finding a speaker's voice in a YouTube video: the audio is downloaded, listened to, and the best clips of the speaker's voice are bookmarked ----------------------------------
    FIND_CLIPS = 3

    def _find_state(self, job: str) -> dict[str, Any] | None:
        return dict(self.__dict__.get("_finds", {}).get(job[:8]) or {}) or None

    def reference_find(self, job: str, run: str, speaker: Any, url: Any) -> dict[str, Any]:
        """Start the search (it takes minutes: the video's audio is downloaded, then recognised): one at a time, its progress is in the view's ``finding``."""
        speaker, link = str(speaker), str(url or "").strip()
        corpus, _at = self._candidate_start(job, run, speaker, self._first_clip_start(job, run, speaker))
        from .x_ingestion import is_x_url
        from .youtube_ingestion import is_youtube_url

        if not link or not (is_youtube_url(link) or is_x_url(link)):
            raise ConsoleError(400, "paste the link of a YouTube video or of an X post with a video")
        with self._lock:
            finds = self.__dict__.setdefault("_finds", {})
            if any(f.get("state") == "running" for f in finds.values()):
                raise ConsoleError(409, "a search is already running")
            finds[job[:8]] = {"state": "running", "stage": "starting", "speaker": speaker, "url": link, "clips": [], "started": time.time(), "cancel": False}
        voice = self._run_voice(job, run)
        threading.Thread(target=self._find_make, args=(job, voice, corpus, speaker, link), daemon=True).start()
        return {"finding": self._find_state(job)}

    def reference_find_stop(self, job: str, run: str) -> dict[str, Any]:
        """Stop the search of this job: it is let go at once (a new one may start) and its thread ends at its next step, keeping nothing.  A recognition already sent to the service is let finish and thrown away."""
        with self._lock:
            state = self.__dict__.get("_finds", {}).get(job[:8])
            if state is not None and state.get("state") == "running":
                state.update({"cancel": True, "state": "error", "stage": "stopped"})
        return self.references_view(job, run)

    def _first_clip_start(self, job: str, run: str, speaker: str) -> float:
        corpus, _g, _s, _gaps, _r = self._draw_unit(job, run, 0)
        bank = self._omni_with(self._run_voice(job, run)).bank_for(corpus)
        mine = [c for c in bank._candidates if c["speaker"] == speaker]
        if not mine:
            raise ConsoleError(400, "this speaker has no clean clip in the job to know their voice by")
        return float(mine[0]["start"])

    def _find_make(self, job: str, voice: Any, corpus: Path, speaker: str, link: str) -> None:
        state = self._finds[job[:8]]

        def say(text: str) -> None:
            if not state["cancel"]:
                state["stage"] = text
                print(f"[reference search {job[:8]} {speaker} +{time.time() - state['started']:.0f}s] {text}", file=sys.stderr, flush=True)          # the journal says where a long search is

        try:
            bank = self._omni_with(voice).bank_for(corpus)
            cookies = ""
            try:
                from .config import load_settings

                cookies = load_settings().youtube_cookies_file
            except Exception:                                                                                           # noqa: BLE001 - no cookies is a valid setting
                pass
            found = reference_library.find_references(link, corpus, speaker, bank, count=self.FIND_CLIPS, work_dir=self.work_dir, progress=say, cookies_file=cookies or None,
                                                      aligner=getattr(bank, "aligner", None), stop=lambda: bool(state["cancel"]))
            if state["cancel"]:
                return
            for clip in found:
                self._set_bookmark(corpus, speaker, round(float(clip["start"]), 2), True, f"{clip.get('title') or 'YouTube'} - voice match {float(clip.get('match') or 0):.2f}")
            state.update({"state": "done", "stage": f"kept {len(found)} clip(s) and bookmarked them", "clips": [round(float(c["start"]), 2) for c in found]})
        except reference_library.LibraryError as exc:
            if not state["cancel"]:
                state.update({"state": "error", "stage": str(exc)})
        except Exception as exc:                                                                                        # noqa: BLE001 - shown to the listener, logged for us
            print(f"reference search failed: {exc!r}", file=sys.stderr, flush=True)
            if not state["cancel"]:
                state.update({"state": "error", "stage": f"the search failed: {str(exc)[:200]}"})

    def draw_revoke(self, job: str, run: str, unit: Any, span: Any) -> dict[str, Any]:
        corpus, _group, spans, _gaps, _ref = self._draw_unit(job, run, unit)
        if not isinstance(span, int) or isinstance(span, bool) or not 0 <= span < len(spans):
            raise ConsoleError(400, "no such sentence")
        return {"revoked": draws.revoke(corpus, spans[span])}

    def _refresh_lessons(self) -> None:
        for prepared in self._prepared.values():
            prepared.refresh_lessons()

    def answer(self, job: str, run: str, data: Mapping[str, Any]) -> dict[str, Any]:
        """Keep the listener's answer: a word's language (``kind`` "word", ``word``, ``language``) or which reading of a stretch was right (``kind`` "stretch", ``id``,
        ``choice`` model / transcript / typed, ``text``).  Both are lessons for every later job."""
        job_root, items = self._items(job, run)
        kind = str(data.get("kind") or "")
        try:
            if kind == "word":
                word = _clean_word(data.get("word"))
                prepared = self._prepared_for(job_root)
                known = next((u for u in [*prepared.unsure, *prepared.resolved] if language.key_of(u["word"]) == language.key_of(word)), None)
                sig = (known or {}).get("signature") or (prepared.lessons["words"].get(language.key_of(word)) or {}).get("signature") or ""          # a word clicked anywhere else is answered but teaches no pattern
                stored = language.answer_word(self.work_dir, word, str(data.get("language") or ""), sig, str(data["comment"]) if "comment" in data else None)
            elif kind == "evidence":
                key = str(data.get("id") or "")
                row = next((e for e in self._evidence(job_root, run, items, None, "", {}) if e["id"] == key), None)
                if row is None:
                    raise ConsoleError(400, "no such question")
                stored = language.answer_evidence(job_root, self.work_dir, key, wanted=row["wanted"], unit=row["unit"], text=str(data.get("text") or ""),
                                                  comment=str(data["comment"]) if "comment" in data else None)
            elif kind == "stretch":
                segment_id = str(data.get("id") or "")
                if not SEGMENT_ID.match(segment_id):
                    raise ConsoleError(400, "no such stretch")
                stored = language.answer_stretch(job_root, self.work_dir, segment_id, str(data.get("choice") or ""), str(data.get("text") or ""), str(data["comment"]) if "comment" in data else None)
            else:
                raise ConsoleError(400, "kind is word, stretch or evidence")
        except ValueError as exc:
            raise ConsoleError(400, str(exc))
        self._refresh_lessons()
        return {"stored": stored, **self.questions(job, run)}

    def answer_revoke(self, job: str, run: str, word: str) -> dict[str, Any]:
        self._items(job, run)
        language.forget_word(self.work_dir, _clean_word(word))
        self._refresh_lessons()
        return self.questions(job, run)

    def _audio_of(self, job: str) -> Path | None:
        """A job's own source audio (a stretch needs nothing else: not the word timings the word lookup also wants)."""
        if not JOB_ID.match(job):
            raise ConsoleError(400, "unknown job")
        root = self.work_dir / "jobs" / job / "audio"
        return next((root / n for n in ("analysis_mono.wav", "mix_source_stereo.wav") if (root / n).is_file()), None)

    def segment_audio(self, job: str, segment_id: str | None = None, start_ms: Any = None, end_ms: Any = None) -> dict[str, Any]:
        """The source audio of one stretch of the video (the first ``SEGMENT_AUDIO_MAX`` seconds of it), cut from the job's own audio: a restored segment by its id, or a window
        of the video by its times (the stretch a dub item was made from)."""
        audio = self._audio_of(job)
        if audio is None:
            raise ConsoleError(404, "this job has no source audio here")
        if segment_id is not None:
            if not SEGMENT_ID.match(str(segment_id)):
                raise ConsoleError(400, "no such stretch")
            segments = json.loads((self.work_dir / "jobs" / job / "native_dub" / "pass1_restored_transcript.json").read_text(encoding="utf-8")).get("segments") or []
            segment = next((s for s in segments if str(s.get("segment_id")) == segment_id), None)
            if segment is None:
                raise ConsoleError(404, "no such stretch")
            start_ms, end_ms = segment["start_ms"], segment["end_ms"]
        if not isinstance(start_ms, (int, float)) or not isinstance(end_ms, (int, float)) or end_ms <= start_ms or start_ms < 0:
            raise ConsoleError(400, "no such stretch")
        start = max(0.0, float(start_ms) / 1000 - 0.15)
        end = min(float(end_ms) / 1000 + 0.15, start + self.SEGMENT_AUDIO_MAX)
        name = hashlib.sha256(f"segment|{job}|{start:.3f}|{end:.3f}".encode("utf-8")).hexdigest()[:32] + ".wav"
        if not (self.audio_dir / name).is_file():
            self._cut(audio, start, max(0.2, end - start), self.audio_dir / name)
        return {"url": f"/audio/{name}", "start": round(start, 2), "end": round(end, 2)}

    # -- wordsmith: any word typed in, heard in both voices -----------------------------------------------------------------------------------
    SMITH_JOB = "_wordsmith"                  # a job root with nothing in it: the rules and the book decide the spelling, no job's research or lexicon

    def smith(self, text: str, as_typed: bool = False) -> dict[str, Any]:
        """The spelling each voice would say for a typed word or short phrase: a word in the pronunciation book as committed, else the rules' spelling from the
        dictionary's sounds, else the word as typed (a Zulu word, or ``as_typed``).  Alternatives from the rules are listed when the text is one word."""
        from .job_pronunciations import core

        text = _clean_word(text)
        prepared = self._prepared_for(self.work_dir / "jobs" / self.SMITH_JOB)
        entries = book.load(self.book_path)["entries"]
        pieces: list[dict[str, Any]] = []
        for token in text.split():
            match = re.fullmatch(r"[^A-Za-z0-9]*(.*?)([.,]*)[^A-Za-z0-9.,]*", token)
            body, tail = (match.group(1), match.group(2)) if match else (token, "")
            english = core(body) if body else body
            prefix = body[:len(body) - len(english)]
            word = english.strip("-")
            piece: dict[str, Any] = {"token": token, "word": word, "source": "as typed", "reading": "", "derivation": [], "english": ""}
            said = {voice: word for voice in VOICES}
            if word and not as_typed and re.fullmatch(r"[A-Za-z][A-Za-z'’]*", word):
                key = book.key_of(word)
                if key in entries:
                    said = {voice: book.spelling_for(entries, word, voice) or word for voice in VOICES}
                    piece.update(source="book", reading="committed", derivation=["committed by the listener; no rule applies"])
                else:
                    found = prepared.interpreter.rules_spelling(word)
                    if found:
                        said = {voice: found["spelling"] for voice in VOICES}
                        piece.update(source="rules", reading=found["reading"], derivation=found["derivation"], english=" ".join(found["english"]))
            piece["by_voice"] = {voice: f"{prefix}{said[voice]}{tail}" if word else token for voice in VOICES}
            piece["bare"] = bool(word) and not prefix and not tail and token == word
            pieces.append(piece)
        if not pieces:
            raise ConsoleError(400, "a word is required")
        alternatives = self._listed(prepared, pieces[0]["word"]) if len(pieces) == 1 and pieces[0]["word"] and not as_typed else []
        sources = {p["source"] for p in pieces}
        committable = len(pieces) == 1 and pieces[0]["bare"] and bool(re.fullmatch(r"[A-Za-z][A-Za-z'’]*", pieces[0]["word"]))          # a single bare word: no Zulu prefix or punctuation to leave out
        return {"text": text, "committable": committable, "source": sources.pop() if len(sources) == 1 else "mixed", "spelling": {voice: " ".join(p["by_voice"][voice] for p in pieces) for voice in VOICES},
                "pieces": pieces, "alternatives": alternatives, "voices": list(VOICES)}

    def smith_commit(self, word: str, spellings: Mapping[str, Any], note: str = "") -> dict[str, Any]:
        """The listener heard these spellings (one per voice) in the Wordsmith and they are right: commit them (see ``_commit``)."""
        word = _clean_word(word)
        if not re.fullmatch(r"[A-Za-z][A-Za-z\'’]*", word):
            raise ConsoleError(400, "only a single word can be committed")
        said = {voice: book._valid_spelling(str(spellings.get(voice) or "")) for voice in VOICES}
        prepared = self._prepared_for(self.work_dir / "jobs" / self.SMITH_JOB)
        found = prepared.interpreter.rules_spelling(word)
        return self._commit(word, said, ruled=found["spelling"] if found else "", alternatives=self._listed(prepared, word), english=" ".join(found["english"]) if found else "",
                            reading=found["reading"] if found else "", derivation=found["derivation"] if found else [], note=note or "committed in the Wordsmith")

    def smith_audio(self, spelling: str, voice: str) -> dict[str, Any]:
        """The spelling spoken alone by one voice."""
        if voice not in VOICES:
            raise ConsoleError(400, "unknown voice")
        try:
            spelling = book._valid_spelling(spelling)
        except ValueError as exc:
            raise ConsoleError(400, str(exc))
        name = hashlib.sha256(f"wordsmith|{voice}|{spelling}".encode("utf-8")).hexdigest()[:32] + ".wav"
        self._ensure(name, self.work_dir / "jobs" / self.SMITH_JOB, "SPEAKER_00", voice, spelling)
        return {"url": f"/audio/{name}", "text": spelling, "voice": voice}

    def ready(self, job: str, run: str, word: str, items: list[Mapping[str, Any]]) -> list[bool]:
        """Which of these clips (each ``{spelling, voice}``) are already made."""
        return [(self.audio_dir / self._clip(job, run, word, str(i.get("spelling") or ""), str(i.get("voice")))[3]).is_file() for i in items[:40]]

    def prefetch(self, job: str, run: str, words: list[str], *, alternatives: bool = False) -> int:
        """Make the clips of these words ahead of the listener (the spelling that is current for each voice, and with ``alternatives`` every alternative of the rules too),
        one at a time in the background.  Returns how many were queued."""
        _, _, spelled, prepared = self._spelled(job, run)
        by_word = {s["word"].casefold(): s for s in spelled}
        wanted: list[tuple[str, str, str]] = []
        for word in words[:8]:
            found = by_word.get(str(word).casefold())
            if not found:
                continue
            for voice in VOICES:
                wanted.append((found["word"], (found.get("by_voice") or {}).get(voice) or found["spelling"], voice))
            if alternatives and found["reading"] not in ("number", "committed"):
                for alt in prepared.interpreter.alternatives(found["word"], limit=8)[1:]:
                    wanted.extend((found["word"], alt["spelling"], voice) for voice in VOICES)
        queued = 0
        for word, spelling, voice in wanted:
            name = self._clip(job, run, word, spelling, voice)[3]
            if name in self._queued or (self.audio_dir / name).is_file():
                continue
            self._queued.add(name)
            self._ahead.put((job, run, word, spelling, voice))
            queued += 1
        if queued and (self._worker is None or not self._worker.is_alive()):
            self._worker = threading.Thread(target=self._make_ahead, name="clips-ahead", daemon=True)
            self._worker.start()
        return queued

    def _make_ahead(self) -> None:
        while True:
            try:
                job, run, word, spelling, voice = self._ahead.get(timeout=30)
            except queue.Empty:
                return
            try:
                self.audio(job, run, word, spelling, voice)
            except ConsoleError as exc:
                if exc.status == 429:                                      # today's ceiling: stop making clips ahead
                    while not self._ahead.empty():
                        self._ahead.get_nowait()
                        self._ahead.task_done()
            except Exception as exc:                                       # one clip that cannot be made must not stop the others
                sys.stderr.write(f"clip ahead failed: {type(exc).__name__}: {str(exc)[:160]}\n")
            finally:
                self._queued.discard(self._clip_name_or_none(job, run, word, spelling, voice))
                self._ahead.task_done()

    def _clip_name_or_none(self, job: str, run: str, word: str, spelling: str, voice: str) -> str | None:
        try:
            return self._clip(job, run, word, spelling, voice)[3]
        except ConsoleError:
            return None

    def wait_idle(self, timeout: float = 5.0) -> bool:
        """For tests: wait until the clips queued ahead are made."""
        end = time.time() + timeout
        while time.time() < end:
            if self._ahead.unfinished_tasks == 0:
                return True
            time.sleep(0.01)
        return False

    def _speak(self, job_root: Path, speaker: str, voice: str, text: str, target: Path) -> None:
        if self._synthesize is not None:
            self._synthesize(job_root=job_root, speaker=speaker, voice=voice, text=text, target=target)
            return
        from .cli import create_tts_backend
        from .config import load_settings
        from .native_dub import _apply_native_pronunciation_research_to_job_cache, _synthesize_group

        if self._tts is None:
            self._tts = create_tts_backend(load_settings())
        _apply_native_pronunciation_research_to_job_cache(job_root, {"accepted_corrections": []})          # the dictionary the renderer reads: this job's lexicon
        voices = self._voices(job_root)
        info = {}
        try:
            info = json.loads((job_root / "direct_dub" / "voice_resolution.json").read_text(encoding="utf-8")).get("assignments", {}).get(speaker, {})
        except (OSError, ValueError):
            pass
        info = {**info, "selected_voice": voice, "base_prosody": info.get("base_prosody") or {}}
        group = {"group_id": "console", "speaker_id": speaker, "parts": [{"type": "text", "text": text}]}
        _synthesize_group(tts=self._tts, group=group, voice_info=info, output_path=target, preferred_ms=max(2000, 120 * len(text)), maximum_ms=max(4000, 240 * len(text)),
                          force=False, job_root=job_root)

    # -- deciding ---------------------------------------------------------------------------------------------------------------------------
    def correct(self, job: str, run: str, word: str, spelling: str, voice: str | None = None, note: str = "") -> dict[str, Any]:
        """The listener heard this spelling and it is right: commit it, for both voices or for ``voice`` only."""
        detail = self.word(job, run, word)
        said = {v: spelling for v in ([voice] if voice else VOICES)}
        if any(v not in VOICES for v in said):
            raise ConsoleError(400, "unknown voice")
        return self._commit(word, said, ruled=detail["rules"], alternatives=detail["alternatives"], english=detail["english"], reading=detail["reading"], derivation=detail["derivation"],
                            job=job, note=note)

    def _commit(self, word: str, spellings: Mapping[str, str], *, ruled: str, alternatives: list[dict[str, Any]], english: str = "", reading: str = "", derivation: Any = (),
                job: str = "", note: str = "") -> dict[str, Any]:
        """Commit a spelling for each voice given.  What the rules wrote is "approved"; anything else is "custom", and is also kept as feedback for the rules (the
        sounds the dictionary heard, how the rules built their spelling, what was chosen, how they differ), for every custom spelling, so that patterns can show."""
        said = {voice: book._valid_spelling(spelling) for voice, spelling in spellings.items()}
        whole = set(said) == set(VOICES)
        if whole and len(set(said.values())) == 1:
            groups = [(book.ALL_VOICES, next(iter(said.values())))]
        else:
            groups = list(said.items())
        entry: dict[str, Any] = {}
        for i, (voice, spelling) in enumerate(groups):
            entry = book.decide(self.book_path, word, spelling, kind="approved" if spelling == ruled else "custom", voice=voice, rule_spelling=ruled, job=job, note=note,
                                replace=whole and i == 0)
        for spelling in dict.fromkeys(said.values()):
            if ruled and spelling != ruled:
                differences = next((a["differences"] for a in alternatives if a["spelling"] == spelling), [])
                book.record_feedback(self.book_path, word=word, rule_spelling=ruled, chosen=spelling, differences=differences, job=job, note=note, english=english, reading=reading,
                                     derivation=derivation)
        self.refresh_lexicons()
        return entry

    def refresh_lexicons(self) -> dict[str, list[str]]:
        """The book changed: every job's lexicon takes it now, so the next render of any video that has the word says it as decided (no speech is made here).  A failure here must not
        undo the commit: the next production run builds the lexicon from the book anyway."""
        try:
            return refresh_lexicons(self.work_dir, self.book_path)
        except Exception as exc:          # noqa: BLE001
            print(f"[console] the lexicons were not refreshed: {type(exc).__name__}: {exc}", flush=True)
            return {}

    def book_view(self) -> dict[str, Any]:
        data = book.load(self.book_path)
        entries = sorted(data["entries"].values(), key=lambda e: str(e.get("decided_at")), reverse=True)
        return {"entries": entries, "feedback": data["feedback"][-100:][::-1], "log": data["log"][-100:][::-1], "tally": book.rule_tally(data)}

    def rules_view(self) -> dict[str, Any]:
        tally = book.rule_tally(book.load(self.book_path))["rules"]
        defaults = rules.rule_defaults()
        try:
            history = json.loads(rules.rules_config_path().read_text(encoding="utf-8")).get("history", [])
        except (OSError, ValueError):
            history = []
        listed = []
        for name, (label, options) in rules.RULE_LABELS.items():
            asked = tally.get(name, {})
            listed.append({"rule": name, "label": label, "options": [{"value": v, "means": m} for v, m in options.items()], "as_written": next(iter(options)),
                           "default": defaults.get(name), "wanted": asked.get("wanted", {}), "words": asked.get("words", {})})
        data = book.load(self.book_path)
        try:
            analysis = json.loads((self.dir / "analysis.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            analysis = None
        return {"rules": listed, "history": history[-30:][::-1], "patterns": book.patterns(data), "lessons": len(data["feedback"]), "analysis": analysis}

    # -- learning: ask the model why the listener's spellings differ from the rules' ---------------------------------------------------------------
    MAX_LESSONS = 80
    MAX_ANALYSES_PER_DAY = 10

    def learn(self) -> dict[str, Any]:
        """One call to the model with the listener's custom spellings (each with the sounds the dictionary heard and how the rules built theirs), the rules and their open
        choices: it says what the spellings have in common, why the rules were wrong and what each change to a rule would be.  It changes nothing; the answer is shown
        on the Rules page.  One call, no retries, ten a day."""
        data = book.load(self.book_path)
        lessons = data["feedback"][-self.MAX_LESSONS:]
        if not lessons:
            raise ConsoleError(400, "no custom spellings yet: commit a spelling of your own first, and the rules have something to learn from")
        with self._lock:
            path, state = self._budget()
            if state.get("analyses", 0) >= self.MAX_ANALYSES_PER_DAY:
                raise ConsoleError(429, f"today's {self.MAX_ANALYSES_PER_DAY} analyses are used")
            state["analyses"] = state.get("analyses", 0) + 1
            path.write_text(json.dumps(state), encoding="utf-8")
        payload = {"the_rules": (rules.__doc__ or "").strip(), "open_choices": {name: {"label": label, "options": {str(k): v for k, v in options.items()}}
                                                                                    for name, (label, options) in rules.RULE_LABELS.items()},
                   "defaults_now": {k: v for k, v in rules.rule_defaults().items()},
                   "lessons": [{"word": r["word"], "english_sounds": r.get("english"), "reading": r.get("reading"), "how_the_rules_built_it": r.get("derivation"),
                                "rules_spelling": r["rule_spelling"], "listener_wrote": r["chosen"], "syllable_changes": r.get("diff"), "listener_note": r.get("note"),
                                "open_choices_that_differ": [d.get("label") for d in r.get("differences") or []]} for r in lessons],
                   "patterns_seen": book.patterns(data)}
        result = (self._analyse or self._ask_model)(payload)
        record = {"at": datetime.fromtimestamp(self.clock(), timezone.utc).isoformat(timespec="seconds"), "lessons": len(lessons), "result": result}
        (self.dir / "analysis.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        return record

    ANALYSIS_SYSTEM = (
        "You help improve a set of rules that spell English words, names and initialisms the way South African isiZulu speakers say them, so that an Azure isiZulu "
        "text-to-speech voice (Thando, Themba) pronounces them right.  A listener hears the rules' spelling and, when it is not right, writes their own.  Every such "
        "spelling is a lesson.  For each lesson you are given the English sounds, how the rules built their spelling, what the listener wrote, and how the syllables "
        "differ.  Find what the lessons have in common, say WHY the rules' spelling was wrong in terms of the sounds and of how the voice reads Zulu spelling (the "
        "listener usually does not know why; the voice reads some letters and doubled letters differently from what a person expects), and say what change to the rules "
        "would make them write the listener's spelling for this kind of word, without breaking words that were right.  Be concrete: name the English sound or "
        "letter, the position in the word, the old and the new spelling.  When a change is one of the rules' open choices, name it and the option.  When the evidence is "
        "one word, say so and say what a second example would settle; never invent a rule from a single example without saying it is a guess.  ``confidence`` is exactly one of "
        "the strings high, medium or low; ``open_choice`` is the name of one of the open choices, or an empty string when the change is not one of them.")
    ANALYSIS_SCHEMA = {
        "type": "object", "additionalProperties": False, "required": ["summary", "findings"],
        "properties": {
            "summary": {"type": "string"},
            "findings": {"type": "array", "maxItems": 12, "items": {
                "type": "object", "additionalProperties": False,
                "required": ["pattern", "why", "words", "proposed_change", "open_choice", "confidence"],
                "properties": {"pattern": {"type": "string"}, "why": {"type": "string"}, "words": {"type": "array", "items": {"type": "string"}, "maxItems": 20},
                               "proposed_change": {"type": "string"}, "open_choice": {"type": "string"},          # the name of one of the rules' open choices, or an empty string
                               "confidence": {"type": "string"}}}}}}          # "high", "medium" or "low" (said in the prompt: the shared client's compact contract shows an enum badly)

    def _ask_model(self, payload: dict[str, Any]) -> dict[str, Any]:
        import dataclasses

        from .foundry_grok import FoundryGrokProvider, native_gpt_config_from_environment

        config = dataclasses.replace(native_gpt_config_from_environment(dict(os.environ)), max_schema_repairs=0, max_retries=2, reasoning_effort="medium", max_output_tokens=6000)
        return dict(FoundryGrokProvider(config).complete_json(operation="pronunciation_rule_lessons", system_prompt=self.ANALYSIS_SYSTEM, payload=payload,
                                                              schema=self.ANALYSIS_SCHEMA).data)

    # -- http --------------------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _audio_reply(base: Mapping[str, str], data: bytes, range_header: str | None) -> tuple[int, dict[str, str], bytes]:
        """A clip, with byte ranges: iPhone Safari will not play an audio element whose server cannot answer a Range request (it asks for bytes 0-1 first)."""
        head = {**base, "Content-Type": "audio/wav", "Cache-Control": "private, max-age=3600", "Accept-Ranges": "bytes"}
        match = re.fullmatch(r"\s*bytes=(\d*)-(\d*)\s*", range_header or "")
        size = len(data)
        if not match or not (match.group(1) or match.group(2)):
            return 200, head, data
        if match.group(1):
            first = int(match.group(1))
            last = min(int(match.group(2)), size - 1) if match.group(2) else size - 1
        else:                                                            # "bytes=-N": the last N bytes
            first, last = max(size - int(match.group(2)), 0), size - 1
        if first >= size or first > last:
            return 416, {**head, "Content-Range": f"bytes */{size}"}, b""
        return 206, {**head, "Content-Range": f"bytes {first}-{last}/{size}"}, data[first:last + 1]

    def handle(self, method: str, target: str, headers: Mapping[str, str], body: bytes = b"") -> tuple[int, dict[str, str], bytes]:
        from .console_ui import PAGE

        parts = urlsplit(target)
        path, query = parts.path, {k: v[0] for k, v in parse_qs(parts.query).items()}
        base = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer"}

        def reply(status: int, payload: Any = None, extra: Mapping[str, str] | None = None) -> tuple[int, dict[str, str], bytes]:
            return status, {**base, "Content-Type": "application/json", **(extra or {})}, json.dumps(payload if payload is not None else {}, ensure_ascii=False).encode("utf-8")

        try:
            if method == "GET" and path == "/":
                nonce = secrets.token_urlsafe(12)
                csp = (f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'; connect-src 'self'; media-src 'self' data:; img-src 'self' data:; "
                       "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
                return 200, {**base, "Content-Type": "text/html; charset=utf-8", "Content-Security-Policy": csp}, PAGE.replace("__NONCE__", nonce).encode("utf-8")
            cookies = dict(c.strip().split("=", 1) for c in (headers.get("Cookie") or headers.get("cookie") or "").split(";") if "=" in c)
            if method in ("POST", "DELETE") and (headers.get("X-Requested-With") or headers.get("x-requested-with")) != "console":
                raise ConsoleError(403, "not from the console page")
            if len(body) > MAX_BODY:
                raise ConsoleError(413, "too large")
            data = json.loads(body.decode("utf-8")) if body else {}
            if method == "POST" and path == "/api/login":
                cookie = self.login(str(data.get("password") or ""))
                return reply(200, {"ok": True}, {"Set-Cookie": f"session={cookie}; Path=/; HttpOnly; Secure; SameSite=Strict; Max-Age={SESSION_SECONDS}"})
            if not self.session_ok(cookies.get("session")):
                raise ConsoleError(401, "sign in")
            if method == "GET" and path == "/api/session":
                return reply(200, {"ok": True, "voices": list(VOICES)})
            if method == "POST" and path == "/api/logout":
                return reply(200, {"ok": True}, {"Set-Cookie": "session=; Path=/; HttpOnly; Secure; SameSite=Strict; Max-Age=0"})
            if method == "GET" and path == "/api/jobs":
                return reply(200, self.jobs())
            if method == "GET" and path == "/api/words":
                return reply(200, self.words(query.get("job", ""), query.get("run", "")))
            if method == "GET" and path == "/api/word":
                return reply(200, self.word(query.get("job", ""), query.get("run", ""), _clean_word(query.get("word"))))
            if method == "POST" and path == "/api/audio":
                sample = data.get("sample")
                return reply(200, self.audio(str(data.get("job")), str(data.get("run")), _clean_word(data.get("word")), str(data.get("spelling") or ""), str(data.get("voice")), None if sample is None else int(sample)))
            if method == "GET" and path == "/api/source":
                return reply(200, {"occurrences": self.source_words(query.get("word", ""), query.get("job") or None)})
            if method == "POST" and path == "/api/source-hear":
                return reply(200, self.source_hear(str(data.get("job")), data.get("index"), str(data.get("mode"))))
            if method == "POST" and path == "/api/source-audio":
                return reply(200, self.source_audio(str(data.get("job")), data.get("index"), str(data.get("mode"))))
            if method == "POST" and path == "/api/smith":
                return reply(200, self.smith(data.get("text"), bool(data.get("as_typed"))))
            if method == "POST" and path == "/api/smith-commit":
                spellings = data.get("spelling") if isinstance(data.get("spelling"), Mapping) else {}
                return reply(200, self.smith_commit(str(data.get("word") or ""), spellings, str(data.get("note") or "")[:400]))
            if method == "POST" and path == "/api/smith-audio":
                return reply(200, self.smith_audio(str(data.get("spelling") or ""), str(data.get("voice"))))
            if method == "POST" and path == "/api/prefetch":
                words = [_clean_word(w) for w in list(data.get("words") or [])[:8]]
                return reply(200, {"queued": self.prefetch(str(data.get("job")), str(data.get("run")), words, alternatives=bool(data.get("alternatives")))})
            if method == "POST" and path == "/api/ready":
                items = [i for i in list(data.get("items") or [])[:40] if isinstance(i, Mapping)]
                return reply(200, {"ready": self.ready(str(data.get("job")), str(data.get("run")), _clean_word(data.get("word")), items)})
            if method == "POST" and path == "/api/correct":
                return reply(200, self.correct(str(data.get("job")), str(data.get("run")), _clean_word(data.get("word")), str(data.get("spelling") or ""), data.get("voice") or None,
                                               str(data.get("note") or "")[:400]))
            if method == "GET" and path == "/api/questions":
                return reply(200, self.questions(query.get("job", ""), query.get("run", "")))
            if method == "POST" and path == "/api/answer":
                return reply(200, self.answer(str(data.get("job")), str(data.get("run")), data))
            if method == "POST" and path == "/api/answer-revoke":
                return reply(200, self.answer_revoke(str(data.get("job")), str(data.get("run")), data.get("word")))
            if method == "POST" and path == "/api/segment-audio":
                return reply(200, self.segment_audio(str(data.get("job")), str(data["id"]) if data.get("id") else None, data.get("start_ms"), data.get("end_ms")))
            if method == "POST" and path == "/api/raw-audio":
                return reply(200, self.raw_audio(str(data.get("job")), str(data.get("run")), data.get("item")))
            if method == "POST" and path == "/api/learn":
                return reply(200, self.learn())
            if method == "GET" and path == "/api/draws":
                return reply(200, self.draws_view(query.get("job", ""), query.get("run", "")))
            if method == "POST" and path == "/api/studio-flag":
                return reply(200, self.studio_flag(str(data.get("job")), str(data.get("run")), data.get("unit"), data.get("span"), data.get("word"), data.get("flagged"), str(data.get("note") or "")))
            if method == "POST" and path == "/api/studio-investigate":
                return reply(200, self.studio_investigate(str(data.get("job")), str(data.get("run")), data.get("unit"), data.get("span"), data.get("word")))
            if method == "POST" and path == "/api/studio-commit":
                return reply(200, self.studio_commit(str(data.get("job")), str(data.get("run")), data.get("unit"), data.get("span"), data.get("take"), str(data.get("note") or "")[:300]))
            if method == "POST" and path == "/api/studio-run":
                return reply(200, self.studio_run(str(data.get("job")), str(data.get("run"))))
            if method == "POST" and path == "/api/draw-hear":
                return reply(200, self.draw_hear(str(data.get("job")), str(data.get("run")), data.get("unit"), data.get("span"), data.get("retake")))
            if method == "POST" and path == "/api/draw-commit":
                return reply(200, self.draw_commit(str(data.get("job")), str(data.get("run")), data.get("unit"), data.get("span"), data.get("retake"), str(data.get("note") or "")[:300]))
            if method == "POST" and path == "/api/draw-revoke":
                return reply(200, self.draw_revoke(str(data.get("job")), str(data.get("run")), data.get("unit"), data.get("span")))
            if method == "GET" and path == "/api/references":
                return reply(200, self.references_view(query.get("job", ""), query.get("run", "")))
            if method == "POST" and path == "/api/reference-hear":
                return reply(200, self.reference_hear(str(data.get("job")), data.get("start"), data.get("end")))
            if method == "POST" and path == "/api/reference-pin":
                return reply(200, self.reference_pin(str(data.get("job")), str(data.get("run")), data.get("speaker"), data.get("start")))
            if method == "POST" and path == "/api/reference-unpin":
                return reply(200, self.reference_unpin(str(data.get("job")), str(data.get("run")), data.get("speaker")))
            if method == "POST" and path == "/api/reference-find":
                return reply(200, self.reference_find(str(data.get("job")), str(data.get("run")), data.get("speaker"), data.get("url")))
            if method == "POST" and path == "/api/reference-find-stop":
                return reply(200, self.reference_find_stop(str(data.get("job")), str(data.get("run"))))
            if method == "POST" and path == "/api/reference-bookmark":
                return reply(200, self.reference_bookmark(str(data.get("job")), str(data.get("run")), data.get("speaker"), data.get("start"), data.get("on"), str(data.get("note") or "")))
            if method == "GET" and path == "/api/pace":
                return reply(200, self.pace_view(query.get("job", ""), query.get("run", "")))
            if method == "GET" and path == "/api/pace-words":
                return reply(200, self.pace_words(query.get("job", ""), query.get("run", ""), query.get("speaker", "")))
            if method == "POST" and path == "/api/pace-hear":
                return reply(200, self.pace_hear(str(data.get("job")), str(data.get("run")), data.get("speaker"), data.get("percent")))
            if method == "POST" and path == "/api/pace-commit":
                return reply(200, self.pace_commit(str(data.get("job")), str(data.get("run")), data.get("speaker"), data.get("person"), data.get("percent"), str(data.get("note") or "")[:300]))
            if method == "GET" and path == "/api/book":
                return reply(200, self.book_view())
            if method == "POST" and path == "/api/book/revoke":
                revoked = book.revoke(self.book_path, _clean_word(data.get("word")))
                self.refresh_lexicons()
                return reply(200, {"revoked": revoked})
            if method == "GET" and path == "/api/rules":
                return reply(200, self.rules_view())
            if method == "POST" and path == "/api/rules":
                rules.write_rule_default(str(data.get("rule")), data.get("pick"), note=str(data.get("note") or "")[:400])
                return reply(200, self.rules_view())
            if method == "GET" and path.startswith("/audio/"):
                name = path[len("/audio/"):]
                if not AUDIO_NAME.match(name) or not (self.audio_dir / name).is_file():
                    raise ConsoleError(404, "no such clip")
                return self._audio_reply(base, (self.audio_dir / name).read_bytes(), headers.get("Range") or headers.get("range"))
            raise ConsoleError(404, "not found")
        except ConsoleError as exc:
            return reply(exc.status, {"error": exc.message})
        except (ValueError, KeyError) as exc:
            return reply(400, {"error": str(exc)[:200]})
        except Exception as exc:                                         # never show a stack trace to the browser
            sys.stderr.write(f"console error: {type(exc).__name__}: {exc}\n")
            return reply(500, {"error": "something went wrong on the server"})


def serve(console: Console, host: str = "127.0.0.1", port: int = 8765) -> None:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _run(self, method: str) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(min(length, MAX_BODY + 1)) if length else b""
            status, headers, payload = console.handle(method, self.path, dict(self.headers), body)
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:
            self._run("GET")

        def do_POST(self) -> None:
            self._run("POST")

        def do_DELETE(self) -> None:
            self._run("DELETE")

        def log_message(self, format: str, *args: Any) -> None:          # no request lines: they would carry words and job ids into the journal for nothing
            pass

    ThreadingHTTPServer((host, port), Handler).serve_forever()


def main(argv: list[str] | None = None) -> int:
    import argparse
    import getpass

    from .config import load_settings

    parser = argparse.ArgumentParser(prog="mathula_tv.console")
    parser.add_argument("command", choices=["serve", "set-password", "studio"])
    parser.add_argument("--port", type=int, default=int(os.environ.get("MATHULA_TV_CONSOLE_PORT", "8765")))
    parser.add_argument("--job", help="studio: the job id")
    parser.add_argument("--run", help="studio: the run, for example prod-130")
    args = parser.parse_args(argv)
    console = Console(Path(load_settings().work_dir))
    if args.command == "studio":
        # The last step of a final run: the whole dub with the three draws of every sentence, made now so that the studio opens at once.
        if not args.job or not args.run:
            parser.error("studio needs --job and --run")
        started = time.time()
        while True:
            answer = console.studio_run(args.job, args.run)
            if answer.get("ready"):
                print(f"studio ready: {answer['seconds']} s, {len(answer['sentences'])} sentences, three draws each, in {time.time() - started:.0f} s")
                return 0
            print(f"{time.time() - started:5.0f} s: {answer.get('made')} of {answer.get('total')} units made", flush=True)
            time.sleep(10)
    if args.command == "set-password":
        first = getpass.getpass("New console password (at least 10 characters): ")
        if first != getpass.getpass("Again: "):
            print("The two did not match; nothing was changed.")
            return 1
        console.set_password(first)
        print("Password stored (only its hash).")
        return 0
    serve(console, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
