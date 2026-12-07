"""Reference clips of a speaker's voice found in a YouTube video, kept for the job they were fetched for.

A job's own audio holds only the clips of the speaker that the news clip happens to contain.  When the same person speaks in a longer video (an interview, a speech, a podcast), that video holds many more
3-9 s sentences of their voice, and the voice is cloned from one such clip, so a better clip is worth fetching.  ``find_references``:

1. downloads the AUDIO of the video (not the picture: the disk is small and a reference is audio) into a folder of its own, deleted when the search ends;
2. has the same recogniser the jobs use (Whisper + pyannote, ``cloud_stt``) write its timed words and speaker turns, and cuts it into sentence clips with ``ReferenceBank`` itself, so a clip here is
   exactly what a clip of a job is: 3-9 s, one speaker, one sentence, ranked by the same measures (``_rank_key``: the old score, fluency, the pace ceiling, trust);
3. keeps only the clips that are the SPEAKER'S voice: each is compared (SpeechBrain ECAPA, the encoder of ``known_speakers``) with the voice of the speaker's best clips in the job.  The comparison is a gate
   on identity and nothing else: among the clips that pass, the render's own order decides which are best;
4. saves the best few as clips of the job's library (``work/reference_library/<corpus id>/``): the clip's audio (already cut at the quietest points), its words and its measures.

A clip of the library has a time of its own that no clip of a job has (``EXTERNAL_BASE`` and up), so that the pin (``reference_overrides.json``), the draws and the render's keys, which name a reference by
its start second, never mistake it for a stretch of the job's audio.  ``ReferenceBank`` loads the library with the job and offers a pinned library clip first; nothing in the library is ever chosen on its own.
"""
from __future__ import annotations

import hashlib
import io
import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

EXTERNAL_BASE = 1_000_000.0           # seconds: a library clip's start, a clip of a job never starts so late (a job's audio is minutes long)
MATCH_MIN = 0.60                      # the least ECAPA cosine, between a clip and the speaker's voice in the job, at which a clip is taken to be the same person
PROFILE_CLIPS = 8                     # how many of the speaker's best clips in the job make their voice
SCAN_LIMIT = 160                      # the most clips of the video that are compared with the voice (the best ranked, the video may hold hundreds)
MAX_VIDEO_S = 2 * 3600.0              # a longer video is refused: the recogniser's upload and the wait grow with it


class LibraryError(RuntimeError):
    """The search could not be done, or found nothing: the message is for the listener."""


def library_dir(corpus: Path | str) -> Path:
    """``work/reference_library/<corpus id>`` for a corpus folder ``work/experience/corpus/<corpus id>``."""
    corpus = Path(corpus)
    return corpus.parents[2] / "reference_library" / corpus.name


def load(corpus: Path | str) -> list[dict[str, Any]]:
    """The library's clips, each marked ``external`` with its time of its own (EXTERNAL_BASE and up)."""
    path = library_dir(corpus) / "library.json"
    try:
        clips = json.loads(path.read_text(encoding="utf-8")).get("clips") or []
    except (OSError, ValueError, AttributeError):
        return []
    return [{**c, "external": True} for c in clips if isinstance(c, dict) and "start" in c and "end" in c and "file" in c]


def clip_bytes(corpus_or_dir: Path | str, clip: Mapping[str, Any]) -> bytes | None:
    """The audio of a library clip (24 kHz mono WAV), None when its file is gone."""
    folder = Path(corpus_or_dir)
    if folder.parent.name == "corpus":
        folder = library_dir(folder)
    try:
        return (folder / str(clip["file"])).read_bytes()
    except OSError:
        return None


def _save(corpus: Path, clips: Sequence[Mapping[str, Any]]) -> None:
    folder = library_dir(corpus)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "library.json"
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps({"clips": [{k: v for k, v in c.items() if k != "external"} for c in clips]}, indent=1, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def _decode(data: bytes) -> tuple[np.ndarray, int]:
    import soundfile as sf

    audio, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    return audio.mean(axis=1), int(rate)


def to_16k(audio: np.ndarray, rate: int) -> np.ndarray:
    """A mono clip at 16 kHz, the rate of the speaker encoder."""
    if rate == 16000:
        return audio
    from math import gcd

    from scipy.signal import resample_poly

    divisor = gcd(16000, rate)
    return resample_poly(audio, 16000 // divisor, rate // divisor).astype("float32")


def _unit(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype="float64").reshape(-1)
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 0 else vector


# -- the defaults of the three things a search needs from outside: the video's audio, its transcript, and a speaker embedding ----------------------------------------------------

def fetch_audio(url: str, folder: Path, *, cookies_file: str | Path | None = None, max_seconds: float = MAX_VIDEO_S, progress: Callable[[str], None] = print) -> dict[str, Any]:
    """Download the audio of a YouTube video or of the video of one X post as a 24 kHz mono WAV in ``folder``: {path, id, title, channel, duration, url}."""
    from . import x_ingestion as xi
    from . import youtube_ingestion as yt

    link = str(url).strip()
    if Path(link).is_file():                                # a video or audio file the listener downloaded themselves (an X video that cannot be fetched from the server): its audio, as the same 24 kHz mono WAV
        import subprocess

        source = Path(link)
        path = folder / "audio.wav"
        done = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(source), "-vn", "-ac", "1", "-ar", "24000", str(path)], capture_output=True, text=True)
        if done.returncode != 0 or not path.is_file():
            raise LibraryError(f"the file could not be read: {done.stderr.strip()[:200]}")
        import soundfile as sf

        info = sf.info(str(path))
        return {"path": path, "id": hashlib.sha256(source.name.encode("utf-8")).hexdigest()[:11], "title": source.stem, "channel": "", "duration": info.frames / float(info.samplerate), "url": source.name}
    from_x = xi.is_x_url(link)
    if not from_x and not yt.is_youtube_url(link):
        raise LibraryError("that is not a YouTube or X link")
    audio_args = ["--no-warnings", "--newline", "--format", xi.X_FORMAT_SELECTOR if from_x else "bestaudio/best", "--extract-audio", "--audio-format", "wav", "--postprocessor-args", "ffmpeg:-ac 1 -ar 24000", "--output", str(folder / "audio.%(ext)s")]
    try:
        if from_x:                                          # one post's video: the same reading and download as a job made from an X link (the audio is in the video's own file)
            cookies = xi._resolve_x_cookies(cookies_file)
            metadata = xi._first_video(xi._read_metadata(link, cookies_file=cookies, site="X", extra_args=("--playlist-items", "1")))
            video_id, title, duration, webpage = xi._validate_metadata(metadata, max_duration_seconds=max_seconds)
            progress(f"downloading the audio of the X post \"{title[:60]}\" ({duration / 60:.1f} min)")
            xi._run_live([*xi._yt_dlp_command("X"), "--playlist-items", "1", *audio_args, *xi._cookies_args(cookies), webpage], purpose="audio download", site="X")
        else:
            cookies = yt._resolve_cookies_file(cookies_file)
            metadata = yt._read_metadata(link, cookies_file=cookies)
            video_id, title, duration, webpage = yt._validate_metadata(metadata, max_duration_seconds=max_seconds)
            progress(f"downloading the audio of \"{title}\" ({duration / 60:.0f} min)")
            yt._run_live([*yt._yt_dlp_command(), "--no-playlist", *audio_args, *yt._cookies_args(cookies), webpage], purpose="audio download")
    except yt.YouTubeIngestionError as exc:                 # XIngestionError is one
        raise LibraryError(str(exc)[:400]) from exc
    path = folder / "audio.wav"
    if not path.is_file():
        raise LibraryError("the download left no audio")
    return {"path": path, "id": video_id, "title": title, "channel": str(metadata.get("channel") or metadata.get("uploader") or ""), "duration": duration, "url": webpage}


def transcribe_english(path: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """(the timed words with their speakers, speaker of each raw label) of an English recording, from the service the jobs use (Whisper large-v3 + pyannote)."""
    from .azure_stt import normalize
    from .cloud_stt import CloudSTTBackend
    from .transcript_merge import reconcile

    normalised = normalize(CloudSTTBackend.from_environment().transcribe(Path(path), "en-ZA"))
    found = reconcile(normalised["words"], normalised["turns"])
    return list(found["words"]), {str(s["raw_speaker"]): str(s.get("speaker_id") or s.get("speaker")) for s in found["segments"] if s.get("raw_speaker")}


def ecapa_embedder(work_dir: Path) -> Callable[[np.ndarray], np.ndarray]:
    """A function from 16 kHz mono audio to a speaker embedding (the pinned SpeechBrain ECAPA of ``known_speakers``, on the CPU)."""
    from .known_speakers import KnownSpeakerError, SpeechBrainECAPAEncoder, known_speaker_root

    encoder = SpeechBrainECAPAEncoder(known_speaker_root(Path(work_dir)) / "model_runtime")

    def embed(audio16: np.ndarray) -> np.ndarray:
        import torch

        try:
            with torch.no_grad():
                return encoder._load().encode_batch(torch.tensor(np.asarray(audio16, dtype="float32")).unsqueeze(0)).detach().cpu().numpy().reshape(-1)
        except KnownSpeakerError:
            raise
        except Exception as exc:                                                                                       # noqa: BLE001 - said to the listener
            raise LibraryError(f"the speaker encoder failed: {exc}") from exc

    return embed


# -- the search ------------------------------------------------------------------------------------------------------------------------------------------------------------

def voice_of(bank: Any, speaker: str, embed: Callable[[np.ndarray], np.ndarray], clips: int = PROFILE_CLIPS) -> np.ndarray:
    """The speaker's voice as the job has it: the mean embedding of their best clips (the render's own order), each cut from the job's audio."""
    mine = sorted((c for c in bank._candidates if c["speaker"] == speaker), key=lambda c: bank._rank_key(speaker, c))[:clips]
    if len(mine) < 2:
        raise LibraryError("this speaker has too few clean clips in the job to know their voice by")
    vectors = [_unit(embed(to_16k(*_decode(bank._clip(float(c["start"]), float(c["end"])))))) for c in mine]
    return _unit(np.mean(vectors, axis=0))


def find_references(url: str, corpus: Path | str, speaker: str, bank: Any, *, count: int = 3, work_dir: Path | None = None, progress: Callable[[str], None] = print,
                    fetch: Callable[..., dict[str, Any]] | None = None, transcribe: Callable[[Path], tuple[list[dict[str, Any]], dict[str, str]]] | None = None,
                    embed: Callable[[np.ndarray], np.ndarray] | None = None, aligner: Any = None, cookies_file: str | Path | None = None, stop: Callable[[], bool] = lambda: False) -> list[dict[str, Any]]:
    """The best ``count`` clips of the speaker's voice in the video, saved to the job's library (and returned, best first).  Raises LibraryError, with what to tell the listener, when there is none."""
    from .omnivoice_tts import ReferenceBank

    corpus = Path(corpus)
    work_dir = Path(work_dir) if work_dir else corpus.parents[2]
    def check() -> None:
        if stop():
            raise LibraryError("the search was stopped")

    embed = embed or ecapa_embedder(work_dir)
    fetch = fetch or (lambda link, folder: fetch_audio(link, folder, cookies_file=cookies_file, progress=progress))
    transcribe = transcribe or transcribe_english
    progress("learning the speaker's voice from the job")
    voice = voice_of(bank, speaker, embed)
    scratch = work_dir / "reference_library" / ".scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="find-", dir=scratch))
    try:
        got = fetch(url, folder)
        check()
        progress("listening to the video (speech recognition and who speaks when)")
        words, speaker_of_raw = transcribe(Path(got["path"]))
        check()
        progress(f"the video's speech is recognised ({len(words)} words); cutting it into sentences")
        video = ReferenceBank(words, speaker_of_raw, Path(got["path"]), cache_dir=None)
        video.aligner = aligner
        if not video._candidates:
            raise LibraryError("the video holds no clean 3-9 s sentence of anyone's voice")
        pool = sorted(video._candidates, key=lambda c: video._rank_key(str(c["speaker"]), c))[:SCAN_LIMIT]
        progress(f"comparing {len(pool)} sentences with the speaker's voice")
        scored: list[tuple[float, dict[str, Any]]] = []
        for done, clip in enumerate(pool):
            check()
            if done and done % 20 == 0:
                progress(f"comparing sentences with the speaker's voice: {done} of {len(pool)}")
            heard = _unit(embed(to_16k(*_decode(video._clip(float(clip["start"]), float(clip["end"]))))))
            scored.append((float(np.dot(voice, heard)), clip))
        same = [(m, c) for m, c in scored if m >= MATCH_MIN]
        if not same:
            best = max((m for m, _ in scored), default=0.0)
            raise LibraryError(f"no sentence of this video is the speaker's voice (the closest matches {best:.2f}, a voice needs {MATCH_MIN:.2f})")
        share: dict[str, int] = {}
        for _, clip in same:
            share[str(clip["speaker"])] = share.get(str(clip["speaker"]), 0) + 1
        main = max(share, key=lambda k: share[k])                                                              # the speaker the diarizer gave most of the matching sentences: their clips are looked at first
        order = sorted(same, key=lambda mc: (0 if str(mc[1]["speaker"]) == main else 1, video._rank_key(str(mc[1]["speaker"]), mc[1])))
        chosen: list[tuple[float, dict[str, Any]]] = []
        for match, clip in order:
            if all(float(clip["end"]) <= float(o["start"]) or float(clip["start"]) >= float(o["end"]) for _, o in chosen):
                chosen.append((match, clip))
            if len(chosen) >= count:
                break
        check()
        library = load(corpus)
        made: list[dict[str, Any]] = []
        target = library_dir(corpus)
        target.mkdir(parents=True, exist_ok=True)
        for match, clip in chosen:
            quality = video._quality(clip)
            ref = video.as_reference(clip)
            ident = hashlib.sha256(f"{got['id']}|{ref.start_s:.2f}|{ref.end_s:.2f}".encode("utf-8")).hexdigest()[:12]
            known = next((c for c in library if c.get("id") == ident), None)
            if known is not None:
                made.append({**known, "match": round(match, 2)})
                continue
            start = EXTERNAL_BASE + 100.0 * (1 + max([int((c["start"] - EXTERNAL_BASE) // 100) for c in library] + [0]))
            entry = {"id": ident, "speaker": speaker, "text": ref.text, "start": start, "end": start + ref.seconds, "seconds": round(ref.seconds, 2), "file": f"{ident}.wav", "confidence": round(float(clip.get("confidence") or 0.0), 3),
                     "wps": round(float(clip.get("wps") or 0.0), 2), "gaps": int(clip.get("gaps") or 0), "quality": quality, "match": round(match, 2), "url": got["url"], "title": got["title"], "channel": got.get("channel", ""),
                     "video_start": round(ref.start_s, 2), "video_end": round(ref.end_s, 2), "added": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            (target / entry["file"]).write_bytes(ref.wav)
            library.append(entry)
            made.append(entry)
        _save(corpus, library)
        progress(f"kept {len(made)} clip(s)")
        return [{**e, "external": True} for e in made]
    finally:
        shutil.rmtree(folder, ignore_errors=True)


# -- people: a named person's clips, kept for every later job ------------------------------------------------------------------------------------------------------------------
# The library above belongs to one job.  The same person comes back (a minister, a party spokesperson), and a clip of them found once, in good audio, is worth more than the poor microphone of the next clip they
# are in (job 1011041732: Dean Macpherson).  ``save_person`` copies a job's library clips into ``work/reference_people/<name>/``; ``attach_person`` puts them into a later job's library as clips of whichever
# speaker of that job is the person (the listener says who: the same identity check as a search is left to ``find_references``).  A clip is never chosen on its own: it is offered, and pinned like any other.

def _slug(name: str) -> str:
    import re

    return re.sub(r"[^a-z0-9]+", "-", str(name).casefold()).strip("-") or "person"


def people_dir(work_dir: Path | str) -> Path:
    return Path(work_dir) / "reference_people"


def people(work_dir: Path | str) -> dict[str, dict[str, Any]]:
    """{slug: {"name", "clips": [...]}} of every saved person."""
    out: dict[str, dict[str, Any]] = {}
    root = people_dir(work_dir)
    for path in sorted(root.glob("*/person.json")) if root.is_dir() else []:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        out[path.parent.name] = {"name": data.get("name") or path.parent.name, "clips": [c for c in data.get("clips") or [] if isinstance(c, dict)], "preferred": data.get("preferred")}
    return out


def save_person(corpus: Path | str, name: str, *, starts: Sequence[float] | None = None, note: str = "") -> list[dict[str, Any]]:
    """Keep the job library's clips (all, or the ones whose start second is in ``starts``) as clips of ``name`` for every later job; a clip kept before (same id) is not stored twice.  Returns the person's clips."""
    corpus = Path(corpus)
    work_dir = corpus.parents[2]
    folder = people_dir(work_dir) / _slug(name)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "person.json"
    try:
        existing = json.loads(path.read_text(encoding="utf-8"))
        kept = [c for c in existing.get("clips") or [] if isinstance(c, dict)]
    except (OSError, ValueError):
        existing, kept = {}, []
    wanted = None if starts is None else [float(s) for s in starts]
    for clip in load(corpus):
        if wanted is not None and not any(abs(float(clip["start"]) - s) < 0.06 for s in wanted):
            continue
        if any(k.get("id") == clip.get("id") for k in kept):
            continue
        audio = clip_bytes(corpus, clip)
        if audio is None:
            continue
        (folder / str(clip["file"])).write_bytes(audio)
        entry = {k: v for k, v in clip.items() if k not in ("external", "start", "end", "speaker")}
        entry.update({"seconds": clip.get("seconds") or round(float(clip["end"]) - float(clip["start"]), 2), "saved": datetime.now(timezone.utc).isoformat(timespec="seconds"), "saved_from_job": corpus.name})
        if note:
            entry["note"] = note
        kept.append(entry)
    _write_person(path, {**existing, "name": name, "clips": kept})          # the preferred clip and the measured voice stay (the voice is measured again when the clips differ)
    return kept


def attach_person(corpus: Path | str, speaker: str, name: str) -> list[dict[str, Any]]:
    """Put the saved clips of ``name`` into this job's library as clips of this job's ``speaker`` (clips already there, by id, are left).  Returns the job's library clips of the person."""
    corpus = Path(corpus)
    found = people(corpus.parents[2]).get(_slug(name))
    if not found:
        raise LibraryError(f"no saved clips of {name}")
    library = load(corpus)
    target = library_dir(corpus)
    target.mkdir(parents=True, exist_ok=True)
    added = []
    for clip in found["clips"]:
        if any(c.get("id") == clip.get("id") for c in library):
            continue
        source = people_dir(corpus.parents[2]) / _slug(name) / str(clip["file"])
        try:
            audio = source.read_bytes()
        except OSError:
            continue
        start = EXTERNAL_BASE + 100.0 * (1 + max([int((c["start"] - EXTERNAL_BASE) // 100) for c in library] + [0]))
        entry = {**clip, "speaker": speaker, "start": start, "end": start + float(clip.get("seconds") or 0.0), "person": found["name"]}
        (target / str(entry["file"])).write_bytes(audio)
        library.append(entry)
        added.append(entry)
    _save(corpus, library)
    return [{**c, "external": True} for c in library if c.get("person") == found["name"] or any(c.get("id") == a.get("id") for a in added)]


# -- the same person in the next job: recognised by voice, their preferred clip pinned --------------------------------------------------------------------------------------------
# A person's clips are only worth anything if the next job uses them.  When a job opens (``omnivoice_tts.bank_for``), ``auto_pin`` compares each of its speakers' voice with every saved person's voice (the
# same ECAPA encoder and the same gate as a search), and a speaker that IS the person gets the person's ``preferred`` clip pinned, once, in ``reference_overrides.json`` like any pin (the listener can unpin
# it; a job is never silently changed afterwards, because the pin is written for that job).  What makes a clip the preferred one is the listener's ear, never a score: pinning a clip for a speaker who is a
# known person (``promote``, called by the console's pin) makes it that person's preferred clip for every job that opens after it.  Measured on 53 speakers of 53 corpora: the same man 0.85-0.86, nobody else above 0.25.

PERSON_MATCH_MIN = 0.65               # the least ECAPA cosine at which a speaker of a job is taken to be a saved person (the known-speakers gate)
PERSON_MATCH_MARGIN = 0.10            # how far the best person must be ahead of the next, when there are two
AUTO_KEY = "_auto"                    # in reference_overrides.json: what was decided for each job's speakers, so that a decision is made once and an unpin stays unpinned


def _write_person(path: Path, data: Mapping[str, Any]) -> None:
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def _person_file(work_dir: Path | str, slug: str) -> Path:
    return people_dir(work_dir) / slug / "person.json"


def set_preferred(work_dir: Path | str, name: str, clip_id: str) -> None:
    """Make ``clip_id`` (one of the person's clips) the clip every later job of this person is pinned to."""
    path = _person_file(work_dir, _slug(name))
    data = json.loads(path.read_text(encoding="utf-8"))
    if not any(c.get("id") == clip_id for c in data.get("clips") or []):
        raise LibraryError(f"{name} has no saved clip {clip_id}")
    _write_person(path, {**data, "preferred": clip_id})


def person_voice(work_dir: Path | str, slug: str, embed: Callable[[np.ndarray], np.ndarray]) -> np.ndarray | None:
    """A saved person's voice: the mean embedding of their clips, measured once and kept in their file until their clips change."""
    path = _person_file(work_dir, slug)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    clips = [c for c in data.get("clips") or [] if isinstance(c, dict) and c.get("id") and c.get("file")]
    ids = sorted(str(c["id"]) for c in clips)
    kept = data.get("voice") or {}
    if kept.get("ids") == ids and kept.get("vector"):
        return _unit(np.asarray(kept["vector"], dtype="float64"))
    vectors = []
    for clip in clips:
        try:
            vectors.append(_unit(embed(to_16k(*_decode((path.parent / str(clip["file"])).read_bytes())))))
        except (OSError, ValueError, LibraryError):
            continue
    if not vectors:
        return None
    voice = _unit(np.mean(vectors, axis=0))
    _write_person(path, {**data, "voice": {"ids": ids, "vector": [round(float(x), 6) for x in voice]}})
    return voice


def recognise(work_dir: Path | str, voice: np.ndarray, embed: Callable[[np.ndarray], np.ndarray], *, threshold: float = PERSON_MATCH_MIN, margin: float = PERSON_MATCH_MARGIN) -> tuple[str, float] | None:
    """(the saved person's slug, the cosine) a voice belongs to, or None: nobody reaches the threshold, or two people are too close to tell apart."""
    scored = []
    for slug in people(work_dir):
        theirs = person_voice(work_dir, slug, embed)
        if theirs is not None and theirs.shape == voice.shape:
            scored.append((float(np.dot(_unit(voice), theirs)), slug))
    scored.sort(reverse=True)
    if not scored or scored[0][0] < threshold or (len(scored) > 1 and scored[0][0] - scored[1][0] < margin):
        return None
    return scored[0][1], round(scored[0][0], 3)


def save_job_clip(corpus: Path | str, name: str, bank: Any, speaker: str, start: float, *, note: str = "") -> dict[str, Any]:
    """Keep a clip of the job's OWN audio (not a library clip) as a clip of the person, and return its entry."""
    corpus = Path(corpus)
    clip = next((c for c in bank._candidates if str(c["speaker"]) == speaker and abs(float(c["start"]) - float(start)) < 0.06), None)
    if clip is None:
        raise LibraryError("that is not one of this speaker's clips")
    ref = bank.as_reference(clip)
    ident = hashlib.sha256(f"own|{corpus.name}|{ref.start_s:.2f}|{ref.end_s:.2f}".encode("utf-8")).hexdigest()[:12]
    folder = people_dir(corpus.parents[2]) / _slug(name)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "person.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {"name": name, "clips": []}
    found = next((c for c in data.setdefault("clips", []) if c.get("id") == ident), None)
    if found is None:
        (folder / f"{ident}.wav").write_bytes(ref.wav)
        found = {"id": ident, "text": ref.text, "seconds": round(ref.seconds, 2), "file": f"{ident}.wav", "confidence": round(float(clip.get("confidence") or 0.0), 3), "wps": round(float(clip.get("wps") or 0.0), 2),
                 "gaps": int(clip.get("gaps") or 0), "quality": bank._quality(clip), "video_start": round(ref.start_s, 2), "video_end": round(ref.end_s, 2), "saved": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "saved_from_job": corpus.name, "note": note or "a clip of the person's own audio in a job, pinned by the listener"}
        data["clips"].append(found)
        _write_person(path, data)
    return found


def _read_pins(work_dir: Path) -> dict[str, Any]:
    try:
        data = json.loads((work_dir / "reference_overrides.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_pins(work_dir: Path, data: Mapping[str, Any]) -> None:
    path = work_dir / "reference_overrides.json"
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def auto_pin(corpus: Path | str, bank: Any, *, embed: Callable[[np.ndarray], np.ndarray] | None = None) -> list[dict[str, Any]]:
    """For each speaker of the job that nobody has pinned and that has not been looked at before: is it a saved person?  If so, pin the person's preferred clip (their clips are put in the job's library first).
    The decision is written to ``reference_overrides.json`` (the pin, and under ``_auto`` what was decided and why) and applied to ``bank``.  Returns what was decided, for the log."""
    corpus = Path(corpus)
    work = corpus.parents[2]
    known = people(work)
    if not known or not any(p.get("preferred") for p in known.values()):
        return []
    data = _read_pins(work)
    pins = {str(k): v for k, v in (data.get(corpus.name) or {}).items()}
    decided = {str(k): v for k, v in ((data.get(AUTO_KEY) or {}).get(corpus.name) or {}).items()}
    decisions: list[dict[str, Any]] = []
    for speaker in sorted({str(c["speaker"]) for c in bank._candidates}):
        if speaker in pins or speaker in decided:
            continue
        embed = embed or ecapa_embedder(work)
        try:
            voice = voice_of(bank, speaker, embed)
        except LibraryError:
            continue                                                                                          # too few clean clips to know the voice: looked at again when there are
        match = recognise(work, voice, embed)
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if match is None:
            decided[speaker] = {"person": None, "decided": stamp}
            continue
        slug, score = match
        person = known[slug]
        entry = {"person": person["name"], "score": score, "decided": stamp}
        wanted = person.get("preferred")
        if wanted:
            attach_person(corpus, speaker, person["name"])
            clip = next((c for c in load(corpus) if c.get("id") == wanted and c.get("speaker") == speaker), None)
            if clip is not None:
                pins[speaker] = float(clip["start"])
                entry.update({"clip": wanted, "start": float(clip["start"])})
        decided[speaker] = entry
        decisions.append({"speaker": speaker, **entry})
    if decided != {str(k): v for k, v in ((data.get(AUTO_KEY) or {}).get(corpus.name) or {}).items()}:
        fresh = _read_pins(work)                                                                              # another process may have written since: add to what is there now
        fresh.setdefault(corpus.name, {}).update({k: v for k, v in pins.items() if k not in (fresh.get(corpus.name) or {})})
        fresh.setdefault(AUTO_KEY, {}).setdefault(corpus.name, {}).update({k: v for k, v in decided.items() if k not in fresh[AUTO_KEY].get(corpus.name, {})})
        if not fresh[corpus.name]:
            fresh.pop(corpus.name)
        _write_pins(work, fresh)
        bank.reference_overrides = {str(k): float(v) for k, v in (fresh.get(corpus.name) or {}).items()}
        bank.external = load(corpus)
    return decisions


def promote(corpus: Path | str, speaker: str, start: float, bank: Any, *, embed: Callable[[np.ndarray], np.ndarray] | None = None) -> dict[str, Any] | None:
    """The listener pinned a clip for this speaker.  If the speaker is a saved person (decided when the job opened, else measured now), the clip is kept with the person and becomes their preferred one: every job
    that opens after this is pinned to it.  None when the speaker is nobody saved."""
    corpus = Path(corpus)
    work = corpus.parents[2]
    known = people(work)
    if not known:
        return None
    said = (((_read_pins(work).get(AUTO_KEY) or {}).get(corpus.name) or {}).get(speaker) or {}).get("person")
    slug = next((s for s, p in known.items() if p["name"] == said), None) if said else None
    if slug is None:
        embed = embed or ecapa_embedder(work)
        match = recognise(work, voice_of(bank, speaker, embed), embed)
        slug = match[0] if match else None
    if slug is None:
        return None
    name = known[slug]["name"]
    if float(start) >= EXTERNAL_BASE:
        clip = next((c for c in load(corpus) if abs(float(c["start"]) - float(start)) < 0.06), None)
        if clip is None:
            return None
        if not any(c.get("id") == clip.get("id") for c in known[slug]["clips"]):
            save_person(corpus, name, starts=[float(start)])
        ident = str(clip["id"])
    else:
        ident = str(save_job_clip(corpus, name, bank, speaker, float(start))["id"])
    set_preferred(work, name, ident)
    return {"person": name, "clip": ident}
