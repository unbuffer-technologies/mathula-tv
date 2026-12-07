"""Fetching a speaker's voice from a YouTube video: the audio is searched for the speaker's own sentences and the best are kept as a library of the job, never chosen unless pinned."""
from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from mathula_tv import reference_library as lib
from mathula_tv.omnivoice_tts import ReferenceBank

RATE = 24000


def tone(seconds: float, hertz: float) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    return (0.3 * np.sin(2 * np.pi * hertz * t)).astype("float32")


def sentences(first: float, count: int, raw: str, per: float = 5.0, gap: float = 0.8) -> list[dict]:
    """``count`` sentences of six words, ``per`` seconds each, from ``first``, a short pause between them."""
    words, at = [], first
    for _ in range(count):
        for i in range(6):
            words.append({"text": "word" + ("." if i == 5 else ""), "start": at + i * per / 6, "end": at + (i + 1) * per / 6 - 0.02, "raw_speaker": raw, "confidence": 0.9, "overlap": False})
        at += per + gap
    return words


def embed(audio16: np.ndarray) -> np.ndarray:
    """A voice is the pitch: the 200 Hz voice and the 400 Hz voice are two directions."""
    spectrum = np.abs(np.fft.rfft(audio16[:16000]))
    pitch = float(np.argmax(spectrum))                                                # one second of audio: one bin a hertz
    return np.array([1.0, 0.0]) if abs(pitch - 200) < 20 else np.array([0.0, 1.0])


@pytest.fixture()
def job(tmp_path):
    corpus = tmp_path / "work" / "experience" / "corpus" / "abcd1234"
    corpus.mkdir(parents=True)
    audio = tmp_path / "job.wav"
    sf.write(str(audio), tone(40.0, 200), RATE)
    bank = ReferenceBank(sentences(1.0, 6, "R0"), {"R0": "SPEAKER_00"}, audio, cache_dir=corpus / "omnivoice_refs")
    bank.library_folder = lib.library_dir(corpus)
    return corpus, bank


def video(folder, url="https://www.youtube.com/watch?v=xyz"):
    """Ten seconds of another person (400 Hz), then the speaker (200 Hz) for six sentences, then the other person again."""
    path = folder / "audio.wav"
    sf.write(str(path), np.concatenate([tone(12.0, 400), tone(36.0, 200), tone(12.0, 400)]), RATE)
    return {"path": path, "id": "xyz", "title": "An interview", "channel": "SABC", "duration": 60.0, "url": url}


def listened(path):
    other = sentences(1.0, 2, "R9", per=5.0)
    speaker = sentences(13.0, 6, "R3", per=5.0)
    return other + speaker + sentences(50.0, 1, "R9"), {"R9": "SPEAKER_00", "R3": "SPEAKER_01"}


def test_only_sentences_in_the_speakers_voice_are_kept_best_first_with_a_time_of_their_own(job):
    corpus, bank = job
    found = lib.find_references("https://www.youtube.com/watch?v=xyz", corpus, "SPEAKER_00", bank, count=3, work_dir=corpus.parents[2], fetch=lambda u, f: video(f), transcribe=listened, embed=embed)
    assert len(found) == 3 and all(c["external"] and c["start"] >= lib.EXTERNAL_BASE and c["match"] >= lib.MATCH_MIN for c in found)
    assert all(13.0 <= c["video_start"] and c["video_end"] <= 49.0 for c in found)                          # the speaker's stretch of the video, not the other person's
    assert len({c["start"] for c in found}) == 3 and sorted((c["video_start"], c["video_end"]) for c in found) == sorted(set((c["video_start"], c["video_end"]) for c in found))
    kept = lib.load(corpus)
    assert [c["id"] for c in kept] == [c["id"] for c in found] and all((lib.library_dir(corpus) / c["file"]).is_file() for c in kept)
    assert not list((corpus.parents[2] / "reference_library" / ".scratch").iterdir())                          # the downloaded audio is not kept


def test_a_search_finds_nothing_when_the_video_has_no_one_with_the_speakers_voice(job):
    corpus, bank = job

    def other_voice(folder):
        path = folder / "audio.wav"
        sf.write(str(path), tone(40.0, 400), RATE)
        return {"path": path, "id": "abc", "title": "Someone else", "channel": "", "duration": 40.0, "url": "https://youtu.be/abc"}

    def heard(path):
        return sentences(1.0, 6, "R1"), {"R1": "SPEAKER_00"}

    with pytest.raises(lib.LibraryError, match="no sentence of this video is the speaker's voice"):
        lib.find_references("https://youtu.be/abc", corpus, "SPEAKER_00", bank, work_dir=corpus.parents[2], fetch=lambda u, f: other_voice(f), transcribe=heard, embed=embed)
    assert lib.load(corpus) == []


def test_searching_the_same_video_again_adds_nothing_new(job):
    corpus, bank = job
    args = dict(count=3, work_dir=corpus.parents[2], fetch=lambda u, f: video(f), transcribe=listened, embed=embed)
    first = lib.find_references("https://www.youtube.com/watch?v=xyz", corpus, "SPEAKER_00", bank, **args)
    again = lib.find_references("https://www.youtube.com/watch?v=xyz", corpus, "SPEAKER_00", bank, **args)
    assert [c["id"] for c in again] == [c["id"] for c in first] and len(lib.load(corpus)) == 3


def test_a_library_clip_is_used_only_when_it_is_pinned_and_then_it_comes_first(job):
    corpus, bank = job
    found = lib.find_references("https://www.youtube.com/watch?v=xyz", corpus, "SPEAKER_00", bank, count=1, work_dir=corpus.parents[2], fetch=lambda u, f: video(f), transcribe=listened, embed=embed)
    bank.external = lib.load(corpus)
    assert bank.ranked("SPEAKER_00", 0, 40000)[0].get("external") is None                                       # nothing in the library is chosen on its own
    bank.reference_overrides = {"SPEAKER_00": found[0]["start"]}
    chosen = bank.ranked("SPEAKER_00", 0, 40000)[0]
    assert chosen["external"] and chosen["start"] == found[0]["start"]
    ref = bank.as_reference(chosen)
    assert ref.start_s == found[0]["start"] and ref.speaker == "SPEAKER_00" and abs(ref.seconds - found[0]["seconds"]) < 0.01
    audio, rate = sf.read(__import__("io").BytesIO(ref.wav))
    assert rate == RATE and abs(len(audio) / rate - found[0]["seconds"]) < 0.05
    assert bank.pick("SPEAKER_00", 0, 40000).start_s == found[0]["start"]
    bank.reference_overrides = {}
    assert bank.pick("SPEAKER_00", 0, 40000).start_s < lib.EXTERNAL_BASE                                         # unpinned: the job's own clip again


def test_a_stopped_search_ends_at_its_next_step_and_keeps_nothing(job):
    corpus, bank = job
    seen = []

    def heard(path):
        seen.append("recognised")
        return listened(path)

    with pytest.raises(lib.LibraryError, match="stopped"):
        lib.find_references("https://www.youtube.com/watch?v=xyz", corpus, "SPEAKER_00", bank, work_dir=corpus.parents[2], fetch=lambda u, f: video(f), transcribe=heard, embed=embed, stop=lambda: bool(seen))
    assert lib.load(corpus) == [] and not list((corpus.parents[2] / "reference_library" / ".scratch").iterdir())


# -- the same person in the next job -------------------------------------------------------------------------------------------------------------------------------------

def person(work, name="Dean Macpherson", hertz=200, clip_id="c1", preferred=True):
    """A saved person with one clip of their voice (the 200 Hz voice of the fixture's speaker)."""
    import json

    folder = lib.people_dir(work) / lib._slug(name)
    folder.mkdir(parents=True, exist_ok=True)
    sf.write(str(folder / f"{clip_id}.wav"), tone(5.0, hertz), RATE)
    data = {"name": name, "clips": [{"id": clip_id, "text": "a sentence of theirs", "seconds": 5.0, "file": f"{clip_id}.wav"}]}
    if preferred:
        data["preferred"] = clip_id
    (folder / "person.json").write_text(json.dumps(data), encoding="utf-8")


def pins(work):
    import json

    return json.loads((work / "reference_overrides.json").read_text(encoding="utf-8"))


def test_a_speaker_who_is_a_saved_person_is_pinned_to_their_preferred_clip_once(job):
    corpus, bank = job
    work = corpus.parents[2]
    person(work)
    made = lib.auto_pin(corpus, bank, embed=embed)
    assert [(m["speaker"], m["person"]) for m in made] == [("SPEAKER_00", "Dean Macpherson")] and made[0]["score"] >= lib.PERSON_MATCH_MIN
    start = pins(work)[corpus.name]["SPEAKER_00"]
    assert start >= lib.EXTERNAL_BASE and bank.reference_overrides == {"SPEAKER_00": start}
    assert pins(work)[lib.AUTO_KEY][corpus.name]["SPEAKER_00"]["clip"] == "c1"
    assert bank.ranked("SPEAKER_00", 0, 40000)[0]["start"] == start and bank.pick("SPEAKER_00", 0, 40000).start_s == start          # the clip is the one the voice is cloned from
    assert lib.auto_pin(corpus, bank, embed=embed) == []                                                                              # decided once


def test_a_speaker_nobody_saved_is_left_alone_and_the_listeners_pin_is_never_overridden(tmp_path):
    work = tmp_path / "work"
    person(work)
    audio = tmp_path / "other.wav"
    sf.write(str(audio), tone(40.0, 400), RATE)
    stranger = work / "experience" / "corpus" / "aaaa1111"
    stranger.mkdir(parents=True)
    bank = ReferenceBank(sentences(1.0, 6, "R0"), {"R0": "SPEAKER_00"}, audio, cache_dir=stranger / "omnivoice_refs")
    assert lib.auto_pin(stranger, bank, embed=embed) == [] and "aaaa1111" not in pins(work) and pins(work)[lib.AUTO_KEY]["aaaa1111"]["SPEAKER_00"]["person"] is None
    mine = work / "experience" / "corpus" / "bbbb2222"
    mine.mkdir(parents=True)
    sf.write(str(tmp_path / "dean.wav"), tone(40.0, 200), RATE)
    bank = ReferenceBank(sentences(1.0, 6, "R0"), {"R0": "SPEAKER_00"}, tmp_path / "dean.wav", cache_dir=mine / "omnivoice_refs")
    import json

    (work / "reference_overrides.json").write_text(json.dumps({**pins(work), "bbbb2222": {"SPEAKER_00": 7.0}}), encoding="utf-8")
    assert lib.auto_pin(mine, bank, embed=embed) == [] and pins(work)["bbbb2222"] == {"SPEAKER_00": 7.0}


def test_two_saved_people_who_sound_alike_are_not_told_apart_so_nobody_is_pinned(job):
    corpus, bank = job
    work = corpus.parents[2]
    person(work, "Dean Macpherson")
    person(work, "Someone Alike", clip_id="c2")
    assert lib.auto_pin(corpus, bank, embed=embed) == [] and "SPEAKER_00" not in (pins(work).get(corpus.name) or {})


def test_a_clip_the_listener_pins_becomes_the_persons_preferred_for_the_next_job(job, tmp_path):
    corpus, bank = job
    work = corpus.parents[2]
    person(work)
    lib.auto_pin(corpus, bank, embed=embed)
    own = sorted((c for c in bank._candidates if c["speaker"] == "SPEAKER_00"), key=lambda c: c["start"])[2]
    done = lib.promote(corpus, "SPEAKER_00", float(own["start"]), bank, embed=embed)
    assert done["person"] == "Dean Macpherson" and done["clip"] != "c1"
    saved = lib.people(work)["dean-macpherson"]
    assert saved["preferred"] == done["clip"] and {c["id"] for c in saved["clips"]} == {"c1", done["clip"]}
    assert (lib.people_dir(work) / "dean-macpherson" / f"{done['clip']}.wav").is_file()
    later = work / "experience" / "corpus" / "cccc3333"                                                                              # the next job, with the same voice
    later.mkdir(parents=True)
    bank2 = ReferenceBank(sentences(1.0, 6, "R0"), {"R0": "SPEAKER_00"}, tmp_path / "job.wav", cache_dir=later / "omnivoice_refs")
    bank2.library_folder = lib.library_dir(later)
    made = lib.auto_pin(later, bank2, embed=embed)
    assert made[0]["clip"] == done["clip"]                                                                                           # pinned to the newer preferred clip, not c1
    assert bank2.pick("SPEAKER_00", 0, 40000).text == own["text"] and abs(bank2.pick("SPEAKER_00", 0, 40000).seconds - (own["end"] - own["start"])) < 0.05
    assert pins(work)[corpus.name]["SPEAKER_00"] >= lib.EXTERNAL_BASE                                                                # the first job keeps its own pin: a job is never changed behind its back


def test_pinning_a_clip_of_a_speaker_nobody_saved_keeps_nothing(job):
    corpus, bank = job
    work = corpus.parents[2]
    assert lib.promote(corpus, "SPEAKER_00", float(bank._candidates[0]["start"]), bank, embed=embed) is None and not lib.people(work)
