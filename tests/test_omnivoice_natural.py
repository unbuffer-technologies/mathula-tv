from pathlib import Path
import re
import pytest
import base64
import io

import numpy as np
import soundfile as sf

from mathula_tv import omnivoice_tts as ot
from mathula_tv.internal_silence import internal_silence_s, silent_runs

RATE = 24000


def _speech(seconds, seed=0):
    t = np.arange(int(seconds * RATE)) / RATE
    rng = np.random.default_rng(seed)
    return (0.2 * np.sin(2 * np.pi * 180 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t)) + 0.02 * rng.standard_normal(len(t))).astype(np.float32)


def _quiet(seconds):
    return np.full(int(seconds * RATE), 0.0004, dtype=np.float32)


def _sentence(start, count, per_word, *, raw="AZURE_1"):
    words = []
    at = start
    for i in range(count):
        words.append({"text": f"w{i}" + ("." if i == count - 1 else ""), "start": at, "end": at + per_word * 0.9, "raw_speaker": raw, "confidence": 0.95, "overlap": False})
        at += per_word
    return words


def _bank(tmp_path):
    rate = 48000
    path = tmp_path / "mix.wav"
    sf.write(str(path), np.zeros((rate * 60, 2), dtype=np.float32), rate, subtype="PCM_16")
    slow = _sentence(0.0, 18, 0.45)                                      # 0-8.7 s: about 2.1 words a second
    for w in slow[9:]:
        w["start"] += 0.4                                                # a hesitation in the middle (a gap, but not a new run)
        w["end"] += 0.4
    words = slow + _sentence(10.0, 26, 0.32) + _sentence(20.0, 26, 0.31) + _sentence(30.0, 26, 0.33)      # the rest: the speaker's usual 3 words a second, fluent
    return ot.ReferenceBank(words, {"AZURE_1": "SPEAKER_00"}, path, cache_dir=tmp_path / "cache")


def test_a_reference_is_chosen_for_fluency_and_the_speakers_usual_pace_not_for_the_slowest_clip_when_that_is_not_too_quick(tmp_path):
    bank = _bank(tmp_path)
    bank.REFERENCE_PACE_CEILING = 1000.0                                                      # nobody is quicker than this: the old order stands
    slow = min(bank._candidates, key=lambda c: c["wps"])
    assert slow["start"] < 1.0 and slow["gaps"] >= 1
    order = bank.ranked("SPEAKER_00", 0, 40000)
    assert order[-1]["start"] == slow["start"]                                                # last, not first
    assert order[0]["gaps"] == 0 and abs(order[0]["wps"] / bank._pace["SPEAKER_00"] - 1.0) < 0.2


def test_a_speaker_whose_best_liked_clip_is_quicker_than_the_ceiling_is_cloned_from_the_best_clip_that_is_not_too_quick_not_from_their_slowest(tmp_path):
    """Job b0656945: 'the slowest clip first' chose the speaker's most hesitant clip (slow because of its pauses), and the dub dragged."""
    first = _bank(tmp_path)
    bank = ot.ReferenceBank(first.words + _sentence(40.0, 26, 0.40), {"AZURE_1": "SPEAKER_00"}, first.audio_path, cache_dir=tmp_path / "cache2")      # one more clip: fluent, a little slower than the rest
    rate = lambda c: sum(ch.isalpha() for ch in c["text"]) / max(c["end"] - c["start"], 0.1)
    mine = [c for c in bank._candidates if c["speaker"] == "SPEAKER_00"]
    liked = min(mine, key=lambda c: (-bank._score(c), c["start"]))
    slowest = min(mine, key=lambda c: round(rate(c), 1))
    assert slowest["gaps"] >= 1                                                                # the slowest clip is the hesitant one
    bank.REFERENCE_PACE_CEILING = round(rate(liked), 1) - 0.1                                  # the liked clip is just above the ceiling
    under = [c for c in mine if round(rate(c), 1) <= bank.REFERENCE_PACE_CEILING]
    assert len(under) >= 2 and slowest in under and any(c["gaps"] == 0 for c in under)          # the hesitant one and a fluent one are under it
    order = bank.ranked("SPEAKER_00", 0, 40000)
    assert len(order) == len(bank._candidates)                                                 # nothing dropped
    assert order[0]["start"] == min(under, key=lambda c: (-bank._score(c), c["start"]))["start"] and order[0]["start"] != slowest["start"]
    assert order.index(liked) > order.index(slowest)                                            # a clip that is too quick still comes after the ones that are not
    bank2 = _bank(tmp_path)
    bank2.REFERENCE_PACE_CEILING = round(rate(liked), 1)                                       # at the ceiling is not above it
    assert bank2.ranked("SPEAKER_00", 0, 40000)[0]["start"] == liked["start"]


def test_a_clip_the_audio_hears_as_hesitant_is_not_the_reference_even_when_the_recogniser_saw_no_gap_in_it(tmp_path):
    """Job 0352ced5: the clip with 'to, you know, to, you know' in it had no word gap in the transcript, so the old score rated it the speaker's best, and the voice cloned its stammer (the dub was sluggish)."""
    bank = _bank(tmp_path)
    bank.REFERENCE_PACE_CEILING = 1000.0
    mine = [c for c in bank._candidates if c["speaker"] == "SPEAKER_00"]
    before = bank.ranked("SPEAKER_00", 0, 40000)[0]
    hesitant = {f"{float(before['start']):.2f}-{float(before['end']):.2f}": {"fluency": 0.41}}
    bank._quality = lambda c: hesitant.get(f"{float(c['start']):.2f}-{float(c['end']):.2f}", {"fluency": 0.85})
    order = bank.ranked("SPEAKER_00", 0, 40000)
    assert len(order) == len(bank._candidates) and order[0]["start"] != before["start"], "the hesitant clip must not stay first"
    assert order.index(before) > 0 and bank._fluency(before) == 0.41
    bank._quality = lambda c: None                                                           # nothing measured: the order is the old one
    assert bank.ranked("SPEAKER_00", 0, 40000)[0]["start"] == before["start"] and len(mine) > 1


def _tone(freq, seconds, seed=0):
    t = np.arange(int(seconds * RATE)) / RATE
    rng = np.random.default_rng(seed)
    return (0.2 * np.sin(2 * np.pi * freq * t) * (0.7 + 0.3 * np.sin(2 * np.pi * 3 * t)) + 0.01 * rng.standard_normal(len(t))).astype(np.float32)


def _span_audio(*, spike=False, gap_s=0.0, seconds=3.0, pad_s=0.1):
    head = np.concatenate([_tone(340, 0.2), _tone(180, seconds - 0.2, 1)]) if spike else _tone(180, seconds)
    half = int(seconds * RATE / 2)
    pieces = [head[:half]] + ([_quiet(gap_s)] if gap_s else []) + [head[half:]]
    pad = np.zeros(int(pad_s * RATE), dtype=np.float32)
    return np.concatenate([pad, np.concatenate(pieces), pad])


def _answer(spans_audio, gaps_ms):
    """What the service returns: the spans one after another with exact-zero gaps between them."""
    pieces, starts, lengths, position = [], [], [], 0
    for i, span in enumerate(spans_audio):
        starts.append(round(position / RATE, 3))
        lengths.append(int(len(span) / RATE * 1000))
        pieces.append(span)
        position += len(span)
        if i < len(gaps_ms):
            gap = np.zeros(int(gaps_ms[i] / 1000.0 * RATE), dtype=np.float32)
            pieces.append(gap)
            position += len(gap)
    buffer = io.BytesIO()
    sf.write(buffer, np.concatenate(pieces), RATE, format="WAV", subtype="PCM_16")
    return {"audio_b64": base64.b64encode(buffer.getvalue()).decode(), "sample_rate": RATE, "span_starts_s": starts, "span_ms": lengths, "gpu_s": 1.0}


def _sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


def _spread(count, start, end):
    step = (end - start) / max(count, 1)
    return [{"start": round(start + i * step, 3), "end": round(start + (i + 1) * step * 0.95, 3), "score": 0.9} for i in range(count)]


class ScriptedClient:
    """A service that answers each call from a script: ``make(call number, reference)`` gives the audio of each unit span.  A span that follows another is asked for with the last sentence of the
    one before in front of it; this fake speaks that lead for a second, a quarter second of quiet, then the span.  ``aligns``: whether it also returns the word times (a service that predates alignment
    does not, and is then asked for each lead alone as well, which it appends at the end of the answer)."""

    def __init__(self, make, aligns=True, lead_texts=()):
        self.make, self.calls, self.aligns, self.requests, self.refs, self.lead_texts, self.pins = make, [], aligns, [], [], list(lead_texts), []
        self.speeds: list[float] = []

    def synthesize(self, *, spans, gaps_ms, reference, durations_s=None, speed=1.0, lora=True, align=False, seeds=None, **_ignored):
        self.calls.append(reference.start_s)
        self.speeds.append(speed)
        self.requests.append({"spans": list(spans), "align": align})
        self.refs.append(reference)
        self.pins.append(durations_s)
        mains = self.make(len(self.calls) - 1, reference)[:len(spans)]
        out, words = [], []
        for index, audio in enumerate(mains):
            before = " ".join(spans[index - 1].split()[:-1]) if index > 0 and align and self.aligns else (spans[index - 1] if index > 0 else "")      # the span before, without the word the service speaks after it
            led = index > 0 and bool(_sentences(spans[index])) and bool(_sentences(before)) and _sentences(spans[index])[0] == _sentences(before)[-1]
            lead_here = next((t for t in self.lead_texts if spans[index].startswith(t + " ")), None)
            led = led or lead_here is not None
            if led:
                audio = np.concatenate([np.zeros(int(0.1 * RATE), dtype=np.float32), _tone(180, 1.0, 7), _quiet(0.25), audio[int(0.1 * RATE):]])
            count = len(spans[index].split())
            n_lead = (len(lead_here.split()) if lead_here else len(_sentences(spans[index])[0].split())) if led else 0
            follow = align and self.aligns and (index + 1 < len(mains) or spans[index].split()[-1:] == [ot.TRAILING_FOLLOW])                     # the service speaks the first word of the next span after this one (the last span of a unit gets a plain word): a quarter second of quiet, then 0.4 s
            seconds = len(audio) / RATE
            spread = _spread(n_lead, 0.1, 1.1) + _spread(count - n_lead - (1 if follow else 0), 1.35 if led else 0.1, seconds - 0.1)
            if follow:
                audio = np.concatenate([audio[: len(audio) - int(0.1 * RATE)], _quiet(0.25), _tone(200, 0.4, 9), np.zeros(int(0.1 * RATE), dtype=np.float32)])
                spread += [{"start": seconds - 0.1 + 0.25, "end": seconds - 0.1 + 0.65, "score": 0.9}]
            out.append(audio)
            words.append(spread)
        out += [_span_audio(seconds=1.0) for _ in spans[len(mains):]]                          # the leads, each alone
        answer = _answer(out, [0] * (len(out) - 1))
        if align and self.aligns:
            answer["words"] = words + [None] * (len(out) - len(words))
            answer["aligned"] = True
        return answer


GROUP = {"group_id": "u", "speaker_id": "SPEAKER_00", "start_ms": 0, "source_end_ms": 40000, "source_span_ms": 40000, "parts": [{"type": "text", "segment_id": "s", "text": "Sawubona baba."}]}


def _backend(tmp_path, client):
    return ot.OmniVoiceTTSBackend(client, banks={"job": _bank(tmp_path)})


def test_the_voice_speaks_at_the_reference_pace_with_nothing_pinned_stretched_or_cut(tmp_path):
    assert ot.DEFAULT_SPEED == 1.0
    client = ScriptedClient(lambda call, ref: [_span_audio()])
    audio, rate, answer, report, reference = _backend(tmp_path, client).speak(GROUP, ["Sawubona baba."], [], "job")
    assert len(client.calls) == 1 and reference.start_s >= 1.0 and report["takes"] == 1         # a clean first take is the only one needed
    assert abs(len(audio) / rate - 3.2) < 0.2                                                     # what the model produced, pads included (the unit end keeps the word's decay up to its own cut, found from the signal and not the aligner's edge: the fake aligner's edges are 0.1 s off its audio)


def test_each_span_is_the_best_of_the_takes_not_the_best_whole_take(tmp_path):
    # take 0 spikes in span 0, take 1 spikes in span 1, take 2 spikes in both: the best of each span comes from takes 1 and 0
    plan = {0: (True, False), 1: (False, True), 2: (True, True)}
    client = ScriptedClient(lambda call, ref: [_span_audio(spike=plan[call][0]), _span_audio(spike=plan[call][1])])
    backend = _backend(tmp_path, client)
    backend.nameless_draws = 3                                                                                              # the Studio makes one draw where there are no names; three here, to test the choice between them
    audio, rate, answer, report, reference = backend.speak(GROUP, ["One.", "Two."], [150], "job", all_takes=True)
    assert len(client.calls) == 3 and report["picked"] == [1, 0]
    assert all(s["onset_ratio"] < 1.6 for s in report["spans"])
    assert len(answer["span_starts_s"]) == 2 and answer["span_starts_s"][0] == 0.0 and answer["span_starts_s"][1] > 3.0


def _words_for():
    return _sentence(0.0, 26, 0.32) + _sentence(10.0, 26, 0.31) + _sentence(20.0, 26, 0.33)


def test_the_join_between_two_spans_is_room_tone_not_digital_zero_and_far_under_the_speech(tmp_path):
    rng = np.random.default_rng(3)
    source = np.concatenate([0.2 * np.sin(2 * np.pi * 150 * np.arange(RATE * 20) / RATE) * 0.8, 0.002 * rng.standard_normal(RATE * 5)]).astype(np.float32)
    path = tmp_path / "src.wav"
    sf.write(str(path), source, RATE, subtype="PCM_16")
    bank = ot.ReferenceBank(_words_for(), {"AZURE_1": "SPEAKER_00"}, path, cache_dir=tmp_path / "cache")
    backend = ot.OmniVoiceTTSBackend(ScriptedClient(lambda call, ref: [_span_audio(), _span_audio()]), banks={"job": bank})
    audio, rate, answer, report, reference = backend.speak(GROUP, ["One.", "Two."], [150], "job")
    next_start = answer["span_starts_s"][1]
    between = audio[int(2.5 * rate): int(next_start * rate)]                                          # from inside the first span's speech to the start of the second
    assert np.abs(between).max() > 0 and (np.abs(between[int(0.5 * rate):]) < 1e-7).mean() < 0.05    # no exact zeros left in the join
    speech_rms = np.sqrt((audio[int(1.0 * rate): int(2.0 * rate)] ** 2).mean())
    window = int(0.05 * rate)
    floor = min(np.sqrt((between[i:i + window] ** 2).mean()) for i in range(0, len(between) - window, window))
    assert 20 * np.log10(floor / speech_rms) < -25                                                    # and the join is a floor, far under the speech
    assert (tmp_path / "cache" / "room_tone.npz").is_file()


def test_a_run_makes_one_take_and_never_a_second_one_on_its_own_the_studio_makes_the_draws_by_hand(tmp_path):
    bank = _bank(tmp_path)
    slow = min(bank._candidates, key=lambda c: c["wps"])
    bank._score = lambda c: 10.0 if c is slow else 0.0                                                 # the slow clip ranks first
    client = ScriptedClient(lambda call, ref: [_span_audio(gap_s=1.0)] if ref.start_s < 1.0 else [_span_audio()])
    backend = ot.OmniVoiceTTSBackend(client, banks={"job": bank})
    audio, rate, answer, report, reference = backend.speak(GROUP, ["Sawubona baba."], [], "job")
    assert len(client.calls) == 1 and report["takes"] == 1 and "fell_back_to_next_reference" not in report            # a gappy take is not redone, with another take or another reference
    taken: list = []
    client.calls.clear()
    backend.speak(GROUP, ["Sawubona baba."], [], "job", takes_out=taken, all_takes=True)
    assert len(client.calls) == 1 and len(taken[0]) == 1                                               # the Studio makes one draw where a unit has no names: the draws are of the names
    client.calls.clear()
    backend.nameless_draws = 3
    taken.clear()
    backend.speak(GROUP, ["Sawubona baba."], [], "job", takes_out=taken, all_takes=True)
    assert len(client.calls) == 3 and len(taken[0]) == 3


def test_a_pitch_spike_at_the_start_and_quiet_stretches_are_what_a_span_is_scored_on():
    from mathula_tv import voice_takes as vt

    clean, spiked = _span_audio(), _span_audio(spike=True)
    assert vt.onset_ratio(vt.trim_zero_pads(clean)[0], RATE) < 1.3 and vt.onset_ratio(vt.trim_zero_pads(spiked)[0], RATE) > 1.6
    assert vt.score_span(vt.trim_zero_pads(spiked)[0], RATE)["score"] > vt.score_span(vt.trim_zero_pads(clean)[0], RATE)["score"] + 0.5
    assert vt.quiet_seconds(vt.trim_zero_pads(_span_audio(gap_s=0.8))[0], RATE) > 0.6 and vt.quiet_seconds(vt.trim_zero_pads(clean)[0], RATE) == 0.0
    core, lead, tail = vt.trim_zero_pads(clean)
    assert lead == int(0.1 * RATE) and tail == int(0.1 * RATE) and len(core) == len(clean) - lead - tail


def test_room_tone_is_the_sources_quietest_non_silent_stretch_and_is_filled_under_the_speech_level(tmp_path):
    from mathula_tv import room_tone as rt

    rng = np.random.default_rng(1)
    speech = 0.2 * np.sin(2 * np.pi * 150 * np.arange(RATE * 10) / RATE)
    source = np.concatenate([speech, 0.003 * rng.standard_normal(RATE * 3), speech]).astype(np.float32)
    path = tmp_path / "s.wav"
    sf.write(str(path), source, RATE, subtype="PCM_16")
    tone, delta = rt.find_room_tone(path)
    assert len(tone) == int(rt.SYNTH_S * rt.RATE) and rt.MIN_DELTA_DB <= delta <= 60.0 and np.sqrt((tone ** 2).mean()) < 0.01          # steady noise of the floor's colour, not a copy of it
    filled = rt.fill(RATE * 2, tone, delta, speech_db=-14.0)
    assert len(filled) == RATE * 2 and abs(20 * np.log10(np.sqrt((filled[2000:-2000] ** 2).mean())) - (-14.0 - delta)) < 1.5
    assert abs(filled[0]) < 1e-3 and np.abs(rt.fill(RATE, np.zeros(RATE, dtype=np.float32), 40.0, -14.0)).max() == 0.0      # faded in; a source with no floor gives silence, not noise


def test_internal_silence_is_measured_and_the_lead_in_and_tail_are_not_counted():
    audio = np.concatenate([_quiet(0.5), _speech(1.0), _quiet(0.9), _speech(1.0, 1), _quiet(0.5)])
    assert abs(internal_silence_s(audio, RATE) - 0.9) < 0.05 and len(silent_runs(audio, RATE)) == 1
    assert internal_silence_s(_speech(3.0), RATE) == 0.0


def test_a_reference_clip_is_cut_in_the_quiet_between_words_and_not_through_the_speech(tmp_path):
    rate = 24000
    t = np.arange(rate * 12) / rate
    tone = 0.2 * np.sin(2 * np.pi * 180 * t)
    for a, b in ((3.0, 3.35), (9.0, 9.4)):                                    # the real silences between words
        tone[int(a * rate): int(b * rate)] = 0.0005
    path = tmp_path / "s.wav"
    sf.write(str(path), tone.astype(np.float32), rate, subtype="PCM_16")
    words = [{"text": f"w{i}.", "start": 3.4 + i * 0.9, "end": 3.4 + i * 0.9 + 0.8, "raw_speaker": "AZURE_1", "confidence": 0.9, "overlap": False} for i in range(7)]
    bank = ot.ReferenceBank(words, {"AZURE_1": "SPEAKER_00"}, path, cache_dir=tmp_path / "cache")
    # the recogniser put the clip's start 0.12 s too late (inside the speech) and its end 0.1 s too early
    start, end = bank.snap(3.5, 8.9, 3.0, 9.4)
    assert 3.0 <= start <= 3.4 and 9.0 <= end <= 9.4                          # both edges now sit in a silence
    assert bank.snap(5.0, 6.0, 4.8, 6.2) == (5.0, 6.0)                         # no quieter place beside it: left where it was


def test_the_last_sentence_of_the_span_before_leads_the_next_one_and_is_cut_off_at_the_quiet_after_it():
    from mathula_tv import voice_takes as vt

    assert vt.lead_sentence("Okokuqala kuhle. Sanibonani ekuseni kuwe Ayanda.") == "Sanibonani ekuseni kuwe Ayanda."
    assert vt.lead_sentence("x" * 300 + ".") is None and vt.lead_sentence("") is None
    # a generation that says the lead for 1 s, is quiet for 0.25 s, then says the new text for 3 s
    core = np.concatenate([_tone(180, 1.0, 1), _quiet(0.25), _tone(190, 3.0, 2)])
    start_s, end_s = vt.active_extent(core, RATE)
    assert start_s < 0.05 and abs(end_s - 4.25) < 0.05
    cut, found = vt.find_cut(core, RATE, 1.1)                                                   # the lead took about a second on its own
    assert found and 1.0 <= cut <= 1.25
    no_valley = _tone(180, 4.0, 3)
    cut2, found2 = vt.find_cut(no_valley, RATE, 1.0)
    assert not found2


def test_a_service_that_does_not_align_is_asked_for_each_lead_alone_and_the_repeat_is_cut_by_warping(tmp_path):
    client = ScriptedClient(lambda call, ref: [_span_audio(), _span_audio()], aligns=False)
    backend = _backend(tmp_path, client)
    audio, rate, answer, report, reference = backend.speak(GROUP, ["Okokuqala kuhle. Siyabonga baba.", "Kunjalo nje."], [150], "job")
    assert client.requests[0]["align"] is True and len(client.requests[0]["spans"]) == 2                  # first it asks the new way
    assert client.requests[1]["spans"] == ["Okokuqala kuhle. Siyabonga baba.", "Siyabonga baba. Kunjalo nje.", "Siyabonga baba."] and client.requests[1]["align"] is False
    assert backend.service_aligns is False and all(not r["align"] for r in client.requests[2:])           # and does not try again
    note = report["overlap"][0]
    assert note["by"] == "warp" and note["found"] is True and note["lead_s"] > 0.8 and 1.0 < note["cut_s"] < 1.5
    assert 3.0 < answer["span_ms"][1] / 1000.0 < 3.5                                                   # what is left of span 1 is its own text (about 3.2 s), the repeated second and a half is gone
    assert report["spans"][1]["uncertain_cut"] is False


def test_with_word_times_one_request_carries_every_span_and_the_cut_is_between_the_last_lead_word_and_the_first_new_one(tmp_path):
    client = ScriptedClient(lambda call, ref: [_span_audio(), _span_audio()])
    backend = _backend(tmp_path, client)
    audio, rate, answer, report, reference = backend.speak(GROUP, ["Okokuqala kuhle. Siyabonga baba.", "Kunjalo nje."], [150], "job")
    assert client.requests[0] == {"spans": ["Okokuqala kuhle. Siyabonga baba. Kunjalo", "Siyabonga baba. Kunjalo nje. " + ot.TRAILING_FOLLOW], "align": True}          # no lead spoken alone: one request, two spans, the first followed by the first word of the second, the last by a plain word
    assert all(r["align"] for r in client.requests) and backend.service_aligns is True
    note = report["overlap"][0]
    assert note["by"] == "words" and 0.9 < note["lead_end_s"] < 1.0 and 1.2 < note["new_start_s"] < 1.3 and 0.95 < note["cut_s"] < 1.3          # seconds into the span without the model's own 0.1 s of padding
    assert 3.0 < answer["span_ms"][1] / 1000.0 < 3.5 and report["spans"][1]["uncertain_cut"] is False


def test_the_first_word_of_the_next_span_is_spoken_after_a_span_and_cut_off_so_its_last_word_is_not_the_end_of_the_generation(tmp_path):
    client = ScriptedClient(lambda call, ref: [_span_audio(), _span_audio()])
    audio, rate, answer, report, reference = _backend(tmp_path, client).speak(GROUP, ["Okokuqala kuhle. Siyabonga baba.", "Kunjalo nje."], [150], "job")
    tail = report["tails"][0]
    assert tail["tail_by"] in ("words", "signal") and tail["cut_check"] == "ok" and tail["tail_word_end_s"] < tail["tail_next_start_s"] and tail["tail_cut_s"] <= tail["tail_word_end_s"] + 0.12 + 1e-6
    assert tail["tail_cut_s"] >= tail["tail_word_end_s"] + 0.03 - 1e-6                      # the word keeps its own decay
    assert answer["span_ms"][0] / 1000.0 < 3.4                                              # the 0.65 s the service spoke for the next span's first word is not in the audio
    last = client.requests[0]["spans"]
    assert last[0].split()[-1] == "Kunjalo" and last[1].split()[-1] == ot.TRAILING_FOLLOW              # the last span of the unit is followed by a plain word: the model does not end on its last word


def test_a_next_span_that_starts_with_a_vowel_is_not_the_word_spoken_after_a_span_because_it_runs_into_the_last_word(tmp_path):
    """ne-ActionSA | Enye: the aligner put Enye's start before ActionSA's end, there was no quiet to cut in, and the dub said 'Action S A A' (job 0352ced5)."""
    assert ot._follow_word("Enye yezinto.") == ot.TRAILING_FOLLOW and ot._follow_word("Asiyona ukuthi.") == ot.TRAILING_FOLLOW and ot._follow_word("“Ubaba wathi.") == ot.TRAILING_FOLLOW
    assert ot._follow_word("Kunjalo nje.") == "Kunjalo" and ot._follow_word("Ngemva kwalokho.") == "Ngemva" and ot._follow_word("1994 kwaba.") is None
    client = ScriptedClient(lambda call, ref: [_span_audio(), _span_audio()])
    _backend(tmp_path, client).speak(GROUP, ["Okokuqala kuhle. Siyabonga baba.", "Enye nje."], [150], "job")
    assert client.requests[0]["spans"][0].split()[-1] == ot.TRAILING_FOLLOW


def test_a_span_whose_words_are_missing_is_asked_again_the_old_way_for_that_take_only(tmp_path):
    class Flaky(ScriptedClient):
        def synthesize(self, **kw):
            reply = super().synthesize(**kw)
            if kw.get("align") and len(self.requests) == 1:
                reply["words"][1] = None                                                                # the aligner failed on span 1 of the first request
            return reply

    client = Flaky(lambda call, ref: [_span_audio(), _span_audio()])
    backend = _backend(tmp_path, client)
    backend.speak(GROUP, ["Okokuqala kuhle. Siyabonga baba.", "Kunjalo nje."], [150], "job")
    assert client.requests[1]["align"] is False and len(client.requests[1]["spans"]) == 3
    assert backend.service_aligns is True                                                                   # one span without words does not make the service a non-aligning one


def test_the_silence_between_two_cut_spans_is_the_voices_own_gap_or_the_longer_planned_pause(tmp_path):
    client = ScriptedClient(lambda call, ref: [_span_audio(), _span_audio()])
    for gap in (700, 150, -200):
        audio, rate, answer, report, reference = _backend(tmp_path, client).speak(GROUP, ["Okokuqala kuhle. Siyabonga baba.", "Kunjalo nje."], [gap], "job")
        note = report["silences"][0]
        planned = max(0.0, 0.2 + gap / 1000.0)
        assert 0.2 < note["natural_gap_s"] < 0.5                                              # the fake service puts the next span's first word about a quarter second after the last
        assert abs(note["target_silence_s"] - max(planned, note["natural_gap_s"])) < 1e-6
        assert abs(note["silence_s"] - note["target_silence_s"]) < 0.002                       # the cuts' own quiet and the room tone make up exactly that
        assert note["kept_tail_s"] >= 0.03 - 1e-6 and note["kept_head_s"] >= 0.03 - 1e-6      # neither word loses its edge


def test_a_zulu_prefix_is_written_apart_from_a_name_the_source_says_and_nothing_else_is_touched():
    names = {"phineas", "manyama"}
    assert ot.separate_name_prefixes("ngowayengu-Superintendent we-JMPD uPhineas Manyama, osolwa", names) == "ngowayengu-Superintendent we-JMPD u-Phineas Manyama, osolwa"
    assert ot.separate_name_prefixes("Ngithe kaManyama uyaphuma", names) == "Ngithe ka-Manyama uyaphuma"
    assert ot.separate_name_prefixes("yoMnyango wamaPhoyisa noSolwa", names) == "yoMnyango wamaPhoyisa noSolwa"          # not names the source says: untouched
    assert ot.separate_name_prefixes("uPhineas", set()) == "uPhineas" and ot.separate_name_prefixes("u-Phineas Phineas", names) == "u-Phineas Phineas"


def _bank_with_a_name(tmp_path):
    bank = _bank(tmp_path)
    for w in bank.words:
        if 10.0 <= float(w["start"]) < 20.0 and w["text"] in ("w5", "w6"):
            w["text"] = "Phineas" if w["text"] == "w5" else "Manyama,"
    bank._candidates = bank._build(bank.words, {"AZURE_1": "SPEAKER_00"})
    return bank


def test_the_speakers_own_names_are_cut_from_the_source_and_put_in_front_of_the_reference_three_times(tmp_path):
    bank = _bank_with_a_name(tmp_path)
    primer = bank.primer_for("SPEAKER_00", 0.0, 40.0, "Siyabonga uPhineas Manyama ukhulumile.")
    assert primer["names"] == ["manyama", "phineas"] and primer["reps"] == 3
    assert [t for t, _, _ in primer["snippets"]] == ["Phineas Manyama"]                       # the two names are one run of the source, cut once, written as the dub writes them
    base = bank.as_reference(bank.ranked("SPEAKER_00", 0, 40000)[0])
    primed = bank.primed(base, primer)
    assert primed.text == "Phineas Manyama " * 3 + base.text                                  # names first, then the fluent clip, the transcript matching
    assert primed.seconds > base.seconds + 3 * primer["snippets"][0][2] - 0.01
    assert bank.primer_for("SPEAKER_00", 0.0, 40.0, "Sawubona baba.") is None and bank.primed(base, None) is base
    assert bank.primer_for("SPEAKER_01", 0.0, 40.0, "uPhineas") is None                       # another speaker's names are not this voice's


def test_the_draw_with_the_clearest_names_is_kept_where_the_aligner_can_say_and_the_longest_name_otherwise():
    draws = [{"name_s": 1.02, "score": 0.0, "clarity": 0.30}, {"name_s": 0.70, "score": 0.0, "clarity": 0.18}, {"name_s": 0.74, "score": 0.0, "clarity": 0.39}]
    assert ot.pick_take(draws) == 2                                                                      # be-ActionSA: the longest (draw 1) was the bad one; the ear took the clearest
    assert ot.pick_take([{**d, "clarity": None} for d in draws]) == 0                                    # no letter confidence: the longest name, as before
    assert ot.pick_take([draws[0], {**draws[1], "clarity": None}, draws[2]]) == 0                        # one draw without it: the rule that every draw can be judged by
    said = lambda s: [{"text": "Phineas", "s": s, "words": [{"text": "Phineas", "s": s}]}]                  # noqa: E731
    long = [{"name_s": 1.0, "score": 0.0, "clarity": 0.5, "names": said(1.0)}, {"name_s": 1.0, "score": 0.0, "clarity": 0.5, "names": said(1.0)}, {"name_s": 2.4, "score": 0.0, "clarity": 0.9, "names": said(2.4)}]
    assert ot.pick_take(long) in (0, 1)                                                                   # a name said twice as long as the others is set aside however clear it reads
    assert ot.pick_take([{"name_s": 0.5, "score": 1.0, "clarity": 0.5}, {"name_s": 0.5, "score": 0.2, "clarity": 0.5}]) == 1                  # equal clarity and length: the least wrong audio


def test_a_name_carries_how_sure_the_aligner_is_of_its_letters_as_its_clarity():
    words = "kodwa be-ActionSA, sekuphele".split()
    times = [{"start": 0.0, "end": 0.3}, {"start": 0.4, "end": 1.2, "letters": [["b", 0.4, 0.9], ["e", 0.5, 0.9], ["a", 0.7, 0.1], ["c", 0.8, 0.1]]}, {"start": 1.3, "end": 1.8}]
    found = ot.name_lengths(words, times, ["actionsa"])
    assert found and found[0]["clarity"] == 0.5
    assert "clarity" not in ot.name_lengths(words, [times[0], {k: v for k, v in times[1].items() if k != "letters"}, times[2]], ["actionsa"])[0]


def test_a_draw_the_listener_committed_is_found_by_the_clip_as_the_studio_names_it_not_by_where_the_render_snaps_its_edges(tmp_path):
    from mathula_tv import draws as dr

    bank = _bank_with_a_name(tmp_path)
    raw = bank.ranked("SPEAKER_00", 0, 40000)[0]
    bank.snap = lambda start, end, prev_end, next_start, inward=0.08: (start + 0.05, end + 0.05)           # the render snaps the clip's edges to the quiet; the Studio stamps a commit with the raw ones
    spans = ["Siyabonga uPhineas Manyama ukhulumile."]
    dr.commit(tmp_path, spans[0], raw["start"], raw["end"], 0, take=1)
    client = ScriptedClient(lambda call, ref: [_span_audio(), _span_audio(), _span_audio()])
    backend = ot.OmniVoiceTTSBackend(client, banks={str(tmp_path): bank})
    report = backend.speak(GROUP, spans, [], str(tmp_path))[3]
    assert report["picked"] == [1]                                                                     # draw 2 was committed: the render keeps it, whatever it would have chosen


def _fake_aligner_for(bank, a, tail_extra_s=0.25):
    """An aligner that finds each word where the recogniser has it, except that the last word of the name runs ``tail_extra_s`` longer (the recogniser's edge cut its end off)."""
    lo = max(0, a - ot.PRIMER_ALIGN_CONTEXT)
    t0 = max(0.0, float(bank.words[lo]["start"]) - 0.1)

    def aligner(text, audio, rate):
        out = []
        for k, _ in enumerate(text.split()):
            w = bank.words[lo + k]
            out.append({"start": float(w["start"]) - t0, "end": float(w["end"]) - t0 + (tail_extra_s if k == a - lo + 1 else 0.0), "score": 0.9})
        return out

    return aligner


def test_the_primer_is_cut_at_the_edges_the_aligner_finds_for_the_name_and_falls_back_to_the_recognisers_when_it_cannot(tmp_path):
    bank = _bank_with_a_name(tmp_path)
    a = next(i for i, w in enumerate(bank.words) if w["text"] == "Phineas")
    plain = bank.primer_for("SPEAKER_00", 0.0, 40.0, "Siyabonga uPhineas Manyama ukhulumile.")
    bank.aligner = _fake_aligner_for(bank, a)
    aligned = bank.primer_for("SPEAKER_00", 0.0, 40.0, "Siyabonga uPhineas Manyama ukhulumile.")
    gain = aligned["snippets"][0][2] - plain["snippets"][0][2]
    assert abs(gain - (0.25 + ot.PRIMER_ALIGN_TAIL_S + ot.PRIMER_ALIGN_LEAD_S)) < 0.03                      # the name's lost last quarter second is back, with the little kept either side
    assert bank.primer_for("SPEAKER_00", 0.0, 40.0, "Siyabonga uPhineas Manyama ukhulumile.", aligned=False)["snippets"][0][2] == plain["snippets"][0][2]      # the switch
    for broken in (lambda text, audio, rate: 1 / 0, lambda text, audio, rate: [None] * len(text.split()), lambda text, audio, rate: [{"start": 0.0, "end": 9.0, "score": 1.0}] * len(text.split()), lambda text, audio, rate: []):
        bank.aligner = broken
        assert bank.primer_for("SPEAKER_00", 0.0, 40.0, "Siyabonga uPhineas Manyama ukhulumile.")["snippets"][0][2] == plain["snippets"][0][2]          # an error, no word, an implausible length or a wrong count: the recogniser's edges


def test_the_source_aligner_is_the_services_own_module_and_the_two_copies_are_the_same_file():
    root = Path(__file__).resolve().parents[1]
    own = (root / "src" / "mathula_tv" / "word_align.py").read_text(encoding="utf-8").splitlines()
    service = (root / "gcp" / "omnivoice_service" / "word_align.py").read_text(encoding="utf-8").splitlines()
    assert own == service


def test_the_primer_gives_way_to_the_budget_when_there_are_many_names(tmp_path):
    bank = _bank_with_a_name(tmp_path)
    import mathula_tv.omnivoice_tts as module
    old = module.PRIMER_MAX_S
    module.PRIMER_MAX_S = 1.0                                                                    # the snippet is about 0.6 s: three copies do not fit, two do not, one does
    try:
        primer = bank.primer_for("SPEAKER_00", 0.0, 40.0, "uPhineas Manyama")
    finally:
        module.PRIMER_MAX_S = old
    assert primer["reps"] == 1 and primer["seconds"] <= 1.0 + 1e-9


def test_a_span_with_names_is_spoken_at_the_fluent_clips_pace_and_again_with_the_names_at_the_pace_that_reference_gives(tmp_path):
    bank = _bank_with_a_name(tmp_path)
    lead = "Siyabonga uPhineas Manyama."
    client = ScriptedClient(lambda call, ref: [_span_audio(), _span_audio()], lead_texts=[lead])
    backend = ot.OmniVoiceTTSBackend(client, banks={"job": bank})
    spans = ["Okokuqala kuhle. " + lead, "Kunjalo nje."]
    audio, rate, answer, report, reference = backend.speak(GROUP, spans, [150], "job")
    base_text = bank.as_reference(bank.ranked("SPEAKER_00", 0, 40000)[0]).text
    assert client.refs[0].text == base_text and len(client.requests[0]["spans"]) == 2 and client.pins[0] is None          # first: every span at the fluent clip's pace
    assert client.refs[1].text.startswith("Phineas Manyama Phineas Manyama Phineas Manyama ") and client.refs[1].text.endswith(base_text)       # then the span with names, names first
    assert len(client.requests[1]["spans"]) == 1 and client.requests[1]["spans"][0].startswith("Okokuqala kuhle. ") and client.pins[1] is None          # not pinned: pinning to the fluent length squeezed the short syllable in front of a name (prod-125 1:01)
    assert report["primers"][0]["names"] == ["manyama", "phineas"] and report["primers"][1] is None
    assert len(answer["span_starts_s"]) == 2 and answer["span_starts_s"][1] > answer["span_starts_s"][0] + 2.0       # both spans, in order
    assert report["overlap"][0]["by"] == "words"                                                # the cut still found the lead by the service's word times


def test_the_free_estimate_is_the_fluent_clips_pace_whatever_names_a_span_carries(tmp_path):
    from mathula_tv import omnivoice_duration as od

    spans = ["Okokuqala uPhineas Manyama kuhle ngempela.", "Kunjalo nje kuhle ngempela."]
    bank = _bank_with_a_name(tmp_path)
    backend = ot.OmniVoiceTTSBackend(ScriptedClient(lambda call, ref: [_span_audio()]), banks={"job": bank})
    backend.plan = lambda group, voice, root: (spans, [150])
    reference = bank.pick("SPEAKER_00", 0, 40000)
    assert abs(backend.estimate_seconds(GROUP, {}, "job") - od.estimate_seconds(spans, [150], reference.text, reference.seconds, backend.speed)) < 1e-9


def test_a_name_said_again_later_is_cut_once_and_names_are_dropped_before_copies_are(tmp_path):
    bank = _bank_with_a_name(tmp_path)
    for w in bank.words:
        if 20.0 <= float(w["start"]) < 30.0 and w["text"] in ("w5", "w9", "w12"):
            w["text"] = {"w5": "manyama", "w9": "Solwa", "w12": "Madlanga"}[w["text"]]
    primer = bank.primer_for("SPEAKER_00", 0.0, 40.0, "uPhineas Manyama noSolwa noMadlanga")
    texts = [t for t, _, _ in primer["snippets"]]
    assert sum(1 for t in texts if "manyama" in t.lower()) == 1                                    # not once per mention
    import mathula_tv.omnivoice_tts as module
    old = module.PRIMER_MAX_S
    module.PRIMER_MAX_S = 3.2                                                                      # room for three copies of one short run, not of everything
    try:
        tight = bank.primer_for("SPEAKER_00", 0.0, 40.0, "uPhineas Manyama noSolwa noMadlanga")
    finally:
        module.PRIMER_MAX_S = old
    assert tight["reps"] == 3 and len(tight["snippets"]) < len(texts)                              # the copies stay at three, a name went


def test_a_year_or_figure_after_a_zulu_prefix_is_one_run_said_as_the_speaker_says_it(tmp_path):
    assert ot.ReferenceBank.dub_name_runs("kwaze kwaba ngo-nineteen-ninety-four.") == [["nineteen", "ninety", "four"]]          # all of it, not its last word
    assert ot.ReferenceBank.dub_name_runs("eminyakeni engu-sixty-seven yami") == [["sixty", "seven"]]
    assert ot.ReferenceBank.dub_name_runs("iqembu elineminyaka engu-seeks,") == [["six"]]                                      # the dub's respelling is the plain number
    assert ot.name_runs("kwaba ngo-nineteen-ninety-four yami engu-seeks".split(), ["four", "six"]) == [(1, 1), (3, 3)]
    assert ot.numeral_words("1994,") == "nineteen ninety four" and ot.numeral_words("67") == "sixty seven" and ot.numeral_words("2024") == "twenty twenty four" and ot.numeral_words("1905") == "nineteen oh five" and ot.numeral_words("Moya") == "Moya"
    bank = _bank(tmp_path)
    for w in bank.words:                                                                          # the recogniser wrote the year as one numeral; elsewhere the speaker says "for" and "even"
        if 10.0 <= float(w["start"]) < 20.0 and w["text"] == "w5":
            w["text"] = "1994"
        if 10.0 <= float(w["start"]) < 20.0 and w["text"] == "w9":
            w["text"] = "for"
    bank._candidates = bank._build(bank.words, {"AZURE_1": "SPEAKER_00"})
    found = bank.name_matches("SPEAKER_00", 0.0, 40.0, "Saphila kwaze kwaba ngo-nineteen-ninety-four, bonke")
    assert [m["text"] for m in found] == ["nineteen ninety four"] and found[0]["source_text"] == "1994"
    assert bank.name_matches("SPEAKER_00", 0.0, 40.0, "kwaba ngo-four") == []                      # the word "for" is not the number four


def test_a_name_the_aligner_cannot_hear_in_the_speakers_saying_is_left_to_the_dictionary(tmp_path):
    bank = _bank_with_a_name(tmp_path)
    a = next(i for i, w in enumerate(bank.words) if w["text"] == "Phineas")
    base = _fake_aligner_for(bank, a)

    def aligner_with(confidence):
        def aligner(text, audio, rate):
            return [{**w, "letters": [[ch, w["start"] + 0.05 * k, confidence] for k, ch in enumerate("abc")]} for w in base(text, audio, rate)]
        return aligner

    text = "Siyabonga uPhineas Manyama ukhulumile."
    assert bank.name_matches("SPEAKER_00", 0.0, 40.0, text) and bank.source_clarity(a, a + 1, "Phineas Manyama") is None          # no aligner: nothing is dropped
    bank.aligner = aligner_with(0.02)                                                                          # mumbled: the aligner finds almost none of its letters
    assert bank.name_matches("SPEAKER_00", 0.0, 40.0, text) == [] and bank.primer_for("SPEAKER_00", 0.0, 40.0, text) is None
    bank._clarity.clear()
    bank.aligner = aligner_with(0.6)
    assert [m["text"] for m in bank.name_matches("SPEAKER_00", 0.0, 40.0, text)] == ["Phineas Manyama"]
    bank._clarity.clear()
    bank.aligner, bank.min_clarity = aligner_with(0.02), 0.0                                                   # the floor off: every name the speaker says is primed
    assert bank.name_matches("SPEAKER_00", 0.0, 40.0, text)


def test_every_name_of_a_sentence_is_primed_alone_with_room_for_all_its_copies():
    snippets = [("Nasiphi Moya", b"a", 0.9), ("ActionSA", b"b", 0.8), ("nineteen ninety four", b"c", 1.1), ("Afrika", b"d", 0.6)]
    primer = {"names": ["actionsa", "moya", "nasiphi"], "snippets": snippets[:2], "reps": 2, "seconds": 5.0, "pool": snippets, "pool_names": sorted(ot._primer_words(snippets))}
    assert ot.primer_names(primer) == sorted({"nasiphi", "moya", "actionsa", "nineteen", "ninety", "four", "afrika"})          # the names beyond what one primer could hold are names too
    moya = ot.narrow_primer(primer, {"udr", "dr", "nasiphi", "moya"})
    assert moya["names"] == ["moya", "nasiphi"] and [s[0] for s in moya["snippets"]] == ["Nasiphi Moya"] and moya["reps"] == 3          # three whole copies of one name, where the span's primer had room for two
    year = ot.narrow_primer(primer, {"ngo", "nineteen", "ninety", "four"})
    assert [s[0] for s in year["snippets"]] == ["nineteen ninety four"] and year["reps"] == 3
    assert ot.narrow_primer(primer, {"moya"}) is None and ot.narrow_primer(primer, {"kwaba"}) is None          # half a name is not a name
    both = ot.narrow_primer(primer, {"nasiphi", "moya", "actionsa"})                                          # names that touch share a stretch, and so a primer
    assert [s[0] for s in both["snippets"]] == ["Nasiphi Moya", "ActionSA"]


def test_a_name_is_found_by_how_it_sounds_when_the_recogniser_spelt_it_differently(tmp_path):
    bank = _bank(tmp_path)
    for w in bank.words:                                                                          # the source says "Kanima Panga"; the dub writes Canny Maphanga
        if 10.0 <= float(w["start"]) < 20.0 and w["text"] in ("w5", "w6"):
            w["text"] = "Kanima" if w["text"] == "w5" else "Panga,"
    bank._candidates = bank._build(bank.words, {"AZURE_1": "SPEAKER_00"})
    matches = bank.name_matches("SPEAKER_00", 0.0, 40.0, "nentatheli ephezulu uCanny Maphanga, bobabili")
    assert [m["text"] for m in matches] == ["Canny Maphanga"] and matches[0]["source_text"] == "Kanima Panga," and matches[0]["similarity"] >= 0.8
    primer = bank.primer_for("SPEAKER_00", 0.0, 40.0, "uCanny Maphanga uyintatheli")
    assert [t for t, _, _ in primer["snippets"]] == ["Canny Maphanga"]                           # the audio of Kanima Panga, written as the dub writes the name
    assert bank.name_matches("SPEAKER_00", 0.0, 40.0, "Sawubona Mayelana ngalokhu") == []         # words the speaker did not say, however capitalised
    assert bank.name_matches("SPEAKER_01", 0.0, 40.0, "uCanny Maphanga") == []                    # not this voice's
    bank.known_names = [["Canny", "Maphanga"]]
    assert [m["text"] for m in bank.name_matches("SPEAKER_00", 0.0, 40.0, "Canny, sisalinde")] == ["Canny Maphanga"]     # her first name alone is her whole name
    assert ot.separate_name_prefixes("uCanny Maphanga uyintatheli", {"canny", "maphanga"}) == "u-Canny Maphanga uyintatheli"


def test_a_run_of_words_stretched_over_half_a_minute_is_not_a_reference_clip(tmp_path):
    stretched = [{"text": "South", "start": 0.2, "end": 10.0, "raw_speaker": "AZURE_1", "confidence": 0.9, "overlap": False},
                 {"text": "African", "start": 10.1, "end": 20.0, "raw_speaker": "AZURE_1", "confidence": 0.9, "overlap": False},
                 {"text": "Bureau.", "start": 20.1, "end": 29.1, "raw_speaker": "AZURE_1", "confidence": 0.9, "overlap": False}]
    assert ot.ReferenceBank._build(stretched, {"AZURE_1": "SPEAKER_00"}) == []                  # three words over 28.9 s: longer than any clip may be, and trimming stops at three words
    fine = [{"text": f"w{i}", "start": 40.0 + i * 0.4, "end": 40.0 + i * 0.4 + 0.35, "raw_speaker": "AZURE_1", "confidence": 0.9, "overlap": False} for i in range(15)]
    fine[-1]["text"] = "w14."
    clips = ot.ReferenceBank._build(stretched + fine, {"AZURE_1": "SPEAKER_00"})
    assert len(clips) == 1 and clips[0]["start"] == 40.0 and clips[0]["end"] - clips[0]["start"] <= ot.CLIP_MAX_S


def test_a_name_the_job_already_restored_is_found_by_its_restored_spelling_not_the_raw_guess(tmp_path):
    bank = _bank(tmp_path)
    for w in bank.words:                                                                          # the recogniser heard "kenny" alone; the job restored it to Canny in pass 1
        if 20.0 <= float(w["start"]) < 30.0 and w["text"] == "w5":
            w["text"] = "kenny"
    bank._candidates = bank._build(bank.words, {"AZURE_1": "SPEAKER_00"})
    assert bank.name_matches("SPEAKER_00", 0.0, 40.0, "Canny, sisalinde") == []                  # raw "kenny" is 0.8 like "Canny": under the bar for one word
    inside = sorted((w for w in bank.words if 20.0 <= float(w["start"]) < 30.0), key=lambda w: float(w["start"]))
    heard = " ".join(str(w["text"]) for w in inside)
    seg = {"start_ms": 20000, "end_ms": 29900, "changed": True, "source_text": heard.lower(), "restored_text": heard.replace("kenny", "Canny") + "."}
    assert bank.restore([seg]) == 1
    found = bank.name_matches("SPEAKER_00", 0.0, 40.0, "Canny, sisalinde")
    assert [m["text"] for m in found] == ["Canny"] and found[0]["source_text"] == "kenny" and found[0]["restored_text"] == "Canny"
    other = {"start_ms": 20000, "end_ms": 29900, "changed": True, "source_text": "not the same words at all", "restored_text": "Not the same words at all"}
    assert bank.restore([other]) == 0                                                              # words that do not line up one for one are left as heard


def test_a_name_the_recogniser_heard_as_two_words_and_pass_1_corrected_is_found_whole(tmp_path):
    # job fa2398a8: "bronco spread" for Bronkhorstspruit (pass 1 wrote it right); one heard word became one written word only, so the two-word saying was never restored and four units were not primed
    bank = _bank(tmp_path)
    inside = sorted((w for w in bank.words if 20.0 <= float(w["start"]) < 30.0), key=lambda w: float(w["start"]))
    k = next(i for i, w in enumerate(inside) if w["text"] == "w5")
    inside[k]["text"], inside[k + 1]["text"] = "bronco", "spread"
    bank._candidates = bank._build(bank.words, {"AZURE_1": "SPEAKER_00"})
    assert bank.name_matches("SPEAKER_00", 0.0, 40.0, "Bronkhorstspruit, sisalinde") == []                   # as heard, too far off to be the name
    heard = " ".join(str(w["text"]) for w in inside)
    seg = {"start_ms": 20000, "end_ms": 29900, "changed": True, "source_text": heard.lower(), "restored_text": heard.replace("bronco spread", "Bronkhorstspruit") + "."}
    assert bank.restore([seg]) == 1
    assert bank.absorbed_between("SPEAKER_00", 20.0, 30.0) and not bank.absorbed_between("SPEAKER_00", 0.0, 10.0)
    found = bank.name_matches("SPEAKER_00", 0.0, 40.0, "Bronkhorstspruit, sisalinde")
    assert [m["text"] for m in found] == ["Bronkhorstspruit"] and found[0]["source_text"] == "bronco spread"              # whole: the audio of both words, not "bronco" alone
    assert found[0]["last"] == found[0]["first"] + 1


def test_every_generation_is_seeded_from_what_it_says_so_the_same_unit_gives_the_same_audio_again(tmp_path):
    seen = []

    class Recording(ScriptedClient):
        def synthesize(self, **kw):
            seen.append((tuple(kw["spans"]), tuple(kw.get("seeds") or ()), kw.get("durations_s")))
            return super().synthesize(**kw)

    spans = ["Okokuqala kuhle. Siyabonga baba.", "Kunjalo nje."]
    for _ in range(2):
        client = Recording(lambda call, ref: [_span_audio(), _span_audio()])
        _backend(tmp_path, client).speak(GROUP, spans, [150], "job")
    half = len(seen) // 2
    assert half >= 1 and seen[:half] == seen[half:]                                            # two runs, the same requests with the same seeds
    first = seen[0]
    assert len(first[1]) == len(first[0]) and len(set(first[1])) == len(first[1])             # one seed for each span, and different ones
    assert ot.stable_seed("a", 0, "first", "1.00-2.00") == ot.stable_seed("a", 0, "first", "1.00-2.00") != ot.stable_seed("a", 1, "first", "1.00-2.00")     # another take is another draw


def test_a_spans_sentences_are_timed_from_the_word_times_without_the_lead_and_the_trailing_word():
    words = [{"start": 0.1, "end": 0.5}, {"start": 0.6, "end": 1.0},                  # the lead sentence, two words
             {"start": 1.5, "end": 1.9}, {"start": 2.0, "end": 2.6}, {"start": 3.1, "end": 3.5}, {"start": 3.6, "end": 4.2},      # the span: two sentences of two words
             {"start": 4.8, "end": 5.2}]                                              # the first word of the next span
    marks = ot.sentence_marks("Sawubona baba. Siyabonga kakhulu.", words, 2, 1.5)
    assert [m["start"] for m in marks] == [0.0, 1.6] and [m["end"] for m in marks] == [1.1, 2.7]       # seconds from the start of the audio kept, the lead's 1.5 s gone
    assert [m["chars"] for m in marks] == [len("Sawubona baba."), len("Siyabonga kakhulu.")]
    assert ot.sentence_marks("Sawubona.", None, 0, 0.0) == [] and ot.sentence_marks("", words, 0, 0.0) == []


def test_the_sources_sentences_are_its_timed_words_and_each_dub_sentence_is_matched_by_its_share_of_the_speech():
    source_words = [{"text": "Good", "start": 10.0, "end": 10.4, "raw_speaker": "A"}, {"text": "morning.", "start": 10.5, "end": 11.0, "raw_speaker": "A"},
                    {"text": "Tonight", "start": 12.0, "end": 12.6, "raw_speaker": "A"}, {"text": "we", "start": 12.7, "end": 12.9, "raw_speaker": "A"}, {"text": "go.", "start": 13.0, "end": 14.0, "raw_speaker": "A"},
                    {"text": "other", "start": 12.0, "end": 12.5, "raw_speaker": "B"}]
    theirs = ot.source_sentences(source_words, {"A": "SPEAKER_00", "B": "SPEAKER_01"}, "SPEAKER_00", 10.0, 15.0)
    assert theirs == [{"start": 0.0, "end": 1.0}, {"start": 2.0, "end": 4.0}]                      # the other speaker's words are not in it
    dub = [{"start": 0.0, "end": 2.0}, {"start": 2.5, "end": 8.0}]
    assert ot.match_source(dub, theirs) == [0, 1] and ot.match_source(dub, []) == [None, None]


def test_the_measurement_carries_the_sentences_the_voice_wrote_beside_its_audio(tmp_path):
    import json

    from mathula_tv.dub_workbench import Workbench

    audio = tmp_path / "unit.wav"
    (tmp_path / "unit.omnivoice.json").write_text(json.dumps({"natural": {"sentences": [{"n": 1, "text": "Sawubona baba.", "chars": 14, "dub_s": 1.1, "start_s": 0.1, "source_s": 0.9, "source_start_s": 0.0}]}}), encoding="utf-8")
    shown = Workbench._measured_sentences(audio)
    assert shown["sentences"] == [{"n": 1, "chars": 14, "dub_s": 1.1, "at_s": 0.1, "source_s": 0.9, "source_at_s": 0.0, "starts": "Sawubona baba."}] and "source_s" in shown["note"]
    assert Workbench._measured_sentences(tmp_path / "missing.wav") is None and Workbench._measured_sentences(None) is None


def test_a_name_the_speaker_says_is_protected_from_the_dictionarys_respelling_and_put_back_as_written():
    text = "ngowayengu-Superintendent we-JMPD uCanny Maphanga, ye-JMPD. Canny, JMPDs no Eric kuEric"
    protected, mapping = ot.protect_names(text, ["JMPD", "Canny", "Maphanga"])
    assert "JMPD" not in protected.replace("JMPDs", "") and "Canny" not in protected and "Maphanga" not in protected
    assert protected.startswith("ngowayengu-Superintendent we-Zqprot") and "uZqprot" in protected          # a Zulu prefix stays in front
    assert "JMPDs" in protected and "Eric" in protected                                                       # a longer word and a name that is not covered are left alone
    assert ot.restore_names(protected, mapping) == text
    assert ot.protect_names("nothing here", []) == ("nothing here", {})
    assert ot.ReferenceBank.dub_name_runs("wayengaphansi kwamaHawks, owanikwa") == [["Hawks"]]          # a name glued to a long Zulu prefix is still a name
    glued, glued_map = ot.protect_names("wayengaphansi kwamaHawks, ama-Hawks, Hawksbill", ["Hawks"])
    assert glued.count("Zqprot") == 2 and "Hawksbill" in glued          # a prefix of any length may be glued to the name; a longer word is not the name
    assert ot.restore_names(glued, glued_map) == "wayengaphansi kwamaHawks, ama-Hawks, Hawksbill"
    assert ot.decouple_names(ot.separate_name_prefixes("wayengaphansi kwamaHawks, owanikwa", {"hawks"}), {"hawks"}) == "wayengaphansi kwa-ma Hawks, owanikwa"          # glued, then apart: the name is the speaker's word


def test_plan_gives_the_dictionary_only_what_the_speaker_does_not_say(tmp_path):
    import mathula_tv.native_dub as native

    seen = []

    def respell(piece):                       # the text rules, stood in for by a respelling of every Hawks and every Canny: what a name the speaker says must be protected from
        seen.append(piece)
        return piece.replace("Hawks", "Hoks").replace("Canny", "Kheni").replace("Bridjit", "Brijit")

    old = native._native_dub_rules_only_text
    native._native_dub_rules_only_text = respell
    try:
        bank = _bank(tmp_path)
        for w in bank.words:
            if 10.0 <= float(w["start"]) < 20.0 and w["text"] in ("w5", "w6"):
                w["text"] = "Kanima" if w["text"] == "w5" else "Hawks"
        bank._candidates = bank._build(bank.words, {"AZURE_1": "SPEAKER_00"})
        backend = ot.OmniVoiceTTSBackend(ScriptedClient(lambda call, ref: [_span_audio()]), banks={"job": bank})
        group = {"group_id": "u", "speaker_id": "SPEAKER_00", "start_ms": 0, "source_end_ms": 40000, "source_span_ms": 40000,
                 "parts": [{"type": "text", "segment_id": "s", "text": "Sawubona ye-Hawks. Sibonga abase-Bridjit uCanny."}]}
        spans, _ = backend.plan(group, {"selected_voice": "x"}, "job")
    finally:
        native._native_dub_rules_only_text = old
    text = " ".join(spans)
    assert "ye-Hawks" in text and "Hoks" not in text                          # the speaker says Hawks in the source: no respelling
    assert "Brijit" in text                                                     # Bridjit is not said by the speaker here: the text rules read it
    assert "Zqprot" not in text and all("Zqprot" not in piece for piece in seen[:0]) and any("Zqprot" in piece for piece in seen)


def test_a_name_after_a_long_prefix_is_its_own_word_and_the_prefixs_last_syllable_is_set_apart():
    names = {"hawks", "superintendent", "brigitte", "tmpd", "chief"}
    assert ot.decouple_names("ozokhumbula ukuthi wayekwi-Hawks, owaphathiswa", names) == "ozokhumbula ukuthi waye-kwi Hawks, owaphathiswa"
    assert ot.decouple_names("ngowayengu-Superintendent we-JMPD abase-Brigitte nakwi-TMPD owayengu-Chief", names | {"jmpd"}) == "ngowaye-ngu Superintendent we-JMPD aba-se Brigitte na-kwi TMPD owaye-ngu Chief"
    assert ot.decouple_names("wayekwi-Hawks u-Canny ka-Manyama", {"canny", "manyama"}) == "wayekwi-Hawks u-Canny ka-Manyama"          # not a name the speaker says, and short prefixes stay
    assert ot.decouple_names("wayekwi-Hawks", set()) == "wayekwi-Hawks" and ot.decouple_names("kwi-Hawks", {"hawks"}) == "kwi-Hawks"


def test_the_silence_between_the_name_copies_makes_the_reference_the_pace_of_the_fluent_clip(tmp_path):
    import numpy as np

    bank = _bank_with_a_name(tmp_path)
    rate = ot.REFERENCE_RATE
    clip = np.zeros(int(8 * rate), dtype=np.float32)
    base = ot.Reference(wav=ot.wav_bytes(clip, rate), text="x" * 99 + " ", seconds=8.0, start_s=0.0, end_s=8.0, speaker="SPEAKER_00")          # 12.5 characters per second

    def seconds_with(name_text: str, name_seconds: float) -> float:
        piece = ot.wav_bytes(np.zeros(int(name_seconds * rate), dtype=np.float32), rate)
        primer = {"names": ["n"], "snippets": [(name_text, piece, name_seconds)], "reps": 3, "seconds": 3 * name_seconds}
        return bank.primed(base, primer).seconds

    fast = seconds_with("Phineas Manyama", 0.9)                   # 16 characters in 0.9 s: 18 per second, faster than the clip
    assert abs(fast - (8.0 + 3 * (16 / 12.5))) < 0.05              # each copy now takes 16 / 12.5 = 1.28 s, as the clip's pace says
    slow = seconds_with("Eric", 1.5)                                # 5 characters in 1.5 s: slower than the clip; it cannot be sped up
    assert abs(slow - (8.0 + 3 * (1.5 + ot.PRIMER_GAP_S))) < 0.05


def _names_unit(tmp_path, primed_seconds):
    bank = _bank_with_a_name(tmp_path)
    lead = "Siyabonga uPhineas Manyama."
    lengths = {0: [_span_audio(seconds=4.0), _span_audio(seconds=3.0)], 1: [_span_audio(seconds=primed_seconds)], 2: [_span_audio(seconds=4.0)]}
    client = ScriptedClient(lambda call, ref: lengths.get(call, [_span_audio(seconds=3.0)]), lead_texts=[lead])
    backend = ot.OmniVoiceTTSBackend(client, banks={"job": bank})
    backend.speak(GROUP, ["Okokuqala kuhle. " + lead, "Kunjalo nje."], [150], "job")
    return client


def test_a_span_the_names_made_faster_than_the_speaker_is_stretched_to_the_speakers_length(tmp_path):
    client = _names_unit(tmp_path, primed_seconds=3.0)                       # the fluent clip took 4.0 s; with the names the voice read it in 3.0
    assert client.pins[1] is None and client.pins[2] is not None and len(client.pins[2]) == 1
    assert client.pins[2][0] > 4.5                                             # asked again at the fluent length (4.0 s and the 1.25 s lead), longer than the 4.25 s the primed pass took


def test_a_span_the_names_made_slower_than_the_speaker_is_left_alone(tmp_path):
    client = _names_unit(tmp_path, primed_seconds=5.0)                       # slower than the 4.0 s of the fluent clip: pinning it down squeezed the syllable before a name
    assert len(client.calls) == 2 and client.pins[1] is None                   # the first pass and the one primed pass: nothing pinned


class _SeedClient(ScriptedClient):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.seed_log = []

    def synthesize(self, *, spans, seeds=None, **kw):
        self.seed_log.append(list(zip(spans, seeds or [])))
        return super().synthesize(spans=spans, seeds=seeds, **kw)


def _first_pass_seeds(tmp_path, marks=None, retakes=None):
    from mathula_tv import draws

    tmp_path.mkdir(parents=True, exist_ok=True)
    bank = _bank(tmp_path)
    client = _SeedClient(lambda call, ref: [_span_audio(), _span_audio()])
    backend = ot.OmniVoiceTTSBackend(client, banks={str(tmp_path): bank})
    spans = ["Okokuqala kuhle impela.", "Kunjalo nje yena."]
    ref = backend.reference_for(GROUP, tmp_path)
    for text, number, rs, re_ in (marks or []):
        draws.commit(tmp_path, text, rs if rs is not None else ref.start_s, re_ if re_ is not None else ref.end_s, number)
    backend.speak(GROUP, spans, [150], tmp_path, retakes=retakes)
    return [seed for _, seed in client.seed_log[0]][:2], spans                    # the first pass: one seed per span, in order


def test_an_approved_retake_changes_the_seed_of_that_sentence_only_and_a_mark_for_another_clip_is_ignored(tmp_path):
    plain, spans = _first_pass_seeds(tmp_path / "a")
    marked, _ = _first_pass_seeds(tmp_path / "b", marks=[(spans[0], 1, None, None)])
    assert marked[1] == plain[1] and marked[0] != plain[0]                      # only the marked sentence has another draw
    other_clip, _ = _first_pass_seeds(tmp_path / "c", marks=[(spans[0], 1, 1.0, 2.0)])
    assert other_clip == plain                                                  # made with another reference clip: no longer applies
    again, _ = _first_pass_seeds(tmp_path / "d", marks=[(spans[0], 1, None, None)])
    assert again == marked                                                      # the same mark gives the same draw every time
    tried, _ = _first_pass_seeds(tmp_path / "e", retakes={0: 1})
    assert tried == marked                                                      # trying retake 1 is the draw committing it keeps


def test_the_speakers_natural_pause_is_read_from_the_pauses_in_their_own_clips(tmp_path):
    rate = ot.REFERENCE_RATE
    speech = (np.sin(np.linspace(0, 3000, rate)) * 0.3).astype(np.float32)
    clip = np.concatenate([speech, np.zeros(int(0.4 * rate), dtype=np.float32), speech, np.zeros(int(0.4 * rate), dtype=np.float32), speech])          # two 0.4 s pauses
    bank = ot.ReferenceBank.__new__(ot.ReferenceBank)
    bank._candidates = [{"speaker": "S", "start": float(i * 10), "end": float(i * 10 + 5)} for i in range(6)] + [{"speaker": "T", "start": 100.0, "end": 105.0}]
    bank._clip = lambda start, end: ot.wav_bytes(clip, rate)
    pause = bank.natural_pause_s("S")
    assert pause is not None and 0.3 < pause < 0.5                      # twelve pauses of about 0.4 s
    assert bank.natural_pause_s("S", 75.0) == pause                      # all the pauses are the same length here
    assert bank.natural_pause_s("nobody") is None                       # no clips of that speaker


def test_a_full_stop_is_given_the_speakers_breath_even_when_the_voice_ran_the_next_sentence_straight_on(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    bank = _bank(tmp_path)
    bank.natural_pause_s = lambda speaker, percentile=95.0: 0.5 if percentile == 75.0 else None          # the speaker leaves about half a second
    client = ScriptedClient(lambda call, ref: [_span_audio(), _span_audio()])
    backend = ot.OmniVoiceTTSBackend(client, banks={str(tmp_path): bank})
    audio, rate, answer, report, reference = backend.speak(GROUP, ["Okokuqala kuhle impela.", "Kunjalo nje yena."], [-200], tmp_path)
    assert report["silences"] and report["silences"][0]["target_silence_s"] >= 0.5          # planned tight (-200 ms): the breath is the floor


def test_every_take_is_handed_out_and_a_committed_take_is_the_one_kept(tmp_path):
    from mathula_tv import draws

    tmp_path.mkdir(parents=True, exist_ok=True)
    bank = _bank(tmp_path)
    client = ScriptedClient(lambda call, ref: [_span_audio(), _span_audio()])
    backend = ot.OmniVoiceTTSBackend(client, banks={str(tmp_path): bank})
    backend.nameless_draws = 3
    spans = ["Okokuqala kuhle impela.", "Kunjalo nje yena."]
    ref = backend.reference_for(GROUP, tmp_path)
    plain = []
    backend.speak(GROUP, spans, [150], tmp_path, takes_out=plain, all_takes=True)
    assert len(plain) == 2 and all(len(takes) == ot.vt.MAX_TAKES if hasattr(ot, "vt") else len(takes) == 3 for takes in plain)          # three draws of each sentence, whatever their scores
    draws.commit(tmp_path, spans[1], ref.start_s, ref.end_s, 0, take=2)
    _, _, _, report, _ = backend.speak(GROUP, spans, [150], tmp_path)
    assert report["picked"][1] == 2 and report["takes"] == 3                      # the committed take is kept, and it was made even though the clean first take would have been enough
    assert draws.take_for(draws.load(tmp_path), spans[1], ref.start_s + 5, ref.end_s) is None          # a mark made with another reference clip does not apply



def test_the_usual_pace_is_how_the_speaker_speaks_overall_not_the_median_of_the_few_clips_found():
    clips = [{"speaker": "SPEAKER_00", "wps": w} for w in (2.87, 2.84, 3.2, 2.51, 1.95)]                       # five short fluent sentences: their median is 2.84
    words = []
    for run in range(2):                                                                                       # 150 words at 2.5 a second, in two runs a second apart
        base = run * 31.0
        words += [{"text": f"w{i}", "start": base + i * 0.4, "end": base + i * 0.4 + 0.3, "raw_speaker": "AZURE_1", "overlap": False} for i in range(75)]
    pace = ot.ReferenceBank._speaker_pace(clips, words, {"AZURE_1": "SPEAKER_00"})
    assert 2.4 < pace["SPEAKER_00"] < 2.65 and pace[""] == pace["SPEAKER_00"]                                  # the speaker's own pace, under the clips' median of 2.84
    few = ot.ReferenceBank._speaker_pace(clips, words[:10], {"AZURE_1": "SPEAKER_00"})
    assert few["SPEAKER_00"] == 2.84                                                                           # too little speech to know: the clips' median stands


def test_sentences_can_be_spoken_together_in_one_generation_for_an_experiment_and_the_gap_after_the_last_is_kept():
    spans = ["Konke sekulungisiwe manje.", "Sesilungele ukuqhubeka.", "Sesihlangene namaqembu ezepolitiki.", "Imikhandlu isisunguliwe."]
    merged, gaps = ot.merge_spans(spans, [150, 300, 450], 2)
    assert merged == ["Konke sekulungisiwe manje. Sesilungele ukuqhubeka.", "Sesihlangene namaqembu ezepolitiki. Imikhandlu isisunguliwe."] and gaps == [300]
    three, gaps3 = ot.merge_spans(spans, [150, 300, 450], 3)
    assert len(three) == 2 and three[0].count(".") == 3 and gaps3 == [450]
    assert ot.merge_spans(spans, [150, 300, 450], 4) == (["Konke sekulungisiwe manje. Sesilungele ukuqhubeka. Sesihlangene namaqembu ezepolitiki. Imikhandlu isisunguliwe."], [])
    long = ["a" * 200, "b" * 200]
    assert ot.merge_spans(long, [150], 3)[0] == long                                                                   # never past 320 characters: the model would chunk it


def test_room_tone_is_a_steady_floor_never_a_breath_that_every_join_would_then_repeat(tmp_path):
    from mathula_tv import room_tone as rt

    rng = np.random.default_rng(2)
    speech = 0.2 * np.sin(2 * np.pi * 150 * np.arange(RATE * 10) / RATE)
    breath = 0.02 * rng.standard_normal(int(0.15 * RATE))                 # a short loud burst of hiss, as a breath at the end of a pause
    floor = 0.002 * rng.standard_normal(RATE * 2)
    quiet_with_breath = np.concatenate([breath, floor])                       # the quietest second on average, but it starts with the breath
    steady_floor = 0.0035 * rng.standard_normal(RATE * 3)                      # a little louder, perfectly steady
    source = np.concatenate([speech, quiet_with_breath, speech, steady_floor, speech]).astype(np.float32)
    path = tmp_path / "s.wav"
    sf.write(str(path), source, RATE, subtype="PCM_16")
    tone, _delta = rt.find_room_tone(path)
    frames = [20 * np.log10(np.sqrt((tone[i:i + 1200] ** 2).mean()) + 1e-9) for i in range(0, len(tone) - 1200, 1200)]
    assert max(frames) - min(frames) <= rt.STEADY_DB                           # no burst anywhere in the tone that is laid in the joins


def _spoken_words(count, per_word, gap=0.05):
    """(audio, times): count words of tone, each per_word long, with a short quiet between them."""
    pieces, times, at = [], [], 0.0
    for i in range(count):
        pieces += [_speech(per_word, seed=i), _quiet(gap)]
        times.append({"text": f"w{i}", "start": at, "end": at + per_word})
        at += per_word + gap
    return np.concatenate(pieces), times


def _mid(audio, t0, t1):
    return (t0 + t1) / 2.0


def test_a_sentence_spoken_again_replaces_itself_in_the_cluster_and_the_words_after_it_move_by_the_difference():
    part, times = _spoken_words(8, 0.3, gap=0.3)          # w0..w7, a real pause between the words
    small, small_times = _spoken_words(3, 0.5, gap=0.3)   # the sentence w3..w5 spoken again: 3 words of 0.5 s (0.6 s longer in all)
    joined, moved = ot.swap_word_run(part, RATE, times, 3, 5, small, small_times, 0, 2, _mid, keep_s=0.05)
    grown = (3 * 0.5 + 2 * 0.3) - (3 * 0.3 + 2 * 0.3)
    assert abs(len(joined) / RATE - (len(part) / RATE + grown)) < 0.1                    # less the crossfades, and the quiet this synthetic snippet has no room for before its first word
    assert moved[:3] == times[:3]                                                         # before the sentence: untouched
    assert abs(moved[6]["start"] - (times[6]["start"] + grown)) < 0.1                   # after it: moved by the difference
    assert abs((moved[5]["end"] - moved[3]["start"]) - (small_times[2]["end"] - small_times[0]["start"])) < 0.03
    assert moved[6]["start"] - moved[5]["end"] > 0.25                                    # the pause after the sentence is still whole


def test_a_swap_that_cannot_be_made_is_refused_and_name_words_are_found_by_how_they_are_said():
    part, times = _spoken_words(3, 0.3)
    small, small_times = _spoken_words(3, 0.3)
    assert ot.swap_word_run(part, RATE, [times[0], None, times[2]], 1, 1, small, small_times, 1, 1, _mid) is None
    assert ot.name_runs("Kanti futhi i-NEC iwamukele umbiko".split(), {"nec"}) == [(2, 2)]
    assert ot.name_runs("Canny Maphanga, uthe Canny Maphanga".split(), {"canny", "maphanga"}) == [(0, 1), (3, 4)]


def test_a_name_with_a_zulu_prefix_is_swapped_together_with_the_vowel_before_it_that_it_runs_into():
    assert ot.joined_with_the_word_before("Kanti futhi i-NEC iwamukele".split(), 2) == 1                 # futhi i-NEC: two i's in a row
    assert ot.joined_with_the_word_before("Kanti futhi NEC iwamukele".split(), 2) == 2                   # no prefix: the name alone
    assert ot.joined_with_the_word_before("Kanti ngenxa yi-ANC".split(), 2) == 1                           # 'ngenxa' ends in a vowel: taken with it
    assert ot.joined_with_the_word_before("Kanti umsebenz yi-ANC".split(), 2) == 2                         # a word ending in a consonant: the name alone
    assert ot.joined_with_the_word_before("I-NEC iyasebenza".split(), 0) == 0                              # at the start of a sentence there is no word before


def test_the_draw_with_the_names_said_longest_is_the_one_used_and_a_span_without_names_keeps_the_audio_score():
    assert ot.pick_take([{"score": 0.0, "name_s": 0.38}, {"score": 0.4, "name_s": 0.301}, {"score": 0.2, "name_s": 0.401}]) == 2          # i-NEC as heard
    assert ot.pick_take([{"score": 0.5, "name_s": 0.42}, {"score": 0.9, "name_s": 0.641}, {"score": 0.1, "name_s": 0.54}]) == 1          # yi-ANC as heard
    assert ot.pick_take([{"score": 0.3, "name_s": 0.0}, {"score": 0.1, "name_s": 0.0}, {"score": 0.2, "name_s": 0.0}]) == 1              # no names: the least wrong audio
    assert ot.pick_take([{"score": 0.4, "name_s": 0.3}, {"score": 0.1, "name_s": 0.3}]) == 1                                        # equal names: the cleaner audio


def test_sentences_are_packed_for_as_long_as_they_fit_and_a_sentence_that_never_fits_stands_alone():
    spans = ["a" * 60, "b" * 50, "c" * 40, "d" * 70, "e" * 200, "f" * 30]
    fits = lambda text: len(text) <= 190                                                 # the budget, as characters here
    merged, gaps = ot.merge_spans(spans, [10, 20, 30, 40, 50], ot.FILL_SENTENCES, fits=fits)
    assert [len(m) for m in merged] == [152, 70, 200, 30] and gaps == [30, 40, 50]                 # the gap after the last sentence of each cluster is the one kept
    assert len(ot.merge_spans(spans, [10] * 5, 3, fits=lambda text: True)[0]) == 2                       # the sentence cap still holds when one is given


def test_a_render_draws_a_span_with_names_as_often_as_the_studio_does_and_a_run_draws_it_once(tmp_path):
    bank = _bank_with_a_name(tmp_path)
    lead = "Siyabonga uPhineas Manyama."
    spans = ["Okokuqala kuhle. " + lead, "Kunjalo nje."]
    client = ScriptedClient(lambda call, ref: [_span_audio(), _span_audio()], lead_texts=[lead])
    backend = ot.OmniVoiceTTSBackend(client, banks={"job": bank})
    assert backend.speak(GROUP, spans, [150], "job")[3]["takes"] == 1                  # a run: one
    backend.name_draws = True
    assert backend.speak(GROUP, spans, [150], "job")[3]["takes"] == 3                  # the render: the draws of the names


def test_the_primed_generations_are_asked_for_with_the_first_pass_when_copies_are_held_and_one_after_another_when_one_is(tmp_path):
    import threading
    import time

    class Counting(ScriptedClient):
        def __init__(self, parallel):
            super().__init__(lambda call, ref: [_span_audio(), _span_audio()])
            self.parallel, self.lock, self.now, self.peak = parallel, threading.Lock(), 0, 0

        def synthesize(self, **kw):
            with self.lock:
                self.now += 1
                self.peak = max(self.peak, self.now)
            time.sleep(0.1)
            try:
                return super().synthesize(**kw)
            finally:
                with self.lock:
                    self.now -= 1

    spans = ["Okokuqala uPhineas Manyama kuhle.", "Kunjalo uPhineas Manyama nje."]
    peaks = {}
    for copies in (1, 3):
        client = Counting(copies)
        folder = tmp_path / f"c{copies}"
        folder.mkdir()
        backend = ot.OmniVoiceTTSBackend(client, banks={"job": _bank_with_a_name(folder)})
        audio, rate, answer, report, reference = backend.speak(GROUP, spans, [150], "job")
        peaks[copies] = (client.peak, len(client.requests), [p["names"] for p in report["primers"]])
    assert peaks[1][0] == 1 and peaks[3][0] == 3                                                 # first pass + two primed generations in the air together, only with three copies
    assert peaks[1][1] == peaks[3][1] >= 3 and all({"manyama", "phineas"} <= set(names) for names in peaks[3][2])         # the same requests either way: the audio does not depend on it


def test_a_title_before_a_name_is_not_part_of_the_name():
    runs = ot.ReferenceBank.dub_name_runs
    assert runs("Hlobo luni, i-ActionSA efisa ukulubona, Mnu Mashaba, ngemuva kokuthola") == [["ActionSA"], ["Mashaba"]] or runs("Mnu Mashaba, ngemuva")[0] == ["Mashaba"]
    assert runs("noMnu. Phineas Manyama, siyabonga") == [["Phineas", "Manyama"]]
    assert runs("uMnumzane Khumalo uzoba yisekela") == [["Khumalo"]]
    assert runs("Dkt Matebula uthe") == [["Matebula"]] and runs("Mnumzana Cele") == [["Cele"]]
    assert runs("Mnu") == []                                                                       # a title alone is no name


def test_an_abbreviated_title_is_spelled_out_for_the_voice_even_when_the_name_after_it_is_one_the_speaker_says(tmp_path):
    bank = _bank_with_a_name(tmp_path)
    backend = ot.OmniVoiceTTSBackend(ScriptedClient(lambda call, ref: [_span_audio()]), banks={"job": bank})
    group = {**GROUP, "parts": [{"type": "text", "segment_id": "s", "text": "Sawubona Mnu Phineas Manyama, siyabonga kakhulu."}]}
    spans, _gaps = backend.plan(group, {"selected_voice": "x"}, "job")
    spoken = " ".join(spans)
    assert "Mnumzana" in spoken and "Mnu " not in spoken                                            # the voice says the word, not the abbreviation
    assert "Phineas Manyama" in spoken                                                              # and the name the speaker says keeps the spelling it was heard with
    group = {**GROUP, "parts": [{"type": "text", "segment_id": "s", "text": "Sikhulume noMnu. Adams, nokho."}]}
    assert "noMnumzana Adams" in " ".join(backend.plan(group, {"selected_voice": "x"}, "job")[0])


def test_a_unit_of_one_sentence_gets_the_times_of_its_words_for_the_studio_strip(tmp_path):
    bank = _bank(tmp_path)
    backend = ot.OmniVoiceTTSBackend(ScriptedClient(lambda call, ref: [_span_audio()]), banks={"job": bank})
    audio, rate, answer, report, reference = backend.speak(GROUP, ["Sawubona baba wami nonke."], [], "job")
    assert len(report["words"]) == 4 and [w["text"] for w in report["words"]] == ["Sawubona", "baba", "wami", "nonke."]
    assert all(w["end_s"] > w["start_s"] for w in report["words"])


def _draws(*durations, text="wase-Ekurhuleni", extra=None):
    return [{"score": 0.1 * i, "name_s": s, "names": [{"text": text, "s": s}] + ([extra[i]] if extra else [])} for i, s in enumerate(durations)]


def test_a_draw_that_said_a_name_far_longer_than_the_others_is_set_aside_even_though_it_is_the_longest():
    echo = _draws(0.98, 1.72, 0.94)                                                     # prod-x1 "wase-Ekurhuleni": the longest is a word said twice
    assert ot.stretched_draws(echo) == [False, True, False] and ot.pick_take(echo) == 0  # draws 1 and 3 are the usual ones, and of them the longer (0.98) is used
    assert ot.pick_take(_draws(0.98, 1.72, 1.05)) == 2


def test_the_draws_the_ear_chose_are_not_set_aside_by_the_guard():
    assert ot.stretched_draws(_draws(0.38, 0.30, 0.40, text="i-NEC")) == [False, False, False] and ot.pick_take(_draws(0.38, 0.30, 0.40, text="i-NEC")) == 2
    assert ot.stretched_draws(_draws(0.42, 0.641, 0.54, text="yi-ANC")) == [False, False, False] and ot.pick_take(_draws(0.42, 0.641, 0.54, text="yi-ANC")) == 1


def test_with_fewer_than_three_draws_the_guard_says_nothing_and_the_longest_name_stands():
    assert ot.stretched_draws(_draws(0.98, 1.72)) == [False, False] and ot.pick_take(_draws(0.98, 1.72)) == 1
    assert ot.stretched_draws([{"score": 0.0}] * 3) == [False] * 3                       # no names: nothing to compare


def test_each_name_of_a_span_is_compared_with_its_own_draws():
    other = [{"text": "Mashaba", "s": 0.23}, {"text": "Mashaba", "s": 0.25}, {"text": "Mashaba", "s": 0.9}]
    flags = ot.stretched_draws(_draws(0.98, 1.0, 1.05, extra=other))
    assert flags == [False, False, True]                                                # the third said "Mashaba" at four times the usual length


def test_a_name_is_given_its_pace_against_the_rest_of_its_sentence():
    words = "Hlobo luni lokwakheka komkhandlu wase-Ekurhuleni efisa ukulubona".split()
    times = [{"start": 0.0, "end": 0.22}, {"start": 0.22, "end": 0.40}, {"start": 0.40, "end": 0.80}, {"start": 0.80, "end": 1.30}, {"start": 1.30, "end": 3.03}, {"start": 3.03, "end": 3.31}, {"start": 3.31, "end": 3.89}]
    [name] = ot.name_lengths(words, times, {"ekurhuleni"})
    assert name["text"] == "wase-Ekurhuleni" and abs(name["s"] - 1.73) < 0.001 and name["pace"] < 0.5          # 8.7 letters a second against about 20 for the rest
    assert ot.name_lengths(words, [None] * 7, {"ekurhuleni"}) == []


def test_the_guard_looks_at_each_word_of_a_run_of_names_so_a_second_name_does_not_hide_an_echo():
    # prod-x1 row 0: the run "wase-Ekurhuleni i-ActionSA" took 1.86, 2.37 and 1.94 s (1.2x the median), but the first word alone 0.98, 1.72 and 0.94 s
    draws = [{"score": 0.0, "name_s": run, "names": [{"text": "wase-Ekurhuleni i-ActionSA", "s": run, "words": [{"text": "wase-Ekurhuleni", "s": a}, {"text": "i-ActionSA", "s": run - a}]}]}
             for run, a in ((1.864, 0.98), (2.366, 1.72), (1.944, 0.94))]
    assert ot.stretched_draws(draws) == [False, True, False] and ot.pick_take(draws) == 2                    # draw 2 is the longest run, and it is set aside: of the rest 3 is the longer
    [name] = ot.name_lengths("Hlobo luni lokwakheka komkhandlu wase-Ekurhuleni i-ActionSA efisa".split(),
                             [{"start": 0.0, "end": 0.2}, {"start": 0.2, "end": 0.4}, {"start": 0.4, "end": 0.8}, {"start": 0.8, "end": 1.3}, {"start": 1.3, "end": 3.03}, {"start": 3.03, "end": 3.65}, {"start": 3.65, "end": 3.9}],
                             {"ekurhuleni", "actionsa"})
    assert [w["text"] for w in name["words"]] == ["wase-Ekurhuleni", "i-ActionSA"] and abs(name["words"][0]["s"] - 1.73) < 0.001


def test_an_english_word_kept_in_english_after_a_zulu_prefix_is_a_candidate_for_the_speakers_own_audio():
    runs = ot.ReferenceBank.dub_name_runs
    assert runs("angikwazi ukukunika ama-details amanye, kodwa") == [["details"]]
    assert runs("izihlalo ezingu-forty kulo mkhandlu?") == [["forty"]]
    assert runs("uPhineas Manyama, ama-details okugcina") == [["Phineas", "Manyama"], ["details"]]               # a name run and a word, apart
    assert runs("Ngakho-ke yilokho, ngoba-ke nje, ama-photos kuphela") == [["photos"]]                         # short stems and Zulu words with a hyphen are not taken
    assert runs("i-ANC iyavuma, no-1 kuphela, kuka-230") == [["ANC"]]


def test_a_snap_that_may_not_go_into_the_word_never_cuts_its_edges_off(tmp_path):
    bank = _bank(tmp_path)
    for start, end in ((2.0, 2.34), (5.1, 5.5), (12.0, 12.3)):
        inside_start, inside_end = bank.snap(start, end, start - 0.3, end + 0.3, inward=0.0)
        assert inside_start <= start + 1e-9 and inside_end >= end - 1e-9                 # outward only: the word is whole
        assert inside_end - inside_start >= end - start - 1e-9



def _bank_where_the_speaker_says(tmp_path, word):
    bank = _bank(tmp_path)
    for w in bank.words:
        if 10.0 <= float(w["start"]) < 20.0 and w["text"] in ("w5", "w6"):
            w["text"] = word if w["text"] == "w5" else "again,"
    bank._candidates = bank._build(bank.words, {"AZURE_1": "SPEAKER_00"})
    return bank


def test_a_word_after_a_glued_prefix_is_spoken_as_two_words_and_its_times_come_back_as_the_words_of_the_text(tmp_path):
    client = ScriptedClient(lambda call, ref: [_span_audio()])
    backend = ot.OmniVoiceTTSBackend(client, banks={"job": _bank(tmp_path)})
    audio, rate, answer, report, reference = backend.speak(GROUP, ["Kunamaqembu ama-details okugcina silinde."], [], "job")
    sent = [t for r in client.requests for t in r["spans"]]
    assert sent and all("ama details" in t and "ama-details" not in t for t in sent)               # the speaker did not say it: the voice must say all of it
    assert [w["text"] for w in report["words"]] == ["Kunamaqembu", "ama-details", "okugcina", "silinde."]      # the words of the dub text, not of what the voice was sent


def test_a_word_the_speaker_says_stays_glued_in_the_sentence_it_is_cut_out_of_and_is_spoken_in_full_in_the_primed_one(tmp_path):
    client = ScriptedClient(lambda call, ref: [_span_audio(), _span_audio(), _span_audio()])
    backend = ot.OmniVoiceTTSBackend(client, banks={"job": _bank_where_the_speaker_says(tmp_path, "details")})
    backend.splice_mix = False                                                                      # the cut-in splice: the cluster keeps the glued form (a mix speaks the host as a reference-only sentence is spoken)
    audio, rate, answer, report, reference = backend.speak(GROUP, ["Kunamaqembu ama-details okugcina silinde."], [], "job")
    sent = [t for r in client.requests for t in r["spans"]]
    assert any("ama-details" in t and "ama details" not in t for t in sent)                        # the cluster: its own "details" is replaced, and the word after it stays whole
    assert any("ama details" in t for t in sent)                                                    # the primed sentence the word is taken from, or the primed span itself, says it in full
    assert [w["text"] for w in report["words"]] == ["Kunamaqembu", "ama-details", "okugcina", "silinde."]


def _spoken(rate, seconds, words, freq):
    """A track of tone bursts (one per (start, end) in ``words``) in silence."""
    audio = np.zeros(int(seconds * rate), dtype=np.float32)
    for a, z in words:
        i, j = int(a * rate), int(z * rate)
        audio[i:j] = (0.2 * np.sin(2 * np.pi * freq * np.arange(j - i) / rate)).astype(np.float32)
    return audio


def _dominant(audio, rate):
    spectrum = np.abs(np.fft.rfft(audio * np.hanning(len(audio))))
    return float(np.argmax(spectrum)) * rate / len(audio)


def test_a_name_is_mixed_in_at_the_quiet_points_beside_it_with_the_host_whole_on_either_side():
    rate = RATE
    host_words = [(0.1, 0.5), (0.6, 1.0), (1.15, 1.55)]
    snippet_words = [(0.1, 0.5), (0.6, 1.1), (1.25, 1.65)]                                              # the name is longer in the primed sentence
    host, snippet = _spoken(rate, 1.7, host_words, 150), _spoken(rate, 1.8, snippet_words, 300)
    times, s_times = _words_at(host_words), _words_at(snippet_words)
    out = ot.mix_word_run(host, rate, times, 1, 1, snippet, s_times, 1, 1)
    assert out is not None
    joined, moved = out
    assert np.array_equal(joined[: int(0.45 * rate)], host[: int(0.45 * rate)])                         # the host is whole until the quiet point before the name
    assert np.array_equal(joined[-int(0.4 * rate):], host[-int(0.4 * rate):])                          # and from the quiet point after it
    name = joined[int(0.62 * rate): int(0.92 * rate)]
    assert abs(_dominant(name, rate) - 300) < 20                                                      # in between it is the primed sentence
    assert abs((len(joined) - len(host)) / rate - (moved[2]["start"] - times[2]["start"])) < 1e-4     # what follows moves by the change in length
    assert 0.05 * rate < len(joined) - len(host) <= 0.12 * rate                                        # the primed name is 0.1 s longer and nothing is cut out of its speech: the sentence is that much longer
    assert float(np.max(np.abs(np.diff(joined)))) < 0.1                                                # no click anywhere


def test_the_cross_fades_never_touch_the_name_even_where_it_has_a_quiet_closure_in_its_first_milliseconds():
    rate = RATE
    words = [(0.1, 0.5), (0.6, 1.0), (1.15, 1.55)]
    host, snippet = _spoken(rate, 1.7, words, 150), _spoken(rate, 1.7, words, 300)
    snippet[int(0.62 * rate): int(0.68 * rate)] = 0.0                                                   # a stop's closure at the start of the primed name: the quietest place near it
    snippet[int(0.92 * rate): int(0.98 * rate)] = 0.0                                                   # and another at its end
    joined, moved = ot.mix_word_run(host, rate, _words_at(words), 1, 1, snippet, _words_at(words), 1, 1, sync=False)
    assert np.array_equal(joined[int(0.6 * rate): int(1.0 * rate)], snippet[int(0.6 * rate): int(1.0 * rate)])        # the primed name is whole: no part of it faded, none of the host's under it
    assert np.array_equal(joined[: int(0.45 * rate)], host[: int(0.45 * rate)]) and np.array_equal(joined[int(1.15 * rate): int(1.5 * rate)], host[int(1.15 * rate): int(1.5 * rate)])


def test_a_name_shorter_than_its_stretch_keeps_its_length_and_the_sentence_closes_up():
    rate = RATE
    host_words = [(0.1, 0.5), (0.6, 1.2), (1.3, 1.7)]
    snippet_words = [(0.1, 0.5), (0.6, 0.9), (1.0, 1.4)]
    host, snippet = _spoken(rate, 1.8, host_words, 150), _spoken(rate, 1.5, snippet_words, 300)
    joined, moved = ot.mix_word_run(host, rate, _words_at(host_words), 1, 1, snippet, _words_at(snippet_words), 1, 1)
    assert len(joined) < len(host) - int(0.2 * rate)                                                   # nothing was repeated to fill it: the sentence is shorter by what the name lacks
    assert moved[2]["start"] < 1.3


def test_a_name_that_opens_its_sentence_starts_from_the_primed_sentence_and_takes_the_lead_times_from_it():
    rate = RATE
    host_words = [(0.1, 0.5), (0.7, 1.1), (1.2, 1.6)]                                                 # lead word, name, word after
    snippet_words = [(0.2, 0.6), (0.9, 1.3), (1.4, 1.8)]
    host, snippet = _spoken(rate, 1.7, host_words, 150), _spoken(rate, 1.9, snippet_words, 300)
    joined, moved = ot.mix_word_run(host, rate, _words_at(host_words), 1, 1, snippet, _words_at(snippet_words), 1, 1, opens_sentence=True)
    assert np.array_equal(joined[: int(0.55 * rate)], snippet[: int(0.55 * rate)])                     # the lead and the quiet before the name are the primed sentence's own
    assert abs(moved[0]["start"] - 0.2) < 1e-6                                                         # the lead word is where the primed sentence has it
    assert np.array_equal(joined[-int(0.3 * rate):], host[-int(0.3 * rate):])


def _syllables(rate, seconds, shift_s=0.0):
    """A voice with a syllable pulse every 0.15 s (a different loudness shape at every syllable), moved ``shift_s`` later."""
    t = np.arange(int(seconds * rate)) / rate - shift_s
    pulse = 0.15 + 0.85 * np.abs(np.sin(np.pi * t / 0.15)) ** 2 * (1.0 + 0.5 * np.sin(2 * np.pi * t / 0.9))
    return (0.2 * pulse * np.sin(2 * np.pi * 150 * t)).astype(np.float32)


def test_two_renditions_that_are_a_few_hundredths_of_a_second_apart_are_lined_up_by_their_syllables():
    rate = RATE
    host, snippet = _syllables(rate, 2.0), _syllables(rate, 2.0, shift_s=0.027)
    found = ot.sync_join(host, int(1.0 * rate), snippet, int(1.0 * rate), rate, int(0.08 * rate))
    assert found["applied"] and abs(int(found["lag"]) - int(0.027 * rate)) <= 0.002 * rate           # the primed track is 27 ms late: it is moved back by that
    assert found["env_corr"] > 0.9 and found["wave_corr"] > 0.8
    silent = np.zeros(2 * rate, dtype=np.float32)
    quiet = ot.sync_join(silent, int(1.0 * rate), silent, int(1.0 * rate), rate, int(0.08 * rate))
    assert quiet["applied"] is False and quiet["lag"] == 0                                              # no speech at the join, nothing to echo, nothing moved
    unlike = (0.2 * np.random.default_rng(1).standard_normal(2 * rate)).astype(np.float32)
    assert ot.sync_join(host, int(1.0 * rate), unlike, int(1.0 * rate), rate, int(0.08 * rate))["applied"] is False      # shapes that do not agree are not trusted


def test_a_mix_records_what_each_join_was_like_and_moves_the_primed_track_only_when_asked_to():
    rate = RATE
    host_words = [(0.1, 0.5), (0.6, 1.0), (1.1, 1.5)]
    snippet_words = [(0.1, 0.5), (0.6, 1.0), (1.1, 1.5)]
    host, snippet = _syllables(rate, 1.7), _syllables(rate, 1.7, shift_s=0.02)
    times = _words_at(host_words)
    notes: list = []
    synced = ot.mix_word_run(host, rate, times, 1, 1, snippet, _words_at(snippet_words), 1, 1, sync=True, notes=notes)
    plain_notes: list = []
    plain = ot.mix_word_run(host, rate, times, 1, 1, snippet, _words_at(snippet_words), 1, 1, sync=False, notes=plain_notes)
    assert synced is not None and plain is not None and len(notes) == 1 and len(plain_notes) == 1
    assert [j["side"] for j in notes[0]["joins"]] == ["before", "after"] and notes[0]["synced"] is True and plain_notes[0]["synced"] is False
    assert all(j["applied"] is False for j in plain_notes[0]["joins"]) and all("lag_ms" in j and "level_host" in j for j in notes[0]["joins"])
    assert all(abs(j["lag_ms"]) <= 1000 * ot.MIX_SYNC_REACH_S + 3 for j in notes[0]["joins"])           # never farther than the reach


def test_a_join_inside_the_next_word_is_at_the_deep_quiet_point_of_both_tracks_not_at_a_dip_or_a_look_alike_position():
    rate = RATE
    host_words = [(0.1, 0.5), (0.6, 1.0), (1.0, 1.6)]                                                  # the next word follows the name at once: no silence to join in
    snippet_words = [(0.1, 0.5), (0.6, 1.0), (1.0, 1.6)]
    host, snippet = _spoken(rate, 1.9, host_words, 150), _spoken(rate, 1.9, snippet_words, 300)
    host[int(1.30 * rate): int(1.34 * rate)] = 0.0                                                     # the stop's closure: 0.30 s into the host's word
    host[int(1.18 * rate): int(1.22 * rate)] *= 0.3                                                    # a dip that is not quiet
    snippet[int(1.20 * rate): int(1.24 * rate)] = 0.0                                                  # the same closure 0.20 s into the primed track's word
    snippet[int(1.50 * rate): int(1.54 * rate)] *= 0.3
    notes: list = []
    out = ot.mix_word_run(host, rate, _words_at(host_words), 1, 1, snippet, _words_at(snippet_words), 1, 1, sync=False, notes=notes)
    assert out is not None
    after = notes[0]["joins"][1]
    assert abs(after["host_s"] - 1.32) < 0.015 and abs(after["primed_s"] - 1.22) < 0.015                # both at the closure, though it is at a different distance into each word
    valleys = ot._valleys(host, rate, 1.1, 1.6, ot._speech_level(host, rate))
    assert [round(c / rate, 2) for c, _ in valleys] == [1.32]                                            # only the deep one counts


def test_a_silence_beside_the_name_in_both_tracks_is_where_the_join_goes_with_a_fade_that_fits_it():
    rate = RATE
    host_words = [(0.1, 0.5), (0.58, 1.0), (1.06, 1.5)]                                                # 0.08 s of silence before the name and 0.06 s after it
    snippet_words = [(0.1, 0.5), (0.7, 1.1), (1.8, 2.2)]                                               # 0.2 s before the name and 0.7 s after it
    host, snippet = _spoken(rate, 1.7, host_words, 150), _spoken(rate, 2.4, snippet_words, 300)
    notes: list = []
    out = ot.mix_word_run(host, rate, _words_at(host_words), 1, 1, snippet, _words_at(snippet_words), 1, 1, sync=False, notes=notes)
    assert out is not None
    before, after = notes[0]["joins"]
    assert 0.5 < before["host_s"] < 0.58 and 0.5 < before["primed_s"] < 0.7                              # inside each silence
    assert abs(after["host_s"] - 1.03) < 0.01 and 1.1 < after["primed_s"] < 1.5 and after["fade_ms"] <= 60                  # in the primed silence (0.7 s long; the search reaches 0.4 s from the name), in the host's short one
    assert 70 <= before["fade_ms"] <= 80 and 50 <= after["fade_ms"] <= 60                                # the full fade (80 ms) about fits the first silence; the 60 ms silence after the name sets that fade


def test_a_letter_is_named_by_its_time_and_a_point_between_letters_by_how_far_along_it_is():
    letters = [0.5, 0.6, 0.8, 0.9]
    assert ot._letter_position(letters, 0.6) == 1.0 and abs(ot._letter_position(letters, 0.7) - 1.5) < 1e-9 and ot._letter_position(letters, 0.9) == 3.0
    assert ot._letter_position(letters, 0.4) < 0 and ot._letter_position(letters, 1.0) > 3
    assert ot._letter_times([{"letters": [["a", 0.1], ["b", 0.2]]}, {"letters": [["c", 0.5]]}]) == [0.1, 0.2, 0.5]
    assert ot._letter_times([{"letters": [["a", 0.1]]}, None]) is None and ot._letter_times([{"start": 0.0}]) is None


def test_with_letter_times_a_pause_is_not_paired_with_the_closure_inside_the_next_word():
    rate = RATE

    def entry(start, end, letters):
        return {"start": start, "end": end, "letters": [[c, round(start + k * (end - start) / len(letters), 3)] for k, c in enumerate(letters)]}

    host_words = [entry(0.1, 0.5, "baph"), entry(0.6, 1.0, "amadetails"), entry(1.15, 1.7, "okugcina")]
    snippet_words = [entry(0.1, 0.5, "baph"), entry(0.6, 1.0, "amadetails"), entry(1.0, 1.55, "okugcina")]          # no pause after the name in the primed track
    host, snippet = _spoken(rate, 1.9, [(0.1, 0.5), (0.6, 1.0), (1.15, 1.7)], 150), _spoken(rate, 1.9, [(0.1, 0.5), (0.6, 1.0), (1.0, 1.55)], 300)
    host[int(1.33 * rate): int(1.37 * rate)] = 0.0                                                       # the "g": the fourth letter of "okugcina"
    snippet[int(1.2 * rate): int(1.24 * rate)] = 0.0
    notes: list = []
    out = ot.mix_word_run(host, rate, host_words, 1, 1, snippet, snippet_words, 1, 1, sync=False, notes=notes)
    assert out is not None
    after = notes[0]["joins"][1]
    assert abs(after["host_s"] - 1.35) < 0.015 and abs(after["primed_s"] - 1.22) < 0.015                  # closure with closure, not the host's pause (1.07) with the primed closure


def test_a_next_word_the_primed_voice_ran_the_name_into_is_taken_with_it_and_the_join_is_made_after_it():
    rate = RATE
    host_words = [(0.1, 0.5), (0.6, 1.0), (1.4, 1.9), (2.2, 2.7)]                                      # a pause before the next word, and another before the one after
    snippet_words = [(0.1, 0.5), (0.6, 1.0), (1.0, 1.5), (1.8, 2.3)]                                   # the primed voice runs the name into the next word: nothing quiet between them
    host, snippet = _spoken(rate, 3.0, host_words, 150), _spoken(rate, 2.6, snippet_words, 300)
    notes: list = []
    out = ot.mix_word_run(host, rate, _words_at(host_words), 1, 1, snippet, _words_at(snippet_words), 1, 1, sync=False, notes=notes)
    assert out is not None and notes[0]["words"] == [1, 2]                                              # the name and the next word are one stretch
    after = notes[0]["joins"][-1]
    assert 1.9 <= after["host_s"] <= 2.2 and 1.5 <= after["primed_s"] <= 1.8                           # the join is in the pause after that word, in both tracks
    assert out[1][3]["start"] < 2.2                                                                      # the primed voice took no pause there, so what follows moves up


def test_a_pause_is_never_joined_to_the_closure_inside_the_next_word_even_when_they_are_all_there_is():
    rate = RATE

    def entry(start, end, letters):
        return {"start": start, "end": end, "letters": [[c, round(start + k * (end - start) / len(letters), 3), 0.9] for k, c in enumerate(letters)]}

    host_words = [entry(0.1, 0.5, "baph"), entry(0.6, 1.0, "amadetails"), entry(1.2, 1.7, "ibalulekile"), entry(2.0, 2.5, "kusasa")]            # the host pauses before "ibalulekile"
    snippet_words = [entry(0.1, 0.5, "baph"), entry(0.6, 1.0, "amadetails"), entry(1.0, 1.5, "ibalulekile"), entry(1.8, 2.3, "kusasa")]        # the primed voice runs the name into it
    host, snippet = _spoken(rate, 2.8, [(0.1, 0.5), (0.6, 1.0), (1.2, 1.7), (2.0, 2.5)], 150), _spoken(rate, 2.6, [(0.1, 0.5), (0.6, 1.0), (1.0, 1.5), (1.8, 2.3)], 300)
    snippet[int(1.30 * rate): int(1.34 * rate)] = 0.0                                                       # the only quiet point in the primed word: a closure inside "ibalulekile"
    notes: list = []
    out = ot.mix_word_run(host, rate, host_words, 1, 1, snippet, snippet_words, 1, 1, sync=False, notes=notes)
    assert out is not None and notes[0]["words"] == [1, 2]                                                   # the host's pause is not joined to that closure: the next word is taken, and the join is made after it
    after = notes[0]["joins"][-1]
    assert after["host_s"] >= 1.7 and after["primed_s"] >= 1.5


def test_there_is_no_mix_without_a_word_on_each_side_of_the_name():
    rate = RATE
    words = [(0.1, 0.5), (0.6, 1.0)]
    track = _spoken(rate, 1.2, words, 150)
    assert ot.mix_word_run(track, rate, _words_at(words), 0, 0, track, _words_at(words), 0, 0) is None
    assert ot.mix_word_run(track, rate, _words_at(words), 1, 1, track, _words_at(words), 1, 1) is None


def test_a_primed_stretch_that_pauses_more_than_the_host_loses_the_pauses_and_no_speech():
    rate = RATE
    speech = _spoken(rate, 1.0, [(0.0, 0.3), (0.7, 1.0)], 200)                                         # a 0.4 s pause in the middle
    squeezed, removed = ot._squeeze_silence(speech, int(0.3 * rate), rate)
    assert 0.25 * rate < removed <= 0.3 * rate + 2 and len(squeezed) < len(speech) - int(0.25 * rate) and ot._squeeze_silence(speech, 0, rate) == (speech, 0)
    tone = _spoken(rate, 1.0, [(0.0, 1.0)], 200)
    assert ot._squeeze_silence(tone, int(0.2 * rate), rate)[1] == 0                                    # no pause, nothing to take out: speech is never cut
    assert not hasattr(ot, "_trim_middle")


def test_where_the_next_word_starts_too_close_to_the_name_the_join_is_made_inside_it_past_its_first_sound_in_both_tracks():
    rate = RATE
    host_words = [(0.1, 0.5), (0.6, 1.0), (1.18, 1.7)]                                                 # the host leaves 0.18 s before the next word
    snippet_words = [(0.1, 0.5), (0.6, 1.0), (1.0, 1.52)]                                              # the primed sentence none: no silence to join in, in one of the tracks
    host, snippet = _spoken(rate, 1.9, host_words, 150), _spoken(rate, 1.9, snippet_words, 300)
    for track, (a, z) in ((host, host_words[2]), (snippet, snippet_words[2])):
        mid = int((a + 0.2) * rate)
        track[mid - int(0.015 * rate): mid + int(0.015 * rate)] = 0.0                                  # a quiet valley between its two syllables, 0.2 s into the word
    notes: list = []
    out = ot.mix_word_run(host, rate, _words_at(host_words), 1, 1, snippet, _words_at(snippet_words), 1, 1, sync=False, notes=notes)
    assert out is not None
    after = notes[0]["joins"][1]
    assert after["host_s"] >= host_words[2][0] + ot.MIX_ONSET_S and after["primed_s"] >= snippet_words[2][0] + ot.MIX_ONSET_S          # neither track is cross-faded across the word's first sound
    wide = [(0.1, 0.5), (0.6, 1.0), (1.3, 1.8)]
    notes2: list = []
    ot.mix_word_run(_spoken(rate, 1.9, wide, 150), rate, _words_at(wide), 1, 1, _spoken(rate, 1.9, wide, 300), _words_at(wide), 1, 1, sync=False, notes=notes2)
    assert notes2[0]["joins"][1]["host_s"] < 1.3                                                       # with room in both, the join stays in the gap before the word


def test_with_the_mix_the_host_is_spoken_as_a_reference_only_sentence_is_and_the_word_stays_in_the_dub_text(tmp_path):
    client = ScriptedClient(lambda call, ref: [_span_audio(), _span_audio(), _span_audio()])
    backend = ot.OmniVoiceTTSBackend(client, banks={"job": _bank_where_the_speaker_says(tmp_path, "details")})
    assert backend.splice_mix is True
    audio, rate, answer, report, reference = backend.speak(GROUP, ["Kunamaqembu ama-details okugcina silinde."], [], "job")
    sent = [t for r in client.requests for t in r["spans"]]
    assert any("details" in t for t in sent) and all("ama-details" not in t for t in sent if "details" in t)          # the host and the primed sentence both say the English word after the prefix
    assert [w["text"] for w in report["words"]] == ["Kunamaqembu", "ama-details", "okugcina", "silinde."]


def test_two_names_with_a_word_or_so_between_them_are_taken_as_one_stretch_from_the_primed_sentence():
    words = "Kodwa ngicabanga ukuthi yebo, ama-details okugcina, silinde i-ANC ukuthi iwabeke phansi,".split()
    names = ["anc", "details"]
    assert ot.swap_regions(words, names) == [(3, 7)]                          # yebo ... i-ANC: "okugcina" is not left between two splices
    far = "Kodwa ama-details okugcina kakhulu silinde i-ANC ukuthi".split()
    assert ot.swap_regions(far, names) == [(0, 1), (4, 5)]                       # two words between: two stretches, as before
    assert ot.swap_regions("Sawubona baba wami.".split(), names) == []
    assert ot.swap_regions("Kanti futhi i-NEC iwamukele".split(), ["nec"]) == [(1, 2)]          # one name: the name with the vowel before it, as before


def test_the_last_span_of_a_unit_is_followed_by_a_plain_word_that_is_cut_away_and_it_fades_out(tmp_path):
    client = ScriptedClient(lambda call, ref: [_span_audio()])
    audio, rate, answer, report, reference = _backend(tmp_path, client).speak(GROUP, ["Sawubona baba wami."], [], "job")
    assert client.requests[0]["spans"][0].split()[-1] == ot.TRAILING_FOLLOW                       # the model does not end on the last word
    assert [w["text"] for w in report["words"]] == ["Sawubona", "baba", "wami."]                  # the plain word is not in the words
    assert len(audio) / rate < 3.4                                                                 # and not in the audio: the 0.65 s the service spoke for it is cut away
    assert abs(float(audio[-1])) < 1e-3                                                            # and the end fades out, it does not stop


def _bank_with_places(tmp_path, middle):
    bank = _bank(tmp_path)
    for w in bank.words:
        if 10.0 <= float(w["start"]) < 20.0:
            if w["text"] == "w5":
                w["text"] = "Tswane"
            elif w["text"] == "w6":
                w["text"] = middle
            elif w["text"] == "w7":
                w["text"] = "Johannesburg,"
    bank._candidates = bank._build(bank.words, {"AZURE_1": "SPEAKER_00"})
    return bank


def test_two_names_the_speaker_says_with_a_connector_between_them_are_cut_whole_with_the_connector_in_the_transcript(tmp_path):
    bank = _bank_with_places(tmp_path, "and")
    text = "kanti e-Tshwane nase-Johannesburg lezo zikhundla"
    match = bank.name_matches("SPEAKER_00", 0.0, 40.0, text)[0]
    assert match["tokens"] == ["Tshwane", "Johannesburg"] and match["text"] == "Tshwane and Johannesburg"          # the model reads the words the clip says
    assert match["last"] - match["first"] == 2 and match["source_text"] == "Tswane and Johannesburg,"            # Tswane is in the clip, not left out as it was ("and Johannesburg")
    primer = bank.primer_for("SPEAKER_00", 0.0, 40.0, text)
    assert [t for t, _, _ in primer["snippets"]] == ["Tshwane and Johannesburg"] and primer["names"] == ["johannesburg", "tshwane"]          # "and" is no name


def test_a_word_between_two_names_that_is_not_a_connector_is_not_taken_into_the_clip(tmp_path):
    bank = _bank_with_places(tmp_path, "kakhulu")
    found = bank.name_matches("SPEAKER_00", 0.0, 40.0, "kanti e-Tshwane nase-Johannesburg lezo")
    assert all("kakhulu" not in m["source_text"] and "kakhulu" not in m["text"] for m in found)                      # only a connector (and, of, the ...) is taken between two names


def test_a_misheard_name_the_job_corrected_in_one_place_is_corrected_wherever_the_recogniser_spelt_it_that_way(tmp_path):
    bank = _bank(tmp_path)
    for start, stop, speaker in ((10.0, 20.0, "AZURE_1"), (20.0, 30.0, "AZURE_1")):
        for w in bank.words:
            if start <= float(w["start"]) < stop and w["text"] == "w5":
                w["text"] = "Iguruleni"
    bank._candidates = bank._build(bank.words, {"AZURE_1": "SPEAKER_00"})
    assert bank.name_matches("SPEAKER_00", 0.0, 40.0, "kwase-Ekurhuleni nje")[0]["restored_text"] == "Iguruleni"          # as heard (0.74 like Ekurhuleni: a long name passes at 0.65)
    first = sorted((w for w in bank.words if 10.0 <= float(w["start"]) < 20.0), key=lambda w: float(w["start"]))
    heard = " ".join(str(w["text"]) for w in first)
    seg = {"start_ms": 10000, "end_ms": 19900, "changed": True, "source_text": heard.lower(), "restored_text": heard.replace("Iguruleni", "Ekurhuleni") + "."}
    assert bank.restore([seg]) == 2                                                                   # the one the pass restored, and the same spelling in the other stretch
    found = bank.name_matches("SPEAKER_00", 0.0, 40.0, "kwase-Ekurhuleni nje")
    assert [m["text"] for m in found] == ["Ekurhuleni"] and found[0]["restored_text"] == "Ekurhuleni"


def test_a_zulu_word_that_only_begins_a_sentence_does_not_take_the_name_the_job_restored_in_the_source(tmp_path):
    """Job b0656945: the dub's first word 'Esikhundleni' (0.73 like Ekurhuleni) took the speaker's Ekurhuleni and the dub said 'Ekurhuleni' for it."""
    bank = _bank(tmp_path)
    for w in bank.words:
        if 10.0 <= float(w["start"]) < 20.0 and w["text"] == "w5":
            w["text"], w["restored"] = "Ikuruleni", "Ekurhuleni"
    bank._candidates = bank._build(bank.words, {"AZURE_1": "SPEAKER_00"})
    assert bank.name_matches("SPEAKER_00", 0.0, 40.0, "Esikhundleni sokuthi bangifonela") == []                   # another word: not the name
    found = bank.name_matches("SPEAKER_00", 0.0, 40.0, "kwase-Ekurhuleni nje")
    assert [m["text"] for m in found] == ["Ekurhuleni"]                                                         # the name itself still is
    for w in bank.words:
        w.pop("restored", None)
    bank._candidates = bank._build(bank.words, {"AZURE_1": "SPEAKER_00"})
    assert [m["text"] for m in bank.name_matches("SPEAKER_00", 0.0, 40.0, "kwase-Ekurhuleni nje")] == ["Ekurhuleni"]     # a far-off guess of the recogniser keeps the lowered bar


def test_only_the_names_the_english_phase_listed_are_names_in_the_zulu_text(tmp_path):
    """The Zulu text is held to the English phase's name list: a capitalised word that is not on it is a Zulu word (a sentence's first), however much it sounds like something the speaker said."""
    bank = _bank(tmp_path)
    for w in bank.words:
        if 10.0 <= float(w["start"]) < 20.0 and w["text"] == "w5":
            w["text"] = "Iguruleni"                                                                       # a raw recogniser guess, not corrected by the job
    bank._candidates = bank._build(bank.words, {"AZURE_1": "SPEAKER_00"})
    assert [m["text"] for m in bank.name_matches("SPEAKER_00", 0.0, 40.0, "Ekurhuleni sokuthi bangifonela")] == ["Ekurhuleni"]       # no list: every capitalised word is a candidate, as before
    bank.list_names(["Herman Mashaba", "Democratic Alliance (DA)", "Johannesburg"])
    assert bank.name_matches("SPEAKER_00", 0.0, 40.0, "Ekurhuleni sokuthi bangifonela") == []                # a list, and Ekurhuleni is not on it: not a name
    bank.list_names(["Ekurhuleni", "Tshwane"])
    assert [m["text"] for m in bank.name_matches("SPEAKER_00", 0.0, 40.0, "kwase-Ekurhuleni nje")] == ["Ekurhuleni"]
    assert bank.name_matches("SPEAKER_00", 0.0, 40.0, "Esikhundleni sokuthi bangifonela") == []             # a Zulu word that begins a sentence is not on the list
    assert bank._is_listed("Mashaba", set()) and bank._is_listed("Johanesburg", set()) and not bank._is_listed("Esikhundleni", set())


def test_a_long_name_said_alone_is_found_through_a_far_off_recogniser_guess_and_a_short_one_is_not(tmp_path):
    bank = _bank(tmp_path)
    for w in bank.words:
        if 10.0 <= float(w["start"]) < 20.0 and w["text"] == "w5":
            w["text"] = "Likuhuli."
        if 20.0 <= float(w["start"]) < 30.0 and w["text"] == "w5":
            w["text"] = "Selo"
    bank._candidates = bank._build(bank.words, {"AZURE_1": "SPEAKER_00"})
    found = bank.name_matches("SPEAKER_00", 0.0, 40.0, "kwi-Ekurhuleni nje")
    assert [m["text"] for m in found] == ["Ekurhuleni"] and found[0]["similarity"] >= ot.NAME_SIMILARITY_LONG          # 0.67 alike: enough for a ten-letter name
    assert bank.name_matches("SPEAKER_00", 0.0, 40.0, "u-Cele nje") == []                                            # a four-letter name is held to the old bar


def test_a_name_the_speaker_draws_out_in_the_window_is_taken_from_where_they_say_it_at_their_usual_pace(tmp_path):
    bank = _bank(tmp_path)
    for w in bank.words:
        if w["text"] != "w5":
            continue
        if 10.0 <= float(w["start"]) < 20.0:                      # the usual saying: a third of a second
            w["text"] = "Anika"
        elif 20.0 <= float(w["start"]) < 30.0:                    # drawn out: more than a second for a short name (prod-s2 unit 2, 1.26 s)
            w["text"] = "Anika"
            w["end"] = float(w["start"]) + 1.3
    bank._candidates = bank._build(bank.words, {"AZURE_1": "SPEAKER_00"})
    slow = bank.primer_for("SPEAKER_00", 20.0, 30.0, "u-Anika iyaphikelela")                       # the window holds only the drawn-out one
    assert slow is not None and [t for t, _, _ in slow["snippets"]] == ["Anika"]
    assert slow["snippets"][0][2] < 0.8                                                            # the usual saying from the other stretch, not the 1.3 s one
    kept = bank.primer_for("SPEAKER_00", 10.0, 20.0, "u-Anika iyaphikelela")
    assert kept is not None and kept["snippets"][0][2] < 0.8                                       # a usual saying in the window stays
    assert bank.typical_chars_per_s("SPEAKER_00") > 5.0


def test_a_drawn_out_name_with_no_other_saying_in_the_job_is_still_used_as_before(tmp_path):
    bank = _bank(tmp_path)
    for w in bank.words:
        if w["text"] == "w5" and 20.0 <= float(w["start"]) < 30.0:
            w["text"] = "Zenzele"
            w["end"] = float(w["start"]) + 1.9
    bank._candidates = bank._build(bank.words, {"AZURE_1": "SPEAKER_00"})
    primer = bank.primer_for("SPEAKER_00", 20.0, 30.0, "u-Zenzele uthe")
    assert primer is not None and primer["snippets"][0][2] > 1.0                                  # nothing better in the job: the one there is


def test_a_word_alike_only_by_its_letters_is_not_taken_for_a_long_name_and_a_name_written_as_two_words_is_cut_whole(tmp_path):
    bank = _bank(tmp_path)
    for w in bank.words:
        if w["text"] == "w5" and 10.0 <= float(w["start"]) < 20.0:
            w["text"] = "Action"
        elif w["text"] == "w6" and 10.0 <= float(w["start"]) < 20.0:
            w["text"] = "SA"
        elif w["text"] == "w5" and 20.0 <= float(w["start"]) < 30.0:
            w["text"] = "national"
    bank._candidates = bank._build(bank.words, {"AZURE_1": "SPEAKER_00"})
    two = bank.name_matches("SPEAKER_00", 10.0, 20.0, "kwi-ActionSA nje")
    assert [m["text"] for m in two] == ["ActionSA"] and two[0]["source_text"] == "Action SA" and two[0]["last"] - two[0]["first"] == 1          # "Action" alone would teach half the name
    assert bank.name_matches("SPEAKER_00", 20.0, 30.0, "kwi-ActionSA nje") == []                                               # "national": 0.75 alike, half its consonants: not the name (prod-s2 unit 6)


def test_a_text_is_counted_in_syllables_with_acronyms_said_letter_by_letter():
    assert ot.syllables("ANC") == 3 and ot.syllables("MMC") == 3 and ot.syllables("WHO") == 5
    assert ot.syllables("details") == 2 and ot.syllables("Ekurhuleni") == 5 and ot.syllables("Johannesburg") == 4
    assert ot.syllables("") == 0


def test_a_name_said_faster_than_the_reference_is_slowed_toward_its_syllable_speed_with_the_text_and_pitch_kept(tmp_path):
    import shutil
    if not shutil.which("ffmpeg"):
        import pytest
        pytest.skip("ffmpeg is not installed here")
    bank = _bank_with_a_name(tmp_path)
    primer = bank.primer_for("SPEAKER_00", 0.0, 40.0, "Siyabonga uPhineas Manyama ukhulumile.")
    base = bank.as_reference(bank.ranked("SPEAKER_00", 0, 40000)[0])
    plain = bank.primed(base, primer)
    matched = bank.primed(base, primer, 1.5)
    said = primer["snippets"][0][2]
    faster = (ot.syllables(primer["snippets"][0][0]) / said) / (ot.syllables(base.text) / base.seconds)
    assert plain.text == matched.text                                                              # the transcript is the same words
    if faster > 1.15:
        extra = matched.seconds - plain.seconds
        assert 0.1 < extra <= 0.5 * said * primer["reps"] + 0.1                                    # each copy is longer, by at most half again
    assert bank.primed(base, primer, 0.0).seconds == plain.seconds                                 # switched off: as before
    data = np.sin(2 * np.pi * 200 * np.arange(RATE) / RATE).astype(np.float32)
    slowed = ot.stretch_audio(data, RATE, 1.5)
    assert abs(len(slowed) / RATE - 1.5) < 0.1 and ot.stretch_audio(data, RATE, 1.0) is data
    spectrum = np.abs(np.fft.rfft(slowed[: RATE]))
    assert abs(np.argmax(spectrum) - 200) <= 3                                                      # the pitch did not move


def test_a_primed_sentence_can_be_pinned_to_the_length_the_plain_reference_gives_it(tmp_path):
    bank = _bank_with_a_name(tmp_path)
    spans = ["Siyabonga uPhineas Manyama ukhulumile kakhulu namhlanje."]

    def requests_for(pin):
        client = ScriptedClient(lambda call, ref: [_span_audio(), _span_audio(), _span_audio()])
        backend = ot.OmniVoiceTTSBackend(client, banks={"job": bank})
        backend.pin_to_reference = pin
        backend.speak(GROUP, spans, [], "job")
        return client.pins

    free, pinned = requests_for(False), requests_for(True)
    assert all(p is None for p in free[:1])                                                         # the first pass is never pinned
    primed_pins = [p for p in pinned if p]
    assert primed_pins and all(len(p) == 1 and p[0] > 1.0 for p in primed_pins)                     # the primed generation carries a length, from the plain reference


def test_with_priming_off_no_name_is_primed_and_none_is_kept_out_of_the_dictionary(tmp_path):
    bank = _bank_with_a_name(tmp_path)
    backend = ot.OmniVoiceTTSBackend(ScriptedClient(lambda call, ref: [_span_audio()]), banks={"job": bank})
    group = {**GROUP, "parts": [{"type": "text", "segment_id": "s", "text": "Siyabonga uPhineas Manyama ukhulumile."}]}
    assert backend.span_primers(group, ["Siyabonga uPhineas Manyama ukhulumile."], "job")[0] is not None
    backend.priming = False
    assert backend.span_primers(group, ["Siyabonga uPhineas Manyama ukhulumile."], "job") == [None]
    client = ScriptedClient(lambda call, ref: [_span_audio()])
    quiet = ot.OmniVoiceTTSBackend(client, banks={"job": bank})
    quiet.priming = False
    quiet.speak(group, ["Siyabonga uPhineas Manyama ukhulumile."], [], "job")
    assert all(ref.text == bank.as_reference(bank.ranked("SPEAKER_00", 0, 40000)[0]).text for ref in client.refs)          # only the reference clip, never names in front of it


def _words_at(spans):
    return [{"start": a, "end": z} for a, z in spans]


def test_a_stretch_of_words_is_widened_to_real_pauses_in_both_generations_and_touching_stretches_become_one():
    # five words; a pause of 0.3 s before word 2 and after word 3 in both generations; words 3 and 4 run together, and so do 0 and 1
    host = _words_at([(0.0, 0.4), (0.45, 0.85), (1.15, 1.5), (1.52, 1.9), (2.2, 2.6)])
    snippet = _words_at([(0.0, 0.4), (0.44, 0.9), (1.2, 1.55), (1.57, 1.95), (2.3, 2.7)])
    assert ot.pause_bounded(2, 3, 5, host, 0, snippet, 0) == (2, 3)                                   # already against pauses
    assert ot.pause_bounded(3, 3, 5, host, 0, snippet, 0) == (2, 3)                                   # word 3 begins in continuous speech with word 2: the stretch widens to the pause before it
    assert ot.pause_bounded(1, 1, 5, host, 0, snippet, 0) == (0, 1)                                   # and word 1 runs on from word 0
    assert ot.pause_bounded(3, 3, 5, host, 0, snippet, 0, max_extra=0) == (3, 3)
    assert ot.merge_regions([(0, 1), (2, 3), (6, 7)]) == [(0, 3), (6, 7)] and ot.merge_regions([(4, 5), (1, 2)]) == [(1, 2), (4, 5)]


def test_the_refined_splice_blends_with_equal_power_matches_the_name_to_its_host_and_keeps_the_audio_whole():
    rate = RATE
    t = np.arange(rate * 4) / rate
    host = (0.2 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
    snippet = (0.15 * np.sin(2 * np.pi * 180 * t + 0.7)).astype(np.float32)                          # the same voice, a quarter quieter, a different phase
    times = [{"start": 0.2, "end": 0.9}, {"start": 1.2, "end": 1.9}, {"start": 2.2, "end": 2.9}]
    s_times = [{"start": 0.2, "end": 0.9}, {"start": 1.2, "end": 1.9}, {"start": 2.2, "end": 2.9}]
    cut = lambda audio, t0, t1: (t0 + t1) / 2.0                                                      # noqa: E731
    plain = ot.swap_word_run(host, rate, times, 1, 1, snippet, s_times, 1, 1, cut)
    refined = ot.swap_word_run(host, rate, times, 1, 1, snippet, s_times, 1, 1, cut, refine=True)
    assert plain is not None and refined is not None and abs(len(plain[0]) - len(refined[0])) < 0.05 * rate
    middle = refined[0][int(1.3 * rate): int(1.8 * rate)]
    assert 0.17 < float(np.sqrt(np.mean(middle ** 2))) * np.sqrt(2) < 0.23                          # the name came in at the host's level (0.2), not its own (0.15)
    around = refined[0][int(1.1 * rate): int(1.3 * rate)]
    assert float(np.max(np.abs(np.diff(around)))) < 0.1                                              # no click across the join
    eq = ot._crossfade_equal(np.ones(200, dtype=np.float32), np.ones(200, dtype=np.float32), 100)
    assert float(eq[100:200].max()) > 1.3 and float(eq[100:200].min()) > 0.95                         # equal power: two equal signals swell to 1.41 in the middle of the blend, they do not dip


def test_a_name_with_a_prefix_is_joined_inside_the_prefix_and_the_word_before_stays_the_hosts():
    rate = RATE
    t = np.arange(rate * 4) / rate
    host = (0.2 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
    snippet = (0.2 * np.sin(2 * np.pi * 180 * t + 1.1) * (1.0 + 0.3 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)          # the same voice, another rendition, a little later in the sentence
    times = [{"start": 0.2, "end": 0.9}, {"start": 1.2, "end": 2.2}, {"start": 2.5, "end": 3.2}]
    s_times = [{"start": 0.2, "end": 0.9}, {"start": 1.5, "end": 2.5}, {"start": 2.8, "end": 3.5}]
    cut = lambda audio, t0, t1: (t0 + t1) / 2.0                                                      # noqa: E731
    words = "kodwa ama-details okugcina".split()
    assert ot.prefix_share(["baphothule", "ama-details"], 1) == 0.3 and ot.prefix_share(words, 1) == 0.3 and ot.prefix_share(["ama-details"], 0) is None and ot.prefix_share(["bonke", "details"], 1) is None
    out = ot.swap_word_run(host, rate, times, 1, 1, snippet, s_times, 1, 1, cut, refine=True, inside=0.3)
    assert out is not None
    joined = out[0]
    n = min(len(joined), len(host))
    differs = np.flatnonzero(np.abs(joined[:n] - host[:n]) > 1e-6)
    assert differs.size and 1.2 <= differs[0] / rate <= 1.5                                           # the host is untouched until the prefix, and the cross-fade begins inside it
    assert float(np.max(np.abs(np.diff(joined[int(1.15 * rate): int(1.6 * rate)])))) < 0.1            # no click across the join
    found = ot._prefix_cut(host, int(1.2 * rate), int(1.5 * rate), snippet, int(1.5 * rate), int(1.8 * rate), int(0.02 * rate), 24)
    assert found is not None and found[0] > 0.9 and int(1.2 * rate) + int(0.02 * rate) <= found[1] <= int(1.5 * rate) and int(1.5 * rate) <= found[2] and found[2] + int(0.02 * rate) <= int(1.8 * rate)          # both overlapping stretches lie wholly inside the prefix
    way_h, way_s = (found[1] - int(0.02 * rate) - int(1.2 * rate)) / (int(0.3 * rate) - int(0.02 * rate)), (found[2] - int(1.5 * rate)) / (int(0.3 * rate) - int(0.02 * rate))
    assert abs(way_h - way_s) <= ot.PREFIX_JOIN_SLACK + 0.05                                          # as far through its prefix in one as in the other: the prefix is said once
    assert ot._prefix_cut(host, 0, 100, snippet, 0, 100, int(0.02 * rate), 24) is None                  # a prefix shorter than the cross-fade is not joined inside
    assert ot.swap_regions("kodwa baphothule ama-details okugcina".split(), {"details", "ama-details"}, with_word_before=False) == [(2, 2)]


def test_with_host_per_draw_every_draw_has_a_first_pass_of_its_own_and_without_it_the_draws_share_one(tmp_path):
    bank = _bank_with_a_name(tmp_path)
    spans = ["Okokuqala uPhineas Manyama kuhle."]

    def first_pass_requests(per_draw):
        client = ScriptedClient(lambda call, ref: [_span_audio(), _span_audio(), _span_audio()])
        backend = ot.OmniVoiceTTSBackend(client, banks={"job": bank})
        backend.host_per_draw = per_draw
        backend.speak(GROUP, spans, [], "job", all_takes=True)
        unprimed = [r for r, ref in zip(client.requests, client.refs) if ref.text == bank.as_reference(bank.ranked("SPEAKER_00", 0, 40000)[0]).text]
        return len(unprimed)

    shared, own = first_pass_requests(False), first_pass_requests(True)
    assert own == 3 * shared                                                                       # one first pass per draw, three draws


def test_the_host_per_draw_setting_is_a_runs_own_voice_setting(tmp_path):
    from mathula_tv import console as console_module
    assert "host_per_draw" in open(console_module.__file__, encoding="utf-8").read()


def test_a_drawn_out_name_is_kept_in_the_primer_when_asked_for_the_speakers_own_saying(tmp_path):
    bank = _bank(tmp_path)
    for w in bank.words:
        if w["text"] != "w5":
            continue
        if 10.0 <= float(w["start"]) < 20.0:
            w["text"] = "Anika"
        elif 20.0 <= float(w["start"]) < 30.0:
            w["text"] = "Anika"
            w["end"] = float(w["start"]) + 1.3
    bank._candidates = bank._build(bank.words, {"AZURE_1": "SPEAKER_00"})
    usual = bank.primer_for("SPEAKER_00", 20.0, 30.0, "u-Anika iyaphikelela")
    own = bank.primer_for("SPEAKER_00", 20.0, 30.0, "u-Anika iyaphikelela", usual_pace=False)
    assert usual["snippets"][0][2] < 0.8 and own["snippets"][0][2] > 1.0                           # the usual saying from the other stretch, or the 1.3 s the speaker took in this window


def test_a_word_of_a_name_the_source_does_not_say_is_left_out_of_the_match_and_the_name_is_primed_without_it(tmp_path):
    bank = _bank(tmp_path)
    for w in bank.words:                                                                          # "...the EFF's Mpile Maudwe is now the deputy mayor": the dub says "Omphile Maotwe we-EFF"; the source's "is" is the verb
        if 10.0 <= float(w["start"]) < 20.0 and w["text"] in ("w5", "w6", "w7"):
            heard = {"w5": "Mpile", "w6": "Maudwe", "w7": "is"}[w["text"]]
            w["text"], w["restored"] = heard, {"Mpile": "Omphile", "Maudwe": "Maotwe", "is": None}[heard]
    bank._candidates = bank._build(bank.words, {"AZURE_1": "SPEAKER_00"})
    found = bank.name_matches("SPEAKER_00", 0.0, 40.0, "kanti u-Omphile Maotwe we-EFF useyiphini lemeya")
    assert [m["text"] for m in found] == ["Omphile Maotwe"]                                      # not "Omphile Maotwe EFF": nothing in the source says EFF there
    primer = bank.primer_for("SPEAKER_00", 0.0, 40.0, "kanti u-Omphile Maotwe we-EFF useyiphini lemeya")
    assert [t for t, _, _ in primer["snippets"]] == ["Omphile Maotwe"] and "eff" not in primer["names"]



def test_a_word_the_listener_decided_is_not_copied_from_the_speaker_is_not_a_name_to_prime(tmp_path):
    bank = _bank_with_a_name(tmp_path)
    assert any("Phineas" in m["tokens"] for m in bank.name_matches("SPEAKER_00", 0.0, 40.0, "Siyabonga uPhineas Manyama ukhulumile."))
    bank.not_primed = frozenset({"phineas"})
    found = bank.name_matches("SPEAKER_00", 0.0, 40.0, "Siyabonga uPhineas Manyama ukhulumile.")
    assert all("Phineas" not in m["tokens"] for m in found)



def test_a_speakers_reference_is_their_slowest_clip_nothing_is_left_out_and_the_listeners_choice_comes_first(tmp_path):
    bank = _bank(tmp_path)
    bank.aligner = lambda text, audio, rate: []
    bank.REFERENCE_PACE_CEILING = 0.0                                                                    # every clip is above the ceiling: the slowest is wanted
    cands = [c for c in bank._candidates if c["speaker"] == "SPEAKER_00"]
    assert len(cands) >= 4
    rate = lambda c: sum(ch.isalpha() for ch in c["text"]) / max(c["end"] - c["start"], 0.1)
    for c in cands:
        bank._quality_cache[f"{float(c['start']):.2f}-{float(c['end']):.2f}"] = {"fidelity": 0.5}
    order = sorted(cands, key=lambda c: bank._rank_key("SPEAKER_00", c))
    assert len(order) == len(cands)                                                                      # every clip is in the list
    assert [round(rate(c), 1) for c in order] == sorted(round(rate(c), 1) for c in cands)                 # slowest first
    bank.reference_overrides = {"SPEAKER_00": float(cands[3]["start"])}
    assert min(cands, key=lambda c: bank._rank_key("SPEAKER_00", c))["start"] == cands[3]["start"]        # the ear outranks the measure


def test_the_slowest_clip_leads_only_where_the_aligner_hears_its_transcript_and_clips_of_one_pace_go_to_the_better_heard(tmp_path):
    bank = _bank(tmp_path)
    bank.aligner = lambda text, audio, rate: []
    bank.REFERENCE_PACE_CEILING = 0.0
    cands = [c for c in bank._candidates if c["speaker"] == "SPEAKER_00"]
    rate = lambda c: sum(ch.isalpha() for ch in c["text"]) / max(c["end"] - c["start"], 0.1)
    put = lambda c, fidelity: bank._quality_cache.__setitem__(f"{float(c['start']):.2f}-{float(c['end']):.2f}", {"fidelity": fidelity})
    by_pace = sorted(cands, key=rate)
    slowest, next_slowest, fastest = by_pace[0], by_pace[1], by_pace[-1]
    for c in cands:
        put(c, 0.80)
    put(slowest, 0.30)                                                                                 # its transcript is not what is said: its pace is not believed
    put(fastest, 0.99)
    order = sorted(cands, key=lambda c: bank._rank_key("SPEAKER_00", c))
    assert order[0]["start"] == next_slowest["start"] and order[-1]["start"] == slowest["start"]       # the slowest believed clip leads; the unbelieved one is last, not dropped
    assert len(order) == len(cands)
    put(slowest, 0.80)
    assert min(cands, key=lambda c: bank._rank_key("SPEAKER_00", c))["start"] == slowest["start"]     # heard as well as the rest, the slowest leads
    twin = dict(fastest, start=fastest["start"] + 1000.0, end=fastest["end"] + 1000.0)                  # a clip of the very same pace, heard worse
    put(twin, 0.20)
    assert min([twin, fastest], key=lambda c: bank._rank_key("SPEAKER_00", c))["start"] == fastest["start"]


def test_with_a_reference_per_unit_the_clip_inside_the_units_own_window_comes_first_and_otherwise_the_nearest_pace(tmp_path):
    bank = _bank(tmp_path)
    cands = sorted([c for c in bank._candidates if c["speaker"] == "SPEAKER_00"], key=lambda c: c["start"])
    assert len(cands) >= 3
    inside, other = cands[1], cands[-1]
    bank.reference_per_unit = True
    first = bank.ranked("SPEAKER_00", int(inside["start"] * 1000), int(inside["end"] * 1000))
    assert first[0]["start"] == inside["start"]                                                       # the unit holds a clip of the speaker's own: that one
    far = bank.ranked("SPEAKER_00", 0, 1000)                                                           # a window with no clip of its own (the first second): pace and nearness decide, and every clip stays in the list
    assert {c["start"] for c in far} >= {c["start"] for c in cands}
    pace = bank._unit_pace("SPEAKER_00", inside["start"], inside["end"])
    assert pace is None or pace > 0



def test_every_unit_is_asked_for_the_plain_speed_whatever_clip_matches_it(tmp_path):
    bank = _bank(tmp_path)
    cands = sorted([c for c in bank._candidates if c["speaker"] == "SPEAKER_00"], key=lambda c: c["start"])
    client = ScriptedClient(lambda call, ref: [_span_audio()])
    backend = ot.OmniVoiceTTSBackend(client, banks={"job": bank})
    group = {**GROUP, "start_ms": int(cands[1]["start"] * 1000), "source_end_ms": int(cands[1]["end"] * 1000)}
    assert backend.unit_speed(group, "job") == backend.speed == 1.0
    backend.speak(group, ["Sawubona baba."], [], "job")
    assert set(client.speeds) == {1.0}                                                                   # the reference clip sets the pace; nothing is pinned


def test_the_client_asks_the_service_for_a_clips_pace_once(monkeypatch):
    import mathula_tv.dub_agent as agent

    calls = []
    monkeypatch.setattr(agent, "post_with_retry", lambda url, headers, body, **kw: calls.append((url, body)) or {"tokens_per_weight": 1.7, "ref_tokens": 170})
    client = ot.OmniVoiceClient("https://voice.example")
    monkeypatch.setattr(client, "_id_token", lambda: "token")
    first = client.estimate(b"wav", "hello there")
    second = client.estimate(b"wav", "hello there")
    assert first is second and len(calls) == 1 and calls[0][0] == "https://voice.example/v1/estimate"
    assert calls[0][1]["ref_text"] == "hello there" and "texts" not in calls[0][1]


def test_the_pin_does_not_depend_on_the_service_being_asked(tmp_path):
    bank = _bank(tmp_path)
    assert not hasattr(bank, "pace_source") and not hasattr(bank, "omni_pace")                              # the pin is our copy of the formula, checked against the service by a script



def test_a_stray_word_of_the_next_segment_at_the_edge_of_a_window_does_not_cost_the_segment_its_corrections(tmp_path):
    rate = 16000
    path = tmp_path / "mix.wav"
    sf.write(str(path), np.zeros((rate * 60, 2), dtype=np.float32), rate, subtype="PCM_16")
    words = [{"text": "residents", "start": 1.0, "end": 1.5, "raw_speaker": "AZURE_1"}, {"text": "of", "start": 1.5, "end": 1.7, "raw_speaker": "AZURE_1"},
             {"text": "Tawane", "start": 1.7, "end": 2.3, "raw_speaker": "AZURE_1"}, {"text": "to", "start": 2.3, "end": 2.5, "raw_speaker": "AZURE_1"},
             {"text": "govern", "start": 2.5, "end": 3.0, "raw_speaker": "AZURE_1"},
             {"text": "it", "start": 3.02, "end": 3.2, "raw_speaker": "AZURE_1"}]                     # the next segment's first word, 0.02 s after this one ends
    bank = ot.ReferenceBank(words, {"AZURE_1": "SPEAKER_00"}, path, cache_dir=tmp_path / "cache")
    segment = {"start_ms": 1000, "end_ms": 3000, "changed": True, "source_text": "residents of Tawane to govern", "restored_text": "residents of Tshwane to govern"}
    assert bank.restore([segment]) == 1
    assert [bank._said(w) for w in bank.words][:5] == ["residents", "of", "Tshwane", "to", "govern"] and bank._said(bank.words[5]) == "it"
    elsewhere = {**segment, "source_text": "residents of Tawane to govern now", "restored_text": "residents of Tshwane to govern now"}
    assert bank.restore([elsewhere]) == 0                                                              # words that do not line up are still left as heard: no guessing



def test_a_name_the_speaker_mumbles_in_the_unit_is_taken_from_where_the_same_speaker_says_it_clearly(tmp_path):
    rate = 16000
    path = tmp_path / "mix.wav"
    sf.write(str(path), np.zeros((rate * 90, 2), dtype=np.float32), rate, subtype="PCM_16")
    def say(start, name):
        return [{"text": "of", "start": start, "end": start + 0.2, "raw_speaker": "AZURE_1"}, {"text": name, "start": start + 0.2, "end": start + 0.8, "raw_speaker": "AZURE_1"},
                {"text": "is", "start": start + 0.8, "end": start + 1.0, "raw_speaker": "AZURE_1"}]
    words = say(1.0, "Tshwane") + _sentence(10.0, 26, 0.32) + say(40.0, "Tshwane") + _sentence(50.0, 26, 0.31)
    bank = ot.ReferenceBank(words, {"AZURE_1": "SPEAKER_00"}, path, cache_dir=tmp_path / "cache")
    bank.min_clarity = 0.1
    mumbled, clear = next(i for i, w in enumerate(bank.words) if w["text"] == "Tshwane"), max(i for i, w in enumerate(bank.words) if w["text"] == "Tshwane")
    bank.source_clarity = lambda a, z, name: 0.05 if a == mumbled else 0.3
    found = bank.name_matches("SPEAKER_00", 0.0, 3.0, "izakhamuzi zaseTshwane ukuba")
    assert found and found[0]["borrowed"] and found[0]["first"] == clear                          # the window's own saying (0.05) is not heard; the clear one at 40 s is the speaker's
    bank.source_clarity = lambda a, z, name: 0.05
    assert not bank.name_matches("SPEAKER_00", 0.0, 3.0, "izakhamuzi zaseTshwane ukuba")            # nowhere clear: nothing to copy, the dictionary reads it
    bank.source_clarity = lambda a, z, name: 0.3
    assert not [m for m in bank.name_matches("SPEAKER_00", 0.0, 3.0, "izakhamuzi zaseTshwane ukuba") if m.get("borrowed")]          # a saying that can be heard is used as it is


def test_a_word_that_only_sounds_like_the_name_is_never_borrowed_for_it(tmp_path):
    rate = 16000
    path = tmp_path / "mix.wav"
    sf.write(str(path), np.zeros((rate * 90, 2), dtype=np.float32), rate, subtype="PCM_16")
    def say(start, name):
        return [{"text": "of", "start": start, "end": start + 0.2, "raw_speaker": "AZURE_1"}, {"text": name, "start": start + 0.2, "end": start + 0.8, "raw_speaker": "AZURE_1"},
                {"text": "is", "start": start + 0.8, "end": start + 1.0, "raw_speaker": "AZURE_1"}]
    words = say(1.0, "Tshwane") + _sentence(10.0, 26, 0.32) + say(40.0, "Tswani") + _sentence(50.0, 26, 0.31)        # "Tswani" is 0.9 alike to Tshwane by sound, said once, and nothing says it is the name
    bank = ot.ReferenceBank(words, {"AZURE_1": "SPEAKER_00"}, path, cache_dir=tmp_path / "cache")
    bank.min_clarity = 0.1
    mumbled = next(i for i, w in enumerate(bank.words) if w["text"] == "Tshwane")
    bank.source_clarity = lambda a, z, name: 0.05 if a == mumbled else 0.3
    assert not bank.name_matches("SPEAKER_00", 0.0, 3.0, "izakhamuzi zaseTshwane ukuba")                          # not borrowed from a look-alike
    bank.words[next(i for i, w in enumerate(bank.words) if w["text"] == "Tswani")]["restored"] = "Tshwane"          # the job's own correction says it is the name
    assert bank.name_matches("SPEAKER_00", 0.0, 3.0, "izakhamuzi zaseTshwane ukuba")[0]["borrowed"]



def test_a_join_where_both_tracks_have_speech_and_do_not_agree_takes_the_next_word_and_is_made_after_it(monkeypatch):
    rate = RATE
    words = [(0.1, 0.5), (0.6, 1.0), (1.15, 1.55), (1.7, 2.1)]
    host, snippet = _spoken(rate, 2.3, words, 150), _spoken(rate, 2.3, words, 300)
    real = ot.sync_join

    def probe(agree_after):
        def fake(host_a, c_host, snippet_a, c_snippet, rate_a, width):
            out = real(host_a, c_host, snippet_a, c_snippet, rate_a, width)
            return {**out, "env_corr": 0.9 if c_host / rate_a > agree_after else 0.1, "level_host": 0.8, "level_snippet": 0.9}
        return fake

    notes: list = []
    monkeypatch.setattr(ot, "sync_join", probe(0.0))                                       # the tracks agree wherever it is joined
    assert ot.mix_word_run(host, rate, _words_at(words), 1, 1, host * 0 + snippet, _words_at(words), 1, 1, sync=False, notes=notes) is not None
    assert notes[0]["words"] == [1, 1]
    notes.clear()
    monkeypatch.setattr(ot, "sync_join", probe(1.1))                                       # they disagree at the join beside the name, and agree after the next word
    assert ot.mix_word_run(host, rate, _words_at(words), 1, 1, snippet, _words_at(words), 1, 1, sync=False, notes=notes) is not None
    assert notes[0]["words"] == [1, 2] and notes[0]["joins"][1]["host_s"] > 1.4          # the next word is the primed sentence's too, and the join is after it
    notes.clear()
    monkeypatch.setattr(ot, "sync_join", probe(9.0))                                       # they never agree: it stops after the extensions it is allowed and still joins
    assert ot.mix_word_run(host, rate, _words_at(words), 1, 1, snippet, _words_at(words), 1, 1, sync=False, notes=notes) is not None
    assert notes[0]["words"][0] == 1 and notes[0]["words"][1] <= 1 + ot.MIX_EXTEND_WORDS



def test_the_next_word_can_be_taken_when_the_host_has_more_words_than_the_primed_sentence(monkeypatch):
    rate = RATE
    lead = [(0.1, 0.4), (0.5, 0.8), (0.9, 1.2), (1.3, 1.6)]                                            # the host carries a lead sentence the primed sentence does not
    body = [(1.8, 2.2), (2.3, 2.7), (2.85, 3.25), (3.4, 3.8)]                                         # lead word, name, next word, one more
    host_words = lead + body
    snippet_words = [(0.1, 0.5), (0.6, 1.0), (1.15, 1.55), (1.7, 2.1)]                                # the primed sentence is the body alone: 4 words against the host's 8
    host, snippet = _spoken(rate, 4.0, host_words, 150), _spoken(rate, 2.3, snippet_words, 300)
    real = ot.sync_join

    def fake(host_a, c_host, snippet_a, c_snippet, rate_a, width):
        out = real(host_a, c_host, snippet_a, c_snippet, rate_a, width)
        return {**out, "env_corr": 0.9 if c_host / rate_a > 3.0 else 0.1, "level_host": 0.8, "level_snippet": 0.9}

    monkeypatch.setattr(ot, "sync_join", fake)
    notes: list = []
    out = ot.mix_word_run(host, rate, _words_at(host_words), 5, 5, snippet, _words_at(snippet_words), 1, 1, sync=False, notes=notes)
    assert out is not None and notes[0]["words"] == [5, 6]                                              # the weak join beside the name moved to after the next word, though 7 is past the end of the primed sentence's list



def test_the_time_a_unit_leaves_short_of_its_window_goes_into_the_joins_between_its_spans(tmp_path):
    backend = _backend(tmp_path, ScriptedClient(lambda call, ref: [_span_audio()]))
    group = {"speaker_id": "SPEAKER_00", "start_ms": 0, "source_end_ms": 30000, "source_span_ms": 30000}
    backend.estimate_seconds = lambda g, info, root: 26.0                                               # the speech and its joins take 26 s of a 30 s window
    assert backend._spread_slack(group, ["a", "b", "c"], [150, 150], None) == [150, 150]               # off by default
    backend.spread_slack = True
    spread = backend._spread_slack(group, ["a", "b", "c"], [150, 150], None)
    assert spread == [1500, 1500]                                                                      # 0.7 x 4 s over two equal joins is 1.4 s each: held at the 1.5 s cap
    backend.estimate_seconds = lambda g, info, root: 29.0
    assert backend._spread_slack(group, ["a", "b", "c"], [150, 150], None) == [150 + 350, 150 + 350]  # 0.7 x 1 s over two equal joins
    assert backend._spread_slack(group, ["a"], [], None) == []                                         # one span has no join to put it in
    backend.estimate_seconds = lambda g, info, root: 29.8
    assert backend._spread_slack(group, ["a", "b"], [150], None) == [150]                              # 0.2 s left: not worth a pause
    backend.estimate_seconds = lambda g, info, root: 10.0                                               # a long way short: each join is capped
    assert all(g <= backend.SLACK_GAP_MAX_MS for g in backend._spread_slack(group, ["a", "b", "c"], [150, 150], None))
    backend.estimate_seconds = lambda g, info, root: 26.0
    backend.SLACK_SHARE = 0.4                                                                          # a smaller share so that neither join reaches the cap
    longer = backend._spread_slack(group, ["a", "b", "c"], [150, 900], None)
    assert longer[1] - 900 > longer[0] - 150                                                           # the join the source speaker made longer takes the larger share



def test_a_units_shortfall_is_counted_as_pauses_only_for_the_units_that_spread_and_only_up_to_what_its_joins_can_take(tmp_path):
    backend = _backend(tmp_path, ScriptedClient(lambda call, ref: [_span_audio()]))
    group = {"group_id": "u-03", "speaker_id": "SPEAKER_00", "start_ms": 0, "source_end_ms": 30000, "source_span_ms": 30000}
    backend.plan = lambda g, info, root: (["a", "b", "c"], [150, 150])
    assert backend.spread_pause_ms(group, {}, None, 4000) == 0                                          # not spreading: dead air as before
    backend.spread_slack = frozenset({"u-04"})
    assert backend.spread_pause_ms(group, {}, None, 4000) == 0                                          # another unit's setting
    backend.spread_slack = frozenset({"u-03"})
    assert backend.spread_pause_ms(group, {}, None, 2000) == 1400                                       # 70% of the shortfall, inside the room of two joins
    assert backend.spread_pause_ms(group, {}, None, 4000) == 2700                                       # 70% would be 2.8 s: the two joins have 2.7 s of room between them
    assert backend.spread_pause_ms(group, {}, None, 9000) == 2 * (backend.SLACK_GAP_MAX_MS - 150)       # a long way short: only what the joins can take
    assert backend.spread_pause_ms(group, {}, None, 200) == 0                                           # not worth a pause
    backend.plan = lambda g, info, root: (["only one"], [])
    assert backend.spread_pause_ms(group, {}, None, 4000) == 0                                          # one span has no join
    backend.spread_slack = True
    backend.plan = lambda g, info, root: (["a", "b"], [150])
    assert backend.spread_pause_ms({**group, "group_id": "any"}, {}, None, 1000) == 700                 # every unit, when it is switched on for all



def test_a_poor_join_before_the_name_is_not_moved_back_into_the_word_before_it(monkeypatch):
    rate = RATE
    words = [(0.1, 0.5), (0.6, 1.0), (1.15, 1.55), (1.7, 2.1), (2.2, 2.6)]
    host, snippet = _spoken(rate, 2.8, words, 150), _spoken(rate, 2.8, words, 300)
    real = ot.sync_join

    def fake(host_a, c_host, snippet_a, c_snippet, rate_a, width):
        out = real(host_a, c_host, snippet_a, c_snippet, rate_a, width)
        return {**out, "env_corr": 0.1 if c_host / rate_a < 1.2 else 0.9, "level_host": 0.8, "level_snippet": 0.9}          # the join before the name is a poor match, the one after it a good one

    monkeypatch.setattr(ot, "sync_join", fake)
    notes: list = []
    out = ot.mix_word_run(host, rate, _words_at(words), 3, 3, snippet, _words_at(words), 3, 3, sync=False, notes=notes)
    assert out is not None and notes[0]["words"] == [3, 3]                                             # the word before the name ("Ey" of "Akshen Es Ey") stays the host's: a name is not built from two generations



def test_a_name_with_a_spelled_acronym_in_it_is_never_rejected_for_the_aligners_poor_hearing_of_its_letters(tmp_path):
    bank = _bank(tmp_path)
    bank.aligner = lambda text, audio, rate: [{"start": 0.0, "end": 0.5, "score": 0.05, "letters": [("a", 0.0, 0.03), ("c", 0.1, 0.02)]}]       # it hears almost nothing of any name
    assert bank.source_clarity(1, 1, "Phineas") is not None and bank.source_clarity(1, 1, "Phineas") < 0.1                                    # an ordinary name it cannot hear: rejected as before
    for name in ("ActionSA", "EFF", "SABC", "ANC"):
        assert bank.source_clarity(1, 1, name) is None                                                                                      # a spelled acronym: it cannot tell, so the saying is kept
    match = {"first": 1, "last": 1, "tokens": ["ActionSA"], "text": "ActionSA"}
    assert bank._audible(match) is True


def test_an_acronym_on_its_own_is_never_taken_from_the_speaker_but_a_name_with_one_in_it_still_is(tmp_path):
    """The speaker says "MMCs" (the English plural); the dub writes "sinama-MMC".  Mixing his saying in was heard broken, the acronym read as written was heard good (2026-11-30)."""
    bank = _bank(tmp_path)
    for w in bank.words:
        if 10.0 <= float(w["start"]) < 20.0 and w["text"] in ("w5", "w6", "w7"):
            w["text"] = {"w5": "Phineas", "w6": "Manyama,", "w7": "MMCs"}[w["text"]]
    bank._candidates = bank._build(bank.words, {"AZURE_1": "SPEAKER_00"})
    assert ot.is_acronym("MMC") and ot.is_acronym("EFF") and ot.is_acronym("SABC") and not ot.is_acronym("ActionSA") and not ot.is_acronym("Canny") and not ot.is_acronym("A")
    assert bank.name_matches("SPEAKER_00", 0.0, 40.0, "Sibonile sinama-MMC angu-ten") == []                    # the acronym alone: read as written
    found = bank.name_matches("SPEAKER_00", 0.0, 40.0, "Sibonile u-Phineas Manyama kanye nama-MMC")
    assert [m["text"] for m in found] == ["Phineas Manyama"]                                                 # a name beside it is still the speaker's saying


def test_a_hole_inside_a_word_in_the_first_take_makes_one_more_take_that_is_kept_only_where_it_is_better(tmp_path, monkeypatch):
    client = ScriptedClient(lambda call, ref: [_span_audio(), _span_audio()])
    backend = _backend(tmp_path, client)
    calls = {"n": 0}
    from mathula_tv import voice_takes as voice_takes_module

    def fake(core, rate, words, span=0):
        calls["n"] += 1
        return [{"kind": "hole_in_word", "word": "x", "span": span}] if calls["n"] <= 1 or calls["n"] == 3 else []          # span 0 has a hole in the first take and in the second, not in the third
    monkeypatch.setattr(voice_takes_module, "word_defects", fake)
    audio, rate, answer, report, reference = backend.speak(GROUP, ["Okokuqala kuhle. Siyabonga baba.", "Kunjalo nje."], [150], "job")
    assert report["takes"] == 3 and report["picked"][0] == 2 and report["picked"][1] == 0               # the span with the hole is taken from the third take (the second had one too), the other stays as it was; no more takes than MAX_TAKES
    backend.repair_defects = False
    calls["n"] = 0
    assert backend.speak(GROUP, ["Okokuqala kuhle. Siyabonga baba.", "Kunjalo nje."], [150], "job")[3]["takes"] == 1


def test_a_unit_that_already_has_its_draws_is_spoken_again_while_a_span_still_has_a_hole_in_a_word_and_never_more_than_two_more_times(tmp_path, monkeypatch):
    """Job 91448aa3 u3: a unit that carries names makes three draws, the first pass of the unit is shared by them, so a break in a word of a span with no name was in all three and the repair (one take, only
    for a unit with a single take) never ran: "ezidingekayo." was heard broken at 1:04."""
    client = ScriptedClient(lambda call, ref: [_span_audio(), _span_audio()])
    backend = _backend(tmp_path, client)
    backend.nameless_draws = 3
    calls = {"n": 0}
    from mathula_tv import voice_takes as voice_takes_module

    def fake(core, rate, words, span=0):
        calls["n"] += 1
        take = (calls["n"] - 1) // 2
        return [{"kind": "hole_in_word", "word": "x", "span": span}] if span == 0 and take < 4 else []          # span 0 is broken in the first four takes, whole in the fifth
    monkeypatch.setattr(voice_takes_module, "word_defects", fake)
    audio, rate, answer, report, reference = backend.speak(GROUP, ["Okokuqala kuhle. Siyabonga baba.", "Kunjalo nje."], [150], "job", all_takes=True)
    assert report["takes"] == 5 and report["picked"][0] == 4 and report["picked"][1] == 0          # three draws and two more; the broken span is taken from the last, the whole span stays as it was
    calls["n"] = 0
    monkeypatch.setattr(voice_takes_module, "word_defects", lambda core, rate, words, span=0: [{"kind": "hole_in_word", "word": "x", "span": span}] if span == 0 else [])
    assert backend.speak(GROUP, ["Okokuqala kuhle. Siyabonga baba.", "Kunjalo nje."], [150], "job", all_takes=True)[3]["takes"] == 5          # a break that no take mends is tried twice more and then left


def test_a_draw_with_a_hole_inside_a_word_is_not_picked_over_one_without_even_where_a_name_decides_the_choice():
    import mathula_tv.omnivoice_tts as ot

    draws = [{"name_s": 0.8, "score": 0.1, "clarity": 0.9, "defects": [("hole_in_word", "ezidingekayo.")]},
             {"name_s": 0.8, "score": 0.1, "clarity": 0.7, "defects": []},
             {"name_s": 0.8, "score": 0.1, "clarity": 0.8, "defects": [("hole_in_word", "a"), ("hole_in_word", "b")]}]
    assert ot.pick_take(draws) == 1                                                                      # the clearest name had a break in a word; the take without one is used
    assert ot.pick_take([{**d, "defects": [("hole_in_word", "x")]} for d in draws]) == 0                  # every draw has one: the choice is as before
    assert ot.pick_take([{**draws[0], "defects": [], "later": True}, {**draws[1], "later": True}, {**draws[2], "defects": []}]) == 2          # a repair take that did not mend the span is not used for it


def test_the_omnivoice_voice_is_given_plain_english_number_words_not_the_azure_respellings():
    # job 498abe36 1:23: "no-twenty-thirty-wan" came out as "twenty thirty", the short last syllable lost at the end of a dragged-out word.  The respellings ("wan", "faif", "thethi") were chosen against the retired Azure voice.
    from mathula_tv.native_dub import _native_dub_rules_only_text, _native_dub_tts_ready_text
    from mathula_tv.pronunciation import PronunciationDictionary

    assert _native_dub_rules_only_text("unyaka ka-2029 kanye no-2031.") == "unyaka ka-twenty-twenty-nine kanye no-twenty-thirty-one."
    assert _native_dub_rules_only_text("ka-2025") == "ka-twenty-twenty-five"
    assert _native_dub_rules_only_text("e-seat 31") == "e-seat thirty-one"
    assert _native_dub_rules_only_text("ngo-9.05") == "ngo-nine oh-five"
    assert _native_dub_rules_only_text("no-75") == "no-seventy-five"
    azure = PronunciationDictionary(dictionary_version="v1", language="zu-ZA")
    assert azure.apply("unyaka ka-2029 kanye no-2031.").tts_text == "unyaka ka-twenty-twenty-nine kanye no-twenty-thirty-wan."          # the Azure path keeps the respellings the ear chose for that voice
    assert azure.apply("ngo-9.30").tts_text == "ngo-nayn thethi"


def test_a_draw_whose_name_mix_left_a_splice_gap_is_not_picked_over_one_without():
    import mathula_tv.omnivoice_tts as ot

    draws = [{"name_s": 0.8, "score": 0.1, "clarity": 0.67, "defects": []},
             {"name_s": 0.8, "score": 0.1, "clarity": 0.62, "defects": []},
             {"name_s": 0.8, "score": 5.1, "clarity": 0.71, "defects": [("splice_gap", "esihlanganisa")]}]          # job 498abe36 span 3: the clearest name came with a word cut short
    assert ot.pick_take(draws) == 0
    assert ot.pick_take([{**d, "defects": [("splice_gap", "x")]} for d in draws]) == 2                           # every draw has one: the choice is as before
    assert ot.pick_take([{**d, "defects": [("stretched_word", "x")]} for d in draws]) == 2                       # other marks do not change the choice of a name span (the ear picks those by enunciation)


def test_a_pause_after_the_name_is_the_hosts_own_and_whole_where_the_primed_track_pauses_less():
    """job 498abe36 live-6 0:12 ("e-Tshwane, nakwezinye"): the host pauses after the name, the primed sentence says the next word almost at once.  The comma belongs to the next word: the name's tail is faded
    out into the start of the host's pause, and the host's pause and next word are kept whole."""
    rate = RATE
    host_words = [(0.1, 0.5), (0.6, 1.0), (1.45, 1.85)]                                               # a 0.45 s pause after the name
    snippet_words = [(0.1, 0.5), (0.6, 1.05), (1.17, 1.57)]                                           # 0.12 s in the primed sentence
    host, snippet = _spoken(rate, 2.0, host_words, 150), _spoken(rate, 1.7, snippet_words, 300)
    joined, moved = ot.mix_word_run(host, rate, _words_at(host_words), 1, 1, snippet, _words_at(snippet_words), 1, 1, sync=False)
    first_sound = 1.1 + int(np.argmax(np.abs(joined[int(1.1 * rate):]) > 0.05)) / rate                # the next word is heard no sooner than the host's pause allows
    assert first_sound - 1.05 >= 0.4                                                                  # the pause after the name is the host's 0.45 s, not the primed 0.12 s
    assert abs(_dominant(joined[-int(0.3 * rate):], rate) - 150) < 20                                  # and the next word is the host's own


def test_a_draw_whose_mix_lost_the_hosts_pause_after_a_name_is_set_aside_unless_every_draw_did():
    draws = [{"name_s": 0.5, "score": 1.0, "clarity": 0.90, "lost_pause": True}, {"name_s": 0.5, "score": 1.0, "clarity": 0.80, "lost_pause": False}, {"name_s": 0.5, "score": 1.0, "clarity": 0.70, "lost_pause": True}]
    assert ot.pick_take(draws) == 1                                                                      # the clearest draw ran the name into the next word; the one with its pause is used
    assert ot.pick_take([{**d, "lost_pause": True} for d in draws]) == 0                                  # all of them did: the clearest, as before


def test_the_agents_choice_of_a_clip_for_a_window_is_the_reference_of_units_in_it_and_clearing_it_restores_the_default(tmp_path):
    root = tmp_path / "work" / "experience" / "corpus" / "job1"
    root.mkdir(parents=True)
    bank = _bank(tmp_path)
    cands = sorted([c for c in bank._candidates if c["speaker"] == "SPEAKER_00"], key=lambda c: c["start"])
    backend = ot.OmniVoiceTTSBackend(ScriptedClient(lambda call, ref: [_span_audio()]), banks={str(root): bank})
    unit = {**GROUP, "speaker_id": "SPEAKER_00", "start_ms": 21000, "source_end_ms": 25000}
    default = backend.reference_for(unit, root).start_s
    other = next(c for c in cands if abs(c["start"] - default) > 1.0)
    backend.set_unit_reference(root, "SPEAKER_00", 20000, 30000, other["start"])
    assert abs(backend.reference_for(unit, root).start_s - other["start"]) < 0.3                            # the clip chosen (its edges are snapped a little)
    elsewhere = {**unit, "start_ms": 41000, "source_end_ms": 45000}
    assert backend.reference_for(elsewhere, root).start_s == backend.reference_for({**elsewhere, "speaker_id": "SPEAKER_00"}, root).start_s
    assert abs(backend.reference_for(elsewhere, root).start_s - other["start"]) > 0.3 or default == other["start"]    # outside the window nothing changes
    spoken = backend.speak(unit, ["Sawubona baba."], [], str(root))[4]                                        # the render speaks from the chosen clip too, not only the estimates
    assert abs(spoken.start_s - other["start"]) < 0.3
    backend.set_unit_reference(root, "SPEAKER_00", 22000, 24000, cands[0]["start"])                            # a new choice replaces the one it overlaps
    assert [r["clip_start"] for r in backend._unit_reference_ranges(root, "SPEAKER_00")] == [round(cands[0]["start"], 2)]
    backend.set_unit_reference(root, "SPEAKER_00", 22000, 24000, None)
    assert backend.reference_for(unit, root).start_s == default and not backend.unit_references_path(root).read_text().strip("{} \n")
    with pytest.raises(LookupError):
        bank.reference_at(12345.0)


def test_the_agent_sees_each_speakers_clips_with_the_pace_they_give_and_a_choice_reports_the_voices_pace_before_and_now(tmp_path):
    from types import SimpleNamespace

    from mathula_tv import dub_workbench as wb

    root = tmp_path / "work" / "experience" / "corpus" / "job1"
    root.mkdir(parents=True)
    bank = _bank(tmp_path)
    backend = ot.OmniVoiceTTSBackend(ScriptedClient(lambda call, ref: [_span_audio()]), banks={str(root): bank})
    paces = {}
    stub = SimpleNamespace(tts=backend, pronunciation_root=root, segments=[{"speaker_id": "SPEAKER_00", "start_ms": 0, "end_ms": 9000}], REFERENCE_CLIPS_SHOWN=10,
                           _segment_pace=lambda s: {"voice_syllables_per_s": paces.get("now", 5.8)})
    stub.reference_clips = lambda speaker_id=None: wb.Workbench.reference_clips(stub, speaker_id)
    shown = wb.Workbench.reference_clips(stub)["SPEAKER_00"]
    assert len(shown) >= 3 and sum(1 for r in shown if r.get("default")) == 1 and all("voice_syllables_per_s" in r and "fluency" in r for r in shown)
    other = next(r for r in shown if not r.get("default"))
    paces["now"] = 4.9
    done = wb.Workbench.choose_reference(stub, "SPEAKER_00", 1000, 5000, other["clip_start"])
    assert done["voice_syllables_per_s_now"] == 4.9 and backend.unit_reference_start({"speaker_id": "SPEAKER_00", "start_ms": 2000, "source_end_ms": 4000}, root) == other["clip_start"]
    refused = wb.Workbench.choose_reference(stub, "SPEAKER_00", 1000, 5000, 999.0)
    assert "error" in refused and refused["clips"]                                                          # a clip that is not the speaker's is never set
    wb.Workbench.choose_reference(stub, "SPEAKER_00", 1000, 5000)
    assert backend.unit_reference_start({"speaker_id": "SPEAKER_00", "start_ms": 2000, "source_end_ms": 4000}, root) is None


def test_a_month_with_a_year_after_it_is_not_protected_so_the_year_is_read_as_a_year():
    # job e323ddc4 0:04: the speaker says "April" in the window, so it was a protected name; the year rule then could not see "month + year" and "2026" became "two zero two six"
    from mathula_tv.native_dub import _native_dub_rules_only_text

    text = "wukuthi ngo-April 2026 wawusuyazi kakade"
    protected, mapping = ot.protect_names(text, ["April"])
    assert protected == text and mapping == {}
    assert ot.restore_names(_native_dub_rules_only_text(protected), mapping) == "wukuthi ngo-April twenty-twenty-six wawusuyazi kakade"
    alone, alone_map = ot.protect_names("kuyo-April kodwa ngo-April, 2026 kwaba", ["April"])          # a month with no year after it is still the speaker's name; one with a year is not
    assert alone.count("Zqprot") == 1 and ot.restore_names(alone, alone_map) == "kuyo-April kodwa ngo-April, 2026 kwaba"


def test_an_english_month_is_never_a_name_to_prime():
    # job e323ddc4: "ngo-April 2026" - April was primed from the speaker's audio as if it were a name, which hid the year from the date rules; the voice says a month by itself
    runs = ot.ReferenceBank.dub_name_runs("wukuthi ngo-April 2026 wawusuyazi, uCanny Maphanga kuMay nangoJune")
    assert ["April"] not in runs and not any(w in {"April", "May", "June"} for run in runs for w in run)
    assert ["Canny", "Maphanga"] in runs                                                                                 # a person is still a name


def test_a_word_with_a_spelling_chosen_by_ear_is_respelled_and_never_primed(monkeypatch):
    # the mechanism stays although the file is empty (2026-12-15): a word listed there is respelled in the voice text and is not a name to prime
    monkeypatch.setattr(ot, "_SPOKEN_SPELLINGS", {"IDAC": "Eyedak"})
    assert ot.respell_words("ngokuba i-IDAC yayisolwa, ne-IDAC, IDACs") == "ngokuba i-Eyedak yayisolwa, ne-Eyedak, IDACs"
    runs = ot.ReferenceBank.dub_name_runs("Ngolwazi lokuthi i-IDAC yayisolwa, uCanny Maphanga")
    assert not any("IDAC" in run for run in runs) and ["Canny", "Maphanga"] in runs


def test_a_word_whose_respelling_was_taken_out_changes_the_key_of_the_units_that_have_it():
    # 2026-12-15: IDAC and mic were respelled for a day and then removed; the units kept their old audio because nothing in their key said so
    state = ot.respelling_state("Phela i-IDAC ~pause200 ngokuphula umthetho, mic was off")
    assert state == {"IDAC": "retired", "mic": "retired"}
    assert ot.respelling_state("uMothibi ugxeka kakhulu") == {}


def test_a_three_letter_english_word_after_a_zulu_prefix_is_a_run_to_prime():
    # job e323ddc4 (2026-12-15): "I-mic ibicishiwe" - the speaker says "mic", the voice read it as English "mike" because three letters were too short to prime
    runs = ot.ReferenceBank.dub_name_runs
    assert runs("I-mic ibicishiwe, uvuma lokho?") == [["mic"]]
    assert runs("Ngakho-ke ukugxeka kwami") == []                          # a two-letter particle after a hyphen is still not one


def test_an_acronym_said_as_a_word_is_written_in_title_case_and_other_acronyms_are_left():
    assert ot.word_case_acronyms("Phela i-IDAC ~pause200 ne-IDAC, i-IDACs, kanye ne-ANC no-SAPS") == "Phela i-Idac ~pause200 ne-Idac, i-IDACs, kanye ne-ANC no-Saps"
    assert ot.ReferenceBank.dub_name_runs("Phela i-Idac ngokuphula") == [["Phela", "Idac"]]          # still a name to prime


def test_a_three_letter_english_word_the_speaker_says_exactly_is_matched_for_priming(tmp_path):
    bank = _bank_where_the_speaker_says(tmp_path, "mic")
    found = bank.name_matches("SPEAKER_00", 0.0, 40.0, "I-mic ibicishiwe.")
    assert [m["text"] for m in found] == ["mic"]                                              # job e323ddc4: a lower-case word under four letters was never taken, so the voice read "mic" as "mik"
    (tmp_path / "x").mkdir()
    other = _bank_where_the_speaker_says(tmp_path / "x", "mac")
    assert other.name_matches("SPEAKER_00", 0.0, 40.0, "I-mic ibicishiwe.") == []             # a word that merely sounds like it is not
