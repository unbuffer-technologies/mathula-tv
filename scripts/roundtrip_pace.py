"""Zulu -> English -> Zulu, with real newsreader Zulu as the ground truth for pace (user, 2026-12-24).

Each item: a sentence or two a Zulu newsreader really said, with its transcript (SABC-CSIR SAMA isiZulu news, SADiLaR 20.500.12185/689; timing and evaluation only).
  1. the transcript is put into English (Gemini), as an English newsreader would say it;
  2. the voice (OmniVoice) says that English, cloned from a real English news speaker of one of our jobs;
  3. the English audio is transcribed word by word by the recogniser the dub pipeline uses (Google's transcription model);
  4. the transcription is put back into Zulu (Gemini) twice: freely, and to the budget of the English time as the dub's writer is given it;
  5. the voice says the original Zulu and both translations, cloned from ANOTHER clip of the same newsreader;
  6. the lengths are compared: how long real Zulu takes beside the same content in English, how much text weight that leaves a second, whether the voice keeps the newsreader's pace, and whether the translations fit.

Every step is kept in items.json and skipped when run again.

  .venv/bin/python -I -u scripts/roundtrip_pace.py --english-job <job id> [--items 24] [--name first]
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import re
import statistics
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np          # noqa: E402
import soundfile as sf          # noqa: E402

from mathula_tv.dub_service_mcp import STANDING_ENV, load_env          # noqa: E402

os.environ.update(load_env(REPO))
for key, value in STANDING_ENV.items():
    os.environ.setdefault(key, value)

from mathula_tv import gemini_stt, omnivoice_cache as oc, omnivoice_duration as od, pace_decision as pd, speech_density as sd, voice_pace          # noqa: E402
from mathula_tv.cloud_stt import CloudSTTBackend          # noqa: E402
from mathula_tv.config import load_settings          # noqa: E402
from mathula_tv.dub_agent import native_client_config, new_agent_client          # noqa: E402
from mathula_tv.omnivoice_tts import OmniVoiceTTSBackend, Reference          # noqa: E402

FRAME_S, PAUSE_S = 0.02, 0.25
SEED = 17

TO_ENGLISH = ("This isiZulu was read in a radio news bulletin. Put it into the English a South African newsreader would say for the same item: every fact, name and figure, nothing added, natural spoken news "
              "English (not a word-for-word gloss). Reply with JSON only: {\"english\": \"...\"}.\n\nisiZulu: ")
TO_ZULU = ("You are dubbing an English news line into isiZulu as a professional Zulu newsreader would say it: natural spoken news isiZulu, every fact, nothing added; names, acronyms and figures as an "
           "isiZulu newsreader says them. {budget}Reply with JSON only: {{\"zulu\": \"...\"}}.\n\nEnglish: {english}")
BUDGET = ("The English takes {seconds:.1f} seconds and your isiZulu is spoken in the same time. That holds a text weight of about {weight} (a letter counts 1, a space 0.2, punctuation 0.5, a digit 3.5); "
          "keep near it, saying the same facts more briefly if need be. ")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def timing(audio: np.ndarray, rate: int) -> dict | None:
    """Seconds from the first sound to the last, and the pauses of PAUSE_S or longer inside them."""
    audio = audio.mean(axis=1) if audio.ndim > 1 else audio
    n = int(FRAME_S * rate)
    frames = np.asarray(audio[: len(audio) // n * n], dtype=np.float32).reshape(-1, n)
    if len(frames) < 10:
        return None
    db = 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-9)
    voiced = db > np.sort(db)[len(db) // 2:].mean() - 25.0
    on = np.flatnonzero(voiced)
    if len(on) < 10:
        return None
    voiced = voiced[on[0]: on[-1] + 1]
    pauses, run = [], 0
    for v in voiced:
        if v:
            if run * FRAME_S >= PAUSE_S:
                pauses.append(round(run * FRAME_S, 2))
            run = 0
        else:
            run += 1
    return {"span_s": round(len(voiced) * FRAME_S, 2), "pause_s": round(sum(pauses), 2), "pauses": pauses}


# ------------------------------------------------------------------ the corpus
def clean(text: str) -> str | None:
    """The words as said; None when the segment has anything else in it (noises, hesitations, spelled letters)."""
    text = re.sub(r"\[foreign_\w+\s*\+\s*([^\]]+)\]", lambda m: m.group(1), text)
    if "[" in text or "_" in text or not text.strip():
        return None
    return " ".join(text.split())


def corpus_items(root: Path, count: int) -> list[dict]:
    """``count`` items from different bulletins: a segment of 7-16 s, and another clip of the same reader (5-11 s) for the voice to be cloned from."""
    flags = {}
    for line in (root / "info" / "sama_zul_news_audio_segment_categories.txt").read_text(encoding="utf-8").splitlines()[1:]:
        parts = line.split()
        if len(parts) == 2:
            flags[parts[0]] = parts[1]
    readers: dict[str, list[dict]] = {}
    for speaker in ET.parse(root / "info" / "sama_zul.xml").getroot().iter("speaker"):
        for rec in speaker.iter("recording"):
            rel = rec.get("audio").split("sama/audio/")[-1]
            seconds = float(rec.get("duration"))
            if flags.get(Path(rel).stem) != "N" or not 5.0 <= seconds <= 16.0:
                continue
            text = clean("".join(rec.find("transcript_word").itertext()))
            if text is None or len(text.split()) < 8:
                continue
            readers.setdefault(speaker.get("id"), []).append({"id": Path(rel).stem, "path": str(root / "audio" / rel), "seconds": seconds, "text": text})
    rng = random.Random(SEED)
    order = sorted(readers)
    rng.shuffle(order)
    items: list[dict] = []
    for round_no in range(8):          # one per bulletin first, then a second from each, until there are enough
        for reader in order:
            segments = [s for s in readers[reader] if 7.0 <= s["seconds"] <= 16.0 and len(s["text"].split()) >= 14]
            rng_r = random.Random(f"{SEED}-{reader}")
            rng_r.shuffle(segments)
            if round_no >= len(segments):
                continue
            chosen = segments[round_no]
            others = [s for s in readers[reader] if s["id"] != chosen["id"] and 5.0 <= s["seconds"] <= 11.0]
            if not others:
                continue
            ref = min(others, key=lambda s: (abs(s["seconds"] - 8.0), s["id"]))
            items.append({"id": chosen["id"], "reader": reader, "zulu": chosen["text"], "zulu_audio": chosen["path"], "ref_id": ref["id"], "ref_text": ref["text"], "ref_audio": ref["path"]})
            if len(items) >= count:
                return items
    return items


# ------------------------------------------------------------------ the voice and the words
def wav_of(audio: np.ndarray, rate: int) -> bytes:
    out = io.BytesIO()
    sf.write(out, audio, rate, format="WAV", subtype="PCM_16")
    return out.getvalue()


def speak(backend: OmniVoiceTTSBackend, text: str, reference: Reference, language: str, path: Path) -> dict:
    """The text in the voice of the reference, at the voice's own pace (speed 1), written to ``path``; its timing."""
    if not path.is_file():
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]          # as the dub speaks: a sentence at a time
        reply = backend.client.synthesize(spans=sentences, gaps_ms=[400] * (len(sentences) - 1), reference=reference, speed=1.0, lora=backend.lora if language == "zu" else False,
                                          generation=backend.generation, languages=[language] * len(sentences), seeds=[SEED] * len(sentences))
        parts, rate = oc.split_reply(reply)
        gap = np.zeros(int(0.4 * rate), dtype=parts[0].dtype)
        pieces = []
        for i, part in enumerate(parts):
            pieces += ([gap] if i else []) + [part]
        sf.write(str(path), np.concatenate(pieces), rate)
    audio, rate = sf.read(str(path), dtype="float32")
    return timing(audio, rate) or {"span_s": round(len(audio) / rate, 2), "pause_s": 0.0, "pauses": []}


def transcribe(path: Path) -> tuple[list[tuple[str, float, float]], str]:
    """The words of an English clip with their times: Google's transcription model as the dub uses it, else the pipeline's Whisper service."""
    try:
        words = gemini_stt.words_for(path, api_key=os.environ.get("GEMINI_TRANSCRIBE_API_KEY") or "", locale="en-ZA", duration_s=sf.info(str(path)).duration)
        return [(str(w["text"]).strip(), float(w["start"]), float(w["end"])) for w in words], gemini_stt.MODEL
    except gemini_stt.GeminiTranscribeError as exc:
        reason = str(exc)[:120]
    os.environ["MATHULA_STT_DIARIZER"], os.environ["MATHULA_STT_WORDS"] = "pyannote", "whisper"          # the service alone: Google has just refused
    raw = CloudSTTBackend.from_environment().transcribe(path, "en-ZA")
    words = [(str(w["text"]).strip(), w["offsetMilliseconds"] / 1000.0, (w["offsetMilliseconds"] + w["durationMilliseconds"]) / 1000.0) for phrase in raw.get("phrases") or [] for w in phrase.get("words") or []]
    return words, f"whisper (Google refused: {reason})"


def english_reference(backend: OmniVoiceTTSBackend, work: Path, job: str, speaker: str | None) -> tuple[Reference, dict]:
    """The clip of the job's main speaker the dub itself would clone first, as the English newsreader's voice."""
    bank = backend.bank_for(work / "experience" / "corpus" / job[:8])
    speakers = [str(c["speaker"]) for c in bank._candidates]
    speaker = speaker or max(set(speakers), key=speakers.count)
    ref = bank.as_reference(bank.ranked(speaker, 0, 10 ** 9)[0])
    audio, rate = sf.read(io.BytesIO(ref.wav), dtype="float32")
    return ref, {"job": job, "speaker": speaker, "text": ref.text, "seconds": round(ref.seconds, 2), "points_per_s": round(voice_pace.clip_points_per_s(audio, rate, ref.text) or 0, 1)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--corpus", default=str(Path.home() / "sadilar_sama" / "news" / "news" / "sabc_csir_sama_zul"))
    parser.add_argument("--english-job", required=True)
    parser.add_argument("--english-speaker", default=None)
    parser.add_argument("--items", type=int, default=24)
    parser.add_argument("--name", default="first")
    args = parser.parse_args()

    settings = load_settings()
    work = Path(settings.work_dir)
    out = work / "roundtrip" / args.name
    out.mkdir(parents=True, exist_ok=True)
    store = out / "items.json"
    data = json.loads(store.read_text(encoding="utf-8")) if store.is_file() else {"items": corpus_items(Path(args.corpus), args.items)}

    def save() -> None:
        store.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    save()
    backend = OmniVoiceTTSBackend.from_environment()
    ask = pd.make_asker(new_agent_client(native_client_config()), max_tokens=24000)
    english_ref, data["english_reference"] = english_reference(backend, work, args.english_job, args.english_speaker)
    log(f"{len(data['items'])} items | English voice: {data['english_reference']['speaker']} of {args.english_job[:8]}, {data['english_reference']['points_per_s']} points/s")

    for number, item in enumerate(data["items"], 1):
        try:
            if "zulu_timing" not in item:
                audio, rate = sf.read(item["zulu_audio"], dtype="float32")
                item["zulu_timing"] = timing(audio, rate)
                item["zulu_weight"] = od.weight(item["zulu"])
            if not item.get("english"):
                item["english"] = str(ask([{"text": TO_ENGLISH + item["zulu"]}]).get("english") or "").strip()
                if not item["english"]:
                    raise RuntimeError(f"no English: {ask.errors[-1:]}")
                save()
            en_wav = out / f"{item['id']}.en.wav"
            item["english_timing"] = speak(backend, item["english"], english_ref, "en", en_wav)
            if "heard" not in item:
                words, item["heard_by"] = transcribe(en_wav)
                if not words:
                    raise RuntimeError("the transcription heard no words")
                item["heard"] = " ".join(w[0] for w in words)
                item["heard_words"] = [[w[0], round(w[1], 2), round(w[2], 2)] for w in words]
                save()
            seconds = item["english_timing"]["span_s"]
            item["budget_weight"] = sd.budget(seconds)["about"]
            for kind, budget in (("free", ""), ("fitted", BUDGET.format(seconds=seconds, weight=item["budget_weight"]))):
                if not item.get(kind):
                    item[kind] = str(ask([{"text": TO_ZULU.format(budget=budget, english=item["heard"])}]).get("zulu") or "").strip()
                    if not item[kind]:
                        raise RuntimeError(f"no {kind} Zulu: {ask.errors[-1:]}")
                    save()
                item[f"{kind}_weight"] = od.weight(item[kind])
            ref_audio, ref_rate = sf.read(item["ref_audio"], dtype="float32")
            reader_ref = Reference(wav=wav_of(ref_audio, ref_rate), text=item["ref_text"], seconds=len(ref_audio) / ref_rate, start_s=0.0, end_s=len(ref_audio) / ref_rate, speaker=item["reader"])
            item["ref_points_per_s"] = round(voice_pace.clip_points_per_s(ref_audio, ref_rate, item["ref_text"]) or 0, 1)
            for kind, text in (("original", item["zulu"]), ("free", item["free"]), ("fitted", item["fitted"])):
                item[f"{kind}_timing"] = speak(backend, text, reader_ref, "zu", out / f"{item['id']}.{kind}.wav")
            item.pop("error", None)
            log(f"{number}/{len(data['items'])} {item['id']}: Zulu {item['zulu_timing']['span_s']}s, English {seconds}s, voice original {item['original_timing']['span_s']}s, fitted {item['fitted_timing']['span_s']}s")
        except Exception as exc:          # noqa: BLE001 - one item never stops the run
            item["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
            log(f"{number}/{len(data['items'])} {item['id']} FAILED: {item['error']}")
        save()
    report(data, out)
    return 0


# ------------------------------------------------------------------ what it shows
def _mid(values: list[float]) -> str:
    """The typical value, and the range the middle half of the items lies in."""
    v = sorted(values)
    if len(v) < 4:
        return f"{statistics.median(v):.2f}"
    q = statistics.quantiles(v, n=4)
    return f"{statistics.median(v):.2f} (half of them {q[0]:.2f} to {q[2]:.2f})"


def report(data: dict, out: Path) -> None:
    items = [i for i in data["items"] if not i.get("error") and i.get("fitted_timing")]
    if not items:
        log("no finished items: no report")
        return
    speech = lambda t: max(t["span_s"] - t["pause_s"], 0.1)          # noqa: E731
    rows = [
        ("Real newsreader: text weight a second of speech (pauses out)", [i["zulu_weight"] / speech(i["zulu_timing"]) for i in items]),
        ("Real newsreader: text weight a second, pauses in", [i["zulu_weight"] / i["zulu_timing"]["span_s"] for i in items]),
        ("Real Zulu time / English time for the same content", [i["zulu_timing"]["span_s"] / i["english_timing"]["span_s"] for i in items]),
        ("Weight a second needed to keep ALL the original Zulu inside the English time", [i["zulu_weight"] / i["english_timing"]["span_s"] for i in items]),
        ("Voice saying the original Zulu: its time / the newsreader's time", [i["original_timing"]["span_s"] / i["zulu_timing"]["span_s"] for i in items]),
        ("Free translation weight / original weight", [i["free_weight"] / i["zulu_weight"] for i in items]),
        ("Fitted translation weight / original weight", [i["fitted_weight"] / i["zulu_weight"] for i in items]),
        ("Fitted translation weight / its budget", [i["fitted_weight"] / i["budget_weight"] for i in items]),
        ("Free translation spoken / English time", [i["free_timing"]["span_s"] / i["english_timing"]["span_s"] for i in items]),
        ("Fitted translation spoken / English time", [i["fitted_timing"]["span_s"] / i["english_timing"]["span_s"] for i in items]),
        ("Pause share of the time: real newsreader", [i["zulu_timing"]["pause_s"] / i["zulu_timing"]["span_s"] for i in items]),
        ("Pause share of the time: voice, original Zulu", [i["original_timing"]["pause_s"] / i["original_timing"]["span_s"] for i in items]),
    ]
    heard = sorted({str(i.get("heard_by", "")).split(" (")[0] for i in items})
    lines = [f"# Zulu -> English -> Zulu, {len(items)} newsreader items", "", f"English voice: {data.get('english_reference')}", f"English transcribed by: {', '.join(heard)}", "", "| what | typical |", "| --- | --- |"]
    for label, values in rows:
        lines.append(f"| {label} | {_mid(values)} |")
        log(f"R {label}: {_mid(values)}")
    lines.append("")
    for i in items:
        lines += [f"## {i['id']}", f"- Newsreader ({i['zulu_timing']['span_s']} s, weight {i['zulu_weight']:.0f}): {i['zulu']}", f"- English ({i['english_timing']['span_s']} s): {i['english']}",
                  f"- Heard: {i['heard']}", f"- Free (weight {i['free_weight']:.0f}, voice {i['free_timing']['span_s']} s): {i['free']}",
                  f"- Fitted (budget {i['budget_weight']}, weight {i['fitted_weight']:.0f}, voice {i['fitted_timing']['span_s']} s): {i['fitted']}",
                  f"- Voice saying the original: {i['original_timing']['span_s']} s (reference {i['ref_points_per_s']} points/s)", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    log(f"report: {out / 'report.md'}")


if __name__ == "__main__":
    raise SystemExit(main())
