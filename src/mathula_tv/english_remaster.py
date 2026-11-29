"""The English of an unscripted speaker, remastered with hindsight, for the dub agent to translate from.

A person speaking without a script builds each sentence as he goes: he starts before he knows how it ends, repeats, repairs himself, fills.  The agent translates what it is given, and what it was given
was that order of discovery, so the Zulu came out in the English speaker's order ("nganitshela ngenkathi simphakamisa ukuthi..." for "I told you when we put her forward that...") with the English commas
and asides in it.  The Zulu a person writes with the whole clip in view is built from the finished thought: the "ngenkathi" clause first, the name inside it, the comma where one clause ends (the
2026-11-29 u-03 rework: no unmarked break in five takes, the clause comma honoured in all five).  The voice clones the speaker's cadence from the audio, so the English is needed for WHAT is said, not for how.

Where it runs: after the names are settled (the glossary, the name research, the source check against the captions) and the clip is frozen with those corrections, so it reads the corrected English of
``<clip>/native_dub/pass1_restored_transcript.json`` and writes ``remastered_english.json`` beside it, with a hash of what it read so a changed transcript is remastered again.  One model call per speaker
turn with the whole clip in view; each segment of the turn comes back as its own text, so every segment keeps its own words and its own timing window.  What the model writes is checked before it is
used: every number and every name of the turn must survive (a deterministic gate), and a second reader compares the facts of the two versions; a turn that fails either keeps the speaker's own
words.  The remastered English is English: the person who reviews the dub can read it, which they cannot do with the Zulu.  Off unless ``MATHULA_REMASTER_ENGLISH=1``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

FILE = "remastered_english.json"
MAX_CALLS = 80
MIN_TURN_CHARS = 40

REMASTER_SYSTEM = """\
You prepare an unscripted speaker's words for translation into isiZulu.  He is thinking aloud: he starts sentences before he knows how they end, repeats himself, repairs himself and uses fillers.
You can see the whole clip, so you know where each sentence ends up.  Rewrite his turn as the finished thought he was reaching for, in plain spoken English.

Keep EVERYTHING he claims:
* every name exactly as written, every number, date, place, amount and percentage;
* every claim, every question (a question stays a question), every negation, every example, who does what to whom;
* every hedge that qualifies a claim ("almost", "probably", "I think" when it qualifies what follows), and his stance and register (informal stays informal; "we", "I", "you" stay).
Take out only what is the mess of speaking: fillers (uh, um, you know, like, I mean), false starts, repeated words, and self-repairs (keep the version he settled on).  Then build each sentence the way a
well-made sentence is built, with the main clause and its subordinate clauses in the order that reads best: you may move a "when/because/if" clause before or after the clause it belongs to.
Do NOT add facts, explanations or reasons; do not say who "they" or "it" is if he did not; do not make it formal or literary; do not shorten by dropping a claim; do not expand.

The recording is cut into segments and a turn may start or stop in the middle of a sentence where it was cut: leave the cut as it is and NEVER complete or invent the missing words.  Words at the very
end of a segment that begin the next speaker's interjection are not his: leave them out.  A segment of fewer than four words keeps its words exactly.  Do not move content from one segment into another.
Reply with JSON only: {"segments": {"<segment id>": "<its words>", ...}, "changed": "what you did, in a few words"}  with every segment id of the turn exactly once.
"""

CHECK_SYSTEM = """\
You compare two versions of what one speaker said: AS SAID (his unscripted words) and REMASTERED (the finished thought).  The remastered version is acceptable only if it keeps every fact of the
original: every name, number, date, place, claim, question, negation and example, every hedge that qualifies a claim, who does what to whom, and his stance; and adds no fact, reason or
explanation of its own, nor completes a sentence the recording cut off.  Dropping fillers, false starts and repetitions is fine; rearranging clauses is fine.
Reply with JSON only: {"checks": [{"key": "<key>", "same_facts": true or false, "problem": "what is lost, changed or added, in a few words, or empty"}]}
"""


def turns(segments: Sequence[Mapping[str, Any]]) -> list[list[Mapping[str, Any]]]:
    """Runs of consecutive segments of one speaker."""
    out: list[list[Mapping[str, Any]]] = []
    for seg in segments:
        if out and out[-1][0].get("speaker_id") == seg.get("speaker_id"):
            out[-1].append(seg)
        else:
            out.append([seg])
    return out


def text_of(seg: Mapping[str, Any]) -> str:
    return str(seg.get("restored_text") or seg.get("source_text") or "").strip()


def literals(text: str) -> set[str]:
    """The numbers and the names of a text (a capitalised word that is not just the start of a sentence), lower case."""
    out = {m.lower() for m in re.findall(r"\d[\d,.]*\d|\d", text)}
    for sentence in re.split(r"(?<=[.?!])\s+", text):
        words = re.findall(r"[A-Za-z][A-Za-z'’\-]*", sentence)
        out |= {w.lower().rstrip("'s") for w in words[1:] if w[:1].isupper() and w.lower() not in {"i", "i'm", "i've", "i'll", "i'd"}}
    return out


def lost_literals(original: str, remastered: str) -> list[str]:
    have = literals(remastered) | {w.lower() for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9'’\-]*", remastered)}
    return sorted(x for x in literals(original) if x not in have and x.rstrip(".,") not in have)


def source_sha(segments: Sequence[Mapping[str, Any]]) -> str:
    """A hash of the English the stage read: when the transcript or a name correction changes, the remaster is made again."""
    return hashlib.sha256(json.dumps([(str(s["segment_id"]), str(s.get("speaker_id")), text_of(s)) for s in segments], ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def _json(client: Any, system: str, user: str, usage: dict[str, int], max_tokens: int = 8000) -> dict[str, Any]:
    reply = client.complete([{"role": "system", "content": system}, {"role": "user", "content": user}], json_mode=True, max_output_tokens=max_tokens)
    usage["calls"] += 1
    used = reply.get("usage") or {}
    usage["prompt_tokens"] += int(used.get("prompt_tokens") or 0)
    usage["completion_tokens"] += int(used.get("completion_tokens") or 0)
    text = ((reply.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    try:
        data = json.loads(text[text.index("{"): text.rindex("}") + 1])
    except (ValueError, TypeError):
        return {}
    return data if isinstance(data, dict) else {}


def remaster(segments: Sequence[Mapping[str, Any]], client: Any, *, max_calls: int = MAX_CALLS) -> dict[str, Any]:
    """The remastered English of a clip, by segment: {segment_id: {"text", "status", "note"}} plus what the calls cost.  ``status`` is "remastered", "unchanged" (the model changed nothing)
    or "as_said" (the turn was too short, or failed a check, and keeps the speaker's own words, with the reason in ``note``)."""
    usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
    clip = "\n".join(f"[{s['speaker_id']}] {text_of(s)}" for s in segments)
    result: dict[str, dict[str, str]] = {}
    proposals: list[tuple[list[Mapping[str, Any]], dict[str, str], str]] = []
    for turn in turns(segments):
        ids = [str(s["segment_id"]) for s in turn]
        for s in turn:
            result[str(s["segment_id"])] = {"text": text_of(s), "status": "as_said", "note": ""}
        original = " ".join(text_of(s) for s in turn)
        if usage["calls"] >= max_calls or len(original) < MIN_TURN_CHARS:
            for sid in ids:
                result[sid]["note"] = "too short to remaster" if usage["calls"] < max_calls else "call ceiling reached"
            continue
        block = "\n".join(f'{s["segment_id"]}: {text_of(s)}' for s in turn)
        reply = _json(client, REMASTER_SYSTEM, f"THE WHOLE CLIP, in order, as said:\n{clip}\n\nREMASTER THIS TURN (speaker {turn[0]['speaker_id']}), one text for each segment id:\n{block}\n\nReply with the JSON only.", usage)
        got = reply.get("segments")
        if not isinstance(got, dict) or set(map(str, got)) != set(ids) or not all(isinstance(v, str) and v.strip() for v in got.values()):
            for sid in ids:
                result[sid]["note"] = "the segments did not come back one for one"
            continue
        parts = {sid: " ".join(str(got[sid]).split()) for sid in ids}
        lost = lost_literals(original, " ".join(parts.values()))
        if lost:
            for sid in ids:
                result[sid]["note"] = f"lost a name or number: {', '.join(lost)}"
            continue
        proposals.append((turn, parts, str(reply.get("changed") or "").strip()))
    # one second reader over every proposal that passed the gate, a few turns at a time
    for start in range(0, len(proposals), 6):
        batch = proposals[start:start + 6]
        if usage["calls"] >= max_calls:
            break
        body = "\n\n".join(f"KEY {t[0]['segment_id']}\nAS SAID: {' '.join(text_of(s) for s in t)}\nREMASTERED: {' '.join(p.values())}" for t, p, _ in batch)
        checked = _json(client, CHECK_SYSTEM, body + "\n\nReply with the JSON only.", usage)
        verdict = {str(c.get("key")): c for c in checked.get("checks") or [] if isinstance(c, dict)}
        for turn, parts, changed in batch:
            c = verdict.get(str(turn[0]["segment_id"]))
            for s in turn:
                sid = str(s["segment_id"])
                if c is None:
                    result[sid]["note"] = "not checked"
                elif c.get("same_facts") is not True:
                    result[sid]["note"] = f"changes facts: {str(c.get('problem') or '').strip()}"
                else:
                    same = parts[sid] == " ".join(text_of(s).split())
                    result[sid] = {"text": parts[sid], "status": "unchanged" if same else "remastered", "note": changed}
    return {"segments": result, "usage": usage}


def load(job_native_dir: Path) -> dict[str, dict[str, str]]:
    """The remastered English of a clip by segment id ({} when the stage has not run)."""
    try:
        return dict(json.loads((Path(job_native_dir) / FILE).read_text(encoding="utf-8")).get("segments") or {})
    except (OSError, ValueError):
        return {}


def view(original: str, entry: Mapping[str, str] | None) -> str:
    """The English the agent is shown for a segment: the remastered words when the turn passed its checks, else the speaker's own."""
    if entry and entry.get("status") == "remastered" and entry.get("text"):
        return str(entry["text"])
    return original


def enabled() -> bool:
    import os

    return os.environ.get("MATHULA_REMASTER_ENGLISH") == "1"


def ensure(native_dir: Path, client_factory: Callable[[], Any], progress: Callable[[str], None] = print) -> dict[str, Any] | None:
    """Make the remastered English of a clip's frozen transcript unless it is already made for this exact transcript.  A failure is reported and the agent works from the speaker's own words."""
    native_dir = Path(native_dir)
    try:
        segments = json.loads((native_dir / "pass1_restored_transcript.json").read_text(encoding="utf-8"))["segments"]
        sha = source_sha(segments)
        path = native_dir / FILE
        if path.is_file() and json.loads(path.read_text(encoding="utf-8")).get("source_sha") == sha:
            progress(f"[remaster] the English was already remastered for this transcript ({sha})")
            return None
        result = remaster(segments, client_factory())
        result["source_sha"] = sha
        path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        counts: dict[str, int] = {}
        for entry in result["segments"].values():
            counts[entry["status"]] = counts.get(entry["status"], 0) + 1
        progress(f"[remaster] {len(segments)} segments remastered after the name search: {counts}; {result['usage']['calls']} calls")
        return result
    except Exception as exc:  # noqa: BLE001 - the remaster is an improvement, never a reason a run cannot start; but never silent
        progress(f"[remaster] skipped: {type(exc).__name__}: {str(exc)[:200]}")
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--job", required=True)
    parser.add_argument("--clip", default=None, help="the frozen clip (default: the first 8 characters of the job id)")
    parser.add_argument("--force", action="store_true", help="remaster again even if it was made for this transcript")
    args = parser.parse_args(argv)
    from .config import load_settings
    from .dub_agent import native_client_config, new_agent_client
    from .experience_store import ExperienceStore

    native = ExperienceStore(load_settings().work_dir).clip_dir(args.clip or args.job[:8]) / "native_dub"
    if args.force and (native / FILE).is_file():
        (native / FILE).unlink()
    ensure(native, lambda: new_agent_client(native_client_config()))
    saved = json.loads((native / FILE).read_text(encoding="utf-8"))
    segments = json.loads((native / "pass1_restored_transcript.json").read_text(encoding="utf-8"))["segments"]
    for seg in segments:
        e = saved["segments"][str(seg["segment_id"])]
        if e["status"] == "remastered":
            print(f"\n{seg['segment_id']} {seg['speaker_id']}  ({e['note']})\n  AS SAID:    {text_of(seg)}\n  REMASTERED: {e['text']}")
        elif e["status"] == "as_said" and e["note"] and e["note"] != "too short to remaster":
            print(f"\n{seg['segment_id']} kept as said: {e['note']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
