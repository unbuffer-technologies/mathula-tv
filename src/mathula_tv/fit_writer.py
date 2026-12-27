"""A writer that fits a sentence to its window before anything is voiced: it proposes isiZulu wordings, the free length calculation (fit_window) answers each, and only those that fit are checked for
meaning and grammar.  No voice call is made (the listener, 2026-12-26: the model learns the weight system so it can "iterate and self correct without expensive omnivoice calls").

    python -m mathula_tv.fit_writer SHEET 7 8 9 [--rounds 4]      writes working/sentences/SHEET/written.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

from . import abbreviations
from . import fit_window as fw
from . import zulu_pace as zp

CANDIDATES = 6

SYSTEM = """You write one sentence of an isiZulu news dub. A voice speaks your text at a natural pace, and it must fill its slot in the video: not run over, not leave the speaker talking in silence.
The length is calculated from your words before anything is spoken, so you are told exactly how much to add or cut.

How the length is counted: the SOUNDS of the words (a cluster written for one sound, such as ng, hl, tsh or ndl, is one), the number of words, and each full stop (0.7 s). A typical word is about 6 sounds and half a second.

Rules:
- Say what the English speaker says, in natural spoken isiZulu as a South African news interview sounds. This is news editing, not a legal transcript: when cutting, drop the least important detail or say it more directly.
- When adding, say the speaker's own point more fully, restore a detail that was left out, or use the connecting words a speaker uses (kusho ukuthi, phela, empeleni, manje, ngakho-ke, ukuthi, uqobo). Never add a fact, a name, a number or an opinion the speaker did not say.
- Never drop a number or an amount: it is usually the point of the sentence. Cut other words instead.
- Keep names, places, organisations and English words spelled exactly as the current wording spells them. Where one sentence carries several English names and the point does not need each, keep at most one and point to the rest together ("ngalawo mahhotela"): the voice drifts into an English accent on a run of English.
- Do not set two words that sound alike side by side, the voice trips on them ("ugesi namanzi", not "amanzi nogesi").
- Name or point to people before a word that depends on them ("usukhulumile nabo?" comes before "abakaxhunywa").
- A wording that does not fill its time gets back something the speaker said, or a connecting word. Punctuation is never used to stretch it.
- A day named without its month is one word, "ngomhlaka-31" (on the 31st): the voice splits "ngomhla ka-31" and drags "mhla zingama-31".
- A direct "you" stays direct. A question stays a question; a yes/no question opens with "Ingabe".
- Use punctuation as the sense needs it: a comma where a speaker breathes, a full stop between separate statements.
- The sentence follows the one before it and leads into the one after it; do not repeat their content and do not take over what they or the other speaker say.
- The English transcript is automatic and mishears names. The Zulu sentences have the right ones: add no name your sentence does not already have.

You get the whole English transcript by speaker turn and all the dub's Zulu sentences in order; "rewrite" names the one sentence you write.

Answer with JSON only: {"candidates": ["...", ...]} with %d different wordings, each a complete replacement for the current sentence. Make them differ in length so that at least some land on the target.""" % CANDIDATES


CHECK = """You check one rewritten sentence of an isiZulu news dub. You get the English transcript by speaker turn (automatic: it mishears names; the Zulu sentences have the right ones), all the dub's Zulu sentences,
the number of the rewritten one, and its old and new wording. Answer with JSON only:
{"back_translation": "plain English of the NEW wording, as its words have it",
 "faithful": 3 if it says what this speaker says at this point and adds no fact or name, 2 if loosely but harmlessly, 1 if it changes the meaning, drops a number or amount the old wording had, takes over another sentence's or speaker's words, or adds something not said,
 "problems": ["short, concrete"]}"""


def turns(words: list[Mapping[str, Any]]) -> list[str]:
    """The English by speaker turn: "SPEAKER: words"."""
    out, who = [], None
    for w in words:
        speaker = w.get("speaker") if w.get("speaker") is not None else w.get("speaker_id")          # speaker 0 (Google's labels) is a speaker
        if not out or speaker != who:
            who = speaker
            out.append(f"{speaker}:")
        out[-1] += " " + str(w.get("text") or w.get("word"))
    return out


def context(sheet: Mapping[str, Any], english: list[str], n: int) -> dict[str, Any]:
    return {"english_transcript": english, "zulu_sentences": {str(i): f"{e.get('speaker')}: {fw.current(sheet, i)}" for i, e in enumerate(sheet["sentences"], 1)}, "rewrite": n}


def brief(sheet: Mapping[str, Any], english: list[str], n: int, text: str, advice: str, tried: list[dict[str, Any]], note: str = "") -> str:
    item = {**context(sheet, english, n), "current_zulu": text, "length": advice}
    if note:
        item["heard_when_voiced"] = note          # what went wrong with the current wording's takes; the calculator cannot see it
    if tried:
        item["already_tried"] = tried
    return json.dumps(item, ensure_ascii=False)


def propose(client: Any, user: str, usage: dict[str, int]) -> list[str]:
    response = client.complete([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}], json_mode=True, max_output_tokens=16000)
    for key in ("prompt_tokens", "completion_tokens"):
        usage[key] = usage.get(key, 0) + int((response.get("usage") or {}).get(key) or 0)
    content = ((response.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    try:
        found = json.loads(content[content.find("{"):content.rfind("}") + 1])
    except ValueError:
        return []
    from .language_repair import one_word_dates

    return [one_word_dates(" ".join(str(c).split())) for c in found.get("candidates") or [] if str(c).strip()]


def check(client: Any, sheet: Mapping[str, Any], english: list[str], n: int, old: str, text: str, usage: dict[str, int]) -> dict[str, Any]:
    """A faithfulness reading (with a back-translation) and the grammar reader, on one wording."""
    from . import dub_judge

    response = client.complete([{"role": "system", "content": CHECK}, {"role": "user", "content": json.dumps({**context(sheet, english, n), "old": old, "new": text}, ensure_ascii=False)}], json_mode=True, max_output_tokens=16000)
    for key in ("prompt_tokens", "completion_tokens"):
        usage[key] = usage.get(key, 0) + int((response.get("usage") or {}).get(key) or 0)
    content = ((response.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    try:
        found = json.loads(content[content.find("{"):content.rfind("}") + 1])
    except ValueError:
        found = {}
    grammar = dub_judge.grammar_issues(client, [{"id": str(n), "english": str(found.get("back_translation") or ""), "zulu": text}], usage).get(str(n)) or []
    return {"meaning": int(found.get("faithful") or 0), "back": found.get("back_translation"), "issues": list(found.get("problems") or []), "grammar": grammar}


def dropped_figures(old: str, new: str) -> list[str]:
    """The number words and digit groups of ``old`` that ``new`` no longer carries (job 9863fa63: "abangu-five thousand" was cut to make a sentence fit)."""
    def figures(text: str) -> Counter:
        parts = (p.strip(".,;:?!\"'()").casefold() for w in text.split() for p in w.split("-"))
        return Counter(p for p in parts if p in abbreviations.NUMBER_WORDS or any(c.isdigit() for c in p))

    return sorted(figures(old) - figures(new))


def unparsed(old: str, new: str) -> list[str]:
    """The new words of a wording the morphology analyser cannot read.  A warning, never a refusal: it has gaps (compound tenses) and reads no names or English."""
    from . import zulu_stems

    bare = lambda text: {w.strip(".,;:?!\"'").casefold() for w in text.split()}
    fresh = sorted(w for w in bare(new) - bare(old) if w and "-" not in w)
    read = zulu_stems.analyse(fresh)
    return [w for w in fresh if w in read and not read[w]]


def write_one(client: Any, sheet: Mapping[str, Any], said: list[str], n: int, window: float, table: Mapping[str, Any], voice: Mapping[str, Any], rounds: int, usage: dict[str, int], note: str = "") -> dict[str, Any]:
    """The best wording found for sentence n: one that fits and keeps the meaning, else the nearest to fitting (said so in "fits")."""
    now = fw.current(sheet, n)
    text, tried, best = now, [], None
    for number in range(1, rounds + 1):
        advice = fw.advice(fw.plan(text, window, table, voice))
        proposed = propose(client, brief(sheet, said, n, now, fw.advice(fw.plan(now, window, table, voice)), tried[-12:], note), usage)
        kept = [c for c in proposed if not dropped_figures(now, c) and not (note and c == now)]          # a wording that failed in the voice is not offered back
        tried += [{"wording": c, "length": "not checked", "meaning_problems": [f"drops the number {', '.join(dropped_figures(now, c))}"]} for c in proposed if c not in kept and c != now][:4]
        planned = sorted(((c, fw.plan(c, window, table, voice)) for c in kept), key=lambda x: -x[1]["chance"])
        fitting = [(c, p) for c, p in planned if p["fits"]]
        print(f"  {n:2d} round {number}: {len(proposed)} wordings, {len(fitting)} fit | {advice}", flush=True)
        for c, p in fitting[:2]:          # the meaning and grammar checks cost model calls: only the likeliest two of each round
            seen = check(client, sheet, said, n, now, c, usage)
            seen["unparsed"] = unparsed(now, c)
            score = (seen["meaning"] >= 2, seen["meaning"] >= 3, -len(seen["grammar"]), -len(seen["unparsed"]), p["chance"])
            entry = {"text": c, "plan": p, **seen, "rounds": number, "fits": True, "score": score}
            if best is None or score > tuple(best["score"]):
                best = entry
            problem = "; ".join(f"{g.get('phrase')}: {g.get('problem')}" for g in seen["grammar"][:2])
            tried.append({"wording": c, "length": "fits", "meaning_score_of_3": seen["meaning"], **({"meaning_problems": seen["issues"][:3]} if seen["issues"] else {}), **({"grammar_problems": problem} if problem else {})})
        if best and best["score"][1] and best["score"][2] == 0:
            break
        tried += [{"wording": c, "length": fw.advice(p).split(": ", 1)[1]} for c, p in planned if not p["fits"]][:4]
    if best is None:
        nearest = max([(c, fw.plan(c, window, table, voice)) for c in [t["wording"] for t in tried] if not dropped_figures(now, c)] or [(now, fw.plan(now, window, table, voice))], key=lambda x: x[1]["chance"])
        best = {"text": nearest[0], "plan": nearest[1], **check(client, sheet, said, n, now, nearest[0], usage), "rounds": rounds, "fits": False}
    best.pop("score", None)
    return {"was": now, "was_plan": fw.plan(now, window, table, voice), **best}


def main(argv: list[str] | None = None) -> int:
    from . import sentence_dub as sd
    from .dub_agent import native_client_config, new_chat_client
    from .dub_service_mcp import load_env
    import os

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sheet")
    parser.add_argument("sentences", nargs="+", type=int)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--work", default="working")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    os.environ.update(load_env())
    work = Path(args.work)
    sheet = sd.load(work, args.sheet)
    table, voice = sd.models(work)
    spots = fw.placed(work, sheet)
    client = new_chat_client(native_client_config())
    words = sd.folder(work, args.sheet) / "english_words.json"
    said = turns(json.loads(words.read_text(encoding="utf-8")))
    out = sd.folder(work, args.sheet) / "written.json"
    written = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    usage: dict[str, int] = {}
    heard = sd.folder(work, args.sheet) / "notes.json"          # {"4": "the last word faded in all 8 takes"}
    notes = json.loads(heard.read_text(encoding="utf-8")) if heard.exists() else {}
    for n in args.sentences:
        start, nxt = spots[n - 1]
        window = fw.window_s(start, nxt, fw.current(sheet, n))
        result = write_one(client, sheet, said, n, window, table, voice, args.rounds, usage, notes.get(str(n), ""))
        written[str(n)] = result
        out.write_text(json.dumps(written, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"  {n:2d} -> {result['text']}\n       back: {result.get('back')} | meaning {result.get('meaning')}/3 | grammar notes {len(result.get('grammar') or [])} | unread words {result.get('unparsed') or 'none'} | {fw.advice(result['plan']).split(': ', 1)[1]}", flush=True)
    print("tokens:", usage)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
