"""Ask the dub agent's own model why a specific comma is in its Zulu, and check what it says against the English.

The model is given the agent's own system prompt (read from the run's saved state), the unit's English and its final Zulu, and the commas to explain: those the voice was measured not to pause at, and a few commas it does
pause at as controls.  It classifies its reason and says which English words sat at that boundary and whether the English had a comma there; the last claim is checked against the English text, so the answer is not
taken on trust.  An explanation given afterwards is a reconstruction, not a recording of the original reasoning: that is why the cross-check is part of the output.

    python scripts/ask_why_comma.py --run prod-w1 --job 667cc6a199284cfc9f532744d11be75f
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mathula_tv import voice_breaks, zulu_pos  # noqa: E402
from mathula_tv.dub_agent import native_client_config, new_agent_client  # noqa: E402

WORK = Path.home() / "mathula-tv" / "working"
CATEGORIES = ["english_comma", "clause_boundary", "aside", "name_of_address", "list", "voice_breath", "habit", "other"]
ASK = """\
This is a question about your own earlier work, not a request to change it.  Below is a news unit: the English as the speaker said it, and the Zulu you wrote for it.  For EACH comma listed, say honestly why that
comma is there.  Do not defend it; if the true reason is that the English had one, or that you wrote it from habit, say so.
Reply with JSON only: {"answers": [{"between": "<the two Zulu words as listed>", "category": one of %s, "reason": "one or two sentences", "english_words_at_this_boundary": "the English words that stood at this
point of the English sentence", "english_had_a_comma_there": true or false, "would_you_keep_it_if_the_voice_does_not_pause_here": true or false, "other_way_to_write_it": "optional: how you would write the sentence
if the break had to come from the sentence structure; empty if you would not change it"}]}
Categories: english_comma (the English had a comma there and you carried it over), clause_boundary (a clause ends and another begins), aside (an inserted phrase), name_of_address, list, voice_breath (to give the voice
a pause), habit (no reason beyond habit), other."""


def commas_of(text: str, tagger, table) -> list[tuple[str, str, bool]]:
    """Every comma of the text as (the two words round it, the boundary class, whether the voice was measured not to pause there)."""
    clean = " ".join(re.sub(r"~pause\d+", " ", text).split())
    tagged = tagger.tag_text(clean)
    flagged = {n["between"] for n in voice_breaks.notes_for(text, tagger, table)}
    found = []
    for i, (word, _tag) in enumerate(tagged):
        if word == "," and 0 < i < len(tagged) - 1:
            between = f"{tagged[i - 1][0]}, {tagged[i + 1][0]}"
            found.append((between, f"{voice_breaks.coarse(tagged[i - 1][1])}->{voice_breaks.coarse(tagged[i + 1][1])}", between in flagged))
    return found


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--job", required=True)
    parser.add_argument("--controls", type=int, default=6, help="commas the voice does pause at, to compare the answers with")
    args = parser.parse_args()
    clip = args.job[:8]
    state = json.loads((WORK / "experience" / "runs" / args.run / clip / "r1" / "agent_state.json").read_text(encoding="utf-8"))
    system_prompt = next(m["content"] for m in state["messages"] if m.get("role") == "system")
    print(f"system prompt of the run: {len(system_prompt)} characters; has the new rules: "
          f"{'The English is there for what it SAYS' in system_prompt} (English is for meaning), {'comma_the_voice_may_not_pause_at' in system_prompt} (voice flag)")
    items = json.loads((WORK / "experience" / "runs" / args.run / clip / "r1" / "submission.json").read_text(encoding="utf-8"))["items"]
    pass1 = json.loads((WORK / "jobs" / args.job / "native_dub" / "pass1_restored_transcript.json").read_text(encoding="utf-8"))["segments"]
    seg = {str(s["segment_id"]): str(s.get("restored_text") or s.get("source_text") or "") for s in pass1}
    table, tagger = voice_breaks.load(WORK), zulu_pos.Tagger.load(WORK)
    plan = []
    controls = []
    for item in items:
        found = commas_of(item["zulu_text"], tagger, table)
        english = " ".join(seg.get(str(s), "") for s in item["source_segment_ids"])
        flagged = [c for c in found if c[2]]
        other = [c for c in found if not c[2]]
        if flagged:
            plan.append((item, english, flagged, []))
        elif other:
            controls.append((item, english, other))
    random.Random(5).shuffle(controls)
    for item, english, other in controls[: args.controls]:
        plan.append((item, english, [], [random.Random(7).choice(other)]))
    client = new_agent_client(native_client_config())
    results = []
    for item, english, flagged, control in plan:
        listed = [(c, "voice does not pause here") for c in flagged] + [(c, "voice pauses here") for c in control]
        user = (f"English of the unit (as the speaker said it):\n{english}\n\nYour Zulu for it:\n{item['zulu_text']}\n\nExplain these commas:\n"
                + "\n".join(f"- \"{c[0]}\"" for c, _ in listed) + "\n\n" + ASK % json.dumps(CATEGORIES))
        reply = client.complete([{"role": "system", "content": system_prompt}, {"role": "user", "content": user}], json_mode=True, max_output_tokens=3000)
        text = ((reply.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        try:
            answers = json.loads(text[text.index("{"): text.rindex("}") + 1]).get("answers") or []
        except (ValueError, TypeError):
            answers = []
        by = {a.get("between", "").strip().lower(): a for a in answers if isinstance(a, dict)}
        for (between, boundary, _), kind in listed:
            a = by.get(between.lower()) or {}
            claimed = a.get("english_had_a_comma_there")
            ctx = str(a.get("english_words_at_this_boundary") or "")
            words = [w for w in re.findall(r"[A-Za-z']+", ctx)]
            actual = None
            if words:      # the English really has a comma inside, or right after, the words the model says stood at that boundary
                pattern = r"\s*".join(re.escape(w) + r"[,]?" for w in words[:6])
                span = re.search(pattern, english, re.IGNORECASE)
                actual = bool(span and "," in span.group(0))
            results.append({"unit": item["item_id"], "kind": kind, "between": between, "boundary": boundary, "category": a.get("category"), "reason": a.get("reason"), "english_words": ctx,
                            "claimed_english_comma": claimed, "english_actually_has_comma": actual, "keep_if_ignored": a.get("would_you_keep_it_if_the_voice_does_not_pause_here"),
                            "other_way": a.get("other_way_to_write_it")})
        print(f"{item['item_id']}: asked about {len(listed)} comma(s)", flush=True)
    out = WORK / "grammar" / f"why_commas_{args.run}.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    for kind in ("voice does not pause here", "voice pauses here"):
        rs = [r for r in results if r["kind"] == kind]
        print(f"\n{kind}: {len(rs)} commas")
        print("  reasons given:", dict(Counter(r["category"] for r in rs)))
        checked = [r for r in rs if r["claimed_english_comma"] is not None and r["english_actually_has_comma"] is not None]
        print(f"  the model said the English had a comma there: {sum(1 for r in rs if r['claimed_english_comma'])} of {len(rs)}; "
              f"of those I could check against the English text, it was right in {sum(1 for r in checked if r['claimed_english_comma'] == r['english_actually_has_comma'])} of {len(checked)}")
        print(f"  the English text itself has a comma at that boundary in {sum(1 for r in rs if r['english_actually_has_comma'])} of the {sum(1 for r in rs if r['english_actually_has_comma'] is not None)} I could locate")
        print(f"  would keep it even if the voice ignores it: {sum(1 for r in rs if r['keep_if_ignored'])} of {len(rs)}")
    print(f"\nanswers: {out}")
    for r in results:
        if r["kind"] == "voice does not pause here":
            print(f"\n{r['unit']} \"{r['between']}\" ({r['boundary']}) -> {r['category']}: {r['reason']}\n   English: {r['english_words']!r} | model says English comma: {r['claimed_english_comma']}, English has one: {r['english_actually_has_comma']} | keep if ignored: {r['keep_if_ignored']}"
                  + (f"\n   other way: {r['other_way']}" if r["other_way"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
