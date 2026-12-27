"""Ask the model that writes the Zulu the grammar test (src/mathula_tv/grammar_test.py), with and without the isiZulu grammar reference, and score it.

    cd ~/mathula-tv && set -a && . ./.env && set +a && .venv/bin/python scripts/grammar_test_run.py [--reps 3] [--batch 26] [--arms plain,reference] [--workers 3]

Two arms, the same questions, the same model and settings as the dub agent: 'plain' (a short instruction) and 'reference' (the same instruction followed by the six-module reference).
Items are shuffled differently in every repetition and sent in batches (a batch is one request, so a run costs a few dozen requests, not hundreds).  Writes
working/grammar/grammar_test/<stamp>/{answers.json, report.txt}.  Nothing here changes the agent: it only measures.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from mathula_tv import grammar_test, zulu_grammar                      # noqa: E402
from mathula_tv.dub_agent import ResponsesClient                       # noqa: E402
from mathula_tv.foundry_grok import native_gpt_config_from_environment  # noqa: E402

INSTRUCTION = (
    "You are a native-level isiZulu speaker and linguist. For every item below, give exactly the isiZulu form asked for, written in standard news orthography "
    "(no hyphens inside words, no explanation). Reply with JSON only, of this shape: {\"answers\": {\"<id>\": \"<form>\"}}."
)


def system_prompt(arm: str) -> str:
    return INSTRUCTION if arm == "plain" else INSTRUCTION + "\n\n" + zulu_grammar.reference()


def ask(client: ResponsesClient, arm: str, batch: list[grammar_test.Item]) -> tuple[dict[str, str], dict]:
    user = "Items:\n" + "\n".join(f"{i.id}: {i.prompt}" for i in batch)
    started = time.time()
    resp = client.complete([{"role": "system", "content": system_prompt(arm)}, {"role": "user", "content": user}], json_mode=True, max_output_tokens=16000)
    text = (resp["choices"][0]["message"].get("content") or "").strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    try:
        answers = json.loads(text).get("answers", {})
    except Exception:
        answers = {}
    usage = resp.get("usage") or {}
    return {k: str(v) for k, v in answers.items()}, {"in": usage.get("prompt_tokens", 0), "out": usage.get("completion_tokens", 0), "cached": usage.get("cached_tokens", 0),
                                                     "seconds": round(time.time() - started, 1), "returned": len(answers), "asked": len(batch)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--batch", type=int, default=26)
    ap.add_argument("--arms", default="plain,reference")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    arms = args.arms.split(",")
    items = grammar_test.build_items()
    by_id = {i.id: i for i in items}
    client = ResponsesClient(native_gpt_config_from_environment(dict(os.environ)))
    out = Path.home() / "mathula-tv" / "working" / "grammar" / "grammar_test" / time.strftime("%Y%m%dT%H%M%S")
    out.mkdir(parents=True, exist_ok=True)

    jobs = []
    for rep in range(args.reps):
        order = items[:]
        random.Random(1000 + rep).shuffle(order)
        for start in range(0, len(order), args.batch):
            for arm in arms:
                jobs.append((arm, rep, order[start:start + args.batch]))
    print(f"{len(items)} items, {len(jobs)} requests ({args.reps} reps x {len(arms)} arms x {-(-len(items) // args.batch)} batches), writing {out}", flush=True)

    def run(job):
        arm, rep, batch = job
        try:
            ans, usage = ask(client, arm, batch)
        except Exception as exc:                                    # one failed request loses its batch only; the report counts the missing answers as wrong
            ans, usage = {}, {"error": f"{type(exc).__name__}: {exc}"[:200], "asked": len(batch), "returned": 0}
        print(f"  {arm:9} rep {rep + 1}: {usage.get('returned')}/{usage.get('asked')} answers, {usage.get('seconds', '-')}s", flush=True)
        return arm, rep, batch, ans, usage

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for r in pool.map(run, jobs):
            results.append(r)

    answers = defaultdict(lambda: defaultdict(dict))               # arm -> id -> rep -> answer
    tokens = defaultdict(Counter)
    for arm, rep, batch, ans, usage in results:
        for i in batch:
            answers[arm][i.id][rep] = ans.get(i.id, "")
        for k in ("in", "out", "cached"):
            tokens[arm][k] += usage.get(k, 0)
        tokens[arm]["errors"] += 1 if usage.get("error") else 0
    (out / "answers.json").write_text(json.dumps({a: {i: dict(v) for i, v in d.items()} for a, d in answers.items()}, ensure_ascii=False, indent=1), encoding="utf-8")

    lines = [f"grammar test: {len(items)} items, {args.reps} repetitions, arms {arms}", ""]
    acc: dict[str, dict[str, list[float]]] = {a: defaultdict(list) for a in arms}
    for arm in arms:
        for item in items:
            reps = answers[arm][item.id]
            acc[arm][item.category].append(sum(grammar_test.correct(item, a) for a in reps.values()) / max(len(reps), 1))
    lines.append(f"{'category':12}" + "".join(f"{a:>12}" for a in arms) + "   items")
    for cat in (*grammar_test.CATEGORIES, "ALL"):
        row = f"{cat:12}"
        for arm in arms:
            vals = [v for c, vs in acc[arm].items() for v in vs] if cat == "ALL" else acc[arm][cat]
            row += f"{sum(vals) / max(len(vals), 1):>12.1%}"
        n = sum(len(v) for v in acc[arms[0]].values()) if cat == "ALL" else len(acc[arms[0]][cat])
        lines.append(row + f"   {n}")
    lines += ["", "tokens (in / out / cached, thousands): " + "; ".join(f"{a} {tokens[a]['in'] // 1000} / {tokens[a]['out'] // 1000} / {tokens[a]['cached'] // 1000} ({tokens[a]['errors']} failed requests)" for a in arms)]

    def right(arm: str, item: grammar_test.Item) -> float:
        reps = answers[arm][item.id]
        return sum(grammar_test.correct(item, a) for a in reps.values()) / max(len(reps), 1)

    lines += ["", "== wrong in EVERY attempt of EVERY arm (a hard item, or a mistake in the gold form: check these first)"]
    for item in items:
        if all(right(a, item) == 0 for a in arms):
            seen = Counter(grammar_test.normalise(x) for a in arms for x in answers[a][item.id].values())
            lines.append(f"  {item.id} gold {item.accept[0]!r}: {dict(seen.most_common(3))}\n      {item.prompt[:150]}")
    if len(arms) == 2:
        better = [i for i in items if right(arms[1], i) - right(arms[0], i) >= 0.67]
        worse = [i for i in items if right(arms[0], i) - right(arms[1], i) >= 0.67]
        lines += ["", f"== the reference helped on {len(better)} items and hurt on {len(worse)} (a gap of at least 2 of 3 attempts)"]
        for tag, group in (("helped", better), ("hurt", worse)):
            for item in group[:15]:
                lines.append(f"  {tag:6} {item.id} gold {item.accept[0]!r}: {arms[0]} {list(answers[arms[0]][item.id].values())} | {arms[1]} {list(answers[arms[1]][item.id].values())}")
    report = "\n".join(lines)
    (out / "report.txt").write_text(report, encoding="utf-8")
    print("\n" + report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
