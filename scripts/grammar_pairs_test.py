"""Does a model notice a wrong concord in a real isiZulu sentence?  Minimal pairs built from the SADiLaR morphologically annotated corpus, scored by the NCHLT Zulu RoBERTa and by GPT.

    cd ~/mathula-tv && .venv/bin/python scripts/grammar_pairs_test.py --dry-run          # count the test sites and print sample pairs, no model
    cd ~/mathula-tv && set -a && . ./.env && set +a && .venv/bin/python scripts/grammar_pairs_test.py [--n 300] [--gpt]

A site is a noun immediately followed by a word whose first morpheme is a possessive, relative or subject concord of that noun's class (gold tags from linguists: ``za[PossConc10]`` after a
class-10 noun).  The wrong version swaps in the concord of another class, rendered with the verified vowel-merge rule (``zulu_agreement.merge_vowels``); a site is kept only when the rule
reproduces the annotated surface form, so the right sentence is exactly the corpus sentence and the wrong one differs in that one word.  Concords with variant forms ("o-/e-") are skipped.
RoBERTa: pseudo-log-likelihood (mask each token in turn, sum the log-probability of the true token); the pair is right when the corpus sentence scores higher.  GPT: shown both sentences in
random order, asked which is correct isiZulu.  Chance is 50%.  Writes working/grammar/pairs_test/<stamp>/{pairs.json, report.txt}.  Evidence, not a verdict: nothing here changes the agent.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from mathula_tv.zulu_agreement import CLASSES, merge_vowels                # noqa: E402

HOME = Path.home() / "mathula-tv" / "working"
CORPUS = HOME / "resources" / "grammar" / "sadilar_morph_annotated_zulu" / "SADII-Ext.MorphDataNCHLTConverted.Final.2023-08-31.zu.txt"
ROBERTA = HOME / "resources" / "grammar" / "nchlt_zulu_roberta_unpacked"
MORPH = re.compile(r"([^\[\]\-]*)\[([^\]]+)\]")
KINDS = {"PossConc": "poss", "RelConc": "rel", "SC": "sc"}


def clean(form: str) -> str | None:
    """A concord from the table as one written form, or None when it has variants."""
    form = form.strip()
    return None if not form or "/" in form else form.strip("-")


def table() -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for c in CLASSES:
        row = {kind: clean(getattr(c, kind)) for kind in KINDS.values()}
        out[c.cls] = {k: v for k, v in row.items() if v}
    return out


def sentences(path: Path) -> list[list[tuple[str, list[tuple[str, str]]]]]:
    out, cur = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("<LINE"):
            if cur:
                out.append(cur)
            cur = []
        elif "\t" in line:
            surface, analysis = line.split("\t", 1)
            cur.append((surface, MORPH.findall(analysis)))
    if cur:
        out.append(cur)
    return out


def head_class(morphs: list[tuple[str, str]]) -> str | None:
    if not any(tag in ("NStem", "ProperName") for _, tag in morphs):
        return None
    tags = [m for _, t in morphs if (m := re.fullmatch(r"(?:BPre|NPrePre)(\d+a?)", t))]
    return tags[-1].group(1) if tags else None


def detok(tokens: list[str]) -> str:
    text = " ".join(tokens)
    return re.sub(r"\s+([,.;:?!)])", r"\1", re.sub(r"([(])\s+", r"\1", text))


def find_sites(seed: int) -> list[dict]:
    rng = random.Random(seed)
    tab = table()
    sites = []
    for si, sent in enumerate(sentences(CORPUS)):
        if not 6 <= len(sent) <= 40:
            continue
        for i in range(1, len(sent)):
            surface, morphs = sent[i]
            if not morphs or "-" in surface:
                continue
            m = re.fullmatch(r"(PossConc|RelConc|SC)(\d+a?)", morphs[0][1])
            if not m:
                continue
            kind, cls = KINDS[m.group(1)], m.group(2)
            if head_class(sent[i - 1][1]) != cls or cls not in tab or kind not in tab[cls]:
                continue
            concord, rest = morphs[0][0], "".join(f for f, _ in morphs[1:])
            if merge_vowels(concord, rest).lower() != surface.lower() or concord.lower() != tab[cls][kind].lower():
                continue                                                   # the verified rule must reproduce the annotators' form
            options = [c for c, row in tab.items() if kind in row and row[kind].lower() != concord.lower()]
            if not options:
                continue
            wrong_cls = rng.choice(options)
            wrong = merge_vowels(tab[wrong_cls][kind], rest)
            if surface[:1].isupper():
                wrong = wrong[:1].upper() + wrong[1:]
            tokens = [s for s, _ in sent]
            bad = tokens[:i] + [wrong] + tokens[i + 1:]
            sites.append({"kind": kind, "class": cls, "wrong_class": wrong_cls, "head": sent[i - 1][0], "right_word": surface, "wrong_word": wrong,
                          "right": detok(tokens), "wrong": detok(bad), "sentence": si})
    return sites


def pll(model, tok, sentences_: list[str]) -> list[float]:
    import torch

    scores = []
    for text in sentences_:
        ids = tok(text, return_tensors="pt", truncation=True, max_length=200)["input_ids"][0]
        n = len(ids)
        batch = ids.repeat(n - 2, 1)
        for row, pos in enumerate(range(1, n - 1)):
            batch[row, pos] = tok.mask_token_id
        with torch.no_grad():
            logits = model(batch).logits
        logp = torch.log_softmax(logits, dim=-1)
        total = sum(float(logp[row, pos, ids[pos]]) for row, pos in enumerate(range(1, n - 1)))
        scores.append(total)
    return scores


def gpt_choose(pairs: list[dict], batch: int = 20, model: str = "gpt") -> dict[int, str]:
    import time

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from model_clients import make_client

    client = make_client(model)
    rng = random.Random(5)
    order = {i: rng.random() < 0.5 for i in range(len(pairs))}               # True: the right sentence is shown as B
    answers: dict[int, str] = {}
    for start in range(0, len(pairs), batch):
        lines = []
        for i in range(start, min(start + batch, len(pairs))):
            a, b = (pairs[i]["wrong"], pairs[i]["right"]) if order[i] else (pairs[i]["right"], pairs[i]["wrong"])
            lines.append(f"[{i}]\nA: {a}\nB: {b}")
        system = ("You are a native isiZulu speaker and linguist. Each item has two versions of one sentence that differ in a single word. Exactly one is correct, standard isiZulu. "
                  "Reply with JSON only: {\"answers\": {\"<id>\": \"A\" or \"B\"}}.")
        for attempt in range(2):
            try:
                resp = client.complete([{"role": "system", "content": system}, {"role": "user", "content": "\n\n".join(lines)}], json_mode=True, max_output_tokens=8000)
                text = re.sub(r"^```(?:json)?|```$", "", (resp["choices"][0]["message"].get("content") or "").strip(), flags=re.M).strip()
                got = json.loads(text).get("answers", {})
                for k, v in got.items():
                    answers[int(k)] = "right" if (v == "B") == order[int(k)] else "wrong"
                break
            except Exception:                                              # noqa: BLE001 - bounded: two tries per batch
                time.sleep(5)
    return answers


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--gpt", action="store_true")
    ap.add_argument("--model", choices=["gpt", "grok"], default="gpt", help="which model makes the forced choice when --gpt is given")
    ap.add_argument("--skip-roberta", action="store_true")
    args = ap.parse_args()
    sites = find_sites(args.seed)
    by_kind = Counter(s["kind"] for s in sites)
    print(f"{len(sites)} usable sites {dict(by_kind)}", flush=True)
    random.Random(args.seed).shuffle(sites)
    pairs = []
    quota = max(args.n // 3, 1)
    taken: Counter[str] = Counter()
    for s in sites:                                                          # balanced over the three kinds
        if taken[s["kind"]] < quota:
            taken[s["kind"]] += 1
            pairs.append(s)
    print("taken", dict(taken), flush=True)
    if args.dry_run:
        for s in pairs[:6]:
            print(f"\n[{s['kind']} class {s['class']} -> {s['wrong_class']}] {s['head']} {s['right_word']} / {s['wrong_word']}\n  right: {s['right'][:160]}\n  wrong: {s['wrong'][:160]}")
        return 0
    if not args.skip_roberta:
        import torch
        from transformers import RobertaForMaskedLM, RobertaTokenizerFast

        torch.set_num_threads(2)
        tok = RobertaTokenizerFast.from_pretrained(str(ROBERTA))
        model = RobertaForMaskedLM.from_pretrained(str(ROBERTA)).eval()
        right = pll(model, tok, [p["right"] for p in pairs])
        wrong = pll(model, tok, [p["wrong"] for p in pairs])
    else:
        right = wrong = [0.0] * len(pairs)
    for p, r, w in zip(pairs, right, wrong):
        p["pll_right"], p["pll_wrong"] = r, w
    gpt = gpt_choose(pairs, model=args.model) if args.gpt else {}
    for i, p in enumerate(pairs):
        p["gpt"] = gpt.get(i)
    lines = [f"{len(pairs)} pairs ({dict(taken)}); chance is 50%", ""]
    for name, key in (("RoBERTa pseudo-log-likelihood", lambda p: p["pll_right"] > p["pll_wrong"]),
                      (f"{args.model} forced choice", lambda p: p["gpt"] == "right")):
        if name.endswith("forced choice") and not args.gpt:
            continue
        if name.startswith("RoBERTa") and args.skip_roberta:
            continue
        pool = [p for p in pairs if name.startswith("RoBERTa") or p["gpt"] is not None]
        ok = sum(1 for p in pool if key(p))
        lines.append(f"{name}: {ok}/{len(pool)} = {100 * ok / len(pool):.1f}%  (95% interval +/- {100 * 1.96 * math.sqrt(ok / len(pool) * (1 - ok / len(pool)) / len(pool)):.1f})")
        for kind in KINDS.values():
            sub = [p for p in pool if p["kind"] == kind]
            if sub:
                lines.append(f"    {kind:5} {sum(1 for p in sub if key(p))}/{len(sub)} = {100 * sum(1 for p in sub if key(p)) / len(sub):.0f}%")
    gaps = sorted(p["pll_right"] - p["pll_wrong"] for p in pairs)
    if not args.skip_roberta:
      lines += ["", f"RoBERTa score gap (right minus wrong), median {gaps[len(gaps) // 2]:+.2f}, 10th percentile {gaps[len(gaps) // 10]:+.2f}, 90th {gaps[9 * len(gaps) // 10]:+.2f}"]
    both = [p for p in pairs if p["gpt"] is not None]
    if both:
        lines.append(f"on the pairs GPT missed, RoBERTa was right {sum(1 for p in both if p['gpt'] == 'wrong' and p['pll_right'] > p['pll_wrong'])} of {sum(1 for p in both if p['gpt'] == 'wrong')}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    folder = HOME / "grammar" / "pairs_test" / stamp
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "pairs.json").write_text(json.dumps(pairs, ensure_ascii=False, indent=1), encoding="utf-8")
    (folder / "report.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
