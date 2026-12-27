"""Run ZulMorph over real isiZulu news and count what grammar the language actually uses there.

Needs the zulmorph venv with libfoma preloaded (see grammar_census.sh).  Output: ~/mathula-tv/working/grammar/census*.json
The analyser segfaults / exhausts memory on a few pathological strings, so the work runs in a child process that logs each word before
analysing it; when the child dies the parent drops that word and resumes after it.
"""
import importlib.resources as r
import json, os, random, re, subprocess, sys, time
from collections import Counter

RES = os.path.expanduser("~/mathula-tv/working/resources/attestation")
OUT = os.path.expanduser("~/mathula-tv/working/grammar")
os.makedirs(OUT, exist_ok=True)
WORD = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)*")
CHUNK = 4000
TYPES_FILE, RESULT_FILE, CURRENT_FILE, BAD_FILE = (f"{OUT}/census_types.txt", f"{OUT}/census_results.tsv", f"{OUT}/census_current.txt", f"{OUT}/census_bad.txt")


def worker(start):
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024 ** 3, 2 * 1024 ** 3))
    import zulmorph.zulmorph as zm
    fst = zm.load_fst(str(r.files("zulmorph.res").joinpath("zul.fom")))
    types = open(TYPES_FILE, encoding="utf-8").read().split("\n")
    with open(RESULT_FILE, "a", encoding="utf-8") as out:
        for i in range(start, min(len(types), start + CHUNK)):       # the analyser's memory grows word by word: a fresh process every CHUNK words
            w = types[i]
            found, it = [], fst.apply_up(w)
            while len(found) < 30:
                try:
                    found.append(next(it))
                except StopIteration:
                    break
            best = zm._sort_analyses(found)[:1]
            out.write(f"{i}\t{w}\t{best[0] if best else ''}\n")
            out.flush()
    return 0


def main():
    lines_n = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
    types_n = int(sys.argv[2]) if len(sys.argv) > 2 else 40000
    random.seed(7)
    news = open(f"{RES}/web/web_news.txt", encoding="utf-8").read().splitlines()
    news = random.sample(news, min(lines_n, len(news)))
    iso = [l.split("\t", 3)[-1] for l in open(f"{RES}/crawl/isolezwe.tsv", encoding="utf-8").read().splitlines()]
    counts, per_source = Counter(), {}
    for name, lines in {"web_news": news, "isolezwe": iso}.items():
        c = Counter(w.lower() for line in lines for w in WORD.findall(line))
        per_source[name] = {"lines": len(lines), "tokens": sum(c.values()), "types": len(c)}
        counts.update(c)
    print(per_source, flush=True)
    types = [w for w, _ in counts.most_common(types_n) if "-" not in w and 1 < len(w) <= 26 and not re.search(r"(.)\1\1", w)]
    open(TYPES_FILE, "w", encoding="utf-8").write("\n".join(types))
    for p in (RESULT_FILE, BAD_FILE):
        open(p, "w").close()
    print("analysing", len(types), "types", flush=True)

    start, t0, bad = 0, time.time(), []
    while start < len(types):
        code = subprocess.call([sys.executable, __file__, "worker", str(start)])
        done = [l for l in open(RESULT_FILE, encoding="utf-8").read().split("\n") if l.count("\t") >= 2]
        next_index = int(done[-1].split("\t")[0]) + 1 if done else 0
        if code != 0 and next_index < len(types):
            bad.append(types[next_index])       # the word after the last one written is the one the analyser died on
            print(f"  worker died (exit {code}) on #{next_index} {types[next_index]!r}; skipping it", flush=True)
            next_index += 1
            with open(RESULT_FILE, "a", encoding="utf-8") as out:
                out.write(f"{next_index - 1}\t{types[next_index - 1]}\t\n")
        start = next_index
        if start % 20000 < CHUNK:
            print(f"  {start} types, {time.time() - t0:.0f}s", flush=True)
    open(BAD_FILE, "w").write("\n".join(bad))

    tag_tok, morph_tag_tok, unparsed = Counter(), Counter(), Counter()
    parsed_types = parsed_tokens = total_tokens = 0
    analysed = {}
    for line in open(RESULT_FILE, encoding="utf-8"):
        _, w, best = line.rstrip("\n").split("\t")
        n = counts[w]
        total_tokens += n
        if best:
            parsed_types += 1
            parsed_tokens += n
            analysed[w] = best
            for tag in re.findall(r"\[([^\]]+)\]", best):
                tag_tok[tag] += n
            for morph, tag in re.findall(r"([^\[\]]+)\[([^\]]+)\]", best):
                morph_tag_tok[f"{morph}[{tag}]"] += n
        else:
            unparsed[w] = n
    summary = {
        "sources": per_source, "types_analysed": len(types), "bad_words": bad,
        "token_coverage": round(parsed_tokens / total_tokens, 4), "type_coverage": round(parsed_types / len(types), 4),
        "seconds": round(time.time() - t0),
        "tags_by_tokens": tag_tok.most_common(500),
        "morpheme_tag_by_tokens": morph_tag_tok.most_common(800),
        "top_unparsed": unparsed.most_common(400),
    }
    json.dump(summary, open(f"{OUT}/census.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(analysed, open(f"{OUT}/census_analyses.json", "w", encoding="utf-8"), ensure_ascii=False)
    print("token coverage", summary["token_coverage"], "type coverage", summary["type_coverage"], "in", summary["seconds"], "s; distinct tags", len(tag_tok), "; bad words", len(bad))


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "worker":
        sys.exit(worker(int(sys.argv[2])))
    main()
