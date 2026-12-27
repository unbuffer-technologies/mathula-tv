"""Count where the news puts commas (module 7, zulu_punctuation): opening words, conjunctions, asides between subject and verb, speech verbs, apposition.

Reads working/grammar/tagged_news/tokens.txt and tags.txt (one sentence per line, tokens and POS tags aligned) and prints counts as JSON.  Usage: python scripts/grammar_mine_punctuation.py conj|shapes|asides
"""
import collections, json, sys

def part_conj():
    T = "/home/mokgethwa/mathula-tv/working/grammar/tagged_news/tokens.txt"; G = "/home/mokgethwa/mathula-tv/working/grammar/tagged_news/tags.txt"
    OPEN = ["njengoba", "uma", "lapho", "ngoba", "kodwa", "futhi", "ngakho", "noma", "nakuba", "ngenxa", "kuthe", "ekugcineni", "ngemuva", "ngaphambi"]
    c = collections.Counter(); mis = 0; n = 0
    ex = collections.defaultdict(list)
    for line, tg in zip(open(T, encoding="utf-8"), open(G, encoding="utf-8")):
        t = line.split(); g = tg.split()
        if len(t) != len(g): mis += 1; continue
        n += 1
        low = [w.lower() for w in t]
        first = next((i for i, w in enumerate(low) if w not in ('"', "“", "”", "‘", "’")), 0)
        w0 = low[first] if first < len(low) else ""
        if w0 in OPEN and len(t) > first + 4:
            window = low[first + 1: first + 16]
            c[f"open:{w0}:n"] += 1
            c[f"open:{w0}:comma_within_15"] += int("," in window)
            c[f"open:{w0}:comma_right_after_word"] += int(len(low) > first + 1 and low[first + 1] == ",")
        # mid-sentence conjunctions
        for i in range(first + 1, len(low) - 1):
            if low[i] in ("kodwa", "futhi", "ngoba", "ukuthi", "ngakho", "noma", "bese", "ukuze"):
                c[f"mid:{low[i]}:n"] += 1; c[f"mid:{low[i]}:comma_before"] += int(low[i - 1] == ",")
        # subject noun + aside + verb
        for i in range(len(t) - 4):
            if not g[i].startswith("N") or g[i].startswith("NLOC"): continue
            # no aside commas: N X X V ; both commas: N , X X , V
            for width in (2, 3, 4):
                # bare
                mid = list(range(i + 1, i + 1 + width)); j = i + 1 + width
                if j < len(t) and g[j].startswith("V") and all(g[k] != "PUNC" and not g[k].startswith("V") for k in mid) and g[mid[0]] in ("ADV", "NLOC") and w0 not in ():
                    c[f"aside{width}:bare"] += 1
                    if len(ex[f"aside{width}:bare"]) < 3: ex[f"aside{width}:bare"].append(" ".join(t[max(0, i - 1): j + 2]))
                # both commas
                if i + width + 2 < len(t) and t[i + 1] == "," and t[i + 2 + width] == "," and g[i + 3 + width: i + 4 + width] == ["V"] if i + 3 + width < len(t) else False:
                    inner = list(range(i + 2, i + 2 + width))
                    if g[inner[0]] in ("ADV", "NLOC") and all(g[k] != "PUNC" and not g[k].startswith("V") for k in inner):
                        c[f"aside{width}:both"] += 1
                        if len(ex[f"aside{width}:both"]) < 3: ex[f"aside{width}:both"].append(" ".join(t[max(0, i - 1): i + 4 + width]))
    print("sentences", n, "misaligned", mis)
    for k in sorted(c): print(k, c[k])
    print(json.dumps(ex, ensure_ascii=False, indent=1))

def part_shapes():
    T = "/home/mokgethwa/mathula-tv/working/grammar/tagged_news/tokens.txt"; G = "/home/mokgethwa/mathula-tv/working/grammar/tagged_news/tags.txt"
    Q = {'"', "“", "”", "‘", "’"}
    c = collections.Counter(); ex = collections.defaultdict(list)
    def keep(k, s):
        if len(ex[k]) < 4: ex[k].append(s)
    for line, tg in zip(open(T, encoding="utf-8"), open(G, encoding="utf-8")):
        t = line.split(); g = tg.split(); n = len(t)
        # 1. subject at the head of the sentence (first N within 3 tokens, quotes skipped), then an aside, then the verb
        start = 0
        while start < n and t[start] in Q: start += 1
        sub = next((i for i in range(start, min(start + 3, n)) if g[i].startswith("N") and not g[i].startswith("NLOC")), None)
        if sub is not None:
            nxt = sub + 1
            # extend the subject over a name (N N) and its possessive
            while nxt < n and g[nxt].startswith(("N", "POSS", "ABBR")) and not g[nxt].startswith("NLOC") and nxt < sub + 4: nxt += 1
            if nxt < n and t[nxt] == ",":
                # a comma straight after the subject: find the closing comma within 6 tokens and a verb after it
                for close in range(nxt + 2, min(nxt + 8, n - 1)):
                    if t[close] == "," and g[close + 1].startswith("V"):
                        inner = g[nxt + 1: close]
                        if not any(x.startswith("V") for x in inner):
                            kind = "appositive_or_aside_bracketed"
                            c[kind] += 1; keep(kind, " ".join(t[start: close + 3]))
                        break
            elif nxt < n and g[nxt] in ("ADV", "NLOC") :
                j = nxt
                while j < n and j < nxt + 5 and not g[j].startswith(("V", "PUNC")): j += 1
                if j < n and g[j].startswith("V") and j - nxt >= 1:
                    c["aside_unbracketed"] += 1; keep("aside_unbracketed", " ".join(t[start: j + 2]))
            elif nxt < n and g[nxt].startswith("V"):
                c["subject_verb_direct"] += 1
        # 2. a fronted adverbial phrase (sentence starts with an ADV/NLOC token): comma within the first 8 tokens
        if start < n and g[start] in ("ADV", "NLOC"):
            c["fronted_adv:n"] += 1
            pos = next((i for i in range(start + 1, min(start + 9, n)) if t[i] == ","), None)
            if pos is not None: c["fronted_adv:comma_within_8"] += 1; keep("fronted_adv", " ".join(t[start: pos + 3]))
        # 3. speech verbs
        for i in range(n - 2):
            if t[i].lower() in ("uthe", "uthi", "ethi", "kuthiwe", "wathi", "bathi", "usho", "ushilo", "ubuze", "wabuza"):
                c[f"speech:{t[i].lower()}:n"] += 1
                if t[i + 1] == ",": c[f"speech:{t[i].lower()}:comma_after"] += 1
                if t[i + 1].lower() == "ukuthi": c[f"speech:{t[i].lower()}:ukuthi_next"] += 1
                if t[i + 1] in Q or (t[i + 1] == "," and t[i + 2] in Q): c[f"speech:{t[i].lower()}:quote_next"] += 1
        # 4. appositive after a person name: N N , N... ,
        for i in range(n - 6):
            if g[i] == "N01a" and t[i + 1] == "," and g[i + 2].startswith("N") :
                for close in range(i + 3, min(i + 8, n)):
                    if t[close] == ",":
                        c["apposition_bracketed"] += 1; keep("apposition_bracketed", " ".join(t[i: close + 2])); break
                    if g[close] == "PUNC": break
    print(json.dumps(c, ensure_ascii=False, indent=1)); print(json.dumps(ex, ensure_ascii=False, indent=1))

def part_asides():
    T = "/home/mokgethwa/mathula-tv/working/grammar/tagged_news/tokens.txt"; G = "/home/mokgethwa/mathula-tv/working/grammar/tagged_news/tags.txt"
    Q = {'"', "“", "”", "‘", "’"}
    c = collections.Counter(); ex = collections.defaultdict(list)
    for line, tg in zip(open(T, encoding="utf-8"), open(G, encoding="utf-8")):
        t = line.split(); g = tg.split(); n = len(t)
        # an adverbial phrase starting at an ADV/NLOC token right after a sentence-head subject, ending at the first verb
        start = 0
        while start < n and t[start] in Q: start += 1
        if start >= n or not g[start].startswith("N") or g[start].startswith("NLOC"): continue
        i = start
        while i + 1 < n and g[i + 1].startswith(("N", "ABBR")) and not g[i + 1].startswith("NLOC") and i < start + 2: i += 1
        # i = last token of the subject; look for [,] ADV.. [,] V  within 6 tokens
        for opening in (0, 1):
            a = i + 1 + opening
            if opening and not (i + 1 < n and t[i + 1] == ","): continue
            if a >= n or g[a] not in ("ADV", "NLOC"): continue
            for closing in (0, 1):
                for width in range(1, 6):
                    e = a + width
                    if closing:
                        if e >= n or t[e] != ",": continue
                        v = e + 1
                    else:
                        v = e
                    if v >= n or not g[v].startswith("V"): continue
                    if any(g[k] == "PUNC" or g[k].startswith("V") for k in range(a, e)): continue
                    key = f"shape:open{opening}_close{closing}"
                    c[key] += 1
                    if len(ex[key]) < 5: ex[key].append(" ".join(t[start: v + 2]))
                    break
    print(json.dumps(c, indent=1)); print(json.dumps(ex, ensure_ascii=False, indent=1))

if __name__ == "__main__":
    {"conj": part_conj, "shapes": part_shapes, "asides": part_asides}[sys.argv[1]]()
