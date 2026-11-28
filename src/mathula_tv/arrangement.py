"""How real isiZulu arranges a thought: evidence for choosing between wordings of one sentence, for the agent and for the reflection phase.

A listener follows a sentence when its words come in an order, and with the commas, that Zulu writers and speakers actually use.  The agent can draft several renderings that differ in
construction (it is told to), but until now it could only measure how LONG each took.  Two free tools give it what to read in the corpora:

* ``compare_wordings``: for each variant of one sentence, how often real text holds each pair and triple of neighbouring words (Zulu news 2013-2024, spoken transcripts, translated government
  text), the pairs no real text holds at all, how real text treats each of the variant's commas (the words round it written with the comma and without), and how its words fall between
  punctuation.  Counts and facts, never a score, a cut-off or a pick: the agent reads them and chooses, and the ear is the gate.
* ``real_sentences``: Zulu news and speech sentences that carry given word parts (a stem or a whole form), in their writers' own order and punctuation, to read how real Zulu puts the same
  idea.  This is the look-up that settled "elineminyaka eyisithupha" (written) against "eline eyisithupha ye-minyaka" (never written).

Both read text that is already on the machine (``resources/attestation/web/web_news.txt``, ``resources/spoken/*.jsonl``, ``resources/attestation/autshumato.zu.txt``) and spend nothing.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Sequence

MAX_VARIANTS = 8
MAX_WORDS = 60
EXAMPLES = 4
SENTENCE_WORDS = (5, 45)                 # a sentence shown as an example: long enough to carry an arrangement, short enough to read
_WORD = r"[^\W\d_][\w'’\-]*"
_BREAK = re.compile(r"[.?!]+\s+|\n")
_cache: dict[str, "Corpora"] = {}


CHUNK = 4_000_000


def _normal_chunks(text: str, keep_commas: bool) -> str:
    """``_normal`` over a long text a piece at a time, cut at a line end so no word is split: the temporary strings stay small."""
    pieces, start = [], 0
    while start < len(text):
        end = min(len(text), start + CHUNK)
        if end < len(text):
            cut = text.find("\n", end)
            end = len(text) if cut < 0 else cut + 1
        pieces.append(_normal(text[start:end], keep_commas).strip())
        start = end
    return " " + " | ".join(p for p in pieces if p) + " "


def _normal(text: str, keep_commas: bool) -> str:
    """Lowercase text as ' word word , word ': spaces round every word, each comma kept as its own token (or dropped), every other mark a break."""
    text = text.lower()
    text = re.sub(r"[‘’`´]", "'", text)
    text = re.sub(r"[.?!;:()\"“”\[\]{}…–—/\\|<>=+*&^%$#@~]+|\s*\n\s*", " | ", text)      # a sentence mark ends the run: a stretch never crosses it
    text = re.sub(r",", " , " if keep_commas else " ", text)
    return " " + re.sub(r"\s+", " ", text) + " "


class Corpora:
    """The three text sources, read once, as normalised strings for counting and as raw news for examples."""

    def __init__(self, news: str = "", spoken: Sequence[str] = (), gov: str = "") -> None:
        self.news_raw = news
        self.news = _normal_chunks(news, keep_commas=True)
        self.news_plain = _normal_chunks(news, keep_commas=False)
        self.news_tokens = max(1, self.news_plain.count(" "))
        self.spoken = _normal_chunks("\n".join(spoken), keep_commas=False)
        self.spoken_raw = list(dict.fromkeys(s for s in spoken if s.strip()))              # one of each: the transcripts repeat
        self.gov = _normal_chunks(gov, keep_commas=False)
        self._single: dict[str, int] = {}

    @classmethod
    def load(cls, work_dir: Path) -> "Corpora | None":
        key = str(work_dir)
        if key in _cache:
            return _cache[key]
        base = Path(work_dir) / "resources"
        news_path = base / "attestation" / "web" / "web_news.txt"
        if not news_path.is_file():
            return None
        news = news_path.read_text(encoding="utf-8", errors="ignore")
        spoken: list[str] = []
        folder = base / "spoken"
        for path in sorted(folder.glob("*.jsonl")) if folder.is_dir() else []:
            for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                try:
                    transcript = str(json.loads(line).get("transcript") or "").strip()
                except ValueError:
                    continue
                if transcript:
                    spoken.append(transcript)
        gov_path = base / "attestation" / "autshumato.zu.txt"
        gov = gov_path.read_text(encoding="utf-8", errors="ignore") if gov_path.is_file() else ""
        _cache[key] = cls(news, spoken, gov)
        return _cache[key]

    def count(self, words: Sequence[str]) -> dict[str, int]:
        """How often these words stand next to each other, in this order, in each source (a comma between them does not part them)."""
        needle = " " + " ".join(w.lower() for w in words) + " "
        return {"news": self.news_plain.count(needle), "spoken": self.spoken.count(needle), "gov": self.gov.count(needle)}

    def alone(self, word: str) -> int:
        """How often the word stands in the news text on its own (any neighbours)."""
        key = word.lower()
        if key not in self._single:
            self._single[key] = self.news_plain.count(f" {key} ")
        return self._single[key]

    def expected(self, first: str, second: str) -> float:
        """How often the two words would stand together in the news text if they were unrelated: the product of their counts over the text's length."""
        return self.alone(first) * self.alone(second) / self.news_tokens

    def comma(self, before: str, after: str) -> dict[str, int]:
        """Real news text with a comma between the two words, and with none."""
        before, after = before.lower(), after.lower()
        return {"with_comma": self.news.count(f" {before} , {after} "), "without_comma": self.news.count(f" {before} {after} ")}


def _tokens(sentence: str) -> list[tuple[str, bool]]:
    """(word, a comma follows) for each word of a sentence, as written."""
    out: list[tuple[str, bool]] = []
    for match in re.finditer(_WORD + r"|,", sentence):
        piece = match.group(0)
        if piece == ",":
            if out:
                out[-1] = (out[-1][0], True)
        else:
            out.append((piece, False))
    return out


def _skip(word: str, first: bool = False) -> bool:
    """A word the corpora cannot answer for: a figure, a name (a capital that is not just the start of the sentence), a lone letter."""
    capital = bool(re.search(r"[A-Z]", word[1:])) or (word[:1].isupper() and not first)
    return any(ch.isdigit() for ch in word) or capital or len(word) < 2


def _one_sentence(corpora: Corpora, sentence: str) -> dict[str, Any]:
    tokens = _tokens(sentence)[:MAX_WORDS]
    words = [w for w, _ in tokens]
    skipped = [_skip(w, first=(i == 0)) for i, w in enumerate(words)]
    pairs, never, commas = [], [], []
    for i in range(len(words) - 1):
        if skipped[i] or skipped[i + 1]:
            continue
        n = corpora.count(words[i:i + 2])
        expect = corpora.expected(words[i], words[i + 1])
        pairs.append(f"{words[i]} {words[i + 1]}: {n['news']} news, {n['spoken']} spoken, {n['gov']} gov "
                     f"(alone in news: {corpora.alone(words[i])} and {corpora.alone(words[i + 1])}; about {expect:.1f} expected together if unrelated)")
        if not sum(n.values()):
            never.append(f"{words[i]} {words[i + 1]} (about {expect:.1f} expected)")
    written3 = total3 = 0
    for i in range(len(words) - 2):
        if any(skipped[i:i + 3]):
            continue
        total3 += 1
        if sum(corpora.count(words[i:i + 3]).values()):
            written3 += 1
    for i, (word, comma_after) in enumerate(tokens[:-1]):
        if comma_after and not skipped[i] and not skipped[i + 1]:
            c = corpora.comma(word, words[i + 1])
            commas.append({"between": f"{word}, {words[i + 1]}", "news_with_comma": c["with_comma"], "news_without_comma": c["without_comma"]})
    return {"words": len(words), "pairs": pairs, "never": never, "written3": written3, "total3": total3, "commas": commas}


def compare_wordings(work_dir: Path, variants: Sequence[str]) -> dict[str, Any]:
    """Evidence for each of several wordings of one sentence (see the module text).  Names and figures are left out of the counts: the corpora cannot speak for them.  A variant of
    several sentences is read a sentence at a time: no pair is counted across a full stop."""
    corpora = Corpora.load(work_dir)
    if corpora is None:
        return {"error": "the Zulu news text is not installed on this machine; choose the arrangement from the structure of what you say"}
    variants = [str(v) for v in variants if str(v).strip()][:MAX_VARIANTS]
    if not variants:
        return {"error": "give one or more wordings of the same sentence"}
    answers = []
    for index, text in enumerate(variants, 1):
        parts = [_one_sentence(corpora, sentence) for sentence in re.split(r"(?<=[.?!])\s+", text.strip()) if sentence.strip()]
        pieces = [len(re.findall(_WORD, piece)) for piece in re.split(r"[,;:.?!]+", text) if re.search(_WORD, piece)]
        answers.append({"variant": index, "text": text, "sentences": len(parts), "words": sum(p["words"] for p in parts), "words_between_marks": pieces,
                        "pairs_no_real_text_holds": [x for p in parts for x in p["never"]],
                        "three_word_stretches_real_text_holds": f"{sum(p['written3'] for p in parts)} of {sum(p['total3'] for p in parts)}",
                        "pairs": [x for p in parts for x in p["pairs"]], "commas": [x for p in parts for x in p["commas"]]})
    return {"variants": answers,
            "note": "Counts of neighbouring words in Zulu news (2013-2024), Zulu speech transcripts and translated government text. Words inflect, so a pair of rare forms can be absent from a "
                    "corpus and still be good Zulu: it says something when both words are common and the pair is still absent (the 'expected' figure). Try the stem in real_sentences. "
                    "One that real text holds often is a safe join. Commas: how often real news writes the same two words with and without a comma. These are facts to "
                    "read, not a score: you choose the arrangement that a listener will follow on one hearing, and keep every fact of the English."}


def real_sentences(work_dir: Path, parts: Sequence[str], limit: int = EXAMPLES) -> dict[str, Any]:
    """Real Zulu sentences that carry every one of ``parts`` (each a stem or a form, matched inside a word, case ignored): how real writers and speakers put the idea."""
    corpora = Corpora.load(work_dir)
    if corpora is None:
        return {"error": "the Zulu news text is not installed on this machine"}
    parts = [str(p).strip().lower() for p in parts if str(p).strip()][:4]
    if not parts or any(len(p) < 3 for p in parts):
        return {"error": "give one to four word parts of at least three letters (a stem such as 'minyaka' or a whole form)"}
    limit = max(1, min(6, int(limit or EXAMPLES)))
    anchor = max(parts, key=len)
    text = corpora.news_raw
    lowered = text.lower()
    if len(lowered) != len(text):                              # a character changed length when lowercased: positions would be off
        lowered, text = text, text
    found: list[str] = []
    seen: set[str] = set()
    total = 0
    positions = [m.start() for m in re.finditer(re.escape(anchor), lowered)]
    step = max(1, len(positions) // 3000)
    for start in positions[::step]:
        left = max(text.rfind(mark, 0, start) for mark in (". ", "? ", "! ", "\n"))
        left = 0 if left < 0 else left + 1
        ends = [e for e in (text.find(mark, start) for mark in (". ", "? ", "! ", "\n")) if e >= 0]
        right = min(ends) + 1 if ends else len(text)
        sentence = " ".join(text[left:right].split())
        words = len(sentence.split())
        if sentence in seen or not SENTENCE_WORDS[0] <= words <= SENTENCE_WORDS[1]:
            continue
        low = sentence.lower()
        if all(p in low for p in parts):
            seen.add(sentence)
            found.append(sentence)
            total += 1
    spoken = [s for s in corpora.spoken_raw if all(p in s.lower() for p in parts)]

    def spread(rows: list[str], n: int) -> list[str]:
        if len(rows) <= n:
            return rows
        return [rows[round(i * (len(rows) - 1) / (n - 1))] for i in range(n)] if n > 1 else rows[:1]

    return {"parts": parts, "news_sentences_found": total * step if step > 1 else total, "news": spread(found, limit),
            "spoken_sentences_found": len(spoken), "spoken": spread(spoken, limit),
            "note": "Real sentences with their own order and punctuation, spread over the whole text. They show how Zulu writers and speakers arrange this idea; your sentence has its own facts to keep."}
