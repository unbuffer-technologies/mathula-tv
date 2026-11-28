"""Search real isiZulu news by CONSTRUCTION: the part-of-speech and class of each word, and optionally its form, not the surface string.

Zulu words inflect, so counting a string ("iqembu elineminyaka") finds almost nothing: the same construction turns up as "iqembu elineminyaka", "ibhungu elineminyaka", "umuntu oneminyaka"...  A construction
is a sequence of tagged words, e.g. a class-5 noun followed by a relative with an -na- word for years:  ``N05 REL:.*minyaka``.  The 530,000 sentences of the Zulu news text (Isolezwe, IOL,
News24 and others, 2013-2024) are tagged by ``zulu_pos`` (91% on held-out expert-tagged text, so counts are good for patterns and carry that error: read the examples).

The pattern language, one atom per word, separated by spaces:
    TAG           a word with this tag.  ``N`` is any noun class (N09, N01a...), ``POSS`` any possessive; ``N09`` only that class; ``*`` any word
    TAG:FORM      the tag and a regular expression the whole (lowercase) word must match, e.g. ``REL:.*minyaka``  ``V:.*ile``  ``:ukuthi`` (any tag)
    ~N            up to N further words may stand here (``N05 ~2 REL``)
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any

from . import zulu_pos

EXAMPLES = 4
SHAPES = 6
MAX_GAP = 6
_cache: dict[str, "Constructions"] = {}


class PatternError(ValueError):
    pass


def _tag_regex(tag: str) -> str:
    if tag in ("", "*"):
        return r"[^ :\n]+"
    if not re.fullmatch(r"[A-Za-z0-9]+", tag):
        raise PatternError(f"a tag is letters and digits (N, N09, POSS04, REL, V, COP...), not {tag!r}")
    if re.search(r"\d", tag):
        return re.escape(tag)
    return re.escape(tag) + r"(?:\d+[a-z]?)?"            # N = any noun class, POSS = any possessive


def _one_word(form: str) -> str:
    """A form pattern that can never run across a word boundary: a bare '.' and a negated class stop at the space between words (and at the line end)."""
    out: list[str] = []
    i, in_class = 0, False
    while i < len(form):
        ch = form[i]
        if ch == "\\" and i + 1 < len(form):
            out.append(form[i:i + 2])
            i += 2
            continue
        if in_class:
            in_class = ch != "]"
            out.append(ch)
        elif ch == "[":
            in_class = True
            if form[i + 1:i + 2] == "^":
                out.append("[^ \\n")
                i += 2
                continue
            out.append(ch)
        elif ch == ".":
            out.append(r"[^ \n]")
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def compile_pattern(pattern: str) -> "re.Pattern[str]":
    parts: list[str] = []
    gap = ""
    for atom in pattern.split():
        if atom.startswith("~"):
            try:
                n = int(atom[1:])
            except ValueError as exc:
                raise PatternError("a gap is ~N, for example ~2") from exc
            gap = rf"(?: [^ \n]+){{0,{min(max(n, 0), MAX_GAP)}}}"
            continue
        tag, _, form = atom.partition(":")
        regex = rf"(?<![^ \n]){_tag_regex(tag)}:" + (rf"(?:{_one_word(form)})(?![^ \n])" if form else r"[^ \n]*")
        if parts:
            parts.append(gap + " ")
        parts.append(regex)
        gap = ""
    if not parts:
        raise PatternError("give at least one word: TAG or TAG:FORM, for example 'N05 REL:.*minyaka'")
    try:
        return re.compile("".join(parts), re.IGNORECASE)
    except re.error as exc:
        raise PatternError(f"the form is not a valid regular expression: {exc}") from exc


class Constructions:
    def __init__(self, tokens: list[str], tags: list[str], tagger: "zulu_pos.Tagger | None" = None) -> None:
        self.n = len(tokens)
        self.tagger = tagger
        # one line per sentence, "tag:word tag:word ...": a pattern is one regular expression over the whole text
        self.text = "\n".join(" ".join(f"{t}:{w}" for w, t in zip(a.split(), b.split())) for a, b in zip(tokens, tags)) + "\n"
        self.text_lower = self.text.lower()

    @classmethod
    def load(cls, work_dir: Path, corpus: str = "news") -> "Constructions | None":
        """``corpus`` is "news" (written, 2013-2024) or "speech" (human-transcribed spoken Zulu: what a voice learns its prosody from)."""
        key = str(work_dir) if corpus == "news" else f"{work_dir}::{corpus}"
        if key in _cache:
            return _cache[key]
        folder = Path(work_dir) / "grammar" / ("tagged_speech" if corpus == "speech" else "tagged_news")
        if not (folder / "tokens.txt").is_file():
            return None
        tokens = (folder / "tokens.txt").read_text(encoding="utf-8", errors="ignore").splitlines()
        tags = (folder / "tags.txt").read_text(encoding="utf-8", errors="ignore").splitlines()
        _cache[key] = cls(tokens[: len(tags)], tags[: len(tokens)], zulu_pos.Tagger.load(work_dir))
        return _cache[key]

    def search(self, pattern: str, limit: int = EXAMPLES) -> dict[str, Any]:
        regex = compile_pattern(pattern)
        limit = max(1, min(8, int(limit or EXAMPLES)))
        lines: dict[int, tuple[int, int]] = {}                 # sentence start -> the first match's span in that sentence
        shapes: Counter[str] = Counter()
        shape_example: dict[str, str] = {}
        for m in regex.finditer(self.text):
            start = self.text.rfind("\n", 0, m.start()) + 1
            if start in lines:
                continue
            lines[start] = (m.start(), m.end())
            span = m.group(0).split(" ")
            key = " ".join(w.split(":", 1)[0] for w in span)
            shapes[key] += 1
            shape_example.setdefault(key, " ".join(w.split(":", 1)[1] for w in span))
        starts = sorted(lines)
        picked = [starts[round(i * (len(starts) - 1) / (limit - 1))] for i in range(limit)] if len(starts) > limit and limit > 1 else starts[:limit]
        examples = []
        for start in picked:
            end = self.text.find("\n", start)
            line = self.text[start:end]
            a, b = lines[start]
            words = [w.split(":", 1)[1] for w in line.split(" ")]
            hit_words = [w.split(":", 1)[1] for w in self.text[a:b].split(" ")]
            before = " ".join(w.split(":", 1)[1] for w in self.text[start:a].split(" ") if w)
            after = " ".join(w.split(":", 1)[1] for w in self.text[b:end].split(" ") if w)
            examples.append(" ".join(x for x in (before, "[[" + " ".join(hit_words) + "]]", after) if x) if words else "")
        return {"pattern": pattern, "sentences_found": len(starts), "of": self.n,
                "shapes": [{"tags": k, "count": c, "example": shape_example[k]} for k, c in shapes.most_common(SHAPES)], "examples": examples,
                "note": "Real news sentences matched by tags, so every class and inflection of the construction counts together. The tagger is 91% right on held-out gold: read the examples before you rely on a count."}

    def tags_of(self, text: str) -> list[dict[str, str]] | None:
        """The tags of the agent's own sentence, so it can write the pattern for what it has."""
        if self.tagger is None:
            return None
        return [{"word": w, "tag": t} for w, t in self.tagger.tag_text(text)]


def construction_search(work_dir: Path, pattern: str = "", text: str = "", limit: int = EXAMPLES, corpus: str = "news") -> dict[str, Any]:
    """The agent's tool: ``pattern`` searches the tagged news (or, with ``corpus="speech"``, the tagged speech transcripts); ``text`` returns that sentence's own tags.  Either or both."""
    corpus = Constructions.load(work_dir, "speech" if str(corpus).lower() == "speech" else "news")
    if corpus is None:
        return {"error": "the tagged Zulu text is not installed on this machine"}
    out: dict[str, Any] = {}
    if text.strip():
        tagged = corpus.tags_of(text)
        out["tags_of_your_text"] = tagged if tagged is not None else "the tagger is not available on this machine"
    if pattern.strip():
        try:
            out.update(corpus.search(pattern, limit))
        except PatternError as exc:
            out["error"] = str(exc)
    if not out:
        out["error"] = "give a pattern (for example 'N05 REL:.*minyaka') and/or a text to see its tags"
    return out
