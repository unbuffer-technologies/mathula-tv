"""What real isiZulu says about the words of a wording, collected once and given to every stage that writes or judges Zulu.

A reviewer judging from its own knowledge called "womathathu" wrong although news writes it far more often than the form it proposed: the counts were on the machine and no stage was shown them.  Nothing here
calls a model.  A stage that is given ``real_text`` is also given ``NOTE``, so it knows what it has and what it does not show.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any, Iterable, Sequence

COMMON = 1000          # a form news writes this often is not in question: it is left out
EXAMPLE_BELOW = 300          # below this many uses one real sentence is shown with the count
FILE = "zulu_evidence.json"
TOKEN = re.compile(r"[A-Za-z][A-Za-z'’\-]*")

KEY = "zulu_in_real_text"          # not "real_text": the agent already cites words_in_real_text by that name
NOTE = ("zulu_in_real_text lists, for words in the isiZulu you are given, how often real isiZulu writes and says that exact form (news: web news; other: government and other text; spoken: transcribed speech), one real sentence "
        "where the form is uncommon, and whether the morphological analyser reads it; a word not listed is very common or a name. Read it before you call a word wrong or choose one: a form real news writes often is a real "
        "form, whatever you expected. A count says only that the form exists, never that it agrees with THIS sentence: a common word can still carry the wrong concord, and a rare or unseen word is not wrong by that alone "
        "(isiZulu builds words freely).")


def enabled() -> bool:
    return (os.environ.get("MATHULA_ZULU_EVIDENCE") or "1").strip().lower() not in {"0", "off", "false", "no"}


def words_of(text: str) -> list[str]:
    """The lower-case isiZulu words of a wording; names, acronyms and hyphenated English are left out."""
    out: list[str] = []
    text = str(text or "")
    for match in TOKEN.finditer(text):
        word = match.group(0)
        before = text[:match.start()].rstrip()
        if not before or before[-1] in ".?!:\"“":
            word = word[:1].lower() + word[1:]
        if len(word) >= 3 and word.islower() and "-" not in word and word not in out:
            out.append(word)
    return out


class Evidence:
    """One work directory's real-text lookups.  Every word is looked up once and kept (``path``: the job's own copy, read again by the next stage)."""

    def __init__(self, work_dir: Path | str, path: Path | str | None = None) -> None:
        self.work_dir = Path(work_dir)
        self.path = Path(path) if path else None
        self.words: dict[str, dict[str, Any]] = {}
        if self.path and self.path.is_file():
            try:
                self.words = json.loads(self.path.read_text(encoding="utf-8")).get("words") or {}
            except (OSError, ValueError):
                self.words = {}
        self._sources: tuple[Any, Any, Any] | None = None
        self._lock = threading.Lock()

    def _open(self) -> tuple[Any, Any, Any]:
        if self._sources is None:
            attested = spoken = pairs = None
            try:
                from . import attestation

                attested = attestation.load(self.work_dir)
            except Exception:          # noqa: BLE001 - an optional resource
                pass
            try:
                from . import spoken_zulu

                spoken = spoken_zulu.SpokenZulu.from_directory(self.work_dir / "resources" / "spoken")
            except Exception:          # noqa: BLE001
                pass
            database = self.work_dir / "resources" / "grammar" / "human_pairs.sqlite"
            if database.is_file():
                pairs = sqlite3.connect(f"file:{database}?mode=ro", uri=True, check_same_thread=False)
            self._sources = attested, spoken, pairs
        return self._sources

    def _example(self, pairs: Any, word: str) -> str | None:
        try:
            row = pairs.execute("SELECT p.zu FROM fts_zu JOIN pairs p ON p.id = fts_zu.rowid WHERE fts_zu MATCH ? AND p.zu_words BETWEEN 4 AND 16 ORDER BY p.zu_words LIMIT 1",
                                ('"' + word.replace('"', "").replace("’", "'") + '"',)).fetchone()
        except sqlite3.Error:
            return None
        return str(row[0])[:160] if row else None

    def _look_up(self, wanted: Sequence[str]) -> None:
        attested, spoken, pairs = self._open()
        if attested is None:
            return          # no counts on this machine: say nothing rather than "nobody writes it"
        read: dict[str, list[str]] = {}
        try:
            from . import zulu_stems

            read = zulu_stems.analyse(list(wanted))
        except Exception:          # noqa: BLE001 - an optional analyser
            pass
        analyser = any(read.values())
        for word in wanted:
            found = attested.status(word)
            news, other = int(found.get("web_news") or 0), int(found.get("corpus_count") or 0) + int(found.get("web_other") or 0)
            entry: dict[str, Any] = {"news": news, "other": other, "spoken": int(spoken.counts.get(word, 0)) if spoken is not None else 0}
            # "the analyser cannot read it" is said only of a word real text hardly has: it lacks whole constructions (womabili), and a reader shown that beside 75 uses in the news discounted the uses
            if analyser and word in read and (read[word] or news + other + entry["spoken"] < 2):
                entry["analyser_reads_it"] = bool(read[word])
            if pairs is not None and 0 < news + other < EXAMPLE_BELOW:
                example = self._example(pairs, word)
                if example:
                    entry["example"] = example
            self.words[word] = entry

    def of(self, texts: Iterable[str]) -> dict[str, dict[str, Any]]:
        """{word: what real isiZulu says of it} for the words of these wordings that are not simply common."""
        wanted: list[str] = []
        for text in texts:
            wanted += [w for w in words_of(text) if w not in wanted]
        with self._lock:          # reviewers ask side by side
            fresh = [w for w in wanted if w not in self.words]
            if fresh:
                self._look_up(fresh)
                self._keep()
        return {w: self.words[w] for w in wanted if w in self.words and self.words[w]["news"] < COMMON}

    def _keep(self) -> None:
        if not self.path:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({"about": NOTE, "words": self.words}, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass


_shared: dict[str, Evidence] = {}


def shared() -> Evidence | None:
    """The lookups for this machine's work directory, for a stage that is not handed one."""
    if not enabled():
        return None
    try:
        from .config import load_settings

        work = str(load_settings().work_dir)
    except Exception:          # noqa: BLE001 - no settings, no evidence
        return None
    return _shared.setdefault(work, Evidence(work))
