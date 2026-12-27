"""Fitting sentence by sentence with reasons (user design, 2026-12-22).  Off unless ``MATHULA_FIT_LOOP=1``.

The agent gets, up front, every sentence of the clip with the OmniVoice weight its Zulu should have (from the time the speaker took over it and the voice's own length formula) and what real text does
with the English words.  It then writes all the sentences with ``fit_sentences``.  Code weighs each exactly, keeps every try with the reason the agent gave for it (the same wording is never checked
twice), reads a fitting wording for meaning, gives the forms real Zulu writes for the words used (ZulMorph tag edits, kept only when the corpus or the transcribed speech has them), and keeps the
agent's notes so one sentence teaches the next.  The trails are saved: later runs read the lessons, and they are the same English at several lengths (training data for a small model).

Weight and time are predictions: the voice still speaks the finished units.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import zulu_evidence
from . import omnivoice_duration as od

TOLERANCE = 0.10            # a sentence fits within this share of its target weight ...
MIN_TOLERANCE = 4.0         # ... and a very short one within this many weight
MAX_TRIES = 10
MIN_SPOKEN_S = 0.9          # the voice says nothing shorter (measured 0.63-0.96 s): a 0.2 s interjection asked for a 3-weight wording and got "Yi-"
JOIN_GAP_MS = 2500          # a sentence a segment boundary cut in two is one sentence again when the speaker goes on within this
NOTES_SHOWN = 12
LESSONS_SHOWN = 12
HELPER_BATCH = 120
WORD = re.compile(r"(?<![A-Za-z'\-])[A-Za-z]{4,}(?![A-Za-z'\-])")          # whole words only: a hyphenated form carries an English or a name, which is left alone
SENTENCE_END = re.compile(r"[.?!][\"'\)]?$")
STOPWORDS = frozenset("about after again against because before being between could every from going have having here into just like more most much only other over really said same should some such than that their them then there "
                      "these they this those through under very want were what when where which while with would your yours".split())

# (name, pattern over a ZulMorph analysis, replacement, what the change does and when it is allowed).  Only changes of form that keep the meaning; a change of meaning (a causative, a tense) is never offered.
EDITS = (
    ("drop_long_present", r"ya\[LongPres\]", "", "drops the long present -ya-: only when something follows the verb in its clause (an object or an adverb)"),
    ("add_long_present", r"(\[SC\]\[\w+\])(?=[a-z]+\[VRoot\])", r"\1ya[LongPres]", "adds the long present -ya-: only when nothing follows the verb in its clause"),
    ("drop_first_vowel", r"^[aeiou]\[NPrePre\]\[\w+\]", "", "drops the noun's first vowel: only after a negative or a demonstrative, or when addressing someone"),
    ("short_future", r"(zo|yo)ku\[Fut\]", r"\1[Fut]", "the short future: same meaning"),
    ("long_future", r"(zo|yo)\[Fut\]", r"\1ku[Fut]", "the long future: same meaning, a little more formal"),
)

DRAFT_SYSTEM = ("You tell a news clip in isiZulu as a fluent Zulu news voice would. Politicians and reporters speak in talking points: a few things they came to get across, said more than once. Read the whole clip and settle those first. Spend your thought there, not on "
                "matching words: a listener takes the talking points, never the words. Then for EVERY sentence listed, one to one, say which point it serves and what it adds, and write that in natural isiZulu. Add no new fact, keep the names and figures you say as given, "
                "say money in English (write an amount as digits with R, and English million or billion, after the Zulu prefix: u-R8 million, never in isiZulu number words), leave out a name the speaker only calls out to hand the turn to someone (\"... Alex?\"), which a listener hears as a stray word, keep an English word where Zulu speakers would say it in English, and drop false starts and repeated words. Check in every sentence who does what to whom and for whose benefit: where a Zulu prefix or -zi- could be heard as 'itself' where 'them' is meant, name the people. Return JSON only: {\"talking_points\": [\"each in plain English\"], \"items\": [{\"id\": \"s01\", \"talking_point\": \"the point this sentence "
                "serves and what it adds, in plain English\", \"zulu\": \"...\", \"short\": \"...\"}]}. "
                "TIME: each sentence comes with window_weight, the most its time holds, weighed as the voice reads it (a letter 1, a space 0.2, a punctuation mark 0.5, a digit 3.5). `zulu` makes the point fully inside that window; `short` makes the same point in less, "
                "for when the voice runs slow. The window is a limit, not a goal, but the speaker talks for all of it and a wording far under it leaves silence: make the point as fully as the time holds. All the sentences are written together in this one reply.")
FILL_SYSTEM = ("You tell a news clip in isiZulu as a fluent Zulu news voice would. The sentences listed were written well under the time the speaker takes, which leaves silence while their mouth still moves. Write each one again so that it takes about its "
               "whole time: make its talking point more fully (what was left out, the person or thing named again, a connective, a courtesy or discourse word), never a new fact, never a bigger or smaller claim, and never a change of who does what to whom. Money stays in English digits (u-R8 million). "
               "Each comes with window_weight, the most its time holds (a letter 1, a space 0.2, a punctuation mark 0.5, a digit 3.5), weight, what the wording takes now. "
               "Return JSON only: {\"items\": [{\"id\": \"s01\", \"zulu\": \"...\"}]}.")
UNREAD_WORD = re.compile(r"(?<![A-Za-z'\-])[a-z]{3,}(?![A-Za-z'\-])")          # lower-case whole words: names and hyphenated English are not the analyser's to judge

PROMPT = """

FITTING SENTENCE BY SENTENCE (this run). Where anything else speaks of weight budgets, target weights or counting weight yourself, this replaces it.
YOUR OBJECTIVE: a listener comes away with the speaker's talking points (`talking_points` for the clip, `talking_point` for each sentence), inside the time the speaker takes. Spend your thought on that, not on exact words.
The time is a LIMIT, not a goal: window_weight is the most the window holds, weighed exactly as the voice reads. NEVER add a fact they did not give. Courtesy closers, connectives, discourse words and paraphrase are welcome.
THE TALKING POINT FIRST, THEN THE TIME: the speaker talks for the whole window, so a wording well under it leaves silence while their mouth moves. Use that room to make the point more fully, then a courtesy or connective;
never a new fact. Aim to end about where the speaker does.
NAMES AND SIZE: where he plainly says a wrong name, use the person meant (the glossary and the clip show who); that is not a new fact. Never make a claim bigger or smaller: 'some' is not 'all', 'linked to'
is not 'belonging to', a possibility is not a fact ('may have' is not 'did'; 'we could link', meaning were able to, may be 'we linked'), and who believes or alleges a thing is never cut.
WHO DOES WHAT: check in every sentence who acts and on whom. Where a Zulu prefix could be heard as "itself" for "them", or point at the wrong noun, name the people.
open_clip gives you `sentences`: each sentence the speaker says, with `draft` (a first translation, already weighed, grammar-checked and read for meaning), window_weight, and words_in_real_text (how often real
translated text writes a Zulu word for an English one). Do not count: fit_sentences returns every exact weight.
1. Start from the drafts. Change one only for something you can point to: a listener would not get its `talking_point` (put that right first), a finding against it, or it is over the window. Send the changed ones together.
2. Every change carries `reason` (what you changed and why the meaning is kept) and `evidence`, the data you used: grammar (name the finding), meaning (the reading's issue), word_forms (the form), real_text
   (the form from words_in_real_text), glossary, source_audio, corpus_lookup (what you looked up and found), lessons, or own_knowledge. own_knowledge means the data did not give you what you needed: say what that
   was. It is how the data gets better, so say it plainly rather than naming a source you did not use.
3. Over the window: first take out what carries no meaning (his repeats and restarts, a word the Zulu prefix already says), then use a shorter construction or form; a lesser detail goes last, and then name it in
   approach_notes; the core never. Never cut further than the window asks.
4. Room left (`have_room`): put back anything left out, then say it more fully, then close with a courtesy or connective; never a new fact. A small remainder is fine.
5. In `note`, write what you learned that helps the other sentences. Your notes come back to you.
6. `word_forms` lists other forms real Zulu writes of words you used, with what each change does and when it is allowed. Evidence, not rules: any wording of your own is welcome if it keeps the meaning.
   `zulu_in_real_text` (with open_clip and each fit_sentences answer, and on a grammar_review issue) says how often real isiZulu writes and says each exact word, with a real sentence for uncommon ones; a word not
   listed is very common or a name. Check it before you change a word or accept a reviewer's fix: do not trade a form real news writes often for one it hardly writes. A count says a form exists, not that it agrees here.
A wording passes when it keeps the meaning, has no gate and is within the window. When the open sentences are settled (or out of tries: the answer names the wording to `keep`), join each unit's sentences into its
zulu_text and submit_dub. The voice then speaks them and what it measures is what counts; after that too, to_fit says how the time stands, not what to add.
"""

EVIDENCE_SOURCES = ("grammar", "meaning", "word_forms", "real_text", "glossary", "source_audio", "corpus_lookup", "lessons", "own_knowledge")


def allowance(window: float) -> float:
    """How far over the window a wording may be: the voice takes that in."""
    return max(MIN_TOLERANCE, TOLERANCE * window)


DRAFT_ONLY_PROMPT = """

FROM A CHECKED DRAFT (this run). Where anything else speaks of weight budgets, target weights or counting weight yourself, this replaces it.
YOUR OBJECTIVE: a listener comes away with the speaker's talking points (`talking_points` for the clip, `talking_point` for each sentence), inside the time the speaker takes. Spend your thought on that, not on exact words.
The time is a LIMIT, not a goal: window_weight is the most the window holds,
weighed exactly as the voice reads. The speaker talks for all of it, so a wording far under leaves silence while the mouth moves: end about where the speaker does, never by adding a fact.
open_clip gives you `sentences`: each sentence the speaker says, with `draft` (a first translation, already weighed, grammar-checked and read for meaning), window_weight and words_in_real_text, and `word_forms`
(other forms real Zulu writes of words in the drafts: evidence, not rules). There is no fit_sentences tool in this run, even where another note names it.
A draft with `room_left` is still well under its time and would leave silence while the speaker talks: lengthen each of those before you submit, by saying its talking point more fully, never with a new fact.
`zulu_in_real_text` says, for words of the drafts, how often real isiZulu writes and says each exact form, with a real sentence for uncommon ones; a word not listed is very common or a name. Before you change a word, or
accept a reviewer's fix, check it there: do not trade a form real news writes often for one it hardly writes. A count says a form exists, not that it agrees with your sentence.
Join each unit's sentence drafts into its zulu_text and submit_dub. A draft's `other_wording` makes the same point longer or shorter: when a unit is over or short of its time, swap to it before writing anything new.
Change a draft only for something you can point to: meaning it lost or left out (put that right first), a finding against it, or it is over the
window (over_by: first take out what carries no meaning, then use a shorter construction or form; a lesser detail goes last, the core never). Where a draft leaves room, fill it: put back what was left out, say
it more fully, then a courtesy or connective; never a new fact. Check who does what to whom; name the people where a prefix could be heard as "itself" for "them". Use the person meant where
he says a wrong name, and keep every claim as big as he made it ('some' is not 'all'). In approach_notes say, for each sentence you changed, which data you used (grammar, meaning, word_forms, real_text, glossary, source_audio, corpus_lookup, lessons or own_knowledge, and for
own_knowledge what the data did not give you). The voice then speaks the units and what it measures is what counts; after that too, to_fit says how the time stands, not what to add.
"""


def enabled() -> bool:
    return os.environ.get("MATHULA_FIT_LOOP") == "1"


def step_enabled() -> bool:
    """The fit_sentences tool itself; MATHULA_FIT_STEP=0 keeps the checked draft and leaves the tool out (to compare the two)."""
    return enabled() and os.environ.get("MATHULA_FIT_STEP", "1") != "0"


def prompt() -> str:
    return PROMPT if step_enabled() else DRAFT_ONLY_PROMPT if enabled() else ""


def split_sentences(words: Sequence[Mapping[str, Any]]) -> list[list[Mapping[str, Any]]]:
    """Timed words cut after a word that ends a sentence."""
    sentences: list[list[Mapping[str, Any]]] = [[]]
    for word in words:
        if not str(word.get("text") or "").strip():
            continue
        sentences[-1].append(word)
        if SENTENCE_END.search(str(word["text"]).strip()):
            sentences.append([])
    return [s for s in sentences if s]


def weight_for_seconds(seconds: float, speech_seconds) -> float | None:
    """The weight that takes ``seconds`` to say as part of a longer run of speech: the voice's steady rate for this speaker (``speech_seconds(weight)`` read far above its short-output lift,
    which is for a generation of under two seconds, not for a short sentence spoken with its neighbours)."""
    long = speech_seconds(1000.0)
    if not long:
        return None
    return round(seconds * 1000.0 / long, 1)


# ---------------------------------------------------------------- word forms (ZulMorph in reverse)
_HELPER = r"""
import json, re, sys, resource, itertools
try:
    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024 ** 3, 2 * 1024 ** 3))
except Exception:
    pass
import importlib.resources as resources
path = str(resources.files("zulmorph.res").joinpath("zul.fom"))
try:
    import zulmorph.zulmorph as zm
    fst = zm.load_fst(path)
except Exception:
    from foma_with_lib.foma import FST
    fst = FST.load(path)
job = json.load(sys.stdin)
out = {}
for w in job["words"]:
    found = {}
    try:
        for analysis in list(itertools.islice(fst.apply_up(w), 6)):
            for name, pattern, replacement in job["edits"]:
                changed = re.sub(pattern, replacement, analysis, count=1)
                if changed == analysis:
                    continue
                for form in itertools.islice(fst.apply_down(changed), 3):
                    if form != w:
                        found.setdefault(form, name)
    except Exception:
        pass
    out[w] = found
json.dump(out, sys.stdout)
"""


def generate_forms(words: Sequence[str]) -> dict[str, dict[str, str]]:
    """{word: {other form: the edit that made it}} from ZulMorph in its own environment (see zulu_stems); empty when it is not installed."""
    python = os.environ.get("MATHULA_ZULMORPH_PYTHON") or str(Path.home() / "sadilar" / "venv_zulmorph" / "bin" / "python")
    if not words or not Path(python).is_file():
        return {}
    library = Path.home() / "sadilar" / "libfoma" / "usr" / "lib" / "x86_64-linux-gnu"
    env = dict(os.environ)
    if (library / "libfoma.so.0").is_file():
        env["LD_LIBRARY_PATH"] = f"{library}:{env.get('LD_LIBRARY_PATH', '')}"
        env["LD_PRELOAD"] = str(library / "libfoma.so.0")
    edits = [[name, pattern, replacement] for name, pattern, replacement, _ in EDITS]
    out: dict[str, dict[str, str]] = {}
    for start in range(0, len(words), HELPER_BATCH):          # the analyser's memory grows word by word: a fresh process per batch
        job = {"words": list(words)[start:start + HELPER_BATCH], "edits": edits}
        try:
            done = subprocess.run([python, "-c", _HELPER], input=json.dumps(job), capture_output=True, text=True, timeout=90, env=env)
            if done.returncode == 0 and done.stdout:
                out.update(json.loads(done.stdout))
        except (OSError, ValueError, subprocess.SubprocessError):
            break
    return out


def lessons(work_dir: Path, *, exclude: str = "") -> dict[str, Any]:
    """What earlier runs learned: their notes, and the reasons that turned a miss into a fit."""
    notes: list[str] = []
    moves: list[dict[str, Any]] = []
    folder = Path(work_dir) / "experience" / "fit_trails"
    for path in sorted(folder.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:8] if folder.is_dir() else []:
        if exclude and path.stem == exclude:
            continue
        try:
            trail = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if "data_use" not in trail:
            continue                                                  # a run that fitted to a target: its reasons would teach that again
        notes += [n for n in trail.get("notes") or [] if n not in notes]
        for sentence in trail.get("sentences") or []:
            tries = sentence.get("tries") or []
            for before, after in zip(tries, tries[1:]):
                if after.get("fits") and not before.get("fits") and after.get("reason"):
                    moves.append({"reason": after["reason"], "used": [e["source"] for e in after.get("evidence") or []], "from_over_by": before.get("over_by"), "english": sentence.get("english")})
    return {"notes": notes[:LESSONS_SHOWN], "changes_that_worked": moves[:LESSONS_SHOWN]} if notes or moves else {}


def _model_client():
    from .dub_agent import native_client_config, new_chat_client

    return new_chat_client(native_client_config())


class FitLoop:
    """One run's sentences, tries, reasons and notes.  ``workbench`` supplies the clip, the voice's formula, the corpus and the meaning judge."""

    def __init__(self, workbench: Any, *, generate=generate_forms, client_factory=None) -> None:
        self.wb = workbench
        self.generate = generate
        self.client_factory = client_factory or _model_client
        self.sentences: dict[str, dict[str, Any]] = {}
        self.tries: dict[str, list[dict[str, Any]]] = {}
        self.notes: list[str] = []
        self._forms_sent: set[str] = set()
        self._forms_given: set[str] = set()          # the other forms shown to the agent: what it may cite
        self._real_sent: set[str] = set()          # the words whose real-text counts the agent has been given
        self._lessons_given = False
        self._glossary = ""
        self.seconds: dict[str, float] = {}          # where the loop's time goes
        self._discovered = False          # the first draft gets the forms of all its words; later tries only those of the misses

    # -------------------------------------------------------------- the discovery: what each sentence has to be
    def _words(self) -> list[dict[str, Any]]:
        try:
            return list(self.wb.tts.bank_for(self.wb.pronunciation_root).refined_words())
        except Exception:                                             # noqa: BLE001 - without word times each segment is one sentence
            return []

    def weigh(self, text: str, key: str | None = None) -> float:
        """The weight the voice reads a text as: its letters."""
        return od.weight(text)

    def _english_facts(self, english: str, key: str | None = None) -> list[dict[str, Any]]:
        """How real translated text writes the content words of a sentence: counts, not text."""
        resources = self._attestation()
        if resources is None:
            return []
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for word in re.findall(r"[A-Za-z]{5,}", english.lower()):
            if word in STOPWORDS or word in seen:
                continue
            seen.add(word)
            try:
                found = resources.equivalents(word)
            except Exception:                                         # noqa: BLE001
                continue
            forms = [{"zulu": f["form"], "weight": self.weigh(f["form"], key), "in": f"{f['shared_sentences']} of {found['sentences']}"} for f in found.get("forms") or [] if f.get("score", 0) >= 0.1][:3]
            kept = found.get("kept_in_english") or 0
            if forms or kept:
                out.append({"english": word, **({"zulu": forms} if forms else {}), **({"stays_english_in": f"{kept} of {found.get('sentences')}"} if kept else {})})
            if len(out) >= 4:
                break
        return out

    def _attestation(self):
        if not hasattr(self, "_resources"):
            from . import attestation

            try:
                self._resources = attestation.load(Path(self.wb.store.root).parent)
            except Exception:                                         # noqa: BLE001 - an optional resource
                self._resources = None
        return self._resources

    def targets(self, facts: bool = True) -> list[dict[str, Any]]:
        """Every sentence the speaker says with when they say it and the weight that takes that long; ``facts`` adds how real text writes its words (the fitting loop's)."""
        if self.sentences:
            return list(self.sentences.values())
        words = self._words()
        spoken: list[dict[str, Any]] = []          # the sentences as spoken, one cut by a segment boundary put back together
        for segment in sorted(self.wb.segments, key=lambda s: int(s["start_ms"])):
            start, end = int(segment["start_ms"]), int(segment["end_ms"])
            speaker = str(segment.get("speaker_id") or "SPEAKER_00")
            inside = [w for w in words if float(w["start"]) >= start / 1000 - 0.05 and float(w["end"]) <= end / 1000 + 0.05]
            parts = [(int(float(p[0]["start"]) * 1000), int(float(p[-1]["end"]) * 1000), " ".join(str(w["text"]).strip() for w in p)) for p in split_sentences(inside)]
            if not parts:
                parts = [(start, end, str(segment.get("restored_text") or segment.get("source_text") or ""))]
            for begin, stop, english in parts:
                last = spoken[-1] if spoken else None
                if last and not SENTENCE_END.search(last["english"]) and last["speaker_id"] == speaker and begin - last["end_ms"] < JOIN_GAP_MS:
                    last.update(english=f"{last['english']} {english}", end_ms=stop, speech_ms=last["speech_ms"] + stop - begin, segment_ids=last["segment_ids"] + [str(segment["segment_id"])])
                else:
                    spoken.append({"segment_ids": [str(segment["segment_id"])], "speaker_id": speaker, "start_ms": begin, "end_ms": stop, "speech_ms": stop - begin, "english": english,
                                   "window": (start, end)})
        for number, found in enumerate(spoken, 1):
            start, end = found.pop("window")
            seconds = max(MIN_SPOKEN_S, found.pop("speech_ms") / 1000.0)
            speech = lambda w, s=found["speaker_id"], a=start, b=end: self.wb._speech_seconds_from_weight(w, s, a, b)          # noqa: E731
            target = weight_for_seconds(seconds, speech)
            if target is None:
                continue
            key = f"s{number:02d}"
            seen = self._english_facts(found["english"], key) if facts else []
            self.sentences[key] = {"id": key, **found, "window_weight": target, **({"words_in_real_text": seen} if seen else {})}
        return list(self.sentences.values())

    # -------------------------------------------------------------- the grammar tools, on any wording
    def grammar_findings(self, zulu: str, english: str) -> list[dict[str, Any]]:
        """What the grammar toolset says of one sentence: the text gates and flags (check_text), the structure alerts of its ZulMorph tags, and the words the analyser cannot read."""
        found: list[dict[str, Any]] = []
        check = getattr(self.wb, "check_text", None)
        if check is not None:
            try:
                for problem in check(zulu, english).get("problems") or []:
                    name = problem.get("gate") or problem.get("flag")
                    if name:
                        found.append({**({"gate": name} if problem.get("gate") else {"flag": name}), "evidence": json.dumps(problem.get("evidence"), ensure_ascii=False)[:200]})
            except Exception as exc:                                  # noqa: BLE001 - said, not swallowed: the agent must know a tool did not run
                found.append({"flag": "text_check_failed", "evidence": f"{type(exc).__name__}: {str(exc)[:120]}"})
        tags = getattr(self.wb, "tag_text", None)
        if tags is not None:
            try:
                for sentence in tags(sentences=[zulu]).get("sentences") or []:
                    for alert in sentence.get("alerts") or []:
                        if alert.get("flag") == "no_parse":
                            continue                                  # the analyser lacks everyday nouns (imali, indlela, imoto): unread words are checked against real text below
                        found.append({"flag": str(alert.get("flag")), "evidence": " ".join(alert.get("words") or [])[:160], **({"note": str(alert["note"])[:200]} if alert.get("note") else {})})
            except Exception as exc:                                  # noqa: BLE001
                found.append({"flag": "tagging_failed", "evidence": f"{type(exc).__name__}: {str(exc)[:120]}"})
        unread = self._unread_words(zulu)
        if unread:
            found.append({"flag": "words_the_analyser_cannot_read", "evidence": ", ".join(unread[:8])})
        seen: set[str] = set()
        return [f for f in found if not (json.dumps(f, sort_keys=True) in seen or seen.add(json.dumps(f, sort_keys=True)))]

    def _unread_words(self, zulu: str) -> list[str]:
        from . import zulu_stems

        words = UNREAD_WORD.findall(zulu)
        try:
            read = zulu_stems.analyse(words)
        except Exception:                                             # noqa: BLE001 - an optional analyser
            return []
        if not any(read.values()):
            return []                                                 # the analyser is not there: silence, not "every word is wrong"
        return [w for w in dict.fromkeys(words) if w in read and not read[w] and not self._written_or_said(w)]

    def _written_or_said(self, word: str) -> bool:
        """Real text writes the word (twice or more) or real speech says it: the analyser not knowing it then means nothing."""
        resources = self._attestation()
        status = resources.status(word) if resources is not None else {}
        if int(status.get("corpus_count") or 0) + int(status.get("web_news") or 0) >= 2:
            return True
        try:
            spoken = self.wb._spoken_zulu()
        except Exception:                                             # noqa: BLE001
            spoken = None
        return bool(spoken is not None and spoken.counts.get(word, 0))

    # -------------------------------------------------------------- the discovery draft
    def discover(self, segments: list[Mapping[str, Any]], glossary: Any = None) -> dict[str, Any]:
        """A first translation of every sentence, run through the same weighing, grammar tools and meaning reading as any later try, BEFORE the agent sees the clip."""
        if getattr(self, "_found", None) is not None:          # the clip opened again (a resume): the same draft, not a second translation
            return self._found
        sentences = self.targets()
        self._glossary = json.dumps(glossary, ensure_ascii=False).lower()
        payload = {"clip": " ".join(str(s.get("english") or "") for s in segments), "glossary": glossary,
                   "sentences": [{k: s[k] for k in ("id", "english", "window_weight", "words_in_real_text") if k in s} for s in sentences]}
        client = self.client_factory()
        reply = client.complete([{"role": "system", "content": DRAFT_SYSTEM}, {"role": "user", "content": json.dumps(payload, ensure_ascii=False)[:120000]}], json_mode=True, max_output_tokens=32000)
        text = str(((reply.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
        from .dub_judge import _parse_items

        drafts = _parse_items(text)
        try:
            points = [str(p).strip() for p in json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())).get("talking_points") or [] if str(p).strip()]
        except (ValueError, AttributeError, TypeError):
            points = []
        for s in sentences:
            point = str((drafts.get(s["id"]) or {}).get("talking_point") or "").strip()
            if point:
                s["talking_point"] = point          # what the check on every later wording compares with
        items, others = [], {}
        for s in sentences:          # the fuller wording where it fits its time, else the shorter one; the other is kept for the agent, to use when the voice measures differently
            given = drafts.get(s["id"]) or {}
            full, short = " ".join(str(given.get("zulu") or "").split()), " ".join(str(given.get("short") or "").split())
            if not (full or short):
                continue
            window = s["window_weight"]
            take_short = bool(short) and (not full or (self.weigh(full, s["id"]) - window > allowance(window) and self.weigh(short, s["id"]) < self.weigh(full, s["id"])))
            chosen, other = (short, full) if take_short else (full, short)
            items.append({"id": s["id"], "zulu": chosen})
            if other and other != chosen:
                others[s["id"]] = {"zulu": other, "weight": self.weigh(other, s["id"])}
        if not items:
            raise RuntimeError(f"the draft translation came back empty ({text[:120]!r})")
        before = self._fill(client, {"clip": payload["clip"], "talking_points": points, "glossary": glossary}, items)
        for key, old in before.items():
            others[key] = {"zulu": old, "weight": self.weigh(old, key)}
        result = self.fit(items)
        lost = [key for key in before if self.tries.get(key) and (self.tries[key][-1].get("meaning_lost") or any("gate" in f for f in self.tries[key][-1].get("grammar") or []))]
        if lost:          # a fuller wording that broke something gives way to the draft it replaced
            result = self.fit([{"id": key, "zulu": before[key], "reason": "the fuller wording did not keep the meaning", "evidence": [{"source": "meaning", "detail": "the check on the fuller wording"}]} for key in lost])
            for key in lost:
                others.pop(key, None)
        last = {item["id"]: self.tries[item["id"]][-1] for item in items if self.tries.get(item["id"])}
        out: dict[str, Any] = {key: {k: entry[k] for k in ("zulu", "weight", "over_by", "fits", "meaning", "grammar", "meaning_lost", "check_these", "left_out", "meaning_unread") if k in entry} for key, entry in last.items()}
        for key, other in others.items():
            if key in out:
                out[key]["other_wording"] = other
        for key, entry in last.items():          # still short: said on the draft, so that the agent lengthens it before anything is voiced
            if self._short(key, entry["weight"]):
                out[key]["room_left"] = round(-entry["over_by"], 1)
        self._found = {"talking_points": points, "talking_point": {s["id"]: s["talking_point"] for s in sentences if s.get("talking_point")}, "drafts": out, "word_forms": result.get("word_forms") or {}, zulu_evidence.KEY: result.get(zulu_evidence.KEY) or {}, "open": result["progress"]["open"], "missing": [s["id"] for s in sentences if s["id"] not in out]}
        return self._found

    def _short(self, key: str, weight: float) -> bool:
        """Well under its time: more than the slack a wording is allowed over it, so the speaker's mouth moves in silence."""
        window = self.sentences[key]["window_weight"]
        return window - weight > allowance(window)

    def _fill(self, client: Any, about: Mapping[str, Any], items: list[dict[str, Any]]) -> dict[str, str]:
        """The draft sentences well under their time, written again in one call; each longer wording that still fits replaces its draft.  Returns the wording each replaced one had."""
        short = {i["id"]: i for i in items if self._short(i["id"], self.weigh(i["zulu"], i["id"]))}
        if not short:
            return {}
        rows = [{**{k: self.sentences[key][k] for k in ("id", "english", "talking_point", "window_weight") if k in self.sentences[key]}, "zulu": item["zulu"], "weight": self.weigh(item["zulu"], key)}
                for key, item in short.items()]
        from .dub_judge import _parse_items

        started = time.time()
        try:
            reply = client.complete([{"role": "system", "content": FILL_SYSTEM}, {"role": "user", "content": json.dumps({**about, "sentences": rows}, ensure_ascii=False)[:120000]}], json_mode=True, max_output_tokens=32000)
            longer = _parse_items(str(((reply.get("choices") or [{}])[0].get("message") or {}).get("content") or ""))
        except Exception as exc:                                      # noqa: BLE001 - the short draft stands, flagged for the agent
            print("[fit] the short sentences were not written again:", type(exc).__name__, str(exc)[:160], flush=True)
            return {}
        finally:
            self._spent("fill", started)
        before: dict[str, str] = {}
        for key, item in short.items():
            new = " ".join(str((longer.get(key) or {}).get("zulu") or "").split())
            window = self.sentences[key]["window_weight"]
            if new and self.weigh(item["zulu"], key) < self.weigh(new, key) <= window + allowance(window):
                before[key], item["zulu"] = item["zulu"], new
        print(f"[fit] {len(short)} sentences were well under their time | {len(before)} written fuller", flush=True)
        return before

    # -------------------------------------------------------------- the loop
    def _forms(self, texts: Sequence[str]) -> dict[str, list[dict[str, Any]]]:
        """Other forms real Zulu writes of the words in these texts, once each a run."""
        wanted: list[str] = []
        for text in texts:
            for match in WORD.finditer(text):
                word = match.group(0)
                if word[0].isupper() and match.start() > 0 and text[:match.start()].rstrip()[-1:] not in ".?!":
                    continue                                          # a name inside a sentence
                low = word.lower()
                if low not in self._forms_sent and low not in wanted:
                    wanted.append(low)
        self._forms_sent.update(wanted)
        found = self.generate(wanted)
        if not found:
            return {}
        resources = self._attestation()
        spoken = None
        try:
            spoken = self.wb._spoken_zulu()
        except Exception:                                             # noqa: BLE001
            spoken = None
        what = {name: text for name, _, _, text in EDITS}
        out: dict[str, list[dict[str, Any]]] = {}
        for word, forms in found.items():
            rows = []
            for form, edit in forms.items():
                status = resources.status(form) if resources is not None else {}
                said = int(spoken.counts.get(form.lower(), 0)) if spoken is not None else 0
                written = int(status.get("corpus_count") or 0) + int(status.get("web_news") or 0)
                if said == 0 and written < 2:
                    continue                                          # ZulMorph accepts forms nobody writes
                self._forms_given.add(form.lower())
                rows.append({"form": form, "weight_change": round(self.weigh(form) - self.weigh(word), 1), "change": what[edit], "spoken": said, "written": written})
            if rows:
                out[word] = rows[:4]
        return out

    def _read_meaning(self, fresh: list[tuple[str, dict[str, Any]]]) -> None:
        """One independent reading of every new wording: meaning is what is being kept, so it is read whether or not the wording is within the window."""
        judge = self._judge() if fresh else None          # the pipeline runs the agent without its submit-time judge, so the loop keeps its own
        if judge is None or not fresh:
            return
        try:          # does a listener get the message: not a list of every word left out (that sent the writer after words)
            read = getattr(judge, "message", None) or judge.judge
            verdicts = read([{"id": key, "source": self.sentences[key]["english"], "dub": entry["zulu"], **({"talking_point": self.sentences[key]["talking_point"]} if self.sentences[key].get("talking_point") else {})} for key, entry in fresh])
        except Exception:                                             # noqa: BLE001 - a judge outage must not lose the agent's work
            return
        by_id = {v["id"]: v for v in verdicts}
        for key, entry in fresh:
            verdict = by_id.get(key) or {}
            score = verdict.get("meaning_preserved")
            if score is None:
                entry["meaning_unread"] = True          # said, so that nobody takes silence for "nothing wrong"
                continue
            found = verdict.get("issues") or []
            issues = [f"{i.get('kind')}: {i.get('detail')}" if i.get("kind") else str(i.get("detail") or "") for i in found][:4]
            entry["meaning"] = score
            left = [str(i.get("detail") or "") for i in found if i.get("kind") == "omission"][:4]
            if left:
                entry["left_out"] = left
            if score <= 1:
                entry["fits"] = False
                entry["meaning_lost"] = issues or ["the meaning is not kept"]
            elif issues:
                entry["check_these"] = issues

    def _judge(self):
        if getattr(self.wb, "judge", None) is not None:
            return self.wb.judge
        if not hasattr(self, "_own_judge"):
            from .dub_judge import UnitJudge

            try:
                self._own_judge = UnitJudge(self.client_factory())
            except Exception:                                         # noqa: BLE001 - no model, no meaning reading (the rows then carry no verdict)
                self._own_judge = None
        return self._own_judge

    def _best(self, key: str) -> dict[str, Any] | None:
        """The wording that keeps most: within the window and kept in meaning first, then the most meaning, the fewest findings, the least room unused."""
        window = self.sentences[key]["window_weight"]

        def rank(t: dict[str, Any]) -> tuple:
            over = t["over_by"] > allowance(window)
            gated = any("gate" in f for f in t.get("grammar") or [])
            return (bool(t.get("meaning_lost")), over, max(0.0, t["over_by"]) if over else 0.0, gated, -int(t.get("meaning") or 0),
                    len(t.get("check_these") or []) + len(t.get("grammar") or []), -t["over_by"])

        return min(self.tries.get(key) or [], key=rank, default=None)

    def _evidence(self, given: Any, sentence: Mapping[str, Any], earlier: Sequence[Mapping[str, Any]], zulu: str) -> list[dict[str, Any]]:
        """What the agent says it used, each marked where it can be checked against what it was actually given (found: true or false; absent: not checkable here)."""
        out: list[dict[str, Any]] = []
        low = zulu.lower()
        for item in given if isinstance(given, list) else []:
            if not isinstance(item, Mapping):
                continue
            source, detail = str(item.get("source") or "").strip(), " ".join(str(item.get("detail") or "").split())
            entry: dict[str, Any] = {"source": source if source in EVIDENCE_SOURCES else "unknown", "detail": detail[:200]}
            said = detail.lower()
            if source == "grammar":
                entry["found"] = any(t.get("grammar") for t in earlier)          # a finding is described in words, rarely by its flag name: only "there was none" can be told
            elif source == "meaning":
                entry["found"] = any(t.get("meaning_lost") or t.get("check_these") for t in earlier)
            elif source == "word_forms":
                entry["found"] = any(form in said and form in low for form in self._forms_given)
            elif source == "real_text":
                forms = [str(f["zulu"]).lower() for fact in sentence.get("words_in_real_text") or [] for f in fact.get("zulu") or []]
                entry["found"] = any(form in said and form in low for form in forms)
            elif source == "glossary" and self._glossary:
                quoted = [q.lower().strip(" .-") for q in re.findall(r"'([^']{4,})'", detail)]
                if quoted:
                    entry["found"] = all(q in self._glossary for q in quoted)
            elif source == "lessons":
                entry["found"] = self._lessons_given
            elif source not in EVIDENCE_SOURCES:
                entry["found"] = False
            out.append(entry)
        return out

    def data_use(self) -> dict[str, Any]:
        """Which of the supplied data the changes came from, and what the agent needed that it was not given: what to improve next."""
        used: dict[str, dict[str, int]] = {}
        gaps: list[str] = []
        for tries in self.tries.values():
            for t in tries:
                for e in t.get("evidence") or []:
                    row = used.setdefault(e["source"], {"cited": 0, "not_found": 0, "in_a_wording_that_passed": 0})
                    row["cited"] += 1
                    row["not_found"] += int(e.get("found") is False)
                    row["in_a_wording_that_passed"] += int(bool(t.get("fits")))
                    if e["source"] == "own_knowledge" and e["detail"] not in gaps:
                        gaps.append(e["detail"])
        return {"sources": used, "needed_and_not_given": gaps}

    def fit(self, items: list[dict[str, Any]], note: str = "") -> dict[str, Any]:
        self.targets()
        rows: list[dict[str, Any]] = []
        taken: list[tuple[str, dict[str, Any]]] = []
        for item in items:
            key, zulu = str(item.get("id") or ""), " ".join(str(item.get("zulu") or "").split())
            reason = " ".join(str(item.get("reason") or "").split())
            sentence = self.sentences.get(key)
            if sentence is None or not zulu:
                rows.append({"id": key, "error": "unknown sentence id (use the ids of `sentences`)" if sentence is None else "no zulu text"})
                continue
            tries = self.tries.setdefault(key, [])
            same = next((t for t in tries if t["zulu"].lower() == zulu.lower()), None)
            if same is not None:
                rows.append({"id": key, "already_tried": True, "weight": same["weight"], "over_by": same["over_by"], "note": "this exact wording was checked before; change something for a reason"})
                continue
            evidence = self._evidence(item.get("evidence"), sentence, tries, zulu)
            if tries and not (reason and evidence):
                rows.append({"id": key, "error": "give `reason` (what you changed and why the meaning is kept) and `evidence` (the data you used; own_knowledge with what was missing when it gave you nothing)"})
                continue
            if len(tries) >= MAX_TRIES:
                best = self._best(key)
                rows.append({"id": key, "out_of_tries": True, "keep": best["zulu"] if best else ""})
                continue
            window = sentence["window_weight"]
            weight = self.weigh(zulu, key)
            entry = {"zulu": zulu, "weight": weight, "over_by": round(weight - window, 1), "fits": weight - window <= allowance(window),
                     **({"reason": reason} if reason else {}), **({"evidence": evidence} if evidence else {})}
            started = time.time()
            findings = self.grammar_findings(zulu, sentence["english"])
            self._spent("grammar", started)
            if findings:
                entry["grammar"] = findings
            if any("gate" in f for f in findings):
                entry["fits"] = False
            tries.append(entry)
            taken.append((key, entry))
        started = time.time()
        self._read_meaning(taken)
        self._spent("meaning", started)
        for key, entry in taken:
            tries = self.tries[key]
            window = self.sentences[key]["window_weight"]
            row = {"id": key, "window_weight": window, "weight": entry["weight"], "fits": entry["fits"], "try": len(tries)}
            row.update({"over_by": entry["over_by"]} if entry["over_by"] > 0 else {"room_left": round(-entry["over_by"], 1)})
            for extra in ("meaning", "grammar", "meaning_lost", "check_these", "left_out", "meaning_unread"):
                if extra in entry:
                    row[extra] = entry[extra]
            unfound = [e["source"] for e in entry.get("evidence") or [] if e.get("found") is False]
            if unfound:
                row["evidence_not_found"] = unfound
            best = self._best(key)
            if best is not entry and best["fits"] and int(best.get("meaning") or 0) > int(entry.get("meaning") or 0):
                row["an_earlier_wording_kept_more"] = best["zulu"]
            if not entry["fits"] and len(tries) > 1:
                row["earlier_tries"] = [{k: t[k] for k in ("zulu", "weight", "over_by", "reason", "meaning_lost") if k in t} for t in tries[:-1]]
            if not entry["fits"] and len(tries) >= MAX_TRIES:
                row["out_of_tries"], row["keep"] = True, best["zulu"]
            rows.append(row)
        note = " ".join(str(note or "").split())
        if note and note not in self.notes:
            self.notes.append(note)
        done = {k for k, tries in self.tries.items() if tries and tries[-1]["fits"]}
        still = [k for k in self.sentences if k not in done and len(self.tries.get(k) or []) < MAX_TRIES]
        more = [k for k in self.sentences if k in done and -self.tries[k][-1]["over_by"] > allowance(self.sentences[k]["window_weight"])]          # silent while he still speaks
        started = time.time()
        forms = self._forms([entry["zulu"] for _, entry in taken if not self._discovered or not entry["fits"]])
        self._spent("word_forms", started)
        real = self._real_text([entry["zulu"] for _, entry in taken])
        self._discovered = self._discovered or bool(taken)
        self._save()
        return {"sentences": rows, **({"word_forms": forms} if forms else {}), **({zulu_evidence.KEY: real} if real else {}), **({"your_notes": self.notes[-NOTES_SHOWN:]} if self.notes else {}),
                "progress": {"fit": len(done), "of": len(self.sentences), "open": still, **({"have_room": more} if more else {})}}

    def _real_text(self, texts: Sequence[str]) -> dict[str, dict[str, Any]]:
        """What real isiZulu says of the words of these wordings, once each a run; kept beside the run's trail for whoever reads it next."""
        if not zulu_evidence.enabled() or not texts:
            return {}
        try:
            if not hasattr(self, "_evidence_store"):
                work = Path(self.wb.store.root).parent
                self._evidence_store = zulu_evidence.Evidence(work, work / "experience" / "fit_trails" / f"{self._name()}.{zulu_evidence.FILE}")
            found = {w: v for w, v in self._evidence_store.of(texts).items() if w not in self._real_sent}
        except Exception:                                             # noqa: BLE001 - counts that cannot be read are no reason to stop
            return {}
        self._real_sent.update(found)
        return found

    def _spent(self, part: str, started: float) -> None:
        self.seconds[part] = round(self.seconds.get(part, 0.0) + time.time() - started, 1)

    # -------------------------------------------------------------- the record
    def _name(self) -> str:
        episode = getattr(self.wb, "episode", None) or {}
        return f"{episode.get('clip_id', 'clip')}__{episode.get('run_id', 'run')}"

    def _save(self) -> None:
        try:
            folder = Path(self.wb.store.root).parent / "experience" / "fit_trails"
            folder.mkdir(parents=True, exist_ok=True)
            trail = {"notes": self.notes, "data_use": self.data_use(), "seconds": self.seconds, "sentences": [{**{k: s[k] for k in ("id", "segment_ids", "speaker_id", "english", "window_weight", "start_ms", "end_ms")}, "tries": self.tries.get(key) or []}
                                                        for key, s in self.sentences.items()]}
            (folder / f"{self._name()}.json").write_text(json.dumps(trail, ensure_ascii=False, indent=1), encoding="utf-8")
        except OSError:
            pass                                                      # the record is a help for later runs, never a reason to stop this one

    def earlier_lessons(self) -> dict[str, Any]:
        found = lessons(Path(self.wb.store.root).parent, exclude=self._name())
        self._lessons_given = self._lessons_given or bool(found)
        return found
