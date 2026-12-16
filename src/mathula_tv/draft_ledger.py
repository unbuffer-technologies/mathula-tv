"""The harness's own record of the agent's working drafts, so the conversation does not have to be the record.

Until its first ``submit_dub`` the agent's drafts live only in its tool calls (the texts it measures, estimates and lays out), so the conversation could not be shortened
without losing them, and a conversation that cannot be shortened grows with every turn (prod-113: 51 turns, no submission, prompts of 155k tokens).  This ledger is built
from those tool calls by the harness, with nothing asked of the agent: the latest text tried for each time window, with its last measured or estimated length.  Compaction
can then drop the old steps and put the ledger in their place, whatever the agent does and whenever it submits.
"""
from __future__ import annotations

import json
from typing import Any, Mapping

LEDGER_NOTE_PREFIX = "[Working drafts so far"
LOOKUP_NOTE_PREFIX = "[Lookups you already made"
LOOKUPS_SHOWN = 40            # lines of the digest a compaction note carries, newest last
LOOKUP_LINE_CHARS = 230
_LOOKUP_KEYS = {"say_it": "text", "attested_zulu": "word", "human_translations": "phrase", "figure_style": "phrase", "punctuation_examples": "phrase", "source_readings": ("segment_id", "phrase"),
                "real_sentences": "parts", "compare_wordings": "variants", "construction_search": ("pattern", "text")}       # the free lookups whose answer does not change while the clip is worked on


class DraftLedger:
    def __init__(self, segments: list[Mapping[str, Any]] | None = None) -> None:
        self.entries: dict[str, dict[str, Any]] = {}
        self._windows = {str(s["segment_id"]): (int(s["start_ms"]), int(s["end_ms"]), str(s.get("speaker_id") or "")) for s in segments or []}
        self.submitted = False          # a full submission is the new record: drafts before it are no longer the state
        self._clock = 0                 # counts every draft written, so overlapping drafts can be told apart by which is newer
        self.lookups: dict[str, str] = {}          # tool + question -> one line of the answer: what the agent has already asked, so a compaction does not make it ask again
        self.checks: dict[str, str] = {}           # item id -> the start of the text that was last checked and what the check said
        self.unit_windows: dict[str, dict[str, Any]] = {}          # item id -> {start_ms, end_ms, speaker_id} of the units of the last submissions: what measure_units measures against

    def set_segments(self, segments: list[Mapping[str, Any]] | None) -> None:
        """The clip's segments once it is open (a timeline_fit item names a segment, and its window comes from here)."""
        self._windows = {str(s["segment_id"]): (int(s["start_ms"]), int(s["end_ms"]), str(s.get("speaker_id") or "")) for s in segments or []}

    # -- recording ------------------------------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _key(start: int, end: int) -> str:
        return f"{int(start)}-{int(end)}"

    def _put(self, start: Any, end: Any, text: Any, *, speaker: Any = None, **facts: Any) -> None:
        text = str(text or "").strip()
        if not text or start is None or end is None:
            return
        key = self._key(int(start), int(end))
        entry = self.entries.get(key)
        if entry is None or entry["text"] != text:          # a new text for a window forgets what was known about the old one
            entry = {"start_ms": int(start), "end_ms": int(end), "speaker": str(speaker or ""), "text": text}
            self.entries[key] = entry
        elif speaker:
            entry["speaker"] = str(speaker)
        self._clock += 1
        entry["seq"] = self._clock
        entry.update({k: v for k, v in facts.items() if v is not None})

    def as_submission(self, segments: list[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
        """The drafts as a submission: (items, uncovered segment ids).  Where drafts overlap (a sentence tried inside a unit, say) the newer one wins; a segment is covered when a
        kept draft's window holds it.  Only a complete cover can be submitted, so the caller submits when ``uncovered`` is empty."""
        ordered = sorted(segments, key=lambda s: (int(s["start_ms"]), str(s["segment_id"])))
        kept: list[dict[str, Any]] = []
        for entry in sorted(self.entries.values(), key=lambda e: -int(e.get("seq", 0))):
            if all(entry["end_ms"] <= k["start_ms"] or entry["start_ms"] >= k["end_ms"] for k in kept):
                kept.append(entry)
        items, covered = [], set()
        for number, entry in enumerate(sorted(kept, key=lambda e: e["start_ms"]), 1):
            inside = [s for s in ordered if int(s["start_ms"]) >= entry["start_ms"] - 50 and int(s["end_ms"]) <= entry["end_ms"] + 50]
            if not inside:
                continue
            covered.update(str(s["segment_id"]) for s in inside)
            items.append({"item_id": f"d{number}", "start_ms": entry["start_ms"], "end_ms": entry["end_ms"], "zulu_text": entry["text"],
                          "speaker_id": entry.get("speaker") or str(inside[0].get("speaker_id") or "SPEAKER_00"), "source_segment_ids": [str(s["segment_id"]) for s in inside]})
        return items, [str(s["segment_id"]) for s in ordered if str(s["segment_id"]) not in covered]

    def observe(self, tool: str, arguments: str, result: str) -> None:
        """One tool call and what it returned.  Never raises: a ledger that cannot read a call just misses it."""
        try:
            args = json.loads(arguments or "{}")
            out = json.loads(result or "{}")
        except (ValueError, TypeError):
            return
        try:
            self._remember(tool, args, out)
        except (KeyError, TypeError, ValueError, AttributeError):
            pass
        try:
            if tool == "measure_tts":
                self._measured(args, out)
            elif tool == "measure_tts_batch":
                results = out.get("results") or []
                for position, request in enumerate(args.get("requests") or []):          # by position, so a batch that failed whole (no results) still keeps every draft it carried
                    self._measured(request, results[position] if position < len(results) else None)
            elif tool == "measure_units":          # the unit's window comes from the submission the draft belongs to
                results = out.get("results") or []
                windows = self.unit_windows
                for position, edit in enumerate(args.get("edits") or []):
                    unit = windows.get(str(edit.get("item_id")))
                    if unit is not None and unit.get("start_ms") is not None and unit.get("end_ms") is not None:
                        self._measured({"text": edit.get("zulu_text"), "start_ms": unit["start_ms"], "end_ms": unit["end_ms"], "speaker_id": unit.get("speaker_id")}, results[position] if position < len(results) else None)
            elif tool == "estimate_fit":
                results = out.get("results") or []
                for position, request in enumerate(args.get("requests") or []):
                    answer = results[position] if position < len(results) else None
                    estimated = int(answer["estimated_ms"]) if isinstance(answer, dict) and answer.get("estimated_ms") else None
                    self._put(request["start_ms"], request["end_ms"], request.get("text"), speaker=request.get("speaker_id"), estimated_ms=estimated, window_ms=int(request["end_ms"]) - int(request["start_ms"]))
            elif tool == "timeline_fit":
                estimated = {str(r.get("segment_id")): r for r in out.get("sentences") or [] if isinstance(r, dict)}
                for item in args.get("items") or []:
                    if item.get("start_ms") is not None and item.get("end_ms") is not None:          # one of the agent's own units
                        label = str(item.get("item_id") or f"{int(item['start_ms'])}-{int(item['end_ms'])}")
                        self._put(item["start_ms"], item["end_ms"], item.get("text"), speaker=item.get("speaker_id"), estimated_ms=(estimated.get(label) or {}).get("estimated_ms"),
                                  window_ms=int(item["end_ms"]) - int(item["start_ms"]))
                        continue
                    window = self._windows.get(str(item.get("segment_id")))
                    if window:
                        row = estimated.get(str(item.get("segment_id"))) or {}
                        self._put(window[0], window[1], item.get("text"), speaker=window[2], estimated_ms=row.get("estimated_ms"), window_ms=window[1] - window[0])
            elif tool == "submit_dub":
                if not args.get("partial"):
                    self.entries.clear()
                    self.submitted = True
                for item in args.get("items") or []:
                    self._put(item.get("start_ms"), item.get("end_ms"), item.get("zulu_text"), speaker=item.get("speaker_id"), status="submitted")
                    if item.get("item_id") is not None:
                        self.unit_windows[str(item["item_id"])] = {"start_ms": item.get("start_ms"), "end_ms": item.get("end_ms"), "speaker_id": item.get("speaker_id")}
        except (KeyError, TypeError, ValueError):
            return

    def _remember(self, tool: str, args: Mapping[str, Any], out: Mapping[str, Any]) -> None:
        """A free lookup, or a check of units, as one line.  Only the question and the gist of the answer: the answer itself can be asked for again, but the agent has to know it was asked."""
        if not isinstance(out, Mapping) or out.get("error"):
            return
        if tool in ("check_texts", "check_text"):
            units = args.get("units") or [args]
            results = out.get("results") if tool == "check_texts" else [dict(out, item_id=args.get("item_id") or "this line")]
            for position, unit in enumerate(units):
                row = (results or [])[position] if position < len(results or []) else None
                if not isinstance(unit, Mapping) or not isinstance(row, Mapping):
                    continue
                flags = ", ".join(str(p.get("flag")) for p in row.get("problems") or [] if isinstance(p, Mapping))
                label = str(unit.get("item_id") or row.get("item_id") or "line")
                self.checks[label] = f"{str(unit.get('zulu_text') or '').strip()[:48]!r}...: " + (flags or "no problem")
            return
        key = _LOOKUP_KEYS.get(tool)
        if key is None:
            return
        asked = next((args.get(k) for k in ((key,) if isinstance(key, str) else key) if args.get(k)), None)
        if not asked:
            return
        asked = ", ".join(map(str, asked)) if isinstance(asked, list) else str(asked)
        gist = ""
        if tool == "say_it":
            gist = f"spoken as {str(out.get('spoken') or '')[:110]!r}" + (f", {len(out['still_as_written'])} left as written" if out.get("still_as_written") else "")
        elif tool == "attested_zulu":
            gist = "forms " + ", ".join(str(f.get("form")) for f in (out.get("forms") or [])[:4] if isinstance(f, Mapping))
        elif tool == "human_translations":
            gist = "usually written " + ", ".join(str(f.get("isizulu")) for f in (out.get("usually_written") or [])[:3] if isinstance(f, Mapping))
        elif tool == "figure_style":
            gist = "asked, answered"
        else:
            gist = "asked, answered"
        self.lookups[f"{tool}|{asked[:100]}"] = f"{tool}({asked[:90]!r}): {gist}"[:LOOKUP_LINE_CHARS]

    def render_lookups(self) -> str:
        """What the agent has already asked and checked, for the note a compaction leaves behind.  Empty when there is nothing to say."""
        lines = list(self.lookups.values())[-LOOKUPS_SHOWN:]
        checked = [f"{label}: {text}" for label, text in list(self.checks.items())[-LOOKUPS_SHOWN:]]
        if not lines and not checked:
            return ""
        body = LOOKUP_NOTE_PREFIX + " (the answers do not change while you work on this clip, so use them instead of asking again; ask again only about something new)]\n"
        if lines:
            body += "\n".join(lines) + "\n"
        if checked:
            body += ("Units last checked with check_texts (the start of the text that was checked, and what it said; check a unit again only if its text has changed since):\n" + "\n".join(checked))
        return body.rstrip()

    def replay(self, messages: list[Mapping[str, Any]]) -> None:
        """Rebuild the ledger from a saved conversation: every tool call in it, with the result that answered it.  For a checkpoint that was saved before the ledger existed."""
        results = {str(m.get("tool_call_id")): str(m.get("content") or "") for m in messages if m.get("role") == "tool"}
        for message in messages:
            if message.get("role") == "assistant":
                for call in message.get("tool_calls") or []:
                    self.observe(call["function"]["name"], call["function"].get("arguments") or "{}", results.get(str(call.get("id")), ""))

    def _measured(self, request: Mapping[str, Any], answer: Any) -> None:
        if not isinstance(answer, dict) or not answer.get("measured_ms"):
            self._put(request["start_ms"], request["end_ms"], request.get("text"), speaker=request.get("speaker_id"))          # a call that failed (budget, validation) still carried a draft the agent wrote
            return
        self._put(request["start_ms"], request["end_ms"], request.get("text"), speaker=request.get("speaker_id"), measured_ms=int(answer["measured_ms"]),
                  window_ms=int(answer.get("window_ms") or int(request["end_ms"]) - int(request["start_ms"])), fits=bool(answer.get("fits_naturally")), direction=answer.get("direction"))

    # -- showing it -----------------------------------------------------------------------------------------------------------------------------------------
    def render(self) -> str:
        lines = []
        for entry in sorted(self.entries.values(), key=lambda e: (e["start_ms"], e["end_ms"])):
            window = entry.get("window_ms") or (entry["end_ms"] - entry["start_ms"])
            if entry.get("measured_ms"):
                gap = (entry["measured_ms"] - window) / max(window, 1) * 100.0
                state = f"measured {entry['measured_ms'] / 1000:.1f}s in a {window / 1000:.1f}s window ({'fits' if entry.get('fits') else ('over by' if gap > 0 else 'short by')}{'' if entry.get('fits') else f' {abs(gap):.0f}%'})"
            elif entry.get("estimated_ms"):
                state = f"only estimated: {entry['estimated_ms'] / 1000:.1f}s in a {window / 1000:.1f}s window, not measured"
            else:
                state = "not measured"
            if entry.get("status") == "submitted":
                state += ", submitted"
            lines.append(f"{entry['start_ms'] / 1000:.1f}-{entry['end_ms'] / 1000:.1f}s {entry['speaker'] or ''}: {entry['text']}  [{state}]")
        return "\n".join(lines)

    # -- the checkpoint -------------------------------------------------------------------------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {"entries": self.entries, "submitted": self.submitted, "clock": self._clock, "lookups": self.lookups, "checks": self.checks, "unit_windows": self.unit_windows}

    def load(self, state: Mapping[str, Any] | None) -> None:
        if state:
            self.lookups = {str(k): str(v) for k, v in (state.get("lookups") or {}).items()}
            self.checks = {str(k): str(v) for k, v in (state.get("checks") or {}).items()}
            self.unit_windows = {str(k): dict(v) for k, v in (state.get("unit_windows") or {}).items()}
            self.entries = {str(k): dict(v) for k, v in (state.get("entries") or {}).items()}
            self.submitted = bool(state.get("submitted"))
            self._clock = int(state.get("clock") or max((int(e.get("seq", 0)) for e in self.entries.values()), default=0))
