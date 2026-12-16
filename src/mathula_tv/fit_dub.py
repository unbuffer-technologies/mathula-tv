"""Fit a dub in stateless rounds: the model is called with a small, fresh message each round and keeps no history; the service keeps the state.

The agent loop (``dub_agent.run_agent``) re-sends its whole conversation every turn: 42 turns and 2.4M input tokens for a nine-unit clip (job 28dfda70), most of it spent moving residual dead air from
10.8% to 3.8% by changing one to three words in a few units.  Everything such a round needs is already computed by the service (the score, which units miss, how many syllables each is off at its own
measured pace, the English, the neighbours), so a round is one call:

    round 0   one call writes every unit from the clip                      -> submit_dub (the service synthesizes and scores the whole dub)
    round k   one call per round, for the units that miss only: English, current Zulu, window, to_fit, neighbours, the constraints and decisions so far
              -> a partial submit_dub of the changed units, scored again
    stop      the harness's own bar (``unmet_targets``) is met, or ``rounds`` is used; the best submission (``submission_rank.score_key``) is the one kept

Each call also returns a short report (per changed unit: what changed, why, syllables moved; constraints to keep; units that cannot be fixed by rewriting).  The reports are written to ``fit_report.json``
beside the submission and are what ``fit_lessons`` compacts for later runs.  A reason in a report is the model's account of its edit, written with the edit: it is read as a hypothesis, never as proof.

    python -m mathula_tv.dub_production --job <job id> --run-id R --mode live --fit        # the same production run with this loop in place of the agent
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Callable, Mapping

from .submission_rank import score_key

DEFAULT_ROUNDS = 3
MAX_CONSTRAINTS = 12
MAX_UNITS_PER_ROUND = 12
NEIGHBOUR_CHARS = 220
TOOL_TURNS = 100                # the most tool turns in one call (the model decides when it has enough); the history of them is dropped when the call ends
LOOKUP_TOOLS = ("source_readings", "say_it", "attested_zulu", "punctuation_examples", "compare_wordings", "real_sentences", "construction_search", "human_translations", "figure_style",
                "check_text", "check_texts", "estimate_fit", "neighbours", "create_loanword", "use_loanword")
REWRITE_TOOLS = ("measure_units", "grammar_review")          # only once there is a submission to measure against
LAST_TURN_NOTE = "That was the last tool turn. Answer now with the one JSON object."

FIT_HEADER = """\
FIT MODE. No conversation history carries over between calls: each call is this system prompt and one user message, and the service keeps the state (the submission, its score, the constraints and
decisions so far, lessons from earlier runs). You have the lookup tools listed in this call (source_readings, say_it, attested_zulu, punctuation_examples, compare_wordings, real_sentences,
construction_search, human_translations, figure_style, check_text(s), estimate_fit, neighbours, create_loanword, use_loanword; in a rewrite round also measure_units and grammar_review): use them
exactly as the guidance below says, with few turns and several calls in the same turn. There is no submit_dub, get_submission, open_clip or recall_lessons: the service submits what you answer, and
it has already opened the clip and read the lessons into the message. When you stop calling tools, your whole reply is one JSON object.

Answer with JSON only:
{"items": [{"item_id": "...", "start_ms": 0, "end_ms": 0, "speaker_id": "...", "zulu_text": "...", "source_segment_ids": ["..."], "leaves_out": []}],
 "decisions": [{"english": "...", "zulu": "...", "note": ""}],
 "report": {"units": [{"item_id": "...", "change": "what you changed, in a few words", "reason": "why, in one line", "syllables_moved": 0}],
            "constraints": ["a thing the next round must keep, e.g. 'i-EFF stays as spoken'"],
            "unfixable": [{"item_id": "...", "why": "e.g. at the syllable budget: the time left is the speaker's own pause"}]}}
In a round after the first, send ONLY the units you changed, each as {"item_id": "...", "zulu_text": "..."} (the service keeps its window, speaker and segments; the same item_id replaces the unit).
Keep the report to one line per changed unit.

"""

ROUND0_INSTRUCTIONS = """\
Dub this complete English news clip into isiZulu. Units must be ordered, non-overlapping, inside the clip, and cover every English segment; the unit's window is where the speaker's own words start and
stop. Write the most fluent, best understood Zulu that fits each window at natural speed (audio is never sped up). The score of your first draft comes back in the next round.

CLIP:
"""


def writer_prompt(base_system_prompt: str) -> str:
    """The agent's own system prompt (the isiZulu writing rules, loanwords, figures, news editing) with the fit-mode header in front: the rules stay, the tool conversation goes."""
    return FIT_HEADER + base_system_prompt


def parse_json(text: str) -> dict[str, Any]:
    """The JSON object in a model answer (it may arrive fenced or with a line of prose)."""
    text = (text or "").strip()
    try:
        value = json.loads(text)
    except ValueError:
        found = re.search(r"\{.*\}", text, re.S)
        if not found:
            raise
        value = json.loads(found.group(0))
    if not isinstance(value, dict):
        raise ValueError("the answer is not a JSON object")
    return value


def _answer_text(response: Mapping[str, Any]) -> str:
    return ((response.get("choices") or [{}])[0].get("message") or {}).get("content") or ""


def _tokens(usage: Mapping[str, Any]) -> tuple[int, int]:
    return int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)


def _cached(usage: Mapping[str, Any]) -> int:
    """The prompt tokens the provider served from its cache (what makes a call's shared context cheap)."""
    return int(usage.get("cached_tokens") or 0)


def english_of(workbench: Any, item: Mapping[str, Any]) -> str:
    by_id = {str(s.get("segment_id")): str(s.get("restored_text") or s.get("source_text") or "") for s in getattr(workbench, "segments", None) or []}
    return " ".join(by_id.get(str(x), "") for x in item.get("source_segment_ids") or []).strip()


def targets(result: Mapping[str, Any] | None) -> list[str]:
    """The item_ids a round works on: the units the score flags, and those named in the listener's open points; in time order is the caller's."""
    ids: list[str] = []
    for entry in (result or {}).get("flagged_units") or []:
        if isinstance(entry, Mapping) and entry.get("item_id") is not None:
            ids.append(str(entry["item_id"]))
    for group in ("held_pauses", "voice_limit_words", "naturalness", "built_words_unexplained"):
        for entry in (result or {}).get(group) or []:
            if isinstance(entry, Mapping) and entry.get("item_id") is not None:
                ids.append(str(entry["item_id"]))
    for entry in (result or {}).get("units_ending_early") or []:
        if isinstance(entry, Mapping) and entry.get("item_id") is not None:
            ids.append(str(entry["item_id"]))
    return list(dict.fromkeys(ids))


def round_message(*, number: int, result: Mapping[str, Any], unmet: list[str], points: list[str], items: list[Mapping[str, Any]], english: Callable[[Mapping[str, Any]], str],
                  constraints: list[str], decisions: list[Mapping[str, Any]], lessons: list[str], refused: Any = None) -> str:
    """What a round-k call is given: only the units that miss, each with the numbers the service measured, and the neighbours so a word can move across a boundary."""
    ordered = sorted(items, key=lambda u: int(u.get("start_ms") or 0))
    position = {str(u["item_id"]): i for i, u in enumerate(ordered)}
    flagged = {str(e["item_id"]): e for e in (result.get("flagged_units") or []) if isinstance(e, Mapping) and e.get("item_id") is not None}
    early = {str(e["item_id"]): e for e in (result.get("units_ending_early") or []) if isinstance(e, Mapping) and e.get("item_id") is not None}
    names = [i for i in targets(result) if i in position][:MAX_UNITS_PER_ROUND]
    units: list[dict[str, Any]] = []
    for item_id in names:
        i = position[item_id]
        unit = ordered[i]
        row: dict[str, Any] = {"item_id": item_id, "english": english(unit), "window_ms": int(unit.get("end_ms") or 0) - int(unit.get("start_ms") or 0), "zulu_text": unit.get("zulu_text")}
        entry = flagged.get(item_id, {})
        for key in ("flags", "gates", "gate_evidence", "to_fit", "ends_early_ms"):
            if entry.get(key) not in (None, [], {}):
                row[key] = entry[key]
        if item_id in early and "ends_early_ms" not in row:
            row["ends_early_ms"] = early[item_id].get("ends_early_ms")
        if i > 0:
            row["previous_unit"] = str(ordered[i - 1].get("zulu_text") or "")[-NEIGHBOUR_CHARS:]
        if i + 1 < len(ordered):
            row["next_unit"] = str(ordered[i + 1].get("zulu_text") or "")[:NEIGHBOUR_CHARS]
        units.append(row)
    body = {"round": number, "headline": result.get("headline"), "still_wrong": unmet, "listener_points": points, "units_to_fix": units,
            "constraints_so_far": constraints, "decisions_so_far": list(decisions)[-MAX_CONSTRAINTS:], "lessons_from_earlier_runs": lessons}
    if refused:
        body["your_last_round_was_refused"] = refused
    return ("Your last submission was scored. Fix ONLY the units under units_to_fix, by their to_fit (syllables_to_change at the unit's own pace: negative takes syllables out anywhere in the unit's speech, "
            "positive is room for that many, never beyond the budget; at_budget means add nothing and report it under unfixable). Keep every name, number and fact; a fact may be left out, never changed. "
            "Where the English continues across a unit boundary, a clause may move to the neighbour. Send partial items for the units you changed.\n\n" + json.dumps(body, ensure_ascii=False))


DEAD_AIR_TARGET_MS = 250          # a unit that ends this much before its window (after the render's own padding) is a target when clip-wide dead air is the only miss
DEAD_AIR_TARGETS = 4


def with_dead_air_targets(workbench: Any, result: Mapping[str, Any]) -> dict[str, Any]:
    """The result with the units that make up the clip's residual dead air added as flagged units.  The score's per-unit view only flags a unit that ends a second or more early, so a clip at 5.7%
    from five units each a few hundred ms short has nothing flagged and, to the loop, nothing to rewrite (job 28dfda70, live-fit-3).  The units are read from the scorecard the submit wrote."""
    from . import speech_density as sd
    from .dub_workbench import Workbench

    try:
        card = json.loads((Path(workbench.episode["dir"]) / "scorecard.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError, TypeError):
        return dict(result)
    texts = {str(u["item_id"]): str(u.get("zulu_text") or "") for u in getattr(workbench, "last_items", None) or []}
    rows = []
    for g in card.get("groups") or []:
        early = int(g.get("shortfall_ms") or 0) - int(g.get("tail_pad_ms") or 0)
        if early >= DEAD_AIR_TARGET_MS and str(g.get("group_id")) in texts:
            entry: dict[str, Any] = {"item_id": str(g["group_id"]), "flags": ["dead_air"], "ends_early_ms": early, "zulu_text": texts[str(g["group_id"])]}
            hint = Workbench._fit_hint(g.get("window_ms"), g.get("measured_ms"), sd.text_syllables(texts[str(g["group_id"])]))
            if hint:
                entry["to_fit"] = hint
            rows.append(entry)
    rows.sort(key=lambda e: -e["ends_early_ms"])
    have = {str(e.get("item_id")) for e in result.get("flagged_units") or [] if isinstance(e, Mapping)}
    return {**result, "flagged_units": [*(result.get("flagged_units") or []), *[r for r in rows if r["item_id"] not in have][:DEAD_AIR_TARGETS]]}


def round_triggers(result: Mapping[str, Any]) -> dict[str, str]:
    """Each unit a round works on, and the class of miss it was (``fit_lessons.trigger_class``): what the lessons are keyed by."""
    from .fit_lessons import trigger_class

    flagged = {str(e["item_id"]): e for e in (result.get("flagged_units") or []) if isinstance(e, Mapping) and e.get("item_id") is not None}
    return {i: trigger_class(flagged.get(i, {"flags": ["listener_point"]})) for i in targets(result)}


def complete_partial(changed: list[Any], current: list[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    """The units a round changed, each a full unit: the model gives the item_id and the new zulu_text, and the window, speaker and source segments come from the unit being replaced (a round
    never moves or adds a unit).  Anything the model also sent is ignored except the text; (the units, the ids it named that are not units of the submission)."""
    by_id = {str(u["item_id"]): u for u in current}
    out: list[dict[str, Any]] = []
    unknown: list[str] = []
    for entry in changed or []:
        if not isinstance(entry, Mapping):
            continue
        item_id = str(entry.get("item_id"))
        text = str(entry.get("zulu_text") or entry.get("text") or "").strip()
        if item_id not in by_id:
            unknown.append(item_id)
        elif text:
            out.append({**by_id[item_id], "zulu_text": text})
    return out, unknown


def merge_constraints(constraints: list[str], new: Any) -> list[str]:
    out = list(constraints)
    for text in new or []:
        text = str(text).strip()
        if text and text not in out:
            out.append(text)
    return out[-MAX_CONSTRAINTS:]


def run_fit(client: Any, workbench: Any, *, clip_id: str, run_id: str, system_prompt: str, repeat: int = 1, max_dead_air_pct: float, rounds: int = DEFAULT_ROUNDS,
            tts_budget: int = 600, speed_policy: str = "natural", seed_items: list[dict[str, Any]] | None = None, lessons: list[str] | None = None,
            progress: Callable[[str], None] = print, tool_turns: int = TOOL_TURNS, dispatch: Mapping[str, Callable[..., Any]] | None = None,
            specs: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """The whole fit; returns the same summary shape the agent's run writes (agent_summary.json), with ``mode`` "fit".  ``tool_turns``: the tool turns one call may take (0: no tools); ``dispatch``
    and ``specs`` default to the agent's own tool set on this workbench (the same tools the MCP services expose)."""
    from .dub_agent import Trace, build_dispatch, execute_tool, open_listener_points, tool_specs, unmet_targets

    if dispatch is None:
        dispatch = build_dispatch(workbench, clip_id=clip_id, run_id=run_id, tts_budget=tts_budget, speed_policy=speed_policy, repeat=repeat)
    all_specs = specs if specs is not None else tool_specs("live")

    directory = workbench.store.repeat_dir(run_id, clip_id, repeat)
    trace = Trace(directory / "trace.jsonl")
    system = writer_prompt(system_prompt)
    clip = workbench.open_clip(clip_id, run_id, repeat=repeat, tts_budget=tts_budget, speed_policy=speed_policy)
    tokens_in = tokens_out = tokens_cached = calls = 0
    reports: list[dict[str, Any]] = []
    constraints: list[str] = []
    decisions: list[dict[str, Any]] = []
    best: tuple[Any, list[dict[str, Any]], dict[str, Any]] | None = None

    def ask(user: str, label: str, *, rewrite: bool) -> dict[str, Any]:
        """One call of the fit: the system prompt and the one message, and (with tools) at most ``tool_turns`` turns of tool calls whose history ends with the call."""
        nonlocal tokens_in, tokens_out, tokens_cached, calls
        names = set(LOOKUP_TOOLS) | (set(REWRITE_TOOLS) if rewrite else set())
        specs = [s for s in all_specs if s["function"]["name"] in names and s["function"]["name"] in dispatch] if tool_turns > 0 else []
        messages: list[dict[str, Any]] = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        turn = 0
        retried = False
        while True:
            last = turn >= tool_turns or not specs
            response = client.complete(messages, json_mode=True) if last else client.complete(messages, tools=specs)          # JSON mode and tools do not mix: the last turn asks for the JSON
            calls += 1
            used_in, used_out = _tokens(response.get("usage") or {})
            tokens_in, tokens_out = tokens_in + used_in, tokens_out + used_out
            tokens_cached += _cached(response.get("usage") or {})
            message = (response.get("choices") or [{}])[0].get("message") or {}
            made = message.get("tool_calls") or []
            trace.log("model", turn=calls, label=label, text=str(message.get("content") or "")[:6000], usage=response.get("usage"),
                      tool_calls=[{"name": c["function"]["name"], "arguments": c["function"]["arguments"]} for c in made])
            if not made or last:
                text = str(message.get("content") or "")
                try:
                    return parse_json(text)
                except ValueError:                                  # prose where the JSON should be: one more call, JSON mode, no tools
                    if retried:
                        raise
                    retried = True
                    messages.append({"role": "user", "content": "Answer with the one JSON object only."})
                    specs = []
                    continue
            messages.append({k: v for k, v in message.items() if k in ("role", "content", "tool_calls", "_raw") and v is not None})
            for call in made:
                started = time.monotonic()
                observation, ok = execute_tool(dispatch, call["function"]["name"], call["function"]["arguments"])
                trace.log("tool", turn=calls, name=call["function"]["name"], ok=ok, seconds=round(time.monotonic() - started, 2), result=observation[:3000])
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": observation})
            turn += 1
            if turn >= tool_turns:
                messages.append({"role": "user", "content": LAST_TURN_NOTE})

    def submit(answer: Mapping[str, Any], *, partial: bool, label: str, triggers: Mapping[str, str] | None = None) -> dict[str, Any]:
        nonlocal constraints, decisions
        report = answer.get("report") if isinstance(answer.get("report"), Mapping) else {}
        constraints = merge_constraints(constraints, report.get("constraints"))
        new_decisions = [d for d in answer.get("decisions") or [] if isinstance(d, Mapping) and d.get("english") and d.get("zulu")]
        decisions = [*{str(d["english"]).casefold(): d for d in [*decisions, *new_decisions]}.values()][-MAX_CONSTRAINTS:]
        result = workbench.submit_dub(list(answer.get("items") or []), approach_notes=f"fit {label}: " + str(report.get("notes") or "")[:300], partial=partial,
                                      decisions=[dict(d) for d in new_decisions][:12] or None)
        trace.log("tool", turn=calls, name="submit_dub", ok=bool(result.get("accepted")), seconds=None, result=json.dumps(result, ensure_ascii=False)[:3000])
        if result.get("accepted"):          # the units that make up the clip's residual dead air are targets too (with_dead_air_targets): a unit is fixed only when it is none of them any more
            result = with_dead_air_targets(workbench, result)
        row: dict[str, Any] = {"round": label, "units": report.get("units") or [], "unfixable": report.get("unfixable") or [], "accepted": bool(result.get("accepted")),
                               "headline": result.get("headline"), "errors": result.get("errors"), "triggers": dict(triggers or {})}
        if triggers and result.get("accepted"):        # measured by the service: a unit the new score no longer flags was fixed by what the round changed
            still = set(targets(result))
            row["outcomes"] = {i: i not in still for i in triggers}
        reports.append(row)
        return result

    result: dict[str, Any] | None = None
    if seed_items:
        result = workbench.submit_dub(list(seed_items), approach_notes="fit: started from the best earlier submission")
        if result.get("accepted"):
            result = with_dead_air_targets(workbench, result)
        reports.append({"round": "seed", "accepted": bool(result.get("accepted")), "headline": result.get("headline"), "errors": result.get("errors")})
    if not result or not result.get("accepted"):
        answer = ask(ROUND0_INSTRUCTIONS + json.dumps(clip, ensure_ascii=False), "round 0", rewrite=False)
        result = submit(answer, partial=False, label="0")
        repairs = 0
        while not result.get("accepted") and repairs < 2:          # the units were not ones the renderer can take: the errors go back once or twice, as a fresh message with the draft
            repairs += 1
            answer = ask("Your submission was refused. Fix it and send the full set of units again.\n\nERRORS:\n" + json.dumps(result.get("errors") or result, ensure_ascii=False)[:4000]
                         + "\n\nYOUR DRAFT:\n" + json.dumps(answer.get("items"), ensure_ascii=False) + "\n\nCLIP:\n" + json.dumps(clip, ensure_ascii=False), f"repair {repairs}", rewrite=False)
            result = submit(answer, partial=False, label=f"0.{repairs}")
    stop = "rounds_used"
    refused: Any = None
    for number in range(1, rounds + 1):
        if not result.get("accepted"):
            stop = "submission_rejected"
            break
        key = score_key(result)
        if best is None or key <= best[0]:
            best = (key, [dict(i) for i in workbench.last_items], result)
        unmet = unmet_targets(result, max_dead_air_pct=max_dead_air_pct)
        points = open_listener_points(result)
        if not unmet and not points:
            stop = "bar_met"
            break
        if not targets(result):
            stop = "nothing_to_rewrite"
            break
        progress(f"[fit] round {number}: {len(unmet)} unmet, {len(points)} listener points")
        answer = ask(round_message(number=number, result=result, unmet=unmet, points=points, items=workbench.last_items, english=lambda u: english_of(workbench, u),
                                   constraints=constraints, decisions=decisions, lessons=lessons or [], refused=refused), f"round {number}", rewrite=True)
        changed, unknown = complete_partial(answer.get("items") or [], workbench.last_items)
        if not changed:
            if unknown:                                            # the model named units that are not in the submission: the next round is told which ids there are
                refused = {"errors": [f"no unit changed; these item_ids are not in the submission: {unknown}; the units are {[str(u['item_id']) for u in workbench.last_items]}"]}
                continue
            stop = "no_changes"
            break
        again = submit({**answer, "items": changed}, partial=True, label=str(number), triggers=round_triggers(result))
        if again.get("accepted"):
            result, refused = again, None
        else:                                                      # a refused round leaves the last accepted submission standing; the next round is told why, since it remembers nothing
            refused = {"errors": (again.get("errors") or [])[:6]}
            trace.log("note", text="round refused: " + json.dumps(again.get("errors"), ensure_ascii=False)[:600])
    if result and result.get("accepted"):
        key = score_key(result)
        if best is None or key <= best[0]:
            best = (key, [dict(i) for i in workbench.last_items], result)
        if stop == "rounds_used" and not unmet_targets(result, max_dead_air_pct=max_dead_air_pct):
            stop = "bar_met"
    if best is not None and result is not None and score_key(result) > best[0]:          # the last round made it worse: the best one is submitted again so the run ends on it
        result = workbench.submit_dub(best[1], approach_notes="fit: the best submission of the run, submitted again")
    summary = {"mode": "fit", "clip_id": clip_id, "run_id": run_id, "speed_policy": speed_policy, "stop_reason": "agent_finished" if stop in ("bar_met", "rounds_used", "nothing_to_rewrite", "no_changes") else stop,
               "fit_stop": stop, "turns": calls, "tokens": {"in": tokens_in, "out": tokens_out, "cached": tokens_cached}, "model": getattr(getattr(client, "config", None), "deployment", None),
               "unmet_at_end": unmet_targets(result, max_dead_air_pct=max_dead_air_pct) if result and result.get("accepted") else ["no accepted submission"],
               "tts_used": (workbench.episode or {}).get("tts_used"), "submissions": (workbench.episode or {}).get("submissions"), "constraints": constraints}
    (directory / "fit_report.json").write_text(json.dumps({"rounds": reports, "constraints": constraints, "decisions": decisions, "summary": summary}, ensure_ascii=False, indent=2), encoding="utf-8")
    (directory / "agent_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    trace.log("end", **summary)
    return summary
