"""People the speaker names only by their office, found by a Gemini Google Search: "our MMC of Public Safety", "the chief of police", "the Minister of Home Affairs".

A recogniser that cannot catch a name (job b710f23c: "the MMC quarters and the chief of police, the the chief") leaves nothing for the entity research to look up, and the dub then says "u-MMC" and "u-Chief" with
no name (the listener: "I never hear the chief's name").  This step asks one grounded question over the whole transcript: who are the office-holders referred to by title, or by a name the recogniser garbled,
and who holds each office on the day of the clip?  An answer counts only with a page Google really returned for it (``evidence_urls``) and a confidence that is not low; the answer is written beside the clip
(``role_holders.json``) and into the context ledger as entities, so the agent, the fabricated-name check and the scoring all know the names.

It is evidence from the web, not from the audio: the agent is told to keep the speaker's own spelling when the audio shows one, and a name the search could not settle is left out (the dub then says the title,
as before).  One search, no loop; a failure leaves the clip as it was.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

FILE = "role_holders.json"
LEDGER_MARK = "role_holders"
MAX_TRANSCRIPT_CHARS = 14_000

MAX_ROLES = 5
LIST_PROMPT = ("You help a newsroom dub a short news clip. Read the transcript (a speech recogniser wrote it and it garbles names). List every person the speakers refer to ONLY by their office or title, or by a "
               "name the recogniser plainly garbled (for example \"the MMC quarters\", \"the the chief\"), and who is not otherwise named clearly in the transcript. Give each office in full, with its organisation and "
               "city or country as the clip's place suggests (\"MMC for Public Safety, City of Johannesburg\"), and the words the transcript has for it. Do not list people the transcript already names clearly. "
               "Return JSON only: {\"roles\": [{\"role\": \"...\", \"said_in_transcript\": \"...\"}]} with at most " + str(MAX_ROLES) + " roles, [] when there are none.")
ASK = ("Use Google Search. Who holds the office of {role} on {day}? Give the full name with the spelling the pages use, say whether anyone replaced the holder recently and who, and give the date of the newest page you "
       "found about it. Answer in three sentences.")
READ_PROMPT = ("Read this answer about who holds an office and return JSON only: {\"name\": \"the full name of the CURRENT holder as the answer spells it, empty when the answer does not settle it\", "
               "\"confidence\": \"high\" | \"medium\" | \"low\", \"newest_page_date\": \"...\", \"note\": \"one short sentence: any recent change of holder\"}. Use only what the answer says.")


def _transcript(segments: Sequence[Mapping[str, Any]]) -> str:
    lines = []
    for s in segments:
        text = str(s.get("restored_text") or s.get("source_text") or "").strip()
        if text:
            lines.append(f"[{s.get('speaker_id') or 'SPEAKER'} {int(s.get('start_ms') or 0) / 1000:.0f}s] {text}")
    return "\n".join(lines)[:MAX_TRANSCRIPT_CHARS]


def _json(provider: Any, system: str, user: str) -> dict[str, Any]:
    """One answer with no search, as JSON ({} when it cannot be read)."""
    raw = provider.client.complete_raw([{"role": "system", "content": system}, {"role": "user", "content": user}], json_mode=True, max_output_tokens=2048)
    text, _usage = provider._text_and_usage(raw)
    try:
        data = json.loads(text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip())
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def search(segments: Sequence[Mapping[str, Any]], provider: Any, *, today: str | None = None, post_text: str = "", place: str = "") -> dict[str, Any]:
    """The offices the speakers name without a name, then ONE plain grounded question per office (a long structured prompt did not make Gemini search, and its answer came from memory: job b710f23c named the
    MMC who had been replaced).  ``provider`` is a gemini_web_research.GeminiWebResearchProvider.  An answer is kept only with pages the search really returned for it (grounding chunks) and a confidence that
    is not low; {"holders": [...], "dropped": n, "clip_date": ...}."""
    from .gemini_web_research import grounding_evidence

    day = today or date.today().isoformat()
    listed = _json(provider, LIST_PROMPT, json.dumps({"transcript": _transcript(segments), "clip_date": day, "place_hint": place, "post_text": post_text[:1200]}, ensure_ascii=False))
    roles = [r for r in (listed.get("roles") or []) if isinstance(r, Mapping) and str(r.get("role") or "").strip()][:MAX_ROLES]
    kept: list[dict[str, Any]] = []
    dropped = 0
    for entry in roles:
        role = " ".join(str(entry["role"]).split())
        raw = provider.client.complete_raw([{"role": "user", "content": ASK.format(role=role, day=day)}], web_search=True, max_output_tokens=4096)
        answer, _usage = provider._text_and_usage(raw)
        evidence = grounding_evidence(raw, session=getattr(provider, "session", None))
        urls = [str(e.get("url")) for e in evidence if isinstance(e, Mapping) and str(e.get("url") or "").startswith("http") and "vertexaisearch" not in str(e.get("url"))]
        if not urls or not answer.strip():
            dropped += 1                    # nothing the search returned stands behind it: the dub says the title, as before
            continue
        read = _json(provider, READ_PROMPT, answer)
        name = " ".join(str(read.get("name") or "").split())
        if not name or str(read.get("confidence")) == "low":
            dropped += 1
            continue
        kept.append({"role": role, "said_in_transcript": str(entry.get("said_in_transcript") or ""), "name": name, "as_of": day, "newest_page_date": str(read.get("newest_page_date") or ""),
                     "confidence": str(read.get("confidence") or "medium"), "evidence_urls": urls[:4], "note": str(read.get("note") or "")[:300]})
    return {"holders": kept, "dropped": dropped, "roles_asked": len(roles), "clip_date": day}


def load_or_search(native_dir: Path | str, segments: Sequence[Mapping[str, Any]], provider_factory: Callable[[], Any], **kwargs: Any) -> dict[str, Any]:
    """The clip's answer (``role_holders.json`` beside its other native-dub files); searched once, the file is the cache.  Any failure returns {} and leaves nothing behind."""
    path = Path(native_dir) / FILE
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    try:
        found = search(segments, provider_factory(), **kwargs)
    except Exception:  # noqa: BLE001 - a search that cannot run leaves the clip as it was
        return {}
    try:
        path.write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8")
    except OSError:
        pass
    return found


def add_to_ledger(ledger_doc: dict[str, Any], found: Mapping[str, Any]) -> dict[str, Any]:
    """The holders as entities of the context ledger (once: an entry this step wrote earlier is replaced), so every reader of the ledger knows the names."""
    body = ledger_doc.get("context_ledger", ledger_doc)
    if not isinstance(body, dict):
        return ledger_doc
    entities = [e for e in body.get("entities") or [] if not (isinstance(e, Mapping) and e.get("from") == LEDGER_MARK)]
    for holder in found.get("holders") or []:
        entities.append({"name": holder["name"], "role": holder["role"], "type": "person", "from": LEDGER_MARK, "as_of": holder.get("as_of"),
                         "evidence_urls": holder.get("evidence_urls"), "note": "found by a web search for the office the speaker named; keep the speaker's own spelling if the audio shows one"})
    body["entities"] = entities
    return ledger_doc


def view(found: Mapping[str, Any]) -> list[dict[str, Any]]:
    """What the agent is shown: the office, what the recogniser wrote, the name, the day it was checked and the first page."""
    return [{"role": h["role"], "recogniser_wrote": h["said_in_transcript"], "name": h["name"], "checked_on": h.get("as_of"), "confidence": h.get("confidence"), "source": (h.get("evidence_urls") or [""])[0]}
            for h in found.get("holders") or []]
