"""Grounded Google search for quality control by hand: one plain question, the answer and the pages the search returned.

    python scripts/qc_ask.py "Who is the mayor of eThekwini?" "..."

A plain question makes Gemini search; a long structured prompt answered from memory (role_holders, job b710f23c).  An answer with no pages behind it is said to be so.
"""
from __future__ import annotations

import os
import sys
from datetime import date

from mathula_tv.dub_service_mcp import load_env


def main(questions: list[str]) -> int:
    os.environ.update(load_env())
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    from mathula_tv.gemini_client import GeminiClient, gemini_config_from_environment
    from mathula_tv.gemini_web_research import GeminiWebResearchProvider, grounding_evidence

    config = gemini_config_from_environment(dict(os.environ))
    provider = GeminiWebResearchProvider(GeminiClient(config), model=config.model)
    for question in questions:
        raw = provider.client.complete_raw([{"role": "user", "content": f"Search the web. Today is {date.today().isoformat()}. {question}"}], web_search=True, max_output_tokens=4096)
        answer, _usage = provider._text_and_usage(raw)
        pages = [str(e.get("url")) for e in grounding_evidence(raw, session=getattr(provider, "session", None)) if isinstance(e, dict) and str(e.get("url") or "").startswith("http")]
        print(f"Q: {question}\nA: {answer.strip()}")
        print("   pages: " + (" | ".join(pages[:4]) if pages else "NONE: answered from memory, do not rely on it"))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
