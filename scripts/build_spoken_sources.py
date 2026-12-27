"""Turn the soap-opera dialogue transcript into a spoken-source file the spoken lookup reads (working/resources/spoken/soap_opera_engzul.jsonl).

    cd ~/mathula-tv && python3 scripts/build_spoken_sources.py

Input: working/resources/code_switching/soap_opera/balanced_engzul.jsonl (from the SADiLaR XML; utterance -> language-tagged segments).  Output rows: {domain, transcript, duration}
with the segments of an utterance joined in speaking order, so an English word inside Zulu stands where it was said.  Kept: utterances with Zulu in them (English-only lines would make
every English word look like a code-switch).  Fragments the transcribers marked with an underscore (uku_) are left as they are.
"""
import json
from pathlib import Path

ROOT = Path.home() / "mathula-tv" / "working" / "resources"
src = ROOT / "code_switching" / "soap_opera" / "balanced_engzul.jsonl"
out = ROOT / "spoken" / "soap_opera_engzul.jsonl"
rows = []
for line in src.read_text(encoding="utf-8").splitlines():
    utt = json.loads(line)
    segs = utt["segments"]
    if not any(s["lang"] == "zul" for s in segs):
        continue
    text = " ".join(s["text"].strip() for s in segs if s["text"].strip())
    if len(text.split()) >= 2:
        rows.append({"domain": "Soap opera dialogue", "transcript": text, "duration": sum(s["ms"] for s in segs) / 1000})
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
print(len(rows), "utterances,", sum(len(r["transcript"].split()) for r in rows), "words ->", out)
