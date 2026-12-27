"""Fetch the isiZulu (and matching English) text of the Masakhane datasets we can use, into working/resources/masakhane/<dataset>/.

    cd ~/mathula-tv && set -a && . ./.env && set +a && ~/venv_data/bin/python scripts/fetch_masakhane.py

Text only (no dataset here has audio); about 250 MB.  Hugging Face parts use ``snapshot_download`` with allow-patterns so other languages' files are skipped, except AfriDocMT, whose
CSVs hold all six languages in columns (am,en,ha,sw,yo,zu) and afriscience_mt, whose parquet holds six language pairs.  Four datasets are loader scripts that point at Masakhane's
GitHub repos; those files are fetched from raw.githubusercontent.com.  Writes MANIFEST.json (what came, how big, what failed).

What each is for (the provenance matters: only human-made text is evidence of how people write):
  human-translated English <-> isiZulu: AfriDocMT (health + IT documents), afriscience_mt (science sentences + a glossary), ntrex_african (news), afrimgsm / afrimmlu / afrixnli /
    uhura-* (benchmarks with their English), mafand (news), InjongoIntent (assistant-style utterances, written by native speakers);
  native Zulu with labels: masakhapos, masakhaner2, masakhaner-x, afriqa (queries);
  machine-translated, NOT evidence of usage: african-ultrachat, african-translated-alpaca (kept apart, labelled).
"""
from __future__ import annotations

import json
import os
import time
import urllib.request
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path.home() / "mathula-tv" / "working" / "resources" / "masakhane"
TOKEN = os.environ.get("HF_TOKEN")

HF = {                                       # dataset -> (allow patterns, provenance)
    "InjongoIntent": (["zul/*", "eng/*"], "human: native-speaker utterances"),
    "afrimgsm": (["data/zul/*", "data/eng/*"], "human translation of benchmark"),
    "afrimmlu": (["data/zul/*", "data/eng/*"], "human translation of benchmark"),
    "afrixnli": (["data/zul/*", "data/eng/*"], "human translation of benchmark"),
    "uhura-arc-easy": (["zu_*.json", "en_*.json"], "human translation of benchmark"),
    "uhura-truthfulqa": (["zu_*.json", "en_*.json"], "human translation of benchmark"),
    "masakhapos": (["zul/*"], "human: native news text with POS tags"),
    "ntrex_african": (["ntrex_african/zul_Latn.tsv"], "human translation of NTREX news (English side: NTREX-128 eng)"),
    "AfrIFact": (["splits/zulu_*"], "gated: fact-checking set"),
    "AfriDocMT": (["data/**/*.csv"], "human translation: health + IT documents, columns am,en,ha,sw,yo,zu"),
    "afriscience_mt": (["corpus/*.parquet", "glossary/*.parquet"], "human translation: science sentences + glossary"),
    "african-ultrachat": (["train/Zulu.jsonl", "test/Zulu.jsonl"], "MACHINE translated chat: not usage evidence"),
    "african-translated-alpaca": (["train/zul.json"], "MACHINE translated instructions: not usage evidence"),
}
GITHUB = {                                   # name -> (url, provenance)
    "mafand/en-zul/train.json": "https://raw.githubusercontent.com/masakhane-io/lafand-mt/main/data/json_files/en-zul/train.json",
    "mafand/en-zul/dev.json": "https://raw.githubusercontent.com/masakhane-io/lafand-mt/main/data/json_files/en-zul/dev.json",
    "mafand/en-zul/test.json": "https://raw.githubusercontent.com/masakhane-io/lafand-mt/main/data/json_files/en-zul/test.json",
    "masakhaner2/zul/train.txt": "https://github.com/masakhane-io/masakhane-ner/raw/main/MasakhaNER2.0/data/zul/train.txt",
    "masakhaner2/zul/dev.txt": "https://github.com/masakhane-io/masakhane-ner/raw/main/MasakhaNER2.0/data/zul/dev.txt",
    "masakhaner2/zul/test.txt": "https://github.com/masakhane-io/masakhane-ner/raw/main/MasakhaNER2.0/data/zul/test.txt",
    "afriqa/zul/train.json": "https://github.com/masakhane-io/afriqa/raw/main/data/queries/zul/queries.afriqa.zul.en.train.json",
    "afriqa/zul/dev.json": "https://github.com/masakhane-io/afriqa/raw/main/data/queries/zul/queries.afriqa.zul.en.dev.json",
    "afriqa/zul/test.json": "https://github.com/masakhane-io/afriqa/raw/main/data/queries/zul/queries.afriqa.zul.en.test.json",
    "masakhaner-x/train/zu.jsonl": "https://raw.githubusercontent.com/masakhane-io/masakhane-ner/main/xtreme-up/MasakhaNER-X/train/zu.jsonl",
    "masakhaner-x/dev/zu.jsonl": "https://raw.githubusercontent.com/masakhane-io/masakhane-ner/main/xtreme-up/MasakhaNER-X/dev/zu.jsonl",
    "masakhaner-x/test/zu.jsonl": "https://raw.githubusercontent.com/masakhane-io/masakhane-ner/main/xtreme-up/MasakhaNER-X/test/zu.jsonl",
}


def size_of(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.is_dir() else (path.stat().st_size if path.is_file() else 0)


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, dict] = {}
    for name, (patterns, why) in HF.items():
        target = ROOT / name
        try:
            snapshot_download(f"masakhane/{name}", repo_type="dataset", allow_patterns=patterns, local_dir=str(target), token=TOKEN)
            manifest[name] = {"source": f"hf:masakhane/{name}", "bytes": size_of(target), "provenance": why, "ok": True}
        except Exception as exc:                                   # noqa: BLE001 - one dataset failing must not stop the rest
            manifest[name] = {"source": f"hf:masakhane/{name}", "ok": False, "error": str(exc)[:200], "provenance": why}
        print(f"{name}: {manifest[name]}", flush=True)
    for rel, url in GITHUB.items():
        target = ROOT / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            with urllib.request.urlopen(url, timeout=120) as r, target.open("wb") as sink:
                sink.write(r.read())
            manifest[rel] = {"source": url, "bytes": target.stat().st_size, "ok": True}
        except Exception as exc:                                   # noqa: BLE001
            target.unlink(missing_ok=True)
            manifest[rel] = {"source": url, "ok": False, "error": str(exc)[:120]}
        print(f"{rel}: {manifest[rel]}", flush=True)
    (ROOT / "MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    ok = [k for k, v in manifest.items() if v["ok"]]
    print(f"\n{len(ok)}/{len(manifest)} fetched, {sum(manifest[k]['bytes'] for k in ok) / 1e6:.1f} MB; failed: {[k for k, v in manifest.items() if not v['ok']]}", flush=True)


if __name__ == "__main__":
    main()
