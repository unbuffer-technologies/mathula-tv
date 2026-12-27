"""Fetch more isiZulu text (no audio): the English-isiZulu code-switching transcript of the soap-opera corpus, the dsfsi government and glossary sets, and a probe of Lelapa Inkuba-Mono.

    cd ~/mathula-tv && set -a && . ./.env && set +a && ~/venv_data/bin/python scripts/fetch_more_zulu.py [--inkuba]

Research use (the user, 2026-11-10: not commercial, no voice cloning).  Licences, from the cards: SADiLaR soap-opera corpus "research only"; dsfsi vukuzenzele and govza CC BY 4.0;
za-mafoko glossaries NOODL (NWU Lite Obodo Open Data License) and the robotics glossary CC BY-NC-SA 4.0; za-isizulu-siswati-news CC BY-SA 4.0.  Credit lines are kept in
working/resources/CREDITS.md by hand.  The 592 MB audio zip of the soap-opera corpus is NOT fetched, only the transcript XML.  ``--inkuba`` downloads the 1.6 GB Lelapa file (gated).
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.request
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

RES = Path.home() / "mathula-tv" / "working" / "resources"
TOKEN = os.environ.get("HF_TOKEN")
SOAP = "https://repo.sadilar.org/server/api/core/bitstreams/{}/content"
SOAP_FILES = {"balanced_engzul.xml": "fcf955ff-94f9-42d3-97aa-48e45f9b9848", "5lang.xml": "5e950d8f-a55d-45b7-a357-15a73e4368d7",
              "README_data.txt": "2db1e48b-6f8f-4aff-b35f-b0718c6f5740", "Readme.txt": "4c7a97ef-0e32-42cd-9893-0982c189035c", "license.txt": "06253570-ccbd-4240-ac23-e7a2b5c37ec8"}
HF = {
    "dsfsi/vukuzenzele-sentence-aligned": ["*eng*zul*/*", "*zul*eng*/*", "README.md"],
    "dsfsi/govza-sa-cabinet-statements-sentence-aligned": ["*eng*zul*/**", "*zul*eng*/**", "README.md"],
    "dsfsi/vukuzenzele-monolingual": ["zul/*", "README.md"],
    "dsfsi/gov-za-monolingual": ["*"],
    "dsfsi/za-isizulu-siswati-news": ["*"],
    "dsfsi/za-mafoko-statssa": ["*"], "dsfsi/za-mafoko-dsac": ["*"], "dsfsi/za-mafoko-up-glossary": ["*"], "dsfsi/za-mafoko-oertb": ["*"],
    "dsfsi/za-mafoko-unisa-multilingual": ["*"], "dsfsi/za-mafoko-ai-glossary": ["*"], "dsfsi/za-mafoko-unisa-robotics": ["*"],
}


def size_of(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.is_dir() else 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inkuba", action="store_true")
    args = ap.parse_args()
    manifest: dict[str, dict] = {}
    soap = RES / "code_switching" / "soap_opera"
    soap.mkdir(parents=True, exist_ok=True)
    for name, uuid in SOAP_FILES.items():
        try:
            with urllib.request.urlopen(SOAP.format(uuid), timeout=300) as r, (soap / name).open("wb") as sink:
                sink.write(r.read())
            manifest[f"soap_opera/{name}"] = {"ok": True, "bytes": (soap / name).stat().st_size}
        except Exception as exc:                                   # noqa: BLE001
            manifest[f"soap_opera/{name}"] = {"ok": False, "error": str(exc)[:120]}
        print(f"soap_opera/{name}: {manifest[f'soap_opera/{name}']}", flush=True)
    for ds, patterns in HF.items():
        target = RES / "dsfsi" / ds.split("/")[1]
        try:
            snapshot_download(ds, repo_type="dataset", allow_patterns=patterns, local_dir=str(target), token=TOKEN)
            manifest[ds] = {"ok": True, "bytes": size_of(target)}
        except Exception as exc:                                   # noqa: BLE001
            manifest[ds] = {"ok": False, "error": str(exc)[:160]}
        print(f"{ds}: {manifest[ds]}", flush=True)
    probe = "lelapa/Inkuba-Mono"
    target = RES / "lelapa" / "Inkuba-Mono"
    try:
        if args.inkuba:
            hf_hub_download(probe, "zul/data.txt", repo_type="dataset", local_dir=str(target), token=TOKEN)
            manifest[probe] = {"ok": True, "bytes": size_of(target)}
        else:
            hf_hub_download(probe, "README.md", repo_type="dataset", local_dir=str(target), token=TOKEN)
            manifest[probe] = {"ok": True, "access": "README readable (the card, not the data); pass --inkuba to download zul/data.txt"}
    except Exception as exc:                                       # noqa: BLE001
        manifest[probe] = {"ok": False, "error": str(exc)[:200]}
    print(f"{probe}: {manifest[probe]}", flush=True)
    (RES / "MORE_ZULU_MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
