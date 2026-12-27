"""Read ONLY the transcript columns of the isiZulu part of African Next Voices (dsfsi-anv/za-african-next-voices) into one JSONL file: no audio is downloaded.

    cd ~/mathula-tv && set -a && . ./.env && set +a && ~/venv_data/bin/python scripts/fetch_anv_text.py [--workers 4]

Each Zulu parquet file holds ~240 recordings with their audio bytes (up to 1.5 GB a file); the Hub serves byte ranges, so reading the footer and four small columns costs about 2 seconds and
0.07 MB a file.  Output: working/resources/spoken/anv_zul.jsonl, one line per recording: {file, split, domain, transcript, duration}.  The dataset is gated (the token's account accepted
the terms); the transcripts are human-made spoken isiZulu with the speaker's code-switching written down ("i-credit score", "one thousand two hundred").
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem

DATASET = "dsfsi-anv/za-african-next-voices"
OUT = Path.home() / "mathula-tv" / "working" / "resources" / "spoken" / "anv_zul.jsonl"
COLUMNS = ("language", "split", "domain", "transcript", "duration")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--language-prefix", default="zul/")
    args = ap.parse_args()
    token = os.environ["HF_TOKEN"]
    files = sorted(f for f in HfApi(token=token).list_repo_files(DATASET, repo_type="dataset") if f.startswith(args.language_prefix) and f.endswith(".parquet"))
    print(f"{len(files)} files", flush=True)
    fs = HfFileSystem(token=token)

    def one(name: str) -> tuple[str, list[dict], str]:
        for attempt in range(3):
            try:
                with fs.open(f"datasets/{DATASET}/{name}", "rb") as handle:
                    pf = pq.ParquetFile(handle)
                    cols = [c for c in COLUMNS if c in pf.schema_arrow.names]
                    rows = pf.read(columns=cols).to_pylist()
                return name, [{"file": name, **{k: r.get(k) for k in cols}} for r in rows], ""
            except Exception as exc:                                   # noqa: BLE001 - bounded: three tries per file
                err = str(exc)[:120]
                time.sleep(5 * (attempt + 1))
        return name, [], err

    OUT.parent.mkdir(parents=True, exist_ok=True)
    started, total, failed = time.time(), 0, []
    with OUT.open("w", encoding="utf-8") as sink, ThreadPoolExecutor(args.workers) as pool:
        for n, (name, rows, err) in enumerate(pool.map(one, files), 1):
            if err:
                failed.append((name, err))
            for row in rows:
                sink.write(json.dumps(row, ensure_ascii=False) + "\n")
            total += len(rows)
            if n % 20 == 0 or n == len(files):
                print(f"{n}/{len(files)} files, {total} recordings, {time.time() - started:.0f} s", flush=True)
    print(f"done: {total} recordings -> {OUT}; failed files: {failed or 'none'}", flush=True)


if __name__ == "__main__":
    main()
