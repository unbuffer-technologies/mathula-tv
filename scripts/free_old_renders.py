"""Free disk: the rendered audio of old agent runs.

    python scripts/free_old_renders.py [--keep 2] [--apply]

Every agent run keeps its ``render`` folder (the dub's audio, 200-600 MB) next to its submission, scorecard and trace.  The render can be made again from the
submission (``dub_render --run <id> --clip <clip>``), so for each clip only the newest ``--keep`` runs keep theirs; the others lose only that folder (the submission,
scorecard, trace and everything else of the run stay).  Without ``--apply`` nothing is deleted: it lists what would go.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


def folder_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def candidates(runs_root: Path, keep: int) -> list[Path]:
    """The render folders to remove: for each clip, all but the ``keep`` most recently written."""
    by_clip: dict[str, list[tuple[float, Path]]] = {}
    for render in runs_root.glob("*/*/r*/render"):
        if render.is_dir():
            by_clip.setdefault(render.parts[-3], []).append((render.stat().st_mtime, render))
    old: list[Path] = []
    for clip, found in by_clip.items():
        found.sort(key=lambda item: item[0], reverse=True)
        old += [path for _, path in found[keep:]]
    return old


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1] / "working" / "experience" / "runs"))
    parser.add_argument("--keep", type=int, default=2)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)
    root = Path(args.root)
    gone = candidates(root, args.keep)
    total = 0
    for path in sorted(gone):
        size = folder_size(path)
        total += size
        print(f"{'removing' if args.apply else 'would remove'} {path.relative_to(root)}  {size / 1e6:.0f} MB")
        if args.apply:
            shutil.rmtree(path)
    print(f"{'freed' if args.apply else 'would free'} {total / 1e9:.2f} GB in {len(gone)} render folder(s); kept the newest {args.keep} per clip")
    return 0


if __name__ == "__main__":
    sys.exit(main())
