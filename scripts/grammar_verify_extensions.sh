#!/bin/bash
# Run the ZulMorph check of the verb-extension builder (ZulMorph lives in its own venv; its foma binding needs libfoma preloaded).
export LD_LIBRARY_PATH=$HOME/sadilar/libfoma/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
export LD_PRELOAD=$HOME/sadilar/libfoma/usr/lib/x86_64-linux-gnu/libfoma.so.0
HERE="$(cd "$(dirname "$0")" && pwd)"
exec ~/sadilar/venv_zulmorph/bin/python "$HERE/grammar_verify_extensions.py" "$@"
