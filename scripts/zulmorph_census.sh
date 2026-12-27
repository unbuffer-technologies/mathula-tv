#!/bin/bash
# ZulMorph census of real isiZulu news (run on the server). Usage: zulmorph_census.sh [lines] [types]
# ZulMorph lives in its own venv; its foma binding needs the extracted libfoma preloaded (the main venv has neither).
# Output: working/grammar/census.json (tag and morpheme counts, unparsed words), census_analyses.json, census_results.tsv
export LD_LIBRARY_PATH=$HOME/sadilar/libfoma/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
export LD_PRELOAD=$HOME/sadilar/libfoma/usr/lib/x86_64-linux-gnu/libfoma.so.0
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$HERE/../night"
~/sadilar/venv_zulmorph/bin/python "$HERE/zulmorph_census.py" "$@" > "$HERE/../night/grammar_census.log" 2>&1
echo "exit $?" >> "$HERE/../night/grammar_census.log"
