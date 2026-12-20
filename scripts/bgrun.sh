#!/bin/bash
# bgrun.sh NAME COMMAND...   start COMMAND detached and return at once.
#   log:   working/scratch/NAME.log     (stdout + stderr; its last line is "DONE exit=<code>", so a watcher can wait for ^DONE)
#   state: working/scratch/NAME.state   "running <pid>" while it runs, then "exit <code>"
# working/scratch is under the repo (git-ignored) and survives a reboot, unlike /tmp, which is a RAM disk.
# bgrun.sh --status NAME   print the state and the last 5 log lines.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIR="$ROOT/working/scratch"
mkdir -p "$DIR"
if [ "${1:-}" = "--status" ]; then
  n="${2:?name}"
  echo "state: $(cat "$DIR/$n.state" 2>/dev/null || echo none)"
  tail -5 "$DIR/$n.log" 2>/dev/null
  exit 0
fi
NAME="${1:?usage: bgrun.sh NAME COMMAND...}"; shift
[ $# -gt 0 ] || { echo "usage: bgrun.sh NAME COMMAND..." >&2; exit 2; }
if grep -q '^running' "$DIR/$NAME.state" 2>/dev/null && kill -0 "$(awk '{print $2}' "$DIR/$NAME.state")" 2>/dev/null; then
  echo "already running: $NAME ($(cat "$DIR/$NAME.state"))" >&2; exit 3
fi
rm -f "$DIR/$NAME.log" "$DIR/$NAME.state"
cd "$ROOT"
setsid nohup bash -c '
  dir=$1; name=$2; shift 2
  echo "running $$" > "$dir/$name.state"
  "$@" > "$dir/$name.log" 2>&1
  code=$?
  echo "DONE exit=$code" >> "$dir/$name.log"
  echo "exit $code" > "$dir/$name.state"
' _ "$DIR" "$NAME" "$@" > /dev/null 2>&1 < /dev/null &
echo "started $NAME; log $DIR/$NAME.log"
