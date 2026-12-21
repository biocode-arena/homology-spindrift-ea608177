#!/usr/bin/env bash
# Spindrift entry point: run.sh <queries.faa> <db.faa> <out.tsv> <threads> [key=value ...]
set -euo pipefail
if [ "$#" -lt 3 ]; then
  echo "usage: run.sh <queries.faa> <db.faa> <out.tsv> <threads>" >&2
  exit 2
fi
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="$DIR/bin/spindrift"
# Runtime libraries of the toolchain, in case the binary was linked dynamically.
if [ -d /opt/nbb-agent-env/lib ]; then
  export LD_LIBRARY_PATH="/opt/nbb-agent-env/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
if [ ! -x "$BIN" ]; then
  "$DIR/build.sh" >&2
fi
QUERIES="$1"
DB="$2"
OUT="$3"
THREADS="${4:-1}"
if [ "$#" -ge 4 ]; then shift 4; else shift "$#"; fi
exec "$BIN" "$QUERIES" "$DB" "$OUT" "$THREADS" "$@"
