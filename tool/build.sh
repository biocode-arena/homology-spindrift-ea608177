#!/usr/bin/env bash
# Build Spindrift. Artifacts go to ./bin inside this directory.
# Tries each available C++ compiler in turn (the toolchain g++ first), first
# with a statically linked C++ runtime, then dynamically, until one succeeds.
set -uo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$DIR/bin"
FLAGS="-O3 -std=c++17 -pthread"
for c in ${CXX:-} /opt/nbb-agent-env/bin/g++ g++ c++ clang++; do
  [ -n "$c" ] || continue
  command -v "$c" >/dev/null 2>&1 || continue
  for link in "-static-libstdc++ -static-libgcc" ""; do
    if "$c" $FLAGS $link -o "$DIR/bin/spindrift.tmp" "$DIR/src/spindrift.cpp" 2>"$DIR/bin/build.log"; then
      mv -f "$DIR/bin/spindrift.tmp" "$DIR/bin/spindrift"
      echo "built $DIR/bin/spindrift with $c $link" >&2
      exit 0
    fi
  done
  echo "build.sh: compiler $c failed:" >&2
  head -5 "$DIR/bin/build.log" >&2
done
rm -f "$DIR/bin/spindrift.tmp"
echo "build.sh: no working C++ compiler found" >&2
exit 1
