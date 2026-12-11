#!/usr/bin/env bash
# Runs the C++ exporter on every golden configuration and compares what it
# writes with the Java reference data.
#
#   golden/check_cpp.sh path/to/ccgi_golden_export [REFERENCE_DIR]
#
# Files the port cannot produce yet are skipped, so this passes as soon as
# everything that is written is equivalent to the reference.
set -euo pipefail

EXPORTER="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
REFERENCE="${2:-golden/reference}"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/ccg-golden-cpp.XXXXXX")"
for config in golden/configs/*.properties; do
  name="$(basename "$config" .properties)"
  "$EXPORTER" "$config" "$WORK/$name"
done
python3 golden/compare.py "$REFERENCE" "$WORK" --allow-missing
