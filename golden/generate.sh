#!/usr/bin/env bash
# Regenerates the Java reference ("golden") data used to validate the C++ port.
#
#   golden/generate.sh [OUT_DIR]        # default: golden/reference
#
# For every golden/configs/NAME.properties this runs the Java exporter
# (CCGInduction.experiments.GoldenExport) and stores the result in
# OUT_DIR/NAME. Run it from anywhere; paths in the configs are relative to
# the repository root.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
OUT="${1:-golden/reference}"
JAR=target/CCGInduction-1.0-jar-with-dependencies.jar

if [[ "${GOLDEN_SKIP_BUILD:-0}" != 1 ]]; then
  mvn -q -B package -DskipTests
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/ccg-golden.XXXXXX")"
for config in golden/configs/*.properties; do
  name="$(basename "$config" .properties)"
  echo "== $name"
  java -cp "$JAR" CCGInduction.experiments.GoldenExport "$config" "$WORK/$name" > "$WORK/$name.log" 2>&1 \
    || { tail -n 30 "$WORK/$name.log"; echo "export failed, full log: $WORK/$name.log" >&2; exit 1; }

  dest="$OUT/$name"
  mkdir -p "$dest/run"
  for f in "$WORK/$name"/*.jsonl; do
    gzip -9 -n -c "$f" > "$dest/$(basename "$f").gz"
  done
  # Human readable experiment output: grammar, lexicon, distributions, test parses.
  cp "$WORK/$name"/run/*.gz "$dest/run/"
  cp "$WORK/$name/tagset.txt" "$dest/"
  # The settings echo the output folder, which is a scratch path: normalise it.
  sed -E 's|^Folder=[^ ]*|Folder=RUN_FOLDER|' "$WORK/$name/run/Settings.properties" > "$dest/Settings.properties"
done

# Experiment independent building blocks: log arithmetic, hashing, formats.
echo "== static"
java -cp "$JAR" CCGInduction.experiments.GoldenExport --static "$WORK/static" > "$WORK/static.log" 2>&1 \
  || { tail -n 30 "$WORK/static.log"; echo "export failed, full log: $WORK/static.log" >&2; exit 1; }
mkdir -p "$OUT/static"
for f in "$WORK/static"/*.jsonl; do
  gzip -9 -n -c "$f" > "$OUT/static/$(basename "$f").gz"
done

# The evaluation programs on the files of golden/data/eval.
echo "== eval"
mkdir -p "$OUT/eval"
grep -v '^#' golden/eval_cases.txt | while read -r name program arguments; do
  [[ -n "$name" ]] || continue
  # shellcheck disable=SC2086
  java -cp "$JAR" "CCGInduction.evaluation.$program" $arguments > "$OUT/eval/$name.txt" 2> "$WORK/eval.$name.log" || true
done
echo "Golden data written to $OUT (scratch files in $WORK)"
