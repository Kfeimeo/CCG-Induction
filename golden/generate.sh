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
# The small programs: derivations to dependencies and TeX, files to JSON, the lexicon of parses.
echo "== tools"
mkdir -p "$OUT/tools"
convert() {  # NAME AUTO-FILE EXTENSION SETTING...
  local name=$1 source=$2 extension=$3 dir="$WORK/tools.$1"
  shift 3
  mkdir -p "$dir"
  cp "$source" "$dir/in.auto"
  printf 'TAGSET=src/main/resources/english.pos.map\nAUTOFileToConvert=%s\nFolder=%s\n' "$dir/in.auto" "$dir/run" > "$dir/c.properties"
  printf '%s\n' "$@" >> "$dir/c.properties"
  java -cp "$JAR" CCGInduction.ccg.ConvertFromAUTO "$dir/c.properties" > "$dir/log" 2>&1
  cp "$dir/in.auto.$extension" "$OUT/tools/$name.$extension"
}
convert system golden/data/tools/system.auto parg ConvertAUTO=PARG
convert system golden/data/tools/system.auto conll ConvertAUTO=CONLL
convert system golden/data/tools/system.auto tex ConvertAUTO=TEX
convert system_chinese golden/data/tools/system.auto tex ConvertAUTO=TEX TEX_LANGUAGE=chinese
convert trees golden/data/trees.auto tex ConvertAUTO=TEX
to_json() {  # NAME FORMAT FILE
  local dir="$WORK/tools.json.$1"
  mkdir -p "$dir"
  cp "$3" "$dir/in"
  java -cp "$JAR" CCGInduction.data.JSON.JSONFormat "$2" "$dir/in" > "$dir/log" 2>&1
  gzip -dc "$dir/in.json.gz" > "$OUT/tools/$1.json"
}
to_json gold_auto AUTO golden/data/eval/gold.auto
to_json gold_conll NAACL golden/data/eval/gold.conll
to_json tinystories60 NAACL golden/data/tinystories60.naacl
# Tags with as many tokens, and categories of a tag likewise, come in an order that changes from run to run.
java -Dstdout.encoding=UTF-8 -cp "$JAR" CCGInduction.utils.ComputeLexicon golden/data/eval/system.JSON.gz \
  > "$OUT/tools/lexicon.txt" 2> "$WORK/tools.lexicon.log"

mkdir -p "$WORK/tools.newlexicon"
(cd "$WORK/tools.newlexicon" && java -cp "$ROOT/$JAR" CCGInduction.utils.FromModelAndCorpusToLexicon \
  "$ROOT/golden/data/tools/word_categories.txt" "$ROOT/golden/data/eval/tagged.JSON.gz" > out.txt 2> log)
cp "$WORK/tools.newlexicon/out.txt" "$OUT/tools/new_lexicon.out.txt"
gzip -dc "$WORK/tools.newlexicon/NewLexicon.txt.gz" > "$OUT/tools/new_lexicon.txt"

echo "Golden data written to $OUT (scratch files in $WORK)"
