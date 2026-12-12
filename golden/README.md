# Golden data

Reference results produced by the Java implementation. The C++ port in `cpp/`
is validated against them.

## Contents

`reference/NAME/` holds one experiment per `configs/NAME.properties`:

| File | Content |
|---|---|
| `Settings.properties` | the settings as echoed by the run; the output folder is replaced by `RUN_FOLDER` |
| `sentences.jsonl.gz` | the training sentences as read: every token with its normalised word, 64-bit word id, lemma and tags, plus the per-sentence flags |
| `tagset.txt` | the tag set after reading the corpus (`Tagset.serialize()`) |
| `categories.jsonl.gz` | every category of the final grammar with its id and structural properties |
| `grammar.N.ACTION.jsonl.gz` | lexicon and rules of the grammar after model initialisation, after each induction step (`I`, `IOneToken`) and after each parse action (parsing adds rules and marks the ones it used as valid), as sorted lines |
| `combine.jsonl.gz` | for each of the eight parse actions, every ordered pair of final-grammar categories that combines: rule type, parent, arity, head, and the same triple read as a treebank production (`supervised`); `FAILED` where the parser gives up |
| `forest.N.ACTION.jsonl.gz` | packed parse forest of each training sentence after parse action `ACTION` (step `N` of the training regimen): the items TOP reaches, sorted, each with its back pointers; `id` is always 0 because the charts went through Java serialisation, so the lines are in text order |
| `io.N.init.jsonl.gz` | the same forests with sentence likelihood and inside/outside scores, right after model initialisation |
| `io.N.jsonl.gz` | likewise, after Inside-Outside step `N` has converged |
| `nll.jsonl.gz` | corpus log-likelihood of every EM iteration, full precision |
| `run/` | the usual experiment output: grammar, lexicon, distributions, test parses |

| Set | Corpus | Regimen |
|---|---|---|
| `sample` | `src/main/resources/english.example` (6 sentences, 4 parse) | `I,I,B2Mod,IO,Test,lexicalize,IO,Test` |
| `sample_argument` | the same corpus, with the plain `ArgumentModel` and `uniformPrior=true` (the model starts from counts of the forests) | `I,I,B2Mod,IO,lexicalize,IO` |
| `sample_prune` | the same corpus | `I,ITr,B2Mod,IO,PruneLexicon,B2Mod,IO,Test`: induction from the parses, and a lexicon pruned by conditional probability |
| `sample_lexicon` | the same corpus, with the lexicon `data/sample.lexicon.txt` and the type-changing rules `data/sample.typechanging.txt` | `readTypeChanging,LoadLexicon,B2Mod,LoadWeightedLexicon,IO,Test` |
| `sample_remap` | the same corpus, with the clusters `data/sample.clusters.txt` | `I,I,B2Mod,IO,RemapTags,IO,Test`: the tags are replaced by clusters; the distributions after the remapping are in `run/remap.*` |
| `tinystories60` | `data/tinystories60.naacl`, the first 60 sentences of 4-12 tokens from the TinyStories validation file | `IOneToken,B3Mod_B2TR_B0Else,IO,IO,IO,lexicalize,IO,Test` |
| `tinystories60_manual` | the same sentences with `manualLexicon=config/function_words.json` (function words with given categories), `englishNPSeeds=true` and type raising | as `tinystories60` |
| `sample_manual` | `english.example` with the manual lexicon `data/sample.manual.json` and `englishPPSeeds=true` without the NP seeds | `I,ITr,B2Mod,IO,Test,lexicalize,IO,Test` |

`reference/static/` holds building blocks that do not depend on an experiment
(exporter: `CCGInduction.experiments.GoldenStatic`):

| File | Content |
|---|---|
| `math.jsonl.gz` | log-space arithmetic (`Log.add/div/mul/subtract/sum/equal/One`, `LogDouble`, `DoubleArray.prod`, `Sample.digamma`) on a grid of edge cases and random arguments; `MathException` where Java throws |
| `hash.jsonl.gz` | the 64-bit string hash that serves as word and category id |
| `doubles.jsonl.gz` | bit patterns and their `Double.toString` rendering |
| `json.jsonl.gz` | the JSON sentence format: read-write round trips and the CoNLL conversion of `english.example` |
| `cats.jsonl.gz` | category strings: parsing (`InducedCAT.valueOf`) with hash and properties, the string rewrites of `CCGCategoryUtilities`, and all pairwise equalities and generalised compositions |
| `nf.jsonl.gz` | complete truth tables of the unary and binary normal-form constraints (`NF`) for every normal form, rule type and arity 0-3 |
| `ccgcat.jsonl.gz` | derivation steps on `CCGcat` feature structures (the scripts of `CCGcatTest`, coordination under every CoNLL dependency style, random steps): operation, arguments, and a full dump of the result and of the arguments afterwards, shared objects included |
| `trees.jsonl.gz` | derivations in AUTO format (`golden/data/trees.auto`: those of `ChartTest` and `TreeTest` plus parses the golden experiments produced), read one after the other into one grammar: the tree with spans, heads and rules, its CCG dependencies, its CoNLL dependencies under each convention for coordination, and the chart a supervised parse makes of it |

`reference/eval/NAME.txt` is what the Java evaluation programs print for the
cases of `eval_cases.txt` (name, program, arguments). Their input files in
`data/eval` are made by `make_eval_data.py` from the test parses of
`tinystories60`: the first parse of a sentence as the system's, the last of
its four as the gold standard, in the JSON, PARG, AUTO and CoNLL formats,
with and without CCGbank features, and a file with clusters for the tag
evaluation. The port must print the same text (`EvaluationTest` in
`cpp/tests`).

`reference/tools` is what the small programs write: `ConvertFromAUTO` for
`data/tools/system.auto` (the system parses above, as dependencies and as
TeX, also with `TEX_LANGUAGE=chinese`) and for `data/trees.auto` (TeX),
`JSONFormat` for `data/eval/gold.auto`, `data/eval/gold.conll` and
`data/tinystories60.naacl`, and `ComputeLexicon` for
`data/eval/system.JSON.gz`. The port must write the same bytes (`tools_test`
in `cpp/tests`), except for the lexicon: Java prints tags and categories of
equal frequency in an order that changes from run to run, so its blocks are
compared as sets. `new_lexicon.txt` and `new_lexicon.out.txt` are what
`FromModelAndCorpusToLexicon` writes and prints for
`data/tools/word_categories.txt` (p(category | word) counted from the system
parses, without the categories of punctuation and conjunctions, which the
Java program cannot read) and `data/eval/tagged.JSON.gz`.

Forest records are canonical: sentences are ordered by id, items by
(span length, start, category, type, arity, punctuation) and back-pointers by
rule and child index (`l`, `r` index into `items`). All scores are natural
logarithms. Each production owns a private copy of its `LEX` leaf in Java;
the export merges those copies into one item and gives it no `beta`.

## Regenerating

```sh
golden/generate.sh                 # rewrites golden/reference
golden/generate.sh /tmp/candidate  # writes elsewhere, e.g. to compare
```

Needs a JDK and Maven. The exporter is
`CCGInduction.experiments.GoldenExport`; it runs an experiment exactly like
`Main` and dumps the extra files.

## Comparing

```sh
golden/compare.py golden/reference /tmp/candidate
```

The equivalence standard:

- **exact** for structure: categories, forests, rules, lexicon, sentence sets;
- **tolerance** for every number (default relative or absolute `1e-9`);
- **score** for Viterbi test parses. Many parses tie on score and Java
  breaks ties by hash and thread order, so the tree differs between two Java
  runs while the score agrees. A derivation that both sides give for a
  sentence must agree in full: its indexed categories (up to the numbering
  of their variables) and its CCG and CoNLL dependencies.

The pruned lexicon of `PruneLexicon` (`run/LexiconN.txt.gz`) is compared
entry by entry (category and tag), not line by line: Java writes it in the
order of a hash map.

Two independent Java runs differ by at most about `1e-10` relative (order of
floating point summation), and their forests are identical, so the default
tolerance leaves two orders of magnitude of headroom. Use `--only TEXT` and
`--allow-missing` to check a partial port.

## Checking the C++ port

```sh
golden/check_cpp.sh cpp/build/release/ccgi_golden_export
```

runs the C++ exporter on every configuration and compares what it writes
with the reference; files the port does not produce yet are skipped. It is
also registered as the CTest test `golden.compare`. The unit tests in
`cpp/tests` read the reference files directly as well.

The distribution printouts in `run/` sort their probability column and their
count column independently, so a count does not belong to the outcome printed
on its line; the comparison treats the counts of a context as a sorted list.
