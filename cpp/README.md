# C++20 port

Work-in-progress port of the Java CCG induction code. The Java sources under
`src/` remain the reference implementation.

## Build and test

Needs CMake 3.24+, Ninja, a C++20 compiler (GCC 13 and Clang 18 are tested)
and zlib. GoogleTest is taken from the system or fetched during configuration.

```sh
cd cpp
cmake --preset release
cmake --build --preset release
ctest --preset release
```

Presets: `release`, `debug`, `asan` (AddressSanitizer + UBSan) and `tsan`
(ThreadSanitizer). All of them treat warnings as errors.

### CMake modules

After configuring, build a single module or program with its dependencies:

```sh
cmake --build --preset release --target ccgi_parser
cmake --build --preset release --target ccgi_eval
```

Use the `ccgi::` targets in a parent project to link individual modules:

```cmake
add_subdirectory(cpp)
target_link_libraries(my_app PRIVATE ccgi::parser)
```

| Target | Provides | Direct module dependencies |
|---|---|---|
| `ccgi::core` | Version, I/O, math, logging and utilities | — |
| `ccgi::config` | Configuration and manual lexicon | core |
| `ccgi::ccg` | Categories and dependency structures | config |
| `ccgi::data` | Corpus formats and token tables | config |
| `ccgi::grammar` | Rules, combinators and induction | ccg, data |
| `ccgi::parser` | Charts, derivations and parsing | grammar |
| `ccgi::learning` | Distributions and counts | config |
| `ccgi::hmm` | Bigram tag induction | grammar, learning |
| `ccgi::models` | Parsing models, K-best and inside-outside backends | parser, learning |
| `ccgi::experiments` | Training regimens | models, hmm |
| `ccgi::evaluation` | Dependency, supertag and tag evaluation | ccg, data |
| `ccgi::conversion` | Format and lexicon tools | parser |

`ccgi::ccgi` provides the complete library. It reuses the object files
compiled for the individual modules. The `ccgi_eval` and `ccgi_tools`
programs link only the dependencies of `evaluation` and `conversion`,
respectively. Training and golden export use `experiments`.

### C++20 parser module

With `CCGI_ENABLE_MODULES=ON`, both `ccgi::parser` and `ccgi::ccgi` provide
the named module `ccgi.parser`. Link either target and enable module scanning
on the importing target (`CXX_SCAN_FOR_MODULES ON`). For example:

```cpp
import ccgi.parser;

bool parsed(const ccgi::parser::Chart& chart) {
  return chart.success();
}
```

The module exports the chart, induction parser, tree and dependency APIs
from the same declarations used by header clients. The chart and induction
implementations import it too. CMake 3.28+ enables it by default for MSVC
19.34+ with Visual Studio or Ninja, and Clang 16+ with Ninja and
`clang-scan-deps`. Use `-DCCGI_ENABLE_MODULES=OFF` for a header-only build
of the interface, including the GCC 13 preset.

`parse_corpus` compacts successful charts after trimming the forest. A direct
call to `Chart::compact()` after `trim_forest` invalidates earlier pointers
and references to cells, items and back pointers. Reacquire them from the
chart after the call.

### GPU

`-DCCGI_ENABLE_CUDA=ON` (with the CUDA toolkit installed) builds the GPU
backend of inside-outside; `ioBackend=cuda` selects it at run time. Without
that option the port has no dependency on CUDA, and `ioBackend=cuda` stops
with an error.

`ioBackend` otherwise chooses among three ways of doing the same sums on the
CPU: `cpu` (the default) runs the batched algorithm of the GPU on the worker
threads, `reference` runs it on one thread as a plain mirror of the kernels,
and `recursive` walks each chart as Java does. `cpu` falls back to
`recursive` for what the batches cannot do (models other than the argument
models).

Floating point follows the `strictfp` Java code: no fast-math and no FMA
contraction (`-ffp-contract=off`).

## Running an experiment

```sh
cpp/build/release/ccgi CONFIG [name=value ...]
```

takes a configuration file of the Java version (and overrides of single
settings) and carries out its `trainingRegimen`; output goes to `Folder`
(`Output.log`, the printouts of grammar, lexicon and model, and
`Test.N.M.JSON.gz` with the K best parses of test file M after the N-th
`Test`). Paths in a configuration are relative to the working directory.
`Save` writes the model with its grammar, tag set and known words to
`saveModelFile` plus a running number; `Load` reads `loadModelFile`. The
format is this program's own: model files of the Java version (Java object
streams) cannot be read. With `source=tagInduction` the regimen trains the
bigram HMM instead (`InduceTags`, `Viterbi`, which writes `tagged.json.gz`,
`LoadLexicon`, `PrintModel`, `Save`, `Load`). `source=supervised` (training
from CCGbank derivations) is not ported, and actions that are not ported
stop the run with a message naming them.

Settings of the grammar that came after the first port:

- `manualLexicon=FILE` names a JSON object of words and their categories
  (`config/function_words.json`). Such a word, in any case, is parsed with
  these categories only; nothing is induced for its tokens, and its
  neighbours are extended against its categories instead of those of its
  tag. The file is read with the configuration, relative to the working
  directory.
- `englishNPSeeds` gives NP to `PRP`, `NNP`, `NNPS` and NP/N to `DT`;
  `englishPPSeeds` gives `IN` PP and PP/NP (PP/N without the NP seeds).
  `englishPhraseSeeds`, the old name, sets both.

## Evaluating

```sh
cpp/build/release/ccgi_eval PARGDependencies  gold=FILE system=FILE [-v -vl -vdl -o -m=MODE -l=N -systFeats]
cpp/build/release/ccgi_eval CoNLLDependencies gold=FILE system=FILE [-o -m=Undirected|Directed|All -l=N]
cpp/build/release/ccgi_eval SupertagAccuracy  gold=FILE system=FILE [-v -o -confusion -removePunct -l=N]
cpp/build/release/ccgi_eval TagEvaluator      system=FILE [-removePunct]
```

are the evaluation programs of the Java version with their arguments; the
system file is a `Test.N.M.JSON.gz` (or `tagged.json.gz` for the tags). They
print what the Java programs print, character for character.

## Other programs

```sh
cpp/build/release/ccgi_tools ConvertFromAUTO CONFIG [name=value ...]
cpp/build/release/ccgi_tools JSONFormat      AUTO|CONLL|NAACL FILE...
cpp/build/release/ccgi_tools ComputeLexicon  FILE
cpp/build/release/ccgi_tools FromModelAndCorpusToLexicon MODEL CORPUS [OUTPUT]
```

- `ConvertFromAUTO` reads the derivations of `AUTOFileToConvert` (AUTO
  format, lines starting with `ID` are skipped) and writes `FILE.parg`,
  `FILE.conll` or `FILE.tex` as `ConvertAUTO` says (`PARG`, `CONLL`, `TEX`;
  before `.gz` when the name has it). The TeX file holds one Beamer frame per
  derivation, drawn with the macros of `ccg.sty`; `TEX_LANGUAGE=chinese`
  sets the words in CJK. The configuration also needs `TAGSET`.
- `JSONFormat` writes `FILE.json.gz` with the sentences of an AUTO, CoNLL
  or NAACL (CoNLL with a universal tag column) file.
- `ComputeLexicon` prints, for every tag and word of the parses in a JSON
  file (at most 25 parses of a sentence), how often it has which category.
- `FromModelAndCorpusToLexicon` turns p(category | word) into a weighted
  lexicon for the clusters of a corpus (`LoadWeightedLexicon` reads it):
  the model has lines of six fields, `_ P:category _ _ w:word probability`,
  the corpus is JSON with a cluster for every word. It writes
  `NewLexicon.txt.gz` (or `OUTPUT`) and prints which clusters hold nouns
  and verbs.

The files are those Java writes, byte for byte.

## Validation

Results are compared with the Java reference data in `../golden`; see
`../golden/README.md` for the format and the equivalence standard.
`ccgi_golden_export CONFIG OUT_DIR` (run from the repository root) writes the
port's results in the layout of the reference data, and
`../golden/check_cpp.sh` compares them. With
`CCGI_EXPORT_IO_BACKEND=recursive` (or `reference`) in the environment the
exporter trains with that backend instead of the default (CTest
`golden.compare.recursive`).

## Speed

A run of `readTrainingFiles, HDPArgumentModel, IOneToken, B3Mod_B2TR_B0Else,
IO, IO, lexicalize, IO, Test` on 2000 training and 300 test sentences of
TinyStories (at most 20 words, 25 EM iterations in all, 4 threads on 4
cores), wall-clock:

| | seconds |
|---|---|
| Java | 120 |
| `ioBackend=recursive` | 69 |
| `ioBackend=cpu` | 26 |

All three end at the same likelihood (nLL 106320.78). Of the 26 s about
10 s are parsing, 8 s encoding the forests (three times: tags, then twice
for words) and 0.2 s each EM iteration; with `recursive` an iteration takes
about 2.3 s.

## What is ported

| Module | Java origin | Notes |
|---|---|---|
| `ccgi/math/log.hpp` | `utils.Math.Log`, `LogDouble`, `Sample.digamma`, `DoubleArray.prod` | log-space arithmetic |
| `ccgi/util/hash.hpp` | `utils.Hash` | 64-bit string hash; ids are identical to the Java ones |
| `ccgi/util/java_text.hpp` | JDK behaviour | `Double.toString`, `String.split`, `trim`, `toLowerCase`, Gson string escaping |
| `ccgi/util/logger.hpp` | `utils.Logger` | an object instead of static state |
| `ccgi/util/thread_pool.hpp` | the executors of `parser.Mapper` and its users | a fixed pool for loops over independent items; `ordered_blocks` reduces in a fixed order |
| `ccgi/io/text_file.hpp` | `utils.TextFile` | plain and gzip text, streaming reader and writer |
| `ccgi/config/configuration.hpp` | `Configuration` | a value type instead of static fields |
| `ccgi/data/tagset.hpp` | `data.Tagset`, `data.POS` | an object; tags are interned ids |
| `ccgi/data/word_table.hpp` | `Grammar.Words`, `Grammar.Lex` | the word half of the grammar's string table |
| `ccgi/data/json_format.hpp` | `data.JSON.*` | Gson-compatible reading and writing |
| `ccgi/data/sentence.hpp`, `sentences.hpp`, `lexical_token.hpp` | `data.Sentence`, `Sentences`, `LexicalToken` | CoNLL-style and JSON corpora |
| `ccgi/ccg/atoms.hpp` | `ccg.CCGAtomic`, the atom constants and punctuation set of `InducedCAT` | a table object; built-in atoms keep the Java ids |
| `ccgi/ccg/category.hpp` | `ccg.InducedCAT`, `ccg.Direction`, string rewrites of `CCGCategoryUtilities` | immutable value type with shared children; hash and so category ids identical to Java |
| `ccgi/ccg/ccgcat.hpp` | `ccg.CCGcat` | feature structures that yield the dependencies of a derivation; a literal port that keeps Java's sharing and in-place updates |
| `ccgi/ccg/dependencies.hpp` | `ccg.HeadWordList`, `DepList`, `DepRel` | linked lists with shared nodes, as in Java |
| `ccgi/grammar/rule.hpp` | `grammar.Rule`, `Unary`, `Binary`, `Rule_Type`, `Rule_Direction`, `valid` | one value struct |
| `ccgi/grammar/normal_form.hpp` | `grammar.NF`, the parsing-power check of the parser | pure functions |
| `ccgi/grammar/grammar.hpp` | `grammar.Grammar` | symbols, lexicon, rules, validity caches, merge; implements `data::GrammarSink` |
| `ccgi/grammar/induction.hpp` | `GrammarInductionUtils`, `GrammarInductionFromTags`, `Experiment.kwords` | induction from tag neighbours, also one token at a time; the choice of the words the lexicalised model knows |
| `ccgi/grammar/combinator.hpp` | rule creation in `parser.InductionParser` | which rule, if any, combines two categories under a parse action |
| `ccgi/parser/chart.hpp` | `parser.Chart`, `CoarseToFineChart`, `Cell`, `ChartItem`, `BackPointer`, `Punctuation` | the packed forest of a sentence in a memory arena of its own (`std::pmr`); span constraints, pruning to what TOP reaches |
| `ccgi/parser/induction_parser.hpp` | `parser.CYKParser`, `InductionParser`, `InductionChart.getLex`, `Grammar.combine` | single-threaded CYK parsing that extends the grammar while training, charts from given derivations (`fromAUTO`); `parse_corpus` is the parse step of the training regimen |
| `ccgi/parser/tree.hpp` | `grammar.Tree` | a derivation read from the AUTO format; CoNLL heads |
| `ccgi/parser/dependencies.hpp` | `Chart.featureStructure`, `CCGdependencies`, `CoNLLdependencies` | feature structures bottom up, then the dependencies they filled |
| `ccgi/data/auto_format.hpp` | AUTO helpers of `CCGCategoryUtilities`, `Sentence(AUTO)` | leaves of a derivation, its sentence; `Sentences` reads AUTO corpora |
| `ccgi/learning/distribution.hpp` | `learning.CondOutcomePair`, `Outcomes`, `Distribution`, `PYDistribution`, `CountsArray` | conditional distributions from expected counts: relative frequencies, and variational Dirichlet / Pitman-Yor process updates around a base distribution |
| `ccgi/models/model.hpp` | `models.Model`, `learning.InsideOutside` | inside and outside scores, expected counts, the EM loop (`inside_outside`) |
| `ccgi/models/argument_model.hpp` | `models.ArgumentModel`, `ArgumentBackPointer` | the argument model with punctuation and lexicalisation |
| `ccgi/models/hdp_argument_model.hpp` | `models.HDPArgumentModel` | its hierarchical version: the model the experiments train |
| `ccgi/models/pcfg_model.hpp` | `models.PCFGModel`, `AAAI12Model` | the two simple models, repaired (see below) |
| `ccgi/models/k_best.hpp` | `ChartItem.populateTopK`, `PointersToTree`, `Chart.viterbi`, `buildAUTORecurse` | the K best derivations of a forest, found lazily; derivations in AUTO format with their dependencies |
| `ccgi/learning/distribution.hpp` (`Distribution::print`), `Model::print`, `print_lexicon` | `Distribution.print`, `Model.print`, `Model.printLexicon` | the text printouts of a run |
| `ccgi/experiments/experiment.hpp`, `tools/ccgi_main.cpp` | `experiments.Experiment`, `UnsupervisedInduction`, `TagInduction`, `Main`, `grammar.TagMapper` | the actions of a training regimen and the `ccgi` program |
| `ccgi/parser/induction_parser.hpp` (`induce_from_trees`) | `grammar.GrammarInductionFromTrees` | new lexical categories from the neighbours in the parses (`ITr`) |
| `ccgi/io/archive.hpp`, `ccgi/models/model_file.hpp` | `Model.writeToDisk`, the `Load` of `Experiment` | a model file: gzip, little-endian, versioned |
| `ccgi/evaluation/evaluation.hpp`, `tools/ccgi_eval.cpp` | `evaluation.*`, `utils.Math.SimpleMath`, `ObjectDoublePair` | dependency, supertag and tag evaluation |
| `ccgi/cuda/forest_batch.hpp` | `learning.cuda.CudaForestEncoder`, `CudaForestBatch` | the forests of many sentences as flat arrays; edges with the same probability and counts share a type |
| `ccgi/cuda/backend.hpp` | `learning.cuda.CudaNativeBridge`, `native/jni_cuda_io.cpp` | where a batch is scored: the GPU (`src/cuda/cuda_io.cu`, the kernels of the Java version unchanged, linked without JNI) or the same passes as loops on the CPU |
| `ccgi/cuda/inside_outside.hpp` | `learning.cuda.CudaInsideOutside`, `CudaTimingStats` | EM over forest batches |
| `ccgi/hmm/bigram_model.hpp` | `hmm.BigramModel`, `BaumWelch`, `Trellis`, `State`, `Viterbi` | tag induction with a bigram HMM |

Deliberate differences from the Java code:

- No global state: the configuration, tag set, word table and logger are
  objects handed to the code that needs them (`data::ReadContext`). The data
  layer reaches the grammar only through the small `data::GrammarSink`
  interface, which removes the package cycle `data` <-> `grammar`.
- `printModelsVerbose` can be set from a configuration file (the Java switch
  compares a lower-cased key with a mixed-case label, so it never matches).
- Blank lines before a sentence are skipped when reading a corpus (Java stops
  with an exception).
- `to_lower` follows `Character.toLowerCase` per code point; the
  context-dependent rule for a word-final Greek sigma is not applied.
- `ComputeLexicon` lists tags with equally many tokens, and equally
  frequent categories of a tag, in the order they first occur. Java's order
  there changes from run to run (eight threads fill a concurrent hash map).
  A line Java cannot read ends one of its threads; here it is skipped.
- `FromModelAndCorpusToLexicon` takes the name of its output as an optional
  third argument, and a category it cannot read (`conj`, punctuation) is
  written without being counted as noun or verb; Java ends there with a
  `NullPointerException` and leaves half a file. Clusters and categories
  come in the order of Java's hash maps for names in ASCII.
- `JSONFormat` names its output after the file without a final `.gz`. Java
  cuts the name at the first `gz` after any character, also inside the
  name of a folder.
- `CCGcat` raises `CCGcatError` where Java throws a runtime exception
  (`conjunction` there ends the process). Its id counters are process-wide
  atomics; only the equality of ids matters. Unused parts of the Java class
  (PropBank fields, lexical probabilities, debug printing, left node raising)
  are dropped.
- Categories are values with immutable shared children, and atoms are small
  ids in a table owned by the grammar (shared by its copies). Java's unused
  `Q` atom and the never-filled type-raising maps are dropped.
- `Grammar` is not synchronised internally (Java uses concurrent maps).
  When several threads parse, each has a copy of the grammar that is merged
  back afterwards, as in Java.
- Charts are kept in memory in corpus order; there is no serialisation to
  disk between passes. A chart owns one arena: items dropped by pruning are
  only released with the chart.
- A chart item does not carry a copy of its category (`iCAT`); the grammar
  is asked. Every back pointer holds its rule by value.
- A model is a `parser::ContextBuilder`: it sees every step of the forests
  that are kept and writes what it generates for a step into the back
  pointer. Without a model the parser uses the base class. There are no
  coarse-to-fine charts: in Java no parser fills the fine chart and every
  model that parses turns `createFine` off, so `CoarseToFineChart` only
  adds the counting of derivations to a chart, which `Chart` does here.
- The K best derivations keep their state beside the chart (Java keeps it
  in the chart items). Parses of equal probability may come in another
  order than in Java, whose order depends on its priority queue.
- `Test` parses all sentences of a test file, then scores them side by
  side and writes them in order; the forests of one file are in memory at
  the same time (Java streams). The sentences are read anew for every
  `Test`, as Java's streaming reader does.
- Threads (`threadCount`) never change a result. Sentences are parsed side
  by side, but the model sees the forests one after the other in corpus
  order (Java gives each thread a copy of the model and merges the copies).
  In EM the counts are summed within fixed blocks (of 16 sentences with
  `recursive`, of 65536 edges of a chunk with `cpu`) and the blocks added in
  order. A run is therefore reproducible bit for bit with any number of
  threads; the results equal Java's up to the rounding of sums taken in
  another order. (`cudaBatchSentences` sets the chunks, and so can change
  the last bits.)
- Inside-outside runs on forest batches by default (`ioBackend=cpu`); Java's
  `cpu` is the walk over the charts, here `recursive`. Parsing keeps what is
  known about pairs of categories in a hash table and looks a cell up once
  per new item.
- The forests of consecutive `IO` actions are encoded once: they are kept
  until another action runs or the model no longer fits them (after
  `lexicalize`).
- The batched inside-outside (`ioBackend=cpu`, `cuda` or `reference`):
  - The model says what the probability of a step is made of
    (`ArgumentModel::factors`) and the encoder records what `count` adds, so
    the encoder knows nothing about the models (Java's repeats their
    formulas). A test holds `factors` to `prob`.
  - An edge type has one list of counts, for the model as it is when the
    forests are encoded; they are encoded again when the model turns from
    tags to words (Java keeps three lists per type and caches the encoding
    with the charts on disk).
  - Types, parameters and count slots are numbered by first use, so a batch
    is the same for any number of encoding threads.
  - Chunks of `cudaBatchSentences` sentences stay on the device while it
    has room and are sent for every pass otherwise. There is no third tier
    that decodes charts from disk, as there are no charts on disk.
  - `ioBackend=reference` is new. It matches the recursive path up to
    rounding and, being loops over flat arrays, takes about half its time on
    one thread; only the encoding uses the thread pool. `cpu` splits the
    nodes of a level, which do not depend on each other, among the threads
    and sums counts as plain numbers rather than logarithms.
  - The GPU path itself is not exercised by the tests: they need no GPU.
    The wrapper around the native interface is tested against a CPU
    implementation of that interface.
- A model file holds what a run needs to go on (atoms, tag set, words,
  grammar, distributions, the state of the model) in a format of its own,
  written field by field; Java serialises its objects.
- `TrimDistributions` stops with a message. In Java it always ends in a
  `NullPointerException` (it looks up the count of a context where only
  counts of outcomes are kept), so there is no behaviour to port. Training
  on the K best parses (`trainK` > 1, `viterbi`) stops likewise: Java's
  throws "Successful with no parses".
- Reading files of an experiment is a little more lenient: lines of the
  type-changing rules that start with `#` are comments (Java means to skip
  them but compares strings by identity, and then fails on the line), and
  lines of a weighted lexicon may start with blanks.
- The evaluation programs are one program with the name of the Java class
  as first argument, and their counts are objects (Java: static maps). They
  keep the quirks that show in the numbers: per-label and per-length
  figures of the oracle above 100, labels with equal counts in the order of
  a Java hash map, percentages rounded half up. Where a Java program ends
  with an exception (sentence counts or lengths that do not fit, a category
  it cannot read, a missing value), this one stops with a message; blank
  lines in a PARG file are skipped.
- Inside and outside scores live in the chart items and are reset at the
  start of each inside pass (Java gets fresh charts from disk every pass).
- A context with its outcome is one small value (`learning::Pair`, at most
  three conditioning variables) and distributions are ordered maps.
- Whether a model is lexicalised is a member of the model, not static state.
- Distributions are not printed yet (`Folder/*.p_*.gz`), and nothing writes
  the vocabulary file of the known words.
- When the known words are chosen by their share of the tokens (`lexFreq`
  below 1), equally frequent words are taken in the order of their ids; Java
  takes them in the order of a hash table.
- `PCFGModel` and `AAAI12Model` throw a `NullPointerException` in Java as
  soon as they are used: the PCFG reads the right child of unary rules; the
  other model never registers its emission distribution, and it builds the
  contexts of head and sister by the head of the rule but scores them by the
  type of the step. The port gives unary rules the right child -1, registers
  the emission distribution and uses the type throughout. There is no Java
  output to compare these two with; their tests check the properties of EM.
- The HMM for tag induction takes the seed of its random start as an
  argument (Java seeds from the clock), and `viterbi()` only sets the induced
  tags: writing the tagged corpus comes with the experiment drivers.
