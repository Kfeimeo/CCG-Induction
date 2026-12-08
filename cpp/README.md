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

Floating point follows the `strictfp` Java code: no fast-math and no FMA
contraction (`-ffp-contract=off`).

## Validation

Results are compared with the Java reference data in `../golden`; see
`../golden/README.md` for the format and the equivalence standard.
`ccgi_golden_export CONFIG OUT_DIR` (run from the repository root) writes the
port's results in the layout of the reference data, and
`../golden/check_cpp.sh` compares them.

## What is ported

| Module | Java origin | Notes |
|---|---|---|
| `ccgi/math/log.hpp` | `utils.Math.Log`, `LogDouble`, `Sample.digamma`, `DoubleArray.prod` | log-space arithmetic |
| `ccgi/util/hash.hpp` | `utils.Hash` | 64-bit string hash; ids are identical to the Java ones |
| `ccgi/util/java_text.hpp` | JDK behaviour | `Double.toString`, `String.split`, `trim`, `toLowerCase`, Gson string escaping |
| `ccgi/util/logger.hpp` | `utils.Logger` | an object instead of static state |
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
| `ccgi/grammar/induction.hpp` | `GrammarInductionUtils`, `GrammarInductionFromTags` | induction from tag neighbours, also one token at a time |
| `ccgi/grammar/combinator.hpp` | rule creation in `parser.InductionParser` | which rule, if any, combines two categories under a parse action |
| `ccgi/parser/chart.hpp` | `parser.Chart`, `CoarseToFineChart`, `Cell`, `ChartItem`, `BackPointer`, `Punctuation` | the packed forest of a sentence in a memory arena of its own (`std::pmr`); span constraints, pruning to what TOP reaches |
| `ccgi/parser/induction_parser.hpp` | `parser.CYKParser`, `InductionParser`, `InductionChart.getLex`, `Grammar.combine` | single-threaded CYK parsing that extends the grammar while training, charts from given derivations (`fromAUTO`); `parse_corpus` is the parse step of the training regimen |
| `ccgi/parser/tree.hpp` | `grammar.Tree` | a derivation read from the AUTO format; CoNLL heads |
| `ccgi/parser/dependencies.hpp` | `Chart.featureStructure`, `CCGdependencies`, `CoNLLdependencies` | feature structures bottom up, then the dependencies they filled |
| `ccgi/data/auto_format.hpp` | AUTO helpers of `CCGCategoryUtilities`, `Sentence(AUTO)` | leaves of a derivation, its sentence; `Sentences` reads AUTO corpora |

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
- Trees are read from derivations only; trees of the best parses of a chart,
  and writing derivations as AUTO or TeX (`ConvertFromAUTO`), need the
  model's probabilities and come with it.
- `CCGcat` raises `CCGcatError` where Java throws a runtime exception
  (`conjunction` there ends the process). Its id counters are process-wide
  atomics; only the equality of ids matters. Unused parts of the Java class
  (PropBank fields, lexical probabilities, debug printing, left node raising)
  are dropped.
- Categories are values with immutable shared children, and atoms are small
  ids in a table owned by the grammar (shared by its copies). Java's unused
  `Q` atom and the never-filled type-raising maps are dropped.
- `Grammar` is not synchronised internally. Java uses concurrent maps; the
  locking scheme is decided together with the parallel parser.
- Charts are kept in memory in corpus order; there is no serialisation to
  disk between passes. A chart owns one arena: items dropped by pruning are
  only released with the chart.
- A chart item does not carry a copy of its category (`iCAT`); the grammar
  is asked. Every back pointer holds its rule by value.
- The parser has no model yet: `ContextBuilder` stands in for the hooks of
  `Model` with the behaviour of the base class. Inside/outside scores, the
  k best derivations and coarse-to-fine charts come with the models.
- Parsing is single-threaded and works on the grammar directly (Java gives
  each thread a copy and merges them afterwards).
