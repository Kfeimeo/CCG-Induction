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
- CCGbank AUTO files (`readAUTO`, AUTO corpora) are not read yet: they need
  the category parser, which arrives with the grammar.
