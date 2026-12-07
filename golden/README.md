# Golden data

Reference results produced by the Java implementation. The C++ port in `cpp/`
is validated against them.

## Contents

`reference/NAME/` holds one experiment per `configs/NAME.properties`:

| File | Content |
|---|---|
| `categories.jsonl.gz` | every category of the final grammar with its structural properties |
| `forest.N.ACTION.jsonl.gz` | packed parse forest of each training sentence after parse action `ACTION` (step `N` of the training regimen) |
| `io.N.init.jsonl.gz` | the same forests with sentence likelihood and inside/outside scores, right after model initialisation |
| `io.N.jsonl.gz` | likewise, after Inside-Outside step `N` has converged |
| `nll.jsonl.gz` | corpus log-likelihood of every EM iteration, full precision |
| `run/` | the usual experiment output: grammar, lexicon, distributions, test parses |

| Set | Corpus | Regimen |
|---|---|---|
| `sample` | `src/main/resources/english.example` (6 sentences, 4 parse) | `I,I,B2Mod,IO,Test,lexicalize,IO,Test` |
| `tinystories60` | `data/tinystories60.naacl`, the first 60 sentences of 4-12 tokens from the TinyStories validation file | `IOneToken,B3Mod_B2TR_B0Else,IO,IO,IO,lexicalize,IO,Test` |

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
- **score only** for Viterbi test parses. Many parses tie on score and Java
  breaks ties by hash and thread order, so the tree differs between two Java
  runs while the score agrees.

Two independent Java runs differ by at most about `1e-10` relative (order of
floating point summation), and their forests are identical, so the default
tolerance leaves two orders of magnitude of headroom. Use `--only TEXT` and
`--allow-missing` to check a partial port.

The distribution printouts in `run/` sort their probability column and their
count column independently, so a count does not belong to the outcome printed
on its line; the comparison treats the counts of a context as a sorted list.
