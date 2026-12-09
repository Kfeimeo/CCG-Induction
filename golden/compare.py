#!/usr/bin/env python3
"""Compare two golden-data directories (see golden/README.md).

    golden/compare.py REFERENCE CANDIDATE [--rtol 1e-9] [--atol 1e-9]

Both directories hold one sub-directory per experiment, as written by
golden/generate.sh. The comparison follows the equivalence standard chosen for
the C++ port:

  exact      structure: categories, parse forests (items, rules, back-pointers),
             sentence sets, lexicon, grammar rules
  tolerance  every floating point number (inside/outside scores, likelihoods,
             distribution parameters), relative or absolute
  score only Viterbi test parses: the best score must agree, the tree itself
             may differ because equally scored parses are tie-broken by hash
             and thread order even between two runs of the Java code

Exit status is 0 when the candidate is equivalent to the reference.
"""
import argparse
import gzip
import json
import math
import os
import re
import sys

NUMBER = re.compile(r"^[-+]?(\d+\.\d*|\.\d+|\d+)([eE][-+]?\d+)?$|^-?Infinity$|^NaN$")


class Report:
    def __init__(self, rtol, atol, max_shown):
        self.rtol, self.atol, self.max_shown = rtol, atol, max_shown
        self.failures = 0
        self.shown = 0
        self.max_rel = 0.0
        self.numbers = 0
        self.notes = []

    def fail(self, where, message):
        self.failures += 1
        if self.shown < self.max_shown:
            self.shown += 1
            print(f"  FAIL {where}: {message}")

    def close(self, where, a, b):
        """Numeric comparison with tolerance; records the worst deviation."""
        self.numbers += 1
        if a == b or (math.isnan(a) and math.isnan(b)):
            return
        if math.isinf(a) or math.isinf(b) or math.isnan(a) or math.isnan(b):
            self.fail(where, f"{a!r} != {b!r}")
            return
        diff = abs(a - b)
        rel = diff / max(abs(a), abs(b))
        if diff <= self.atol or rel <= self.rtol:
            self.max_rel = max(self.max_rel, rel)
        else:
            self.fail(where, f"{a!r} != {b!r} (rel {rel:.3g})")


def open_text(path):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "rt", encoding="utf-8")


def compare_json(report, where, a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        if a is not b:
            report.fail(where, f"{a!r} != {b!r}")
    elif isinstance(a, float) or isinstance(b, float):
        if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
            report.fail(where, f"{a!r} != {b!r}")
        else:
            report.close(where, float(a), float(b))
    elif type(a) is not type(b):
        report.fail(where, f"type {type(a).__name__} != {type(b).__name__}")
    elif isinstance(a, dict):
        if a.keys() != b.keys():
            report.fail(where, f"keys {sorted(a.keys() ^ b.keys())} differ")
            return
        for key in a:
            compare_json(report, f"{where}.{key}", a[key], b[key])
    elif isinstance(a, list):
        if len(a) != len(b):
            report.fail(where, f"length {len(a)} != {len(b)}")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            compare_json(report, f"{where}[{i}]", x, y)
    elif a != b:
        report.fail(where, f"{a!r} != {b!r}")


def compare_jsonl(report, name, ref, cand):
    with open_text(ref) as f:
        a = [json.loads(line) for line in f if line.strip()]
    with open_text(cand) as f:
        b = [json.loads(line) for line in f if line.strip()]
    if len(a) != len(b):
        report.fail(name, f"{len(a)} records != {len(b)} records")
        return
    for i, (x, y) in enumerate(zip(a, b)):
        label = f"{name}#{x.get('id', i)}" if isinstance(x, dict) else f"{name}#{i}"
        compare_json(report, label, x, y)


def tokenize(line):
    """Splits a line into (text key, numbers): numbers compare with tolerance."""
    words, numbers = [], []
    for token in line.split():
        if NUMBER.match(token):
            numbers.append(float(token.replace("Infinity", "inf")))
            words.append("#")
        else:
            words.append(token)
    return " ".join(words), numbers


def read_text_records(path):
    """Model printouts group outcome lines under a conditioning header line;
    the header is prepended to each outcome so lines stay meaningful when
    sorted. Returns {text key: sorted list of number tuples}."""
    records = {}
    header = ""
    with open_text(path) as f:
        for raw in f:
            line = raw.rstrip("\n")
            if not line.strip():
                continue
            key, numbers = tokenize(line)
            if not raw[0].isspace():
                header = key
            elif header:
                key = header + " || " + key
                if len(numbers) == 2:
                    # Distribution.print sorts the probability column and the
                    # count column independently, so the count on a line does
                    # not belong to the outcome named on it. Compare the
                    # counts of a context as a sorted list instead.
                    records.setdefault(header + " || <counts>", []).append((numbers[1],))
                    numbers = numbers[:1]
            records.setdefault(key, []).append(tuple(numbers))
    for values in records.values():
        values.sort()
    return records


def compare_text(report, name, ref, cand):
    a, b = read_text_records(ref), read_text_records(cand)
    for key in sorted(a.keys() - b.keys()):
        report.fail(name, f"missing line: {key}")
    for key in sorted(b.keys() - a.keys()):
        report.fail(name, f"unexpected line: {key}")
    for key in a.keys() & b.keys():
        if len(a[key]) != len(b[key]):
            report.fail(name, f"{len(a[key])} != {len(b[key])} occurrences of: {key}")
            continue
        for x, y in zip(a[key], b[key]):
            for u, v in zip(x, y):
                report.close(f"{name}: {key}", u, v)


def compare_pruned_lexicon(report, name, ref, cand):
    """LexiconN.txt.gz of PruneLexicon: "p(category | tag)  category  tag" in
    the order of a hash map."""
    def read(path):
        entries = {}
        with open_text(path) as f:
            for line in f:
                fields = line.split()
                if fields:
                    entries[(fields[1], fields[2])] = float(fields[0])
        return entries
    a, b = read(ref), read(cand)
    for key in sorted(a.keys() - b.keys()):
        report.fail(name, f"missing entry: {key[0]} {key[1]}")
    for key in sorted(b.keys() - a.keys()):
        report.fail(name, f"extra entry: {key[0]} {key[1]}")
    for key in sorted(a.keys() & b.keys()):
        report.close(f"{name}: {key[0]} {key[1]}", a[key], b[key])


def _without_ids(derivation):
    return re.sub(r"_\d+", "", derivation or "")


def _renumbered(derivation):
    """The variables of the indexed categories come from a running counter:
    number them in order of appearance."""
    seen = {}
    return re.sub(r"_(\d+)", lambda m: "_" + str(seen.setdefault(m.group(1), len(seen))), derivation or "")


def compare_test_parses(report, name, ref, cand):
    with open_text(ref) as f:
        a = [json.loads(line) for line in f if line.strip()]
    with open_text(cand) as f:
        b = [json.loads(line) for line in f if line.strip()]
    if len(a) != len(b):
        report.fail(name, f"{len(a)} sentences != {len(b)} sentences")
        return
    different_trees = 0
    for i, (x, y) in enumerate(zip(a, b)):
        where = f"{name}#{i}"
        compare_json(report, where + ".words", x.get("words"), y.get("words"))
        px, py = x.get("synPars") or [], y.get("synPars") or []
        if len(px) != len(py):
            report.fail(where, f"{len(px)} parses != {len(py)} parses")
            continue
        if x.get("parses") != y.get("parses"):
            report.fail(where, f"{x.get('parses')} derivations != {y.get('parses')} derivations")
        # Parses of equal score come in any order, and either side may pick
        # another of them; a derivation both sides have must agree in full.
        by_tree = {_without_ids(p.get("synPar")): p for p in px}
        for k, (p, q) in enumerate(zip(px, py)):
            report.close(f"{where}.synPars[{k}].score", float(p["score"]), float(q["score"]))
            same = by_tree.get(_without_ids(q.get("synPar")))
            if same is None:
                different_trees += 1
                continue
            if _renumbered(same.get("synPar")) != _renumbered(q.get("synPar")):
                report.fail(f"{where}.synPars[{k}]", "indexed categories differ")
            for key in ("depParse", "conllParse"):
                if same.get(key) != q.get(key):
                    report.fail(f"{where}.synPars[{k}].{key}", "dependencies of the same derivation differ")
    if different_trees:
        report.notes.append(f"{name}: {different_trees} equally scored parse(s) differ in tree shape (allowed)")


def list_files(root):
    found = set()
    for base, _, files in os.walk(root):
        for name in files:
            found.add(os.path.relpath(os.path.join(base, name), root))
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference")
    parser.add_argument("candidate")
    parser.add_argument("--rtol", type=float, default=1e-9, help="relative tolerance for numbers")
    parser.add_argument("--atol", type=float, default=1e-9, help="absolute tolerance for numbers")
    parser.add_argument("--only", default="", help="only compare files whose path contains this text")
    parser.add_argument("--allow-missing", action="store_true",
                        help="do not fail when the candidate lacks files (partial ports)")
    parser.add_argument("--max-shown", type=int, default=20, help="failures printed per file")
    args = parser.parse_args()

    ref_files, cand_files = list_files(args.reference), list_files(args.candidate)
    total_failures = 0
    compared = 0
    for rel in sorted(ref_files | cand_files):
        if args.only not in rel:
            continue
        if rel not in cand_files:
            if not args.allow_missing:
                print(f"MISSING {rel}")
                total_failures += 1
            continue
        if rel not in ref_files:
            print(f"EXTRA   {rel}")
            total_failures += 1
            continue
        report = Report(args.rtol, args.atol, args.max_shown)
        ref, cand = os.path.join(args.reference, rel), os.path.join(args.candidate, rel)
        base = os.path.basename(rel)
        if ".jsonl" in base:
            compare_jsonl(report, rel, ref, cand)
        elif ".JSON" in base:
            compare_test_parses(report, rel, ref, cand)
        elif re.fullmatch(r"Lexicon\d+\.txt\.gz", base):
            compare_pruned_lexicon(report, rel, ref, cand)
        else:
            compare_text(report, rel, ref, cand)
        compared += 1
        status = "ok  " if report.failures == 0 else "FAIL"
        detail = f"{report.numbers} numbers, max rel. deviation {report.max_rel:.2e}"
        if report.failures:
            detail += f", {report.failures} failure(s)"
        print(f"{status} {rel}  ({detail})")
        for note in report.notes:
            print(f"     note: {note}")
        total_failures += report.failures

    print(f"\n{compared} file(s) compared, {total_failures} failure(s)")
    return 1 if total_failures or compared == 0 else 0


if __name__ == "__main__":
    sys.exit(main())
