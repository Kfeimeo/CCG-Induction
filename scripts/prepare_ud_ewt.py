#!/usr/bin/env python3
"""
Preprocess Universal Dependencies English-EWT (UD_English-EWT) `.conllu` files
into the gzipped NAACL/CoNLL format expected by CCG-Induction:
    <idx>\t<word>\t<lemma>\t<coarse_pos>\t<fine_pos>\t<universal_pos>

Or, when `--include-deps` is specified, the 10-column NAACL format (which also
supports direct dependency evaluation via `CCGInduction.evaluation.CoNLLDependencies`):
    <idx>\t<word>\t<lemma>\t<coarse_pos>\t<fine_pos>\t<universal_pos>\t_\t<head>\t<deprel>\t_

By default, if local `.conllu` files are not provided, the script downloads
`en_ewt-ud-{train,dev,test}.conllu` from:
    https://github.com/UniversalDependencies/UD_English-EWT
"""

import argparse
import gzip
import random
import re
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Optional, TextIO, Tuple

UD_EWT_RAW_BASE_URL = (
    "https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/master"
)

DEFAULT_SPLIT_FILES = {
    "train": "en_ewt-ud-train.conllu",
    "dev": "en_ewt-ud-dev.conllu",
    "test": "en_ewt-ud-test.conllu",
}

# Tags defined in src/main/resources/english.pos.map
VALID_PTB_TAGS = {
    "#", ",", "$", ":", "--", "-", ".", "?", "!", ";",
    "``", "''", "`", "'", "-LRB-", "-RRB-", "LRB", "RRB",
    "(", ")", "{", "}", "[", "]", "LQU", "RQU",
    "CC", "CD", "DT", "EX", "FW", "IN", "JJ", "JJR", "JJS",
    "LS", "MD", "NN", "NNS", "NNP", "NNPS", "PDT", "POS",
    "PRP", "PRP$", "RB", "RBR", "RBS", "RP", "SYM", "TO",
    "UH", "VB", "VBD", "VBG", "VBN", "VBP", "VBZ",
    "WDT", "WP", "WP$", "WRB", "SO", "AS",
}

# Punctuation tags in src/main/resources/english.pos.map & Tagset.java
PUNCT_PTB_TAGS = {
    "#", ",", "$", ":", "--", "-", ".", "?", "!", ";",
    "``", "''", "`", "'", "-LRB-", "-RRB-", "LRB", "RRB",
    "(", ")", "{", "}", "[", "]", "LQU", "RQU",
}

# Map UD-EWT extended PTB tags (XPOS) into standard english.pos.map tags
XPOS_FALLBACK = {
    "HYPH": "-",
    "NFP": ".",
    "AFX": "JJ",
    "ADD": "NN",
    "XX": "NN",
    "GW": "NN",
    "BES": "VBZ",
    "HVS": "VBZ",
    "SP": ".",
    "_SP": ".",
    "-LCB-": "-LRB-",
    "-LSB-": "-LRB-",
    "-RCB-": "-RRB-",
    "-RSB-": "-RRB-",
}

# Fallback from UD v2 UPOS -> PTB fine POS when XPOS is "_" or unknown
UPOS_TO_PTB_FALLBACK = {
    "ADJ": "JJ",
    "ADP": "IN",
    "ADV": "RB",
    "AUX": "VB",
    "CCONJ": "CC",
    "DET": "DT",
    "INTJ": "UH",
    "NOUN": "NN",
    "NUM": "CD",
    "PART": "RP",
    "PRON": "PRP",
    "PROPN": "NNP",
    "PUNCT": ".",
    "SCONJ": "IN",
    "SYM": "SYM",
    "VERB": "VB",
    "X": "FW",
}

# Map UD v2 UPOS -> Google/Petrov 12 Universal POS tags used by CCG-Induction
UD_UPOS_TO_PETROV = {
    "ADJ": "ADJ",
    "ADP": "ADP",
    "ADV": "ADV",
    "AUX": "VERB",
    "CCONJ": "CONJ",
    "DET": "DET",
    "INTJ": "X",
    "NOUN": "NOUN",
    "NUM": "NUM",
    "PART": "PRT",
    "PRON": "PRON",
    "PROPN": "NOUN",
    "PUNCT": ".",
    "SCONJ": "ADP",
    "SYM": "X",
    "VERB": "VERB",
    "X": "X",
}

LEFT_BRACKETS = {"(", "[", "{"}
RIGHT_BRACKETS = {")", "]", "}"}
# Characters that CCGcat.parseCat() treats as category syntax if a token is punctuation
CCG_CAT_SYNTAX_CHARS = set("/\\()[]")


def sanitize_token_str(text: str) -> str:
    """Ensure a token/lemma contains no whitespace (Sentence.java splits on \\s+)."""
    cleaned = re.sub(r"\s+", "_", text.strip())
    return cleaned if cleaned else "_"


def normalize_fine_pos(word: str, upos: str, xpos: str) -> str:
    """Normalize UD (word, UPOS, XPOS) into a valid PTB tag from english.pos.map."""
    if word in LEFT_BRACKETS:
        return "-LRB-"
    if word in RIGHT_BRACKETS:
        return "-RRB-"

    if xpos in VALID_PTB_TAGS:
        fine = xpos
    elif xpos in XPOS_FALLBACK:
        fine = XPOS_FALLBACK[xpos]
    elif word in VALID_PTB_TAGS:
        fine = word
    elif upos in UPOS_TO_PTB_FALLBACK:
        fine = UPOS_TO_PTB_FALLBACK[upos]
    else:
        fine = "NN"

    # Normalize raw bracket POS tags to -LRB- / -RRB- as in english.example
    if fine in LEFT_BRACKETS:
        fine = "-LRB-"
    elif fine in RIGHT_BRACKETS:
        fine = "-RRB-"
    return fine


def sanitize_word_for_ccg(word: str, fine_pos: str) -> str:
    """
    When ignorePunctuation=false, CCG-Induction promotes the word form of any
    punctuation token (Tagset.Punct) to a CCGAtomic category name and later
    parses it with CCGcat.parseCat() during Test.
    Sanitize punctuation surface forms containing '/', '\\', '(', ')', '[', ']'.
    """
    word = sanitize_token_str(word)
    if fine_pos in PUNCT_PTB_TAGS:
        if word in LEFT_BRACKETS or fine_pos == "-LRB-":
            return "-LRB-"
        if word in RIGHT_BRACKETS or fine_pos == "-RRB-":
            return "-RRB-"
        if any(ch in CCG_CAT_SYNTAX_CHARS for ch in word):
            if word in {"/", "\\"}:
                return "-"
            return "."
    return word


def to_coarse_tag(fine_tag: str) -> str:
    """Derive 2-char coarse POS tag matching src/main/resources/english.example."""
    return fine_tag[:2] if len(fine_tag) > 2 else fine_tag


def to_universal_tag(upos: str, fine_tag: str) -> str:
    """Map UD v2 UPOS / PTB fine tag to the 12-tag Petrov Universal tagset."""
    if fine_tag in PUNCT_PTB_TAGS:
        return "."
    if upos in UD_UPOS_TO_PETROV:
        return UD_UPOS_TO_PETROV[upos]
    return "X"


def open_text_file(path: Path) -> TextIO:
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "rt", encoding="utf-8", errors="replace")


def download_ud_split(split: str, cache_dir: Path, base_url: str = UD_EWT_RAW_BASE_URL) -> Path:
    """Download `en_ewt-ud-<split>.conllu` if not already cached."""
    filename = DEFAULT_SPLIT_FILES[split]
    target_path = cache_dir / filename
    if target_path.exists() and target_path.stat().st_size > 0:
        print(f"Using cached {split} file: {target_path}")
        return target_path

    cache_dir.mkdir(parents=True, exist_ok=True)
    url = f"{base_url.rstrip('/')}/{filename}"
    print(f"Downloading {url} -> {target_path} ...")
    urllib.request.urlretrieve(url, target_path)
    return target_path


RawToken = Tuple[int, str, str, str, str, int, str]
ProcessedRow = Tuple[int, str, str, str, str, str, int, str]


def iter_conllu_sentences(conllu_path: Path) -> Iterable[List[RawToken]]:
    """
    Yield sentences from a CoNLL-U file.
    Skips comments (`#`), multi-word token ranges (`1-2`), and empty nodes (`1.1`).
    Each token is `(orig_id, form, lemma, upos, xpos, head, deprel)`.
    """
    current: List[RawToken] = []
    with open_text_file(conllu_path) as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                if current:
                    yield current
                    current = []
                continue
            if line.startswith("#"):
                continue

            cols = line.split("\t")
            if len(cols) < 8:
                continue

            token_id_str = cols[0]
            # Skip multiword tokens (e.g. "1-2") and ellipsis empty nodes (e.g. "5.1")
            if "-" in token_id_str or "." in token_id_str:
                continue
            try:
                token_id = int(token_id_str)
            except ValueError:
                continue

            form = cols[1]
            lemma = cols[2]
            upos = cols[3]
            xpos = cols[4]
            try:
                head = int(cols[6]) if cols[6] != "_" else 0
            except ValueError:
                head = 0
            deprel = cols[7] if cols[7] else "_"

            current.append((token_id, form, lemma, upos, xpos, head, deprel))

    if current:
        yield current


def convert_sentence(
    tokens: List[RawToken],
    keep_lemma: bool = False,
) -> List[ProcessedRow]:
    """
    Convert a CoNLL-U sentence into CCG-Induction rows:
        (new_idx, word, lemma, coarse_pos, fine_pos, univ_pos, new_head, deprel)
    Returns an empty list if the sentence has no non-punctuation tokens.
    """
    if not tokens:
        return []

    id_map: Dict[int, int] = {0: 0}
    for new_idx, (orig_id, *_rest) in enumerate(tokens, start=1):
        id_map[orig_id] = new_idx

    rows: List[ProcessedRow] = []
    non_punct_count = 0

    for new_idx, (orig_id, form, raw_lemma, upos, xpos, orig_head, deprel) in enumerate(
        tokens, start=1
    ):
        fine = normalize_fine_pos(form, upos, xpos)
        word = sanitize_word_for_ccg(form, fine)
        coarse = to_coarse_tag(fine)
        univ = to_universal_tag(upos, fine)
        lemma = sanitize_token_str(raw_lemma) if keep_lemma else "_"
        new_head = id_map.get(orig_head, 0)
        clean_deprel = sanitize_token_str(deprel)

        if fine not in PUNCT_PTB_TAGS and univ != ".":
            non_punct_count += 1

        rows.append((new_idx, word, lemma, coarse, fine, univ, new_head, clean_deprel))

    # CCG-Induction requires at least 1 non-punctuation word to build a chart
    if non_punct_count == 0:
        return []
    return rows


def collect_and_filter_sentences(
    conllu_path: Path,
    keep_lemma: bool = False,
    min_len: int = 1,
    max_len: Optional[int] = None,
    max_sentences: Optional[int] = None,
    seed: int = 42,
    shuffle_when_sampling: bool = True,
) -> List[List[ProcessedRow]]:
    """Read, convert, filter by non-punctuation length, and optionally sample sentences."""
    all_sentences: List[List[ProcessedRow]] = []
    for raw_sent in iter_conllu_sentences(conllu_path):
        rows = convert_sentence(raw_sent, keep_lemma=keep_lemma)
        if not rows:
            continue
        len_no_p = sum(1 for r in rows if r[4] not in PUNCT_PTB_TAGS and r[5] != ".")
        if len_no_p < min_len:
            continue
        if max_len is not None and len_no_p > max_len:
            continue
        all_sentences.append(rows)

    if max_sentences is not None and max_sentences > 0 and len(all_sentences) > max_sentences:
        if shuffle_when_sampling:
            rng = random.Random(seed)
            all_sentences = rng.sample(all_sentences, max_sentences)
        else:
            all_sentences = all_sentences[:max_sentences]

    return all_sentences


def write_naacl_gz(
    sentences: List[List[ProcessedRow]],
    output_path: Path,
    include_deps: bool = False,
) -> int:
    """Write preprocessed sentences to a gzipped NAACL file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with gzip.open(output_path, "wt", encoding="utf-8", newline="\n") as out:
        for rows in sentences:
            if not rows:
                continue
            for idx, word, lemma, coarse, fine, univ, head, deprel in rows:
                if include_deps:
                    out.write(
                        f"{idx}\t{word}\t{lemma}\t{coarse}\t{fine}\t{univ}\t_\t{head}\t{deprel}\t_\n"
                    )
                else:
                    out.write(f"{idx}\t{word}\t{lemma}\t{coarse}\t{fine}\t{univ}\n")
            out.write("\n")
            written += 1
    return written


def resolve_split_file(
    split: str,
    explicit_path: Optional[Path],
    input_dir: Optional[Path],
    cache_dir: Path,
    base_url: str,
) -> Path:
    """Locate a split's `.conllu` file locally or download it from GitHub."""
    if explicit_path is not None:
        if not explicit_path.exists():
            raise FileNotFoundError(f"Specified {split} file not found: {explicit_path}")
        return explicit_path

    if input_dir is not None:
        candidates = [
            input_dir / DEFAULT_SPLIT_FILES[split],
            input_dir / f"{DEFAULT_SPLIT_FILES[split]}.gz",
        ]
        for cand in candidates:
            if cand.exists():
                return cand
        raise FileNotFoundError(
            f"Could not find {DEFAULT_SPLIT_FILES[split]} in {input_dir}"
        )

    return download_ud_split(split, cache_dir=cache_dir, base_url=base_url)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preprocess UD_English-EWT (.conllu) into NAACL format for CCG-Induction."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Path to local cloned UD_English-EWT directory containing en_ewt-ud-{train,dev,test}.conllu. "
             "If omitted, downloads directly from GitHub.",
    )
    parser.add_argument("--train-file", type=Path, default=None, help="Explicit path to train .conllu file.")
    parser.add_argument("--dev-file", type=Path, default=None, help="Explicit path to dev .conllu file.")
    parser.add_argument("--test-file", type=Path, default=None, help="Explicit path to test .conllu file.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/ud_ewt"),
        help="Output directory forud_ewt_{train,dev,test}.naacl.gz (default: data/ud_ewt).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/ud_ewt/raw"),
        help="Cache directory when auto-downloading raw .conllu files from GitHub.",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="ud_ewt",
        help="Filename prefix for generated files: <prefix>_{train,dev,test}.naacl.gz.",
    )
    parser.add_argument(
        "--keep-lemma",
        action="store_true",
        help="Keep the gold lemma in column 3 instead of '_'.",
    )
    parser.add_argument(
        "--include-deps",
        action="store_true",
        help="Output 10-column NAACL format with gold HEAD (col 8) and DEPREL (col 9) "
             "for evaluation with CCGInduction.evaluation.CoNLLDependencies.",
    )
    parser.add_argument(
        "--min-len",
        type=int,
        default=1,
        help="Minimum sentence length (excluding punctuation). Default: 1.",
    )
    parser.add_argument(
        "--max-len",
        type=int,
        default=None,
        help="Maximum sentence length (excluding punctuation). Default: None (keep all).",
    )
    parser.add_argument(
        "--num-sentences",
        type=int,
        default=0,
        help="Number of training sentences to sample (0 or negative = full dataset).",
    )
    parser.add_argument(
        "--max-train-sentences",
        type=int,
        default=None,
        help="Optionally sample/limit number of training sentences (0 = full dataset).",
    )
    parser.add_argument(
        "--max-dev-sentences",
        type=int,
        default=None,
        help="Optionally sample/limit number of dev sentences (0 = full dataset).",
    )
    parser.add_argument(
        "--max-test-sentences",
        type=int,
        default=None,
        help="Optionally sample/limit number of test sentences (0 = full dataset).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for subsampling.")
    parser.add_argument(
        "--base-url",
        type=str,
        default=UD_EWT_RAW_BASE_URL,
        help="Base URL for downloading raw UD_English-EWT files.",
    )
    args = parser.parse_args()

    max_train = args.max_train_sentences if args.max_train_sentences is not None else args.num_sentences
    split_configs = [
        ("train", args.train_file, max_train),
        ("dev", args.dev_file, args.max_dev_sentences),
        ("test", args.test_file, args.max_test_sentences),
    ]

    for split_name, explicit_file, max_sents in split_configs:
        conllu_path = resolve_split_file(
            split=split_name,
            explicit_path=explicit_file,
            input_dir=args.input_dir,
            cache_dir=args.cache_dir,
            base_url=args.base_url,
        )
        sentences = collect_and_filter_sentences(
            conllu_path=conllu_path,
            keep_lemma=args.keep_lemma,
            min_len=args.min_len,
            max_len=args.max_len,
            max_sentences=max_sents,
            seed=args.seed,
        )
        out_path = args.out_dir / f"{args.prefix}_{split_name}.naacl.gz"
        n_written = write_naacl_gz(
            sentences=sentences,
            output_path=out_path,
            include_deps=args.include_deps,
        )
        print(f"[{split_name}] Wrote {n_written} sentences -> {out_path}")


if __name__ == "__main__":
    main()
