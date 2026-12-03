#!/usr/bin/env python3
"""
Sample sentences from the TinyStories dataset and preprocess them into the
6-column NAACL/CoNLL format expected by CCG-Induction:
    <idx>\t<word>\t_\t<coarse_pos>\t<fine_pos>\t<universal_pos>

Outputs gzipped files into `data/` matching `config/Config.TinyStories.properties`:
    data/tinystories_train.naacl.gz
    data/tinystories_val.naacl.gz
"""

import argparse
import gzip
import json
import os
import random
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import nltk
from nltk.tag.mapping import map_tag

# Tags present in src/main/resources/english.pos.map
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

TAG_FALLBACK = {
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
}


def ensure_nltk_resources() -> None:
    """Download required NLTK tokenizers, tagger, and universal tagset if missing."""
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
        ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
        ("taggers/universal_tagset", "universal_tagset"),
    ]
    for path, name in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)


def iter_stories_from_file(input_path: Path) -> Iterable[str]:
    """Yield story texts from a .txt, .jsonl, .json, or .parquet file."""
    suffix = input_path.suffix.lower()
    if suffix == ".gz":
        inner_suffix = Path(input_path.stem).suffix.lower()
        opener = lambda p: gzip.open(p, "rt", encoding="utf-8", errors="replace")
    else:
        inner_suffix = suffix
        opener = lambda p: open(p, "rt", encoding="utf-8", errors="replace")

    if inner_suffix == ".txt":
        with opener(input_path) as f:
            buffer: List[str] = []
            for line in f:
                if "<|endoftext|>" in line:
                    part = line.replace("<|endoftext|>", "").strip()
                    if part:
                        buffer.append(part)
                    if buffer:
                        yield " ".join(buffer)
                        buffer.clear()
                else:
                    stripped = line.strip()
                    if stripped:
                        buffer.append(stripped)
            if buffer:
                yield " ".join(buffer)
    elif inner_suffix == ".jsonl":
        with opener(input_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                text = obj.get("text") or obj.get("story") or ""
                if text:
                    yield text
    elif inner_suffix == ".json":
        with opener(input_path) as f:
            data = json.load(f)
            for obj in data:
                text = obj["text"] if isinstance(obj, dict) else str(obj)
                if text:
                    yield text
    elif inner_suffix == ".parquet":
        import pandas as pd  # optional dependency only when reading parquet
        df = pd.read_parquet(input_path)
        col = "text" if "text" in df.columns else df.columns[0]
        for text in df[col].dropna():
            yield str(text)
    else:
        raise ValueError(f"Unsupported input file format: {input_path}")


def iter_stories_from_hf(split: str = "train") -> Iterable[str]:
    """Stream TinyStories directly from HuggingFace datasets."""
    from datasets import load_dataset
    ds = load_dataset("roneneldan/TinyStories", split=split, streaming=True)
    for row in ds:
        text = row.get("text", "")
        if text:
            yield text


def normalize_tag(token: str, raw_tag: str) -> str:
    """Map any non-standard POS tag into VALID_PTB_TAGS."""
    if raw_tag in VALID_PTB_TAGS:
        return raw_tag
    if raw_tag in TAG_FALLBACK:
        return TAG_FALLBACK[raw_tag]
    if token in VALID_PTB_TAGS:
        return token
    return "NN"


def to_coarse_tag(fine_tag: str) -> str:
    """Derive 2-char coarse POS tag matching src/main/resources/english.example."""
    return fine_tag[:2] if len(fine_tag) > 2 else fine_tag


def to_universal_tag(fine_tag: str) -> str:
    """Map PTB tag to Google Universal POS tag."""
    if fine_tag in {".", ",", ":", ";", "!", "?", "--", "-", "(", ")", "-LRB-", "-RRB-", "``", "''", "`", "'"}:
        return "."
    mapped = map_tag("en-ptb", "universal", fine_tag)
    return mapped if mapped else "X"


def sample_sentences(
    stories: Iterable[str],
    num_sentences: int,
    seed: int,
    max_scan_stories: Optional[int],
) -> List[str]:
    """Collect sentences from stories and randomly sample `num_sentences` (<= 0 means all)."""
    rng = random.Random(seed)
    pool: List[str] = []
    for i, story in enumerate(stories):
        if max_scan_stories is not None and max_scan_stories > 0 and i >= max_scan_stories:
            break
        for sent in nltk.sent_tokenize(story):
            sent = sent.strip()
            if sent:
                pool.append(sent)
        # Keep memory bounded when subsampling while ensuring enough diversity
        if num_sentences > 0 and len(pool) >= num_sentences * 5 and i >= 10000:
            break

    if num_sentences <= 0 or len(pool) <= num_sentences:
        rng.shuffle(pool)
        return pool
    return rng.sample(pool, num_sentences)


def process_sentence(sentence: str) -> List[Tuple[int, str, str, str, str]]:
    """Tokenize and POS-tag a single sentence."""
    tokens = nltk.word_tokenize(sentence)
    tokens = [t.replace("\t", " ").replace("\n", " ").strip() for t in tokens]
    tokens = [t for t in tokens if t]
    if not tokens:
        return []

    tagged = nltk.pos_tag(tokens)
    rows: List[Tuple[int, str, str, str, str]] = []
    for idx, (word, raw_tag) in enumerate(tagged, start=1):
        fine = normalize_tag(word, raw_tag)
        coarse = to_coarse_tag(fine)
        univ = to_universal_tag(fine)
        rows.append((idx, word, coarse, fine, univ))
    return rows


def write_naacl_gz(sentences: List[str], output_path: Path) -> int:
    """Write preprocessed sentences to a gzipped NAACL file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with gzip.open(output_path, "wt", encoding="utf-8") as out:
        for sent in sentences:
            rows = process_sentence(sent)
            if not rows:
                continue
            for idx, word, coarse, fine, univ in rows:
                out.write(f"{idx}\t{word}\t_\t{coarse}\t{fine}\t{univ}\n")
            out.write("\n")
            written += 1
    return written


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sample and preprocess TinyStories into NAACL format for CCG-Induction."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to local TinyStories file (.txt, .jsonl, .json, .parquet, or .gz). "
             "If omitted, streams from HuggingFace `roneneldan/TinyStories`.",
    )
    parser.add_argument(
        "--num-sentences",
        type=int,
        default=2000,
        help="Total sentences to sample (set to 0 or negative to use the full dataset).",
    )
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation split ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--max-scan-stories",
        type=int,
        default=None,
        help="Max number of stories to scan before sampling (defaults to 50000 when "
             "--num-sentences > 0, or unlimited when --num-sentences <= 0).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data"),
        help="Output directory for tinystories_train.naacl.gz and tinystories_val.naacl.gz.",
    )
    args = parser.parse_args()

    ensure_nltk_resources()

    if args.input is not None:
        stories = iter_stories_from_file(args.input)
    else:
        stories = iter_stories_from_hf(split="train")

    max_scan_stories = args.max_scan_stories
    if max_scan_stories is None and args.num_sentences > 0:
        max_scan_stories = 50000

    if args.num_sentences <= 0:
        print("Collecting all sentences from the full dataset...")
    else:
        print(f"Sampling {args.num_sentences} sentences...")
    sentences = sample_sentences(
        stories,
        num_sentences=args.num_sentences,
        seed=args.seed,
        max_scan_stories=max_scan_stories,
    )

    val_count = max(1, int(len(sentences) * args.val_ratio))
    val_sents = sentences[:val_count]
    train_sents = sentences[val_count:]

    train_path = args.out_dir / "tinystories_train.naacl.gz"
    val_path = args.out_dir / "tinystories_val.naacl.gz"

    n_train = write_naacl_gz(train_sents, train_path)
    n_val = write_naacl_gz(val_sents, val_path)

    print(f"Done! Wrote {n_train} train sentences to {train_path}")
    print(f"Done! Wrote {n_val} val sentences to {val_path}")


if __name__ == "__main__":
    main()
