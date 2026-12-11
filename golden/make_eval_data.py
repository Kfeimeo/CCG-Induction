#!/usr/bin/env python3
"""Writes the input files of the evaluation cases (golden/eval_cases.txt).

    golden/make_eval_data.py

They are made from the test parses of the tinystories60 reference: the first
parse of every sentence is what the system says, the last of its four parses
plays the gold standard, so that the two agree in part. Everything here is
deterministic; the files are checked in under golden/data/eval.
"""
import copy
import gzip
import json
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(ROOT, "reference", "tinystories60", "run", "Test.0.1.JSON.gz")
OUT = os.path.join(ROOT, "data", "eval")


def write(name, lines):
    path = os.path.join(OUT, name)
    data = "".join(line + "\n" for line in lines).encode("utf-8")
    if name.endswith(".gz"):
        with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as out:
            out.write(data)
    else:
        with open(path, "wb") as out:
            out.write(data)


def dumps(record):
    return json.dumps(record, ensure_ascii=False, separators=(",", ":"))


def with_features(category):
    """A CCGbank flavour of an induced category."""
    return category.replace("S\\N", "S[dcl]\\NP")


def conll_of(words, deps):
    """One head per word from the dependencies of a parse (1-based, 0 = root)."""
    rows = []
    for i in range(len(words)):
        heads = [d["head"] + 1 for d in deps if d["dependent"] == i]
        rows.append({"index": i + 1, "head": heads[0] if heads else 0, "label": "dep" if heads else "root"})
    return rows


def main():
    os.makedirs(OUT, exist_ok=True)
    with gzip.open(SOURCE, "rt", encoding="utf-8") as source:
        sentences = [json.loads(line) for line in source]

    system, system_feats, gold_json, parg, auto, conll, tagged = [], [], [], [], [], [], []
    for number, sentence in enumerate(sentences):
        words = sentence["words"]
        parses = sentence.get("synPars") or []
        record = copy.deepcopy(sentence)
        # Every seventh sentence has no parse on one of the sides.
        if number % 7 == 3:
            record.pop("synPars", None)
        else:
            for parse in record["synPars"]:
                parse["conllParse"] = conll_of(words, parse["depParse"])
        system.append(dumps(record))

        feats = copy.deepcopy(record)
        for parse in feats.get("synPars") or []:
            for dep in parse["depParse"]:
                dep["category"] = with_features(dep["category"])
        system_feats.append(dumps(feats))

        truth = parses[-1] if parses and number % 7 != 5 else None
        gold = {"words": words}
        if truth:
            # The gold reader drops the last dependency (C&C lists the supertags there).
            gold["synPars"] = [{"synPar": truth["synPar"],
                                "depParse": truth["depParse"] + [{"category": "", "slot": 0, "dependent": 0, "head": 0}],
                                "score": truth["score"]}]
        gold_json.append(dumps(gold))

        parg.append("<s id=\"tiny.%d\"> %d" % (number + 1, len(words)))
        for dep in (truth["depParse"] if truth else []):
            parg.append("%d \t %d \t %s \t %d \t %s %s" % (
                dep["dependent"], dep["head"], with_features(dep["category"]), dep["slot"],
                words[dep["dependent"]]["word"], words[dep["head"]]["word"]))
        parg.append("<\\s>")

        auto.append("ID=tiny.%d PARSER=GOLD NUMPARSE=%d" % (number + 1, 1 if truth else 0))
        if truth:
            auto.append(truth["synPar"])

        heads = conll_of(words, truth["depParse"]) if truth else conll_of(words, [])
        for i, word in enumerate(words):
            conll.append("\t".join([str(i + 1), word["word"], "_", word["cpos"], word["pos"], word["upos"], "_",
                                    str(heads[i]["head"]), heads[i]["label"], "_"]))
        conll.append("")

        clustered = {"words": copy.deepcopy(words)}
        for i, word in enumerate(clustered["words"]):
            # Clusters that follow the tags in part.
            word["cluster"] = str((sum(map(ord, word["cpos"])) + (i % 3 == 0)) % 6)
            if number % 2:
                word.pop("cpos")
        tagged.append(dumps(clustered))

    write("system.JSON.gz", system)
    write("system_feats.JSON.gz", system_feats)
    write("gold.JSON.gz", gold_json)
    write("gold.parg", parg)
    write("gold.auto", auto)
    write("gold.conll", conll)
    write("tagged.JSON.gz", tagged)
    write("tagged_few.JSON.gz", tagged[:5])


if __name__ == "__main__":
    main()
