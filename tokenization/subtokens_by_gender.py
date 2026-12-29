"""Does multilingual BERT split nouns differently depending on grammatical gender?

    python -m tokenization.subtokens_by_gender UD_French-Sequoia/*.conllu
"""
import argparse

import pandas as pd


def read_nouns(paths):
    """Return one row per noun occurrence with its lemma and gender."""
    rows = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                columns = line.rstrip("\n").split("\t")
                if len(columns) != 10 or columns[3] != "NOUN":
                    continue
                features = dict(p.split("=", 1) for p in columns[5].split("|") if "=" in p)
                if "Gender" in features:
                    rows.append((columns[2], features["Gender"]))
    return pd.DataFrame(rows, columns=["lemma", "gender"])


def count_subtokens(nouns, tokenize):
    counts = {lemma: len(tokenize(lemma)) for lemma in nouns["lemma"].unique()}
    return nouns.assign(subtokens=nouns["lemma"].map(counts))


def summarize(nouns):
    return nouns.groupby("gender")["subtokens"].agg(["count", "mean"])


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--tokenizer", default="bert-base-multilingual-cased")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    nouns = count_subtokens(read_nouns(args.paths), tokenizer.tokenize)
    print(summarize(nouns).round(3))
    print(f"all nouns: {nouns['subtokens'].mean():.3f}")


if __name__ == "__main__":
    main()
