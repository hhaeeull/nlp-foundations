"""Does multilingual BERT split nouns differently depending on grammatical gender?

    python -m tokenization.subtokens_by_gender
"""
import argparse
import json
from pathlib import Path

import numpy as np

from tokenization.data import TREEBANKS, UD_VERSION, load_tokenizer, read_nouns, treebank

FEMININE_SUFFIX = {"German": "ung", "French": "tion"}


def count_subtokens(nouns, tokenize):
    counts = {lemma: len(tokenize(lemma)) for lemma in nouns["lemma"].unique()}
    return nouns.assign(subtokens=nouns["lemma"].map(counts))


def summarize(nouns):
    return nouns.groupby("gender")["subtokens"].agg(["count", "mean"])


def distinct_nouns(nouns):
    """One row per lemma with its length and frequency. Lemmas seen with two genders are left out."""
    grouped = nouns.groupby("lemma")
    lemmas = grouped.agg(gender=("gender", "first"), genders=("gender", "nunique"),
                         subtokens=("subtokens", "first"), frequency=("gender", "size")).reset_index()
    lemmas = lemmas[lemmas["genders"] == 1].drop(columns="genders").reset_index(drop=True)
    return lemmas.assign(length=lemmas["lemma"].str.len())


def gender_effect(lemmas, controls=()):
    """Extra subtokens of each gender compared with masculine nouns, controls held constant."""
    genders = sorted(set(lemmas["gender"]) - {"Masc"})
    columns = [np.ones(len(lemmas))] + [(lemmas["gender"] == g).to_numpy(float) for g in genders]
    for name in controls:
        values = lemmas[name].to_numpy(float)
        columns.append(np.log(values) if name == "frequency" else values)
    weights = np.linalg.lstsq(np.column_stack(columns), lemmas["subtokens"].to_numpy(float), rcond=None)[0]
    return dict(zip(genders, weights[1:]))


def with_interval(lemmas, controls, samples=1000, seed=0):
    """The effect with a 95% bootstrap interval over nouns."""
    rng = np.random.default_rng(seed)
    runs = [gender_effect(lemmas.iloc[rng.integers(len(lemmas), size=len(lemmas))], controls)
            for _ in range(samples)]
    return {g: {"effect": float(value), "interval": np.percentile([r[g] for r in runs], [2.5, 97.5]).tolist()}
            for g, value in gender_effect(lemmas, controls).items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--languages", nargs="+", choices=TREEBANKS, default=list(TREEBANKS))
    parser.add_argument("--out", default="tokenization/results.json")
    args = parser.parse_args()
    tokenize = load_tokenizer()
    results = {"treebanks": UD_VERSION, "tokenizer": "bert-base-multilingual-cased", "languages": {}}
    for language in args.languages:
        nouns = count_subtokens(read_nouns(treebank(language)), tokenize)
        lemmas = distinct_nouns(nouns)
        suffix = FEMININE_SUFFIX[language]
        has_suffix = lemmas["lemma"].str.endswith(suffix)
        results["languages"][language] = result = {
            "occurrences": len(nouns), "mean": float(nouns["subtokens"].mean()),
            "by_gender": summarize(nouns).to_dict("index"),
            "distinct": len(lemmas), "distinct_mean": float(lemmas["subtokens"].mean()),
            "distinct_by_gender": lemmas.groupby("gender")[["subtokens", "length", "frequency"]].mean().to_dict("index"),
            "difference_from_masculine": {
                "no control": with_interval(lemmas, ()),
                "same length": with_interval(lemmas, ("length",)),
                "same length and frequency": with_interval(lemmas, ("length", "frequency")),
                f"same length and frequency, without -{suffix}":
                    with_interval(lemmas[~has_suffix], ("length", "frequency"))},
            f"share of feminine nouns with -{suffix}": float(has_suffix[lemmas["gender"] == "Fem"].mean()),
        }
        print(language, json.dumps(result, indent=1))
    Path(args.out).write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
