"""Can cosine similarity tell synonyms from antonyms?

    python -m antonyms.evaluate
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from antonyms.data import load_pairs, load_sentence_model, load_word2vec, random_pairs

MODELS = {"word2vec": load_word2vec, "minilm": load_sentence_model}
# Pairs of sentences that differ in one word, as a search engine would see them.
SENTENCES = [
    ("The battery life is good.", "The battery life is great.", "The battery life is bad."),
    ("How do I increase the volume?", "How do I raise the volume?", "How do I decrease the volume?"),
    ("The flight was cheap.", "The flight was inexpensive.", "The flight was expensive."),
    ("Is this food safe for dogs?", "Is this food harmless for dogs?", "Is this food dangerous for dogs?"),
    ("The store accepts cards.", "The store takes cards.", "The store refuses cards."),
]


def similarities(pairs, vectors):
    return np.array([float(vectors[a] @ vectors[b]) for a, b, *_ in pairs])


def closer_synonym_rate(pairs, sims):
    """Among words that have both, how often the average synonym is closer than the average antonym."""
    groups = defaultdict(lambda: ([], []))
    for (a, b, antonym), sim in zip(pairs, sims):
        groups[a][antonym].append(sim)
        groups[b][antonym].append(sim)
    both = [np.mean(syn) > np.mean(ant) for syn, ant in groups.values() if syn and ant]
    return (float(np.mean(both)) if both else None), len(both)


def evaluate(pairs, vectors, seed=0):
    known = [p for p in pairs if p[0] in vectors and p[1] in vectors]
    sims = similarities(known, vectors)
    antonym = np.array([p[2] for p in known])
    unrelated = similarities(random_pairs(known, seed), vectors)
    rate, n_words = closer_synonym_rate(known, sims)
    return {
        "pairs": len(known), "skipped": len(pairs) - len(known),
        "similarity": {"synonym": float(sims[~antonym].mean()), "antonym": float(sims[antonym].mean()),
                       "random": float(unrelated.mean())},
        # 0.5 is a coin flip, 1.0 means every synonym is closer than every antonym.
        "auc_synonym_vs_antonym": float(roc_auc_score(~antonym, sims)),
        "auc_antonym_vs_random": float(roc_auc_score(
            np.r_[np.ones(antonym.sum()), np.zeros(len(unrelated))], np.r_[sims[antonym], unrelated])),
        "synonym_closer": rate, "words_with_both": n_words,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--out", default="antonyms/results.json")
    args = parser.parse_args()

    data = load_pairs()
    data["all"] = [pair for pairs in data.values() for pair in pairs]
    words = {w for a, b, _ in data["all"] for w in (a, b)}
    results = {"models": {}}
    for name in args.models:
        vectors = MODELS[name](words)
        results["models"][name] = {pos: evaluate(pairs, vectors) for pos, pairs in data.items()}
        for pos, r in results["models"][name].items():
            print(name, pos, json.dumps(r), flush=True)
    if "minilm" in args.models:
        vectors = load_sentence_model({s for row in SENTENCES for s in row})
        results["sentences"] = [
            {"sentence": s, "same_meaning": same, "opposite": opposite,
             "similarity_same": float(vectors[s] @ vectors[same]),
             "similarity_opposite": float(vectors[s] @ vectors[opposite])} for s, same, opposite in SENTENCES]
        for row in results["sentences"]:
            print(row)
    Path(args.out).write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
