"""Compare averaged word vectors with a TF-IDF baseline on IMDB.

    python -m sentiment.train --seeds 0 1 2
"""
import argparse
import copy
import json
import random
import statistics
from pathlib import Path

import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from torch import nn

from sentiment.data import (GLOVE_URL, IMDB_URL, batches, download, encode, frequent_words,
                            load_glove, read_imdb, split_train, tokenize)
from sentiment.model import AveragingClassifier

VARIANTS = ("tfidf", "frozen", "finetuned")


@torch.no_grad()
def evaluate(model, rows, batch_size=256):
    model.eval()
    loss = correct = 0
    for ids, offsets, y in batches(rows, batch_size):
        logits = model(ids, offsets)
        loss += nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="sum").item()
        correct += ((logits > 0) == (y > 0)).sum().item()
    return loss / len(rows), correct / len(rows)


def fit(vectors, train_rows, valid_rows, freeze=False, seed=0, epochs=30, patience=3,
        batch_size=64, lr=1e-3):
    random.seed(seed)
    torch.manual_seed(seed)
    model = AveragingClassifier(vectors, freeze=freeze)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)

    best_loss, best_state, stale = float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        for ids, offsets, y in batches(train_rows, batch_size, shuffle=True):
            optimizer.zero_grad()
            nn.functional.binary_cross_entropy_with_logits(model(ids, offsets), y).backward()
            optimizer.step()
        loss, accuracy = evaluate(model, valid_rows)
        print(f"freeze={freeze} seed={seed} epoch={epoch} "
              f"valid loss={loss:.4f} accuracy={accuracy:.4f}", flush=True)
        if loss < best_loss:
            best_loss, best_state, stale = loss, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    return model


def run_tfidf(train, valid, test):
    vectorizer = TfidfVectorizer(analyzer=tokenize, min_df=5, sublinear_tf=True)
    classifier = LogisticRegression(max_iter=1000)
    classifier.fit(vectorizer.fit_transform([x for x, _ in train]), [y for _, y in train])
    return {name: classifier.score(vectorizer.transform([x for x, _ in rows]), [y for _, y in rows])
            for name, rows in (("valid", valid), ("test", test))}


def run_averaging(train, valid, test, glove, freeze, seed):
    tokens = [tokenize(x) for x, _ in train]
    index, vectors = load_glove(glove, frequent_words(tokens))
    encoded = [[(encode(tokenize(x), index), y) for x, y in rows] for rows in (train, valid, test)]
    model = fit(vectors, encoded[0], encoded[1], freeze, seed)
    # The test split is used once, after the best epoch was chosen on validation.
    return {name: evaluate(model, encoded[i])[1] for i, name in ((0, "train"), (1, "valid"), (2, "test"))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--out", default="sentiment/results.json")
    args = parser.parse_args()

    data = read_imdb(download(IMDB_URL, "data/imdb"))
    glove = download(GLOVE_URL, "data/glove")
    results = {}
    for variant in args.variants:
        runs = []
        for seed in args.seeds:
            train, valid = split_train(data["train"], seed=seed)
            runs.append({"seed": seed, **(
                run_tfidf(train, valid, data["test"]) if variant == "tfidf"
                else run_averaging(train, valid, data["test"], glove, variant == "frozen", seed))})
        results[variant] = runs
        test = [run["test"] for run in runs]
        print(f"== {variant}: test accuracy {statistics.mean(test):.4f} over {len(test)} seed(s)",
              flush=True)
    Path(args.out).write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
