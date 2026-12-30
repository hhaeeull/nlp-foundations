"""Train the surname language identifier and compare it with simple baselines.

    python -m name_language.train --seeds 0 1 2
"""
import argparse
import copy
import json
import random
import statistics
from collections import Counter
from pathlib import Path

import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from torch import nn

from name_language.data import LANGUAGES, batches, build_vocabs, encode, load_names, split_names, split_rows
from name_language.model import LanguageIdentifier


@torch.no_grad()
def evaluate(model, rows, char_index, language_index, device, batch_size=256):
    model.eval()
    loss = correct = 0
    for x, y in batches(rows, char_index, language_index, batch_size):
        logits = model(x.to(device))
        loss += nn.functional.cross_entropy(logits, y.to(device), reduction="sum").item()
        correct += (logits.argmax(1).cpu() == y).sum().item()
    return loss / len(rows), correct / len(rows)


def fit(train_rows, valid_rows, epochs=30, batch_size=128, lr=1e-3, patience=3, seed=0, device="cpu",
        windows=(2,)):
    random.seed(seed)
    torch.manual_seed(seed)
    char_index, language_index = build_vocabs(train_rows)
    model = LanguageIdentifier(len(char_index), len(language_index), windows).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_loss, best_state, stale = float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in batches(train_rows, char_index, language_index, batch_size, shuffle=True):
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(x.to(device)), y.to(device)).backward()
            optimizer.step()
        loss, _ = evaluate(model, valid_rows, char_index, language_index, device)
        if loss < best_loss:
            best_loss, best_state, stale = loss, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    return model, char_index, language_index


@torch.no_grad()
def predict(model, names, char_index, language_index, device="cpu", batch_size=256):
    model.eval()
    languages = list(language_index)
    result = []
    for i in range(0, len(names), batch_size):
        logits = model(encode(names[i:i + batch_size], char_index).to(device))
        result += [languages[j] for j in logits.argmax(1).tolist()]
    return result


def majority(train, valid, names, seed, device):
    return [Counter(language for _, language in train).most_common(1)[0][0]] * len(names)


def ngram_regression(train, valid, names, seed, device):
    """Logistic regression on character n-grams, with the regularization chosen on validation data."""
    def build(c):
        return make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), sublinear_tf=True),
                             LogisticRegression(C=c, max_iter=1000)).fit(*zip(*train))
    x, y = zip(*valid)
    best = max((build(c) for c in (10, 30, 100)), key=lambda model: model.score(x, y))
    return best.predict(names).tolist()


def cnn(train, valid, names, seed, device):
    model, chars, languages = fit(train, valid, seed=seed, device=device)
    return predict(model, names, chars, languages, device)


def mark_edges(rows):
    """Add start and end characters, so that a filter can tell "-ski" at the end from "ski" elsewhere."""
    return [(f"^{name}$", language) for name, language in rows]


def cnn_ngrams(train, valid, names, seed, device):
    """The same CNN with the information the regression has: name edges and n-grams of 1 to 4 characters."""
    model, chars, languages = fit(mark_edges(train), mark_edges(valid), seed=seed, device=device,
                                  windows=(1, 2, 3, 4))
    return predict(model, [f"^{name}$" for name in names], chars, languages, device)


MODELS = {"majority": majority, "ngram_regression": ngram_regression, "cnn": cnn, "cnn_ngrams": cnn_ngrams}


def score(truth, predicted):
    per_language = f1_score(truth, predicted, labels=LANGUAGES, average=None, zero_division=0)
    return {"accuracy": accuracy_score(truth, predicted), "macro_f1": float(per_language.mean()),
            "f1": dict(zip(LANGUAGES, per_language.tolist()))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--keep-repeats", action="store_true",
                        help="keep repeated names and split them at random, to see how much that inflates the score")
    parser.add_argument("--out", default="name_language/results.json")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = load_names(distinct=not args.keep_repeats)
    split = split_rows if args.keep_repeats else split_names
    several = [n for n, used in Counter(name for name, _ in set(rows)).items() if used > 1]
    results = {"names": Counter(language for _, language in rows), "names_in_several_languages": len(several),
               "models": {name: [] for name in args.models}}
    for seed in args.seeds:
        train, valid, test = split(rows, seed)
        seen = {name for name, _ in train}
        names, truth = zip(*test)
        for name in args.models:
            run = {"seed": seed, "test_names": len(test),
                   "seen_in_training": sum(name in seen for name in names) / len(names),
                   **score(truth, MODELS[name](train, valid, list(names), seed, device))}
            results["models"][name].append(run)
            print(f"{name} seed={seed} accuracy={run['accuracy']:.4f} macro F1={run['macro_f1']:.4f}", flush=True)
    for name, runs in results["models"].items():
        print(f"== {name}: accuracy {statistics.mean(r['accuracy'] for r in runs):.4f}, "
              f"macro F1 {statistics.mean(r['macro_f1'] for r in runs):.4f}")
    Path(args.out).write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
