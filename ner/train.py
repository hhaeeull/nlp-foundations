"""Train one tagger, or compare all variants.

    python -m ner.train --variant attention_pos
    python -m ner.train --variant all --seeds 0 1 2
"""
import argparse
import copy
import json
import random
import statistics
from pathlib import Path

import torch
from torch import nn

from ner.data import batches, build_vocabs, download, read_conll
from ner.metrics import score
from ner.model import Tagger

VARIANTS = {
    "lstm": {},
    "attention": {"use_attention": True, "dropout": 0.3},
    "attention_pos": {"use_attention": True, "use_pos": True, "dropout": 0.3},
}


@torch.no_grad()
def evaluate(model, sentences, vocabs, device, batch_size=128):
    model.eval()
    labels = vocabs["ner"].itos
    gold, predicted = [], []
    for words, pos, y in batches(sentences, vocabs, batch_size):
        logits = model(words.to(device), pos.to(device))
        logits[..., 0] = float("-inf")  # never predict padding
        for g, p in zip(y.tolist(), logits.argmax(-1).tolist()):
            length = sum(i != 0 for i in g)
            gold.append([labels[i] for i in g[:length]])
            predicted.append([labels[i] for i in p[:length]])
    return score(gold, predicted)


def train(variant, data, vocabs, seed, epochs, patience, batch_size, lr, device):
    random.seed(seed)
    torch.manual_seed(seed)
    model = Tagger(len(vocabs["word"]), len(vocabs["pos"]), len(vocabs["ner"]),
                   **VARIANTS[variant]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss(ignore_index=0)

    best_f1, best_state, stale = -1.0, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        for words, pos, y in batches(data["train"], vocabs, batch_size, shuffle=True):
            optimizer.zero_grad()
            logits = model(words.to(device), pos.to(device))
            loss_fn(logits.flatten(0, 1), y.to(device).flatten()).backward()
            optimizer.step()
        valid = evaluate(model, data["valid"], vocabs, device)
        print(f"{variant} seed={seed} epoch={epoch} valid F1={valid['f1']:.4f}", flush=True)
        if valid["f1"] > best_f1:
            best_f1, best_state, stale = valid["f1"], copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    # The test split is used once, after the best epoch was chosen on validation.
    return {split: evaluate(model, data[split], vocabs, device) for split in ("valid", "test")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=[*VARIANTS, "all"], default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out", default="ner/results.json")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = {split: read_conll(path) for split, path in download().items()}
    vocabs = build_vocabs(data["train"])

    results = {}
    for variant in VARIANTS if args.variant == "all" else [args.variant]:
        runs = [train(variant, data, vocabs, seed, args.epochs, args.patience,
                      args.batch_size, args.lr, device) for seed in args.seeds]
        results[variant] = {"seeds": args.seeds, "runs": runs}
        f1 = [run["test"]["f1"] for run in runs]
        print(f"== {variant}: test F1 {statistics.mean(f1):.4f} over {len(f1)} seed(s)", flush=True)
    Path(args.out).write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
