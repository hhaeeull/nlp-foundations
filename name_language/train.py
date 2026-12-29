"""Train the surname language identifier.

    python -m name_language.train --train name2lang.train --valid name2lang.valid
"""
import argparse
import copy
import random

import torch
from torch import nn

from name_language.data import batches, build_vocabs, read_names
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


def fit(train_rows, valid_rows, epochs=30, batch_size=128, lr=1e-3, patience=3, seed=0, device="cpu"):
    random.seed(seed)
    torch.manual_seed(seed)
    char_index, language_index = build_vocabs(train_rows)
    model = LanguageIdentifier(len(char_index), len(language_index)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_loss, best_state, stale = float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in batches(train_rows, char_index, language_index, batch_size, shuffle=True):
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(x.to(device)), y.to(device)).backward()
            optimizer.step()
        loss, accuracy = evaluate(model, valid_rows, char_index, language_index, device)
        print(f"epoch={epoch} valid loss={loss:.4f} accuracy={accuracy:.4f}")
        if loss < best_loss:
            best_loss, best_state, stale = loss, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    return model, char_index, language_index


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--valid", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    valid = read_names(args.valid)
    model, chars, languages = fit(read_names(args.train), valid, seed=args.seed, device=device)
    loss, accuracy = evaluate(model, valid, chars, languages, device)
    print(f"best model: valid loss={loss:.4f} accuracy={accuracy:.4f}")


if __name__ == "__main__":
    main()
