"""Read `surname, language` files and build padded batches."""
import random

import torch

PAD, UNK = "<pad>", "<unk>"


def read_names(path):
    with open(path, encoding="utf-8") as f:
        rows = [line.rsplit(",", 1) for line in f if line.strip()]
    return [(name.strip(), language.strip()) for name, language in rows]


def build_vocabs(rows):
    """Character and language indices, from the training split only."""
    chars = [PAD, UNK] + sorted({c for name, _ in rows for c in name})
    languages = sorted({language for _, language in rows})
    return {c: i for i, c in enumerate(chars)}, {l: i for i, l in enumerate(languages)}


def encode(names, char_index):
    width = max(len(name) for name in names)
    ids = [[char_index.get(c, char_index[UNK]) for c in name] for name in names]
    return torch.tensor([row + [0] * (width - len(row)) for row in ids])


def batches(rows, char_index, language_index, batch_size, shuffle=False):
    rows = list(rows)
    if shuffle:
        random.shuffle(rows)
    rows.sort(key=lambda row: len(row[0]))
    chunks = [rows[i:i + batch_size] for i in range(0, len(rows), batch_size)]
    if shuffle:
        random.shuffle(chunks)
    for chunk in chunks:
        yield (encode([name for name, _ in chunk], char_index),
               torch.tensor([language_index[language] for _, language in chunk]))
