"""IMDB reviews, GloVe vectors and batches for an averaging classifier."""
import gzip
import random
import re
import tarfile
from collections import Counter
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import torch

UNK = 0
IMDB_URL = "https://s3.amazonaws.com/fast-ai-nlp/imdb.tgz"
GLOVE_URL = ("https://github.com/piskvorky/gensim-data/releases/download/"
             "glove-wiki-gigaword-50/glove-wiki-gigaword-50.gz")


def download(url, directory):
    path = Path(directory) / url.rsplit("/", 1)[1]
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        urlretrieve(url, path)
    return path


def tokenize(text):
    return re.findall(r"n't\b|\w+(?=n't\b)|\w+|[^\w\s]", text.replace("<br />", " ").lower())


def read_imdb(path):
    """Return {"train": [(text, label)], "test": [...]} with label 1 for positive reviews."""
    data = {"train": [], "test": []}
    with tarfile.open(path) as tar:
        for member in tar:
            parts = member.name.split("/")
            if len(parts) == 4 and parts[1] in data and parts[2] in ("neg", "pos") and member.isfile():
                text = tar.extractfile(member).read().decode("utf-8")
                data[parts[1]].append((text, int(parts[2] == "pos")))
    return data


def split_train(rows, valid_ratio=0.25, seed=0):
    """Hold out a validation set with the same share of each label."""
    rng = random.Random(seed)
    train, valid = [], []
    for label in sorted({y for _, y in rows}):
        group = [row for row in rows if row[1] == label]
        rng.shuffle(group)
        cut = int(len(group) * valid_ratio)
        valid += group[:cut]
        train += group[cut:]
    return train, valid


def load_glove(path, words):
    """Vectors of the given words. Row 0 is <unk>, the average of the others."""
    index, vectors = {"<unk>": UNK}, []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        next(f)  # header: vocabulary size and dimension
        for line in f:
            word, vector = line.rstrip().split(" ", 1)
            if word in words:
                index[word] = len(index)
                vectors.append(np.array(vector.split(), dtype=np.float32))
    vectors = np.stack(vectors)
    return index, torch.from_numpy(np.vstack([vectors.mean(0), vectors]))


def frequent_words(token_lists, min_count=5):
    counts = Counter(t for tokens in token_lists for t in tokens)
    return {word for word, n in counts.items() if n >= min_count}


def encode(tokens, index):
    return torch.tensor([index.get(t, UNK) for t in tokens] or [UNK])


def batches(rows, batch_size, shuffle=False):
    """Yield (all token ids in a row, start of each review, labels): no padding needed."""
    order = list(range(len(rows)))
    if shuffle:
        random.shuffle(order)
    for i in range(0, len(order), batch_size):
        chunk = [rows[j] for j in order[i:i + batch_size]]
        lengths = torch.tensor([len(ids) for ids, _ in chunk])
        yield (torch.cat([ids for ids, _ in chunk]), lengths.cumsum(0) - lengths,
               torch.tensor([y for _, y in chunk], dtype=torch.float))
