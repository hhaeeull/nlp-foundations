"""CoNLL 2003 reader, vocabularies and length-bucketed batches."""
import random
from pathlib import Path
from urllib.request import urlretrieve

import torch

PAD, UNK = "<pad>", "<unk>"
BASE_URL = "https://raw.githubusercontent.com/pranabsarkar/Conll_task/master/conll-2003/"
FILES = {"train": "eng.train", "valid": "eng.testa", "test": "eng.testb"}


def download(data_dir="data/conll2003"):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in FILES.values():
        if not (data_dir / name).exists():
            urlretrieve(BASE_URL + name, data_dir / name)
    return {split: data_dir / name for split, name in FILES.items()}


def read_conll(path):
    """Return a list of sentences; each sentence is a list of (word, pos, ner)."""
    sentences, current = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.startswith("-DOCSTART-"):
                continue
            if not line:
                if current:
                    sentences.append(current)
                    current = []
                continue
            word, pos, _chunk, ner = line.split()
            current.append((word, pos, ner))
    if current:
        sentences.append(current)
    return sentences


class Vocab:
    def __init__(self, symbols, unk=True):
        self.itos = [PAD] + ([UNK] if unk else []) + sorted(set(symbols))
        self.stoi = {s: i for i, s in enumerate(self.itos)}
        self.unk = self.stoi.get(UNK)

    def __len__(self):
        return len(self.itos)

    def encode(self, symbols):
        if self.unk is None:
            return [self.stoi[s] for s in symbols]
        return [self.stoi.get(s, self.unk) for s in symbols]


def build_vocabs(sentences):
    """Vocabularies come from the training split only."""
    words, tags, labels = zip(*(token for sentence in sentences for token in sentence))
    return {"word": Vocab(words), "pos": Vocab(tags), "ner": Vocab(labels, unk=False)}


def batches(sentences, vocabs, batch_size, shuffle=False):
    """Yield (words, pos, labels) tensors.

    Sentences of similar length share a batch, which keeps padding low.
    During training the order of the batches is shuffled.
    """
    order = list(range(len(sentences)))
    if shuffle:
        random.shuffle(order)
    order.sort(key=lambda i: len(sentences[i]))
    chunks = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    if shuffle:
        random.shuffle(chunks)
    for chunk in chunks:
        width = max(len(sentences[i]) for i in chunk)
        columns = []
        for column, name in enumerate(("word", "pos", "ner")):
            rows = [vocabs[name].encode(tok[column] for tok in sentences[i]) for i in chunk]
            columns.append(torch.tensor([row + [0] * (width - len(row)) for row in rows]))
        yield tuple(columns)
