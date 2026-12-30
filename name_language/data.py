"""Surnames from 18 languages: download, clean, split and batch."""
import random
import unicodedata
from collections import defaultdict
from pathlib import Path
from urllib.request import urlretrieve

import torch

URL = "https://raw.githubusercontent.com/spro/practical-pytorch/master/data/names/{}.txt"
LANGUAGES = ("Arabic", "Chinese", "Czech", "Dutch", "English", "French", "German", "Greek", "Irish",
             "Italian", "Japanese", "Korean", "Polish", "Portuguese", "Russian", "Scottish", "Spanish",
             "Vietnamese")
PAD, UNK = "<pad>", "<unk>"


def clean(name):
    """Drop accents: only some of the lists have them, so they would give the language away."""
    decomposed = unicodedata.normalize("NFD", name.replace("\u00a0", " ").strip())
    return "".join(c for c in decomposed if unicodedata.category(c) != "Mn")


def load_names(directory="data/names", distinct=True):
    """(name, language) pairs. The lists repeat many names, so repeats are dropped by default."""
    rows = []
    for language in LANGUAGES:
        path = Path(directory) / f"{language}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            urlretrieve(URL.format(language), path)
        for line in path.read_text(encoding="utf-8").splitlines():
            if name := clean(line):
                rows.append((name, language))
    return list(dict.fromkeys(rows)) if distinct else rows


def split_names(rows, seed=0, ratios=(0.8, 0.1)):
    """Train, validation and test sets with a similar share of each language.

    A name used in several languages goes to one set as a whole, so that no name is seen twice.
    """
    languages = defaultdict(list)
    for name, language in rows:
        languages[name].append(language)
    groups = defaultdict(list)
    for name, used_in in languages.items():
        groups[used_in[0]].append(name)
    rng = random.Random(seed)
    splits = [], [], []
    for language in sorted(groups):
        names = groups[language]
        rng.shuffle(names)
        first, second = round(len(names) * ratios[0]), round(len(names) * sum(ratios))
        for split, part in zip(splits, (names[:first], names[first:second], names[second:])):
            split += [(name, used) for name in part for used in languages[name]]
    return splits


def split_rows(rows, seed=0, ratios=(0.8, 0.1)):
    """A plain random split, which lets the same name into several sets. Only for comparison."""
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    first, second = round(len(rows) * ratios[0]), round(len(rows) * sum(ratios))
    return rows[:first], rows[first:second], rows[second:]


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
