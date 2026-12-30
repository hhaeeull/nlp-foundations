"""Nouns from Universal Dependencies and the vocabulary of multilingual BERT."""
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

UD_VERSION = "r2.13"
UD_URL = "https://raw.githubusercontent.com/UniversalDependencies/{repo}/{version}/{prefix}-ud-{split}.conllu"
TREEBANKS = {"German": ("UD_German-GSD", "de_gsd"), "French": ("UD_French-Sequoia", "fr_sequoia")}
VOCAB_URL = "https://s3.amazonaws.com/models.huggingface.co/bert/bert-base-multilingual-cased-vocab.txt"


def download(url, directory="data/ud"):
    path = Path(directory) / url.rsplit("/", 1)[1]
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        partial = path.with_name(path.name + ".part")
        urlretrieve(url, partial)
        partial.rename(path)
    return path


def treebank(language):
    repo, prefix = TREEBANKS[language]
    return [download(UD_URL.format(repo=repo, version=UD_VERSION, prefix=prefix, split=split))
            for split in ("train", "dev", "test")]


def load_tokenizer():
    from tokenizers import BertWordPieceTokenizer
    tokenizer = BertWordPieceTokenizer(str(download(VOCAB_URL)), lowercase=False)
    return lambda word: tokenizer.encode(word, add_special_tokens=False).tokens


def read_nouns(paths):
    """Return one row per noun occurrence with its lemma and gender."""
    rows = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                columns = line.rstrip("\n").split("\t")
                if len(columns) != 10 or columns[3] != "NOUN":
                    continue
                features = dict(p.split("=", 1) for p in columns[5].split("|") if "=" in p)
                if "Gender" in features:
                    rows.append((columns[2], features["Gender"]))
    return pd.DataFrame(rows, columns=["lemma", "gender"])
