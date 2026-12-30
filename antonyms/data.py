"""Synonym and antonym pairs (Nguyen et al., 2017) and vectors for their words."""
import gzip
import random
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np

PAIRS_URL = "https://raw.githubusercontent.com/nguyenkh/AntSynNET/master/dataset/{pos}-pairs.{split}"
GENSIM_URL = "https://github.com/piskvorky/gensim-data/releases/download/{name}/{name}.gz"
PARTS_OF_SPEECH = ("adjective", "noun", "verb")


def download(url, directory):
    path = Path(directory) / url.rsplit("/", 1)[1]
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        partial = path.with_name(path.name + ".part")
        urlretrieve(url, partial)
        partial.rename(path)
    return path


def parse_pairs(text):
    """(word, word, is antonym) per line. Read as plain text on purpose: pandas turns the words
    "null" and "nan" into missing values."""
    rows = [line.split("\t") for line in text.splitlines() if line]
    return [(a, b, label == "1") for a, b, label in rows]


def load_pairs(directory="data/antonyms"):
    """{part of speech: pairs}, without repeated pairs."""
    result = {}
    for pos in PARTS_OF_SPEECH:
        pairs = {}
        for split in ("train", "val", "test"):
            path = download(PAIRS_URL.format(pos=pos, split=split), directory)
            for a, b, antonym in parse_pairs(path.read_text(encoding="utf-8")):
                pairs.setdefault((*sorted((a, b)), antonym), (a, b, antonym))
        result[pos] = list(pairs.values())
    return result


def random_pairs(pairs, seed=0):
    """The same words paired at random: what "unrelated" looks like."""
    rng = random.Random(seed)
    left, right = [a for a, _, _ in pairs], [b for _, b, _ in pairs]
    rng.shuffle(right)
    related = {frozenset((a, b)) for a, b, _ in pairs}
    return [(a, b) for a, b in zip(left, right) if a != b and frozenset((a, b)) not in related]


def parse_word2vec(stream, words):
    """Unit vectors of the wanted words from a word2vec binary stream."""
    n_words, dim = map(int, stream.readline().split())
    vectors = {}
    for _ in range(n_words):
        word = bytearray()
        while (byte := stream.read(1)) != b" ":
            if not byte:
                raise EOFError("truncated vectors")
            if byte != b"\n":
                word += byte
        raw = stream.read(4 * dim)
        word = word.decode("utf-8", errors="ignore")
        if word in words:
            vector = np.frombuffer(raw, dtype="<f4")
            vectors[word] = vector / np.linalg.norm(vector)
    return vectors


def load_word2vec(words, directory="data/word2vec"):
    path = download(GENSIM_URL.format(name="word2vec-google-news-300"), directory)
    cache = Path(directory) / "pairs.npz"
    if cache.exists():
        saved = np.load(cache)
        if set(words) == set(saved["wanted"]):
            return dict(zip(saved["words"].tolist(), saved["vectors"]))
    with gzip.open(path, "rb") as f:
        vectors = parse_word2vec(f, words)
    np.savez(cache, wanted=sorted(words), words=list(vectors), vectors=np.stack(list(vectors.values())))
    return vectors


def load_sentence_model(words):
    """The same words through the sentence model used in semantic_search."""
    from semantic_search.retrievers import SentenceEmbedding
    words = sorted(words)
    return dict(zip(words, SentenceEmbedding().encode(words)))
