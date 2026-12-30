"""Quora Question Pairs as a retrieval benchmark: find the duplicates of a question."""
import csv
import gzip
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlretrieve

URL = ("https://github.com/piskvorky/gensim-data/releases/download/"
       "quora-duplicate-questions/quora-duplicate-questions.gz")


@dataclass
class Benchmark:
    queries: list    # question texts
    documents: list  # question texts, the search index
    relevant: list   # for each query, the set of positions of its duplicates in `documents`


def download(data_dir="data/quora"):
    path = Path(data_dir) / "quora-duplicate-questions.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        urlretrieve(URL, path)
    return path


def read_pairs(path):
    """Return {id: question} and the list of (id, id) pairs labelled as duplicates."""
    questions, duplicates = {}, []
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if not (row["question1"] and row["question2"]):
                continue
            questions[row["qid1"]] = row["question1"]
            questions[row["qid2"]] = row["question2"]
            if row["is_duplicate"] == "1":
                duplicates.append((row["qid1"], row["qid2"]))
    return questions, duplicates


def build_benchmark(questions, duplicates, n_queries, n_distractors, seed=0):
    """Sample queries, then index all their duplicates plus random other questions.

    A query is never part of the index: it would retrieve itself.
    """
    neighbours = defaultdict(set)
    for a, b in duplicates:
        neighbours[a].add(b)
        neighbours[b].add(a)

    rng = random.Random(seed)
    candidates = sorted(neighbours)
    rng.shuffle(candidates)
    queries, reserved = [], set()
    for q in candidates:
        if len(queries) == n_queries:
            break
        # Skip duplicates of a chosen query, so every query keeps all its answers.
        if q not in reserved:
            queries.append(q)
            reserved |= neighbours[q] | {q}

    answers = set().union(*(neighbours[q] for q in queries))
    others = sorted(set(questions) - set(queries) - answers)
    documents = sorted(answers) + rng.sample(others, n_distractors)
    rng.shuffle(documents)
    position = {d: i for i, d in enumerate(documents)}
    return Benchmark([questions[q] for q in queries],
                     [questions[d] for d in documents],
                     [{position[d] for d in neighbours[q]} for q in queries])
