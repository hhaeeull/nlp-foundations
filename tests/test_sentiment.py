import gzip

import torch

from sentiment.data import batches, encode, frequent_words, load_glove, split_train, tokenize
from sentiment.model import AveragingClassifier
from sentiment.train import evaluate, fit


def test_tokenize_keeps_negation():
    assert tokenize("I didn't like it.<br />Bad!") == ["i", "did", "n't", "like", "it", ".", "bad", "!"]


def test_split_keeps_label_balance():
    train, valid = split_train([(str(i), i % 2) for i in range(40)])
    assert len(train) == 30 and len(valid) == 10
    assert sum(y for _, y in valid) == 5
    assert not set(train) & set(valid)


def test_glove_unknown_is_the_average(tmp_path):
    path = tmp_path / "glove.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write("3 2\ngood 1 0\nbad 0 1\nrare 9 9\n")
    index, vectors = load_glove(path, frequent_words([["good", "bad"]], min_count=1))
    assert index == {"<unk>": 0, "good": 1, "bad": 2}
    assert vectors.tolist() == [[0.5, 0.5], [1, 0], [0, 1]]
    assert encode(["good", "rare"], index).tolist() == [1, 0]


def test_prediction_does_not_depend_on_the_batch():
    model = AveragingClassifier(torch.randn(10, 4)).eval()
    rows = [(torch.tensor([1, 2]), 0), (torch.tensor([3, 4, 5, 6]), 1)]
    ids, offsets, _ = next(batches(rows, 2))
    alone, start, _ = next(batches(rows[:1], 1))
    assert torch.allclose(model(ids, offsets)[:1], model(alone, start), atol=1e-6)


def test_word_order_is_ignored():
    model = AveragingClassifier(torch.randn(10, 4)).eval()
    start = torch.tensor([0])
    assert torch.allclose(model(torch.tensor([1, 2, 3]), start),
                          model(torch.tensor([3, 1, 2]), start), atol=1e-6)


def test_frozen_vectors_do_not_change():
    vectors = torch.randn(10, 4)
    rows = [(torch.tensor([i % 5 + 1, 2]), i % 2) for i in range(20)]
    model = fit(vectors, rows, rows, freeze=True, epochs=2)
    assert torch.equal(model.embedding.weight, vectors)


def test_learns_a_separable_toy_problem():
    rows = [(torch.tensor([1, 3]), 1), (torch.tensor([2, 3]), 0)] * 100
    model = fit(torch.randn(4, 8), rows, rows, epochs=10)
    assert evaluate(model, rows)[1] == 1.0
