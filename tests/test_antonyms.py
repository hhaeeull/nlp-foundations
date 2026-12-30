import io

import numpy as np

from antonyms.data import parse_pairs, parse_word2vec, random_pairs
from antonyms.evaluate import closer_synonym_rate, evaluate

VECTORS = {w: np.array(v, dtype=np.float32) for w, v in
           {"hot": (1, 0), "warm": (.8, .6), "cold": (.96, .28), "tea": (0, 1)}.items()}


def test_null_and_nan_are_words():
    assert parse_pairs("valid\tnull\t1\nnan\tgrandmother\t0\n") == [("valid", "null", True), ("nan", "grandmother", False)]


def test_word2vec_format_keeps_wanted_words_as_unit_vectors():
    raw = b"2 2\nhot " + np.array([3, 4], "<f4").tobytes() + b"\ncold " + np.array([1, 0], "<f4").tobytes()
    vectors = parse_word2vec(io.BytesIO(raw), {"hot"})
    assert list(vectors) == ["hot"]
    assert np.allclose(vectors["hot"], [.6, .8])


def test_random_pairs_are_not_known_pairs():
    pairs = [(f"a{i}", f"b{i}", False) for i in range(20)]
    assert not {frozenset(p) for p in random_pairs(pairs)} & {frozenset(p[:2]) for p in pairs}


def test_only_words_with_both_relations_are_counted():
    pairs = [("hot", "warm", False), ("hot", "cold", True), ("tea", "warm", False)]
    assert closer_synonym_rate(pairs, [.9, .5, .1]) == (1.0, 1)
    assert closer_synonym_rate(pairs, [.5, .9, .1]) == (0.0, 1)


def test_unknown_words_are_skipped_not_guessed():
    pairs = [("hot", "warm", False), ("hot", "cold", True), ("tea", "missing", False), ("tea", "warm", False)]
    result = evaluate(pairs, VECTORS)
    assert (result["pairs"], result["skipped"]) == (3, 1)
    assert np.isclose(result["similarity"]["antonym"], .96)
    assert result["auc_synonym_vs_antonym"] == 0.0
