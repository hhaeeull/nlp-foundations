import numpy as np
import pytest

from semantic_search.data import build_benchmark
from semantic_search.metrics import average_precision, score
from semantic_search.retrievers import BM25, TfIdf, tokenize, top_k

DOCUMENTS = ["How do I learn to cook pasta?",
             "What is the capital of France?",
             "Which city is the capital of Germany?",
             "How can I learn Python quickly?"]


def test_average_precision_depends_on_order():
    assert average_precision([7, 1, 2], {7}) == 1.0
    assert average_precision([1, 2, 7], {7}) == pytest.approx(1 / 3)


def test_average_precision_counts_missed_answers():
    # One of two answers found at rank 1: half of what was possible.
    assert average_precision([7, 1, 2], {7, 9}) == 0.5


def test_score_averages_over_queries():
    assert score([[1], [2]], [{1}, {3}]) == {"hit": 0.5, "map": 0.5}


def test_top_k_is_sorted_by_score():
    assert top_k(np.array([[0.1, 0.9, 0.5, 0.7]]), 3) == [[1, 3, 2]]


@pytest.mark.parametrize("retriever", [TfIdf, BM25])
def test_best_match_comes_first(retriever):
    results = retriever().fit(DOCUMENTS).search(["learning python", "capital city of Germany"], k=2)
    assert [r[0] for r in results] == [3, 2]
    assert results[1] == [2, 1]


def test_bm25_matches_the_formula():
    documents = ["cat cat dog", "dog", "bird"]
    scores = BM25(k1=1.5, b=0.75).fit(documents).scores(["cat"])[0]
    idf = np.log(1 + (3 - 1 + 0.5) / (1 + 0.5))
    norm = 1.5 * (0.25 + 0.75 * 3 / (5 / 3))
    assert scores == pytest.approx([idf * 2 * 2.5 / (2 + norm), 0, 0])


def test_tokenize_stems_and_drops_stop_words():
    assert tokenize("How are the Cats running?") == ["cat", "run"]


def test_benchmark_excludes_queries_and_keeps_all_answers():
    questions = {str(i): f"question {i}" for i in range(30)}
    duplicates = [("0", "1"), ("0", "2"), ("3", "4"), ("5", "6")]
    data = build_benchmark(questions, duplicates, n_queries=3, n_distractors=5)
    assert len(data.queries) == 3
    assert not set(data.queries) & set(data.documents)
    pairs = {frozenset((questions[a], questions[b])) for a, b in duplicates}
    for query, relevant in zip(data.queries, data.relevant):
        expected = {q for pair in pairs if query in pair for q in pair} - {query}
        assert {data.documents[i] for i in relevant} == expected
