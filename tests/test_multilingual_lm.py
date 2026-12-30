import io
import math
import struct
from pathlib import Path

import pytest

icu = pytest.importorskip("icu")
pytest.importorskip("sentencepiece")

from multilingual_lm import lm
from multilingual_lm.data import article_text, join_words, normalize, read_records, sentences, words
from multilingual_lm.evaluate import type_token_ratio
from multilingual_lm.languages import LANGUAGES, MORPHOLOGY

needs_kenlm = pytest.mark.skipif(not Path(lm.kenlm("lmplz")).exists(), reason="KenLM is not built")


def message(number, payload):
    size, length = len(payload), b""
    while size > 127:
        length += bytes([size & 127 | 128])
        size >>= 7
    return bytes([number << 3 | 2]) + length + bytes([size]) + payload


def test_reads_text_from_a_tfrecord():
    text = "한국어 " * 100
    def entry(key, value):
        return message(1, message(1, key) + message(2, message(1, message(1, value))))
    example = message(1, entry(b"wikidata_id", b"Q1") + entry(b"text", text.encode()))
    record = struct.pack("<Q", len(example)) + b"\0" * 4 + example + b"\0" * 4
    assert [article_text(r) for r in read_records(io.BytesIO(record * 2))] == [text, text]
    with pytest.raises(EOFError):
        list(read_records(io.BytesIO(record[:-9])))


def test_titles_and_headings_are_not_sentences():
    article = ("\n_START_ARTICLE_\nA long article title\n_START_SECTION_\nA section heading\n"
               "_START_PARAGRAPH_\nThe first sentence. The second one._NEWLINE_A third sentence.")
    breaker = icu.BreakIterator.createSentenceInstance(icu.Locale("en"))
    assert list(sentences(article, breaker)) == ["The first sentence.", "The second one.", "A third sentence."]


@pytest.mark.parametrize("lang, text", [
    ("ko", "나는 '학교'에 갔다. 😀 좋았다!"), ("en", "Don't (really) go, 3.5 times."),
    ("ja", "私は東京に住んでいます。"), ("th", "ฉันรักภาษาไทย มาก"), ("ar", "ذهبت إلى المدرسة.")])
def test_words_lose_nothing(lang, text):
    tokens = words(normalize(text), icu.BreakIterator.createWordInstance(icu.Locale(lang)))
    assert len(tokens) > 2 and not any(" " in t for t in tokens)
    assert join_words(tokens) == normalize(text)


def test_type_token_ratio_ignores_case_and_punctuation():
    assert type_token_ratio([["The", "cat", "\uffed."], ["the", "dog"]]) == 3 / 4


def test_each_language_has_one_type():
    assert len(LANGUAGES) == len(set(LANGUAGES)) == sum(map(len, MORPHOLOGY.values())) == 41


@needs_kenlm
def test_scores_match_the_model(tmp_path):
    model = lm.train(["a b", "a b", "a c"] * 5, tmp_path / "m", order=2)
    known, unknown = lm.score(model, ["a b", "a z"])
    assert [u for u, _ in known] == [False] * 3 and [u for u, _ in unknown] == [False, True, False]
    # All continuations of "a", the unknown word included, must share a probability of 1.
    p = sum(2 ** -lm.score(model, [f"a {w}"])[0][1][1] for w in ("b", "c", "a", "z"))
    end = 2 ** -lm.score(model, ["a"])[0][1][1]
    assert math.isclose(p + end, 1, abs_tol=1e-3)


@needs_kenlm
def test_unknown_words_cost_their_spelling(tmp_path):
    train = ["ab ba", "ba ab ab", "aab bba"] * 5
    short = lm.word_bits(train, ["ab abb"], tmp_path / "s", order=2)
    long = lm.word_bits(train, ["ab abbabbabb"], tmp_path / "l", order=2)
    assert short["unknown_rate"] == long["unknown_rate"] == .5
    assert short["prediction_bits"] == long["prediction_bits"]
    assert long["spelling_bits"] > short["spelling_bits"] > 0
    assert lm.word_bits(train, ["ab ba"], tmp_path / "k", order=2)["spelling_bits"] == 0
