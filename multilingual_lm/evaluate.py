"""Does splitting words into pieces help more in languages with many word forms?

    python -m multilingual_lm.evaluate --workers 4
"""
import argparse
import io
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import sentencepiece
from scipy.stats import spearmanr

from multilingual_lm.data import JOINER, is_word, join_words, load_sentences
from multilingual_lm.languages import LANGUAGES, TYPE_OF
from multilingual_lm.lm import subword_bits, word_bits


def type_token_ratio(token_lists):
    """Distinct words / words. Only comparable between texts with the same number of words."""
    tokens = [t.removeprefix(JOINER).lower() for tokens in token_lists for t in tokens if is_word(t)]
    return len(set(tokens)) / len(tokens)


def segmenter(sentences, vocab_size):
    model = io.BytesIO()
    sentencepiece.SentencePieceTrainer.train(
        sentence_iterator=iter(sentences), model_writer=model, vocab_size=vocab_size,
        model_type="bpe", character_coverage=1.0, byte_fallback=True, normalization_rule_name="identity",
        max_sentence_length=10_000, num_threads=1, minloglevel=2)
    return sentencepiece.SentencePieceProcessor(model_proto=model.getvalue())


def evaluate(lang, n_train, n_test, vocab_size):
    train_words = load_sentences(lang, "train", n_train)
    train = [join_words(w) for w in train_words]
    test_words = load_sentences(lang, "test", n_test, exclude=train)
    test = [join_words(w) for w in test_words]
    chars = sum(len(s) for s in test)
    pieces = segmenter(train, vocab_size)
    with tempfile.TemporaryDirectory() as tmp:
        word = word_bits([" ".join(w) for w in train_words], [" ".join(w) for w in test_words], f"{tmp}/word")
        encode = [[" ".join(p) for p in pieces.encode(s, out_type=str)] for s in (train, test)]
        subword = subword_bits(*encode, f"{tmp}/subword")
        n_pieces = sum(len(line.split()) for line in encode[1]) + len(test)
    result = {
        "language": lang, "type": TYPE_OF[lang], "train_sentences": len(train), "test_sentences": len(test),
        "test_chars": chars, "ttr": type_token_ratio(train_words),
        "unknown_rate": word["unknown_rate"],
        "word_bpc": word["bits"] / chars, "subword_bpc": subword / chars,
        "saving": 1 - subword / word["bits"],
        # What the 2024 version compared: perplexity per unit, with a different unit on each side.
        "word_perplexity": 2 ** (word["prediction_bits"] / word["units"]),
        "subword_perplexity": 2 ** (subword / n_pieces),
    }
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--languages", nargs="+", choices=LANGUAGES, default=LANGUAGES)
    parser.add_argument("--train", type=int, default=500_000, help="number of words")
    parser.add_argument("--test", type=int, default=50_000, help="number of words")
    parser.add_argument("--vocab", type=int, default=16_000)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", default="multilingual_lm/results.json")
    args = parser.parse_args()

    run = partial(evaluate, n_train=args.train, n_test=args.test, vocab_size=args.vocab)
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(run, args.languages))
    summary = {}
    if len(results) > 2:
        for name in ("unknown_rate", "word_bpc", "subword_bpc", "saving"):
            rho, p = spearmanr([r["ttr"] for r in results], [r[name] for r in results])
            summary[f"ttr_vs_{name}"] = {"spearman": rho, "p": p}
        print(json.dumps(summary, indent=2))
    config = {k: v for k, v in vars(args).items() if k not in ("out", "workers", "languages")}
    Path(args.out).write_text(json.dumps({"config": config, "summary": summary, "results": results},
                                         indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
