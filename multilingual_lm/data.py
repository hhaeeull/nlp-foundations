"""Sentences from Wiki-40B, read straight from the public TFRecord files (no TensorFlow needed)."""
import json
import struct
import unicodedata
from pathlib import Path
from urllib.request import urlopen

import icu

BASE_URL = "https://storage.googleapis.com/tfds-data/datasets/wiki40b/{lang}/1.3.0/"
JOINER = "\uffed"  # marks a token that was not preceded by a space


def read_varint(data, pos):
    value = shift = 0
    while True:
        byte = data[pos]
        pos += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, pos
        shift += 7


def fields(data):
    """Yield (field number, bytes) for the length-delimited fields of a protobuf message."""
    pos = 0
    while pos < len(data):
        key, pos = read_varint(data, pos)
        if key & 7 != 2:
            raise ValueError(f"unexpected wire type {key & 7}")
        size, pos = read_varint(data, pos)
        yield key >> 3, data[pos:pos + size]
        pos += size


def article_text(example):
    """The "text" feature of a serialized tf.train.Example."""
    for _, features in fields(example):
        for _, entry in fields(features):
            key, feature = (value for _, value in fields(entry))
            if key == b"text":
                _, bytes_list = next(fields(feature))
                _, text = next(fields(bytes_list))
                return text.decode("utf-8")
    raise ValueError("no text feature")


def read_records(stream):
    """Records of a TFRecord stream: length (8 bytes), checksum (4), data, checksum (4)."""
    while len(header := stream.read(12)) == 12:
        size, = struct.unpack("<Q", header[:8])
        data = stream.read(size + 4)
        if len(data) < size + 4:
            raise EOFError("truncated record")
        yield data[:size]


def split_text(text, iterator):
    iterator.setText(text)
    # ICU counts UTF-16 units, so cut the UTF-16 form instead of the Python string.
    raw, start = text.encode("utf-16-le"), 0
    for end in iterator:
        yield raw[2 * start:2 * end].decode("utf-16-le")
        start = end


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).replace(JOINER, "").split())


def paragraphs(article):
    """Body text only: titles and section headings are not sentences."""
    lines = article.split("\n")
    for marker, line in zip(lines, lines[1:]):
        if marker.strip() == "_START_PARAGRAPH_":
            yield from line.split("_NEWLINE_")


def sentences(article, iterator, max_chars=1000):
    for paragraph in paragraphs(article):
        for sentence in split_text(normalize(paragraph), iterator):
            sentence = sentence.strip()
            if 10 <= len(sentence) <= max_chars and "<" not in sentence:
                yield sentence


def words(sentence, iterator):
    """Split into words and punctuation. Joining them back gives the original sentence."""
    tokens, spaced = [], True
    for piece in split_text(sentence, iterator):
        if piece.isspace():
            spaced = True
            continue
        tokens.append(piece if spaced else JOINER + piece)
        spaced = False
    return tokens


def join_words(tokens):
    return " ".join(tokens).replace(" " + JOINER, "")


def is_word(token):
    return any(c.isalnum() for c in token)


def load_sentences(lang, split, n_words, exclude=(), cache="data/wiki40b"):
    """Distinct tokenized sentences with n_words words in total. Only the needed part is downloaded."""
    path = Path(cache) / f"{lang}.{split}.{n_words}.txt"
    if path.exists():
        return [line.split(" ") for line in path.read_text(encoding="utf-8").split("\n")]
    base = BASE_URL.format(lang=lang)
    with urlopen(base + "dataset_info.json") as response:
        info = json.load(response)
    n_shards = next(len(s["shardLengths"]) for s in info["splits"] if s["name"] == split)
    locale = icu.Locale(lang)
    sentence_breaker = icu.BreakIterator.createSentenceInstance(locale)
    word_breaker = icu.BreakIterator.createWordInstance(locale)

    def stream_sentences():
        for shard in range(n_shards):
            with urlopen(f"{base}wiki40b-{split}.tfrecord-{shard:05d}-of-{n_shards:05d}") as stream:
                for record in read_records(stream):
                    yield from sentences(article_text(record), sentence_breaker)

    result, seen, total = [], set(exclude), 0
    for sentence in stream_sentences():
        if sentence in seen:
            continue
        seen.add(sentence)
        result.append(words(sentence, word_breaker))
        total += sum(map(is_word, result[-1]))
        if total >= n_words:
            break
    else:
        raise ValueError(f"{lang}: only {total} words in {split}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(" ".join(tokens) for tokens in result), encoding="utf-8")
    return result
