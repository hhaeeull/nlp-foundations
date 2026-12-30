"""N-gram language models with KenLM, measured in bits so that different units can be compared."""
import math
import os
import re
import subprocess
from collections import Counter
from pathlib import Path

BITS_PER_LOG10 = math.log2(10)
UNSEEN_CHAR_BITS = 16  # a character never seen in training is written out as 16 bits
SCORE = re.compile(r"(.*)=(\d+) \d+ (\S+)")


def kenlm(tool):
    return str(Path(os.environ.get("KENLM_BIN", "kenlm/build/bin")) / tool)


def train(lines, path, order=5):
    """Kneser-Ney model of whitespace separated units."""
    arpa = f"{path}.arpa"
    subprocess.run([kenlm("lmplz"), "-o", str(order), "-S", "10%", "-T", str(Path(path).parent),
                    "--discount_fallback", "--skip_symbols", "--arpa", arpa],
                   input="\n".join(lines) + "\n", text=True, check=True, capture_output=True)
    subprocess.run([kenlm("build_binary"), arpa, f"{path}.bin"], check=True, capture_output=True)
    os.remove(arpa)
    return f"{path}.bin"


def score(model, lines):
    """For each line, a list of (is unknown, bits) per unit. The last one is the end of the line."""
    out = subprocess.run([kenlm("query"), "-v", "word", model], input="\n".join(lines) + "\n",
                         text=True, check=True, capture_output=True).stdout
    result, line = [], []
    for unit in out.rstrip("\n").rstrip("\t").split("\t"):  # KenLM does not separate the lines
        text, index, log10 = SCORE.fullmatch(unit).groups()
        line.append((index == "0", -float(log10) * BITS_PER_LOG10))
        if text == "</s>":
            result.append(line)
            line = []
    if len(result) != len(lines):
        raise RuntimeError(f"KenLM scored {len(result)} of {len(lines)} lines")
    return result


def subword_bits(train_lines, test_lines, path, order=5):
    """Bits needed for the test lines when every unit can be spelled with known units."""
    scores = score(train(train_lines, path, order), test_lines)
    return sum(bits + unknown * UNSEEN_CHAR_BITS for line in scores for unknown, bits in line)


def word_bits(train_lines, test_lines, path, order=5):
    """Bits for the test lines with a word model, and the share spent on unknown words.

    A word model only says "unknown word here". To be comparable with a subword model it must
    also pay for spelling that word, which a character model trained on the known words does.
    """
    scores = score(train(train_lines, path, order), test_lines)
    known = sorted({word for line in train_lines for word in line.split()})
    speller = train([" ".join(word) for word in known], f"{path}.chars", order)
    tokens = [word for line in test_lines for word in line.split()]
    is_unknown = [unknown for line in scores for unknown, _ in line[:-1]]
    unknown_words = Counter(w for w, unknown in zip(tokens, is_unknown, strict=True) if unknown)
    spelling = 0.0
    if unknown_words:
        spelled = score(speller, [" ".join(word) for word in unknown_words])
        spelling = sum(n * sum(bits + unknown * UNSEEN_CHAR_BITS for unknown, bits in chars)
                       for n, chars in zip(unknown_words.values(), spelled, strict=True))
    prediction = sum(bits for line in scores for _, bits in line)
    return {"bits": prediction + spelling, "spelling_bits": spelling,
            "prediction_bits": prediction, "units": len(tokens) + len(test_lines),
            "unknown_rate": sum(is_unknown) / len(tokens)}
