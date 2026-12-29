import torch

from ner.data import batches, build_vocabs
from ner.metrics import extract_entities, score
from ner.model import Tagger

SENTENCES = [
    [("EU", "NNP", "I-ORG"), ("rejects", "VBZ", "O"), ("German", "JJ", "I-MISC")],
    [("Peter", "NNP", "I-PER")],
]


def test_iob1_entities():
    assert extract_entities(["I-PER", "I-PER", "O", "I-LOC"]) == {("PER", 0, 2), ("LOC", 3, 4)}


def test_b_tag_splits_adjacent_entities_of_same_type():
    assert extract_entities(["I-LOC", "B-LOC", "I-LOC"]) == {("LOC", 0, 1), ("LOC", 1, 3)}


def test_type_change_splits_entities():
    assert extract_entities(["I-PER", "I-LOC"]) == {("PER", 0, 1), ("LOC", 1, 2)}


def test_wrong_boundary_is_not_a_match():
    result = score([["I-PER", "I-PER", "O"]], [["I-PER", "O", "O"]])
    assert result["f1"] == 0 and result["accuracy"] == 2 / 3


def test_all_o_has_high_accuracy_but_zero_f1():
    result = score([["O"] * 9 + ["I-PER"]], [["O"] * 10])
    assert result["accuracy"] == 0.9 and result["f1"] == 0


def test_padding_does_not_change_attention_output():
    vocabs = build_vocabs(SENTENCES)
    model = Tagger(len(vocabs["word"]), len(vocabs["pos"]), len(vocabs["ner"]),
                   use_attention=True, use_pos=True).eval()
    words, pos, _ = next(batches(SENTENCES[1:], vocabs, 1))
    padded = torch.nn.functional.pad(words, (0, 3)), torch.nn.functional.pad(pos, (0, 3))
    assert torch.allclose(model(words, pos)[0, 0], model(*padded)[0, 0], atol=1e-6)


def test_unknown_word_maps_to_unk():
    vocab = build_vocabs(SENTENCES)["word"]
    assert vocab.encode(["never-seen"]) == [vocab.unk]
