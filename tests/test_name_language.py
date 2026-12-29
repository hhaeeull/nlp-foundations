from name_language.data import build_vocabs, encode, read_names
from name_language.model import LanguageIdentifier
from name_language.train import evaluate, fit


def test_read_names(tmp_path):
    path = tmp_path / "names"
    path.write_text("Takara, Japanese\n\nBlanc, French\n", encoding="utf-8")
    assert read_names(path) == [("Takara", "Japanese"), ("Blanc", "French")]


def test_name_shorter_than_window():
    model = LanguageIdentifier(n_chars=5, n_languages=3, window=4)
    assert model(encode(["a"], {"<pad>": 0, "<unk>": 1, "a": 2})).shape == (1, 3)


def test_unseen_character_uses_unk():
    chars, _ = build_vocabs([("ab", "X")])
    assert encode(["z"], chars).tolist() == [[1]]


def test_learns_a_separable_toy_problem():
    rows = [("aba" + c, "A") for c in "abab"] * 10 + [("xyx" + c, "B") for c in "xyxy"] * 10
    model, chars, languages = fit(rows, rows, epochs=15)
    assert evaluate(model, rows, chars, languages, "cpu")[1] == 1.0
