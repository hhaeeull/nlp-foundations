from name_language.data import build_vocabs, clean, encode, split_names
from name_language.model import LanguageIdentifier
from name_language.train import evaluate, fit, mark_edges, predict, score


def test_accents_do_not_give_the_language_away():
    assert clean(" Peláez ") == "Pelaez" and clean("Ślusarski") == "Slusarski"
    assert clean("O'Neal") == "O'Neal"


def test_a_name_never_crosses_the_split():
    rows = [(f"n{i}", "A") for i in range(50)] + [(f"n{i}", "B") for i in range(25, 75)]
    splits = split_names(rows)
    assert sorted(row for split in splits for row in split) == sorted(rows)
    names = [{name for name, _ in split} for split in splits]
    assert not names[0] & names[1] and not names[0] & names[2] and not names[1] & names[2]


def test_name_shorter_than_window():
    model = LanguageIdentifier(n_chars=5, n_languages=3, windows=(1, 2, 4))
    assert model(encode(["a"], {"<pad>": 0, "<unk>": 1, "a": 2})).shape == (1, 3)


def test_unseen_character_uses_unk():
    chars, _ = build_vocabs([("ab", "X")])
    assert encode(["z"], chars).tolist() == [[1]]


def test_learns_a_separable_toy_problem():
    rows = [("aba" + c, "A") for c in "abab"] * 10 + [("xyx" + c, "B") for c in "xyxy"] * 10
    model, chars, languages = fit(rows, rows, epochs=15)
    assert evaluate(model, rows, chars, languages, "cpu")[1] == 1.0


def test_edges_separate_what_is_only_a_matter_of_position():
    rows = [(a + "ski", "end") for a in "abcdefgh"] * 5 + [("ski" + a, "start") for a in "abcdefgh"] * 5
    marked = mark_edges(rows)
    model, chars, languages = fit(marked, marked, epochs=20, windows=(1, 2, 3))
    assert predict(model, ["^aski$", "^skia$"], chars, languages) == ["end", "start"]


def test_macro_f1_shows_ignored_languages():
    result = score(["Russian"] * 9 + ["Korean"], ["Russian"] * 10)
    assert result["accuracy"] == 0.9
    assert result["f1"]["Korean"] == 0 and result["macro_f1"] < 0.1
