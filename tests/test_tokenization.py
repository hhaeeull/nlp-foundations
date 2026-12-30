import numpy as np
import pandas as pd

from tokenization.data import read_nouns
from tokenization.subtokens_by_gender import count_subtokens, distinct_nouns, gender_effect, summarize

ROWS = [
    "1\tLa\tle\tDET\t_\tGender=Fem|Number=Sing\t2\tdet\t_\t_",
    "2\tmaison\tmaison\tNOUN\t_\tGender=Fem|Number=Sing\t0\troot\t_\t_",
    "3\tchat\tchat\tNOUN\t_\tGender=Masc|Number=Sing\t2\tnmod\t_\t_",
    "4\tfois\tfois\tNOUN\t_\t_\t2\tnmod\t_\t_",
]


def test_only_nouns_with_gender_are_counted(tmp_path):
    path = tmp_path / "toy.conllu"
    path.write_text("# text\n" + "\n".join(ROWS) + "\n\n", encoding="utf-8")
    nouns = read_nouns([path])
    assert nouns.values.tolist() == [["maison", "Fem"], ["chat", "Masc"]]
    table = summarize(count_subtokens(nouns, list))
    assert table.loc["Fem", "mean"] == 6 and table.loc["Masc", "mean"] == 4


def test_each_noun_counts_once_and_ambiguous_ones_are_dropped():
    nouns = pd.DataFrame([("maison", "Fem")] * 3 + [("chat", "Masc"), ("tour", "Fem"), ("tour", "Masc")],
                         columns=["lemma", "gender"])
    lemmas = distinct_nouns(count_subtokens(nouns, list)).set_index("lemma")
    assert sorted(lemmas.index) == ["chat", "maison"]
    assert lemmas.loc["maison", ["frequency", "length"]].tolist() == [3, 6]


def test_length_explains_a_difference_that_is_only_length():
    # One piece per three letters for every gender, but the feminine nouns are longer.
    lengths = {"Fem": [6, 9, 12, 15], "Masc": [3, 6, 9, 12]}
    lemmas = pd.DataFrame([(g, n, n / 3) for g, ns in lengths.items() for n in ns],
                          columns=["gender", "length", "subtokens"])
    assert np.isclose(gender_effect(lemmas)["Fem"], 1)
    assert np.isclose(gender_effect(lemmas, ("length",))["Fem"], 0)
