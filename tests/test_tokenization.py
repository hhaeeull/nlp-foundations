from tokenization.subtokens_by_gender import count_subtokens, read_nouns, summarize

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
