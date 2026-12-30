"""Ranking metrics over the top-k results. The order of `ranked` matters."""


def hit(ranked, relevant):
    return float(any(d in relevant for d in ranked))


def average_precision(ranked, relevant):
    """Mean of the precision at each relevant result, over all results that could be found."""
    found = total = 0
    for rank, d in enumerate(ranked, start=1):
        if d in relevant:
            found += 1
            total += found / rank
    return total / min(len(relevant), len(ranked))


def score(rankings, relevant):
    n = len(rankings)
    return {"hit": sum(map(hit, rankings, relevant)) / n,
            "map": sum(map(average_precision, rankings, relevant)) / n}
