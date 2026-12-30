"""Compare the retrievers on the same queries and index.

    python -m semantic_search.evaluate --distractors 10000 100000 --seeds 0 1 2
"""
import argparse
import json
import statistics
import time
from pathlib import Path

from semantic_search.data import build_benchmark, download, read_pairs
from semantic_search.metrics import score
from semantic_search.retrievers import BM25, SentenceEmbedding, TfIdf

RETRIEVERS = {"tfidf": TfIdf, "bm25": BM25, "embedding": SentenceEmbedding}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrievers", nargs="+", choices=RETRIEVERS, default=list(RETRIEVERS))
    parser.add_argument("--queries", type=int, default=1000)
    parser.add_argument("--distractors", type=int, nargs="+", default=[10_000])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--out", default="semantic_search/results.json")
    args = parser.parse_args()

    questions, duplicates = read_pairs(download())
    results = []
    for n_distractors in args.distractors:
        for name in args.retrievers:
            runs = []
            for seed in args.seeds:
                data = build_benchmark(questions, duplicates, args.queries, n_distractors, seed)
                start = time.perf_counter()
                rankings = RETRIEVERS[name]().fit(data.documents).search(data.queries, args.k)
                run = {"seed": seed, "documents": len(data.documents),
                       **score(rankings, data.relevant),
                       # Same documents, but listed in index order instead of by score.
                       "map_index_order": score([sorted(r) for r in rankings], data.relevant)["map"],
                       "seconds": round(time.perf_counter() - start, 1)}
                runs.append(run)
                print(name, run, flush=True)
            results.append({"retriever": name, "distractors": n_distractors, "runs": runs})
            print(f"== {name} {n_distractors}: MAP@{args.k} "
                  f"{statistics.mean(r['map'] for r in runs):.4f}", flush=True)
    Path(args.out).write_text(json.dumps({"k": args.k, "queries": args.queries,
                                          "results": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
