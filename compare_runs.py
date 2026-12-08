"""
Compare condition A across two runs of the main experiment (e.g. recursive vs page-level
chunking, or scoped vs no-scope), question by question, with a paired bootstrap 95% interval.

Usage:
    python compare_runs.py RUN_1/results_per_question.csv RUN_2/results_per_question.csv
    (the difference printed is RUN_2 minus RUN_1)

Example:
    python compare_runs.py results/scoped/results_per_question.csv results/scoped_page/results_per_question.csv

Both runs must use the same questions. Runs are made at temperature 0, but a hosted model can
still give slightly different answers between runs, so a small difference may be run-to-run noise.
"""
import sys

import numpy as np
import pandas as pd

PRICE_IN_USD, PRICE_OUT_USD, USD_TO_EUR = 0.15, 0.60, 0.87   # keep in sync with the experiment


def load_a(path):
    df = pd.read_csv(path)
    a = df[df["pipeline"].str.startswith("A")].copy()
    a["answered"] = (~a["refused"].astype(bool)).astype(float)
    a["cost_eur"] = (a["input_tokens"] * PRICE_IN_USD
                     + a["output_tokens"] * PRICE_OUT_USD) / 1e6 * USD_TO_EUR
    return a.drop_duplicates("question").set_index("question")


def paired_ci(d, n_boot=5000, seed=0):
    d = np.asarray(d, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
    return d.mean(), lo, hi


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    a1, a2 = load_a(sys.argv[1]), load_a(sys.argv[2])
    common = a1.index.intersection(a2.index)
    print(f"{len(common)} questions in both runs "
          f"({len(a1)} in run 1, {len(a2)} in run 2)\n")
    a1, a2 = a1.loc[common], a2.loc[common]

    metrics = [
        ("correctness (LLM judge)", "correctness", None),
        ("numeric accuracy (final number)", "num_match_final", "num_ref"),
        ("faithfulness (RAGAS)", "faithfulness", None),
        ("answer relevancy (RAGAS)", "answer_relevancy", None),
        ("coverage (share answered)", "answered", None),
        ("cost per question (EUR)", "cost_eur", None),
    ]
    print("Run 2 minus run 1, condition A")
    for label, col, mask in metrics:
        if col not in a1.columns:
            continue
        x1, x2 = a1[col].astype(float), a2[col].astype(float)
        keep = pd.Series(True, index=common)
        if mask:
            keep = a1[mask].astype(bool) & a2[mask].astype(bool)
        d = (x2 - x1)[keep].dropna()
        mean, lo, hi = paired_ci(d)
        verdict = "interval excludes 0" if (lo > 0 or hi < 0) else "no clear difference"
        print(f"{label:36s}: {mean:+.3f}  [{lo:+.3f}, {hi:+.3f}]  n={len(d):3d}  -> {verdict}")

    better = int(((a2["correctness"] - a1["correctness"]) > 0).sum())
    worse = int(((a2["correctness"] - a1["correctness"]) < 0).sum())
    print(f"\nQuestions where correctness differs: run 2 better {better}, run 2 worse {worse}, "
          f"same {len(common) - better - worse}")
    print("Note: run-to-run noise exists even at temperature 0; read small differences with care.")


if __name__ == "__main__":
    main()
