import sys

import numpy as np
import pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else "results_per_question.csv"
df = pd.read_csv(path)

PRICE_IN_USD, PRICE_OUT_USD, USD_TO_EUR = 0.15, 0.60, 0.87   
df["cost_eur"] = (df["input_tokens"] * PRICE_IN_USD
                  + df["output_tokens"] * PRICE_OUT_USD) / 1e6 * USD_TO_EUR
df["answered"] = (~df["refused"].astype(bool)).astype(float)
df["qid"] = df.groupby("pipeline").cumcount()

arms = list(dict.fromkeys(df["pipeline"]))


def arm(letter):
    for a in arms:
        if a.startswith(letter):
            return a
    return None



METRICS = [
    ("correctness", "correctness (LLM judge)", True),
    ("num_match_final", "numeric accuracy (final number)", True),
    ("faithfulness", "faithfulness (RAGAS)", True),
    ("answer_relevancy", "answer relevancy (RAGAS)", True),
    ("answered", "coverage (share answered)", True),
    ("unsupported_number", "answers with an untraceable number", False),
]

rng = np.random.default_rng(0)
changed_rows = []


def paired_ci(d, n_boot=5000):
    d = np.asarray(d, dtype=float)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return d.mean(), lo, hi


def compare(x_name, y_name):
    """Difference X minus Y, paired by question."""
    x = df[df["pipeline"] == x_name].set_index("qid")
    y = df[df["pipeline"] == y_name].set_index("qid")
    common = x.index.intersection(y.index)
    x, y = x.loc[common], y.loc[common]

    print("=" * 78)
    print(f"{x_name}  minus  {y_name}   ({len(common)} paired questions)")
    print("=" * 78)
    for col, label, higher_better in METRICS:
        if col not in df.columns:
            continue
        d = (x[col].astype(float) - y[col].astype(float)).dropna()
        if len(d) == 0:
            continue
        mean, lo, hi = paired_ci(d)
        if lo <= 0 <= hi:
            verdict = "no clear difference"
        else:
            better = (mean > 0) == higher_better
            verdict = "X better" if better else "X worse"
        print(f"{label:38s}: {mean:+.3f}  [{lo:+.3f}, {hi:+.3f}]  n={len(d):3d}  -> {verdict}")

    changed = x["response"].fillna("").str.strip() != y["response"].fillna("").str.strip()
    print(f"\nAnswers that differ: {int(changed.sum())} of {len(common)} ({changed.mean():.0%})")
    if "correctness" in df.columns and changed.any():
        cx, cy = x.loc[changed, "correctness"], y.loc[changed, "correctness"]
        print(f"Among those -> X better: {int((cx > cy).sum())}, X worse: {int((cx < cy).sum())},"
              f" same correctness: {int((cx == cy).sum())}")
        part = pd.DataFrame({
            "comparison": f"{x_name} vs {y_name}",
            "question": x.loc[changed, "question"],
            "answer_Y": y.loc[changed, "response"],
            "answer_X": x.loc[changed, "response"],
            "reference": x.loc[changed, "reference"],
            "correctness_Y": cy, "correctness_X": cx,
        })
        changed_rows.append(part)

    tok = x["total_tokens"].mean() / y["total_tokens"].mean()
    cost = x["cost_eur"].mean() / y["cost_eur"].mean()
    lat = x["latency_s"].mean() / y["latency_s"].mean()
    print(f"Tokens x{tok:.2f}   cost x{cost:.2f}   latency x{lat:.2f}   "
          f"(cost per 1,000 queries: EUR {x['cost_eur'].mean() * 1000:.2f} vs "
          f"{y['cost_eur'].mean() * 1000:.2f})\n")


base = arm("A")
for other in arms:
    if other != base:
        compare(other, base)
for hi_letter, lo_letter in (("D", "B"), ("D", "C")):
    if arm(hi_letter) and arm(lo_letter):
        compare(arm(hi_letter), arm(lo_letter))

if changed_rows:
    pd.concat(changed_rows).to_csv("changed_answers.csv", index=False)
    print("Saved: changed_answers.csv (read the rows where correctness got worse)")

if "refused" in df.columns:
    print("\nRefusal rate by condition:")
    print(df.groupby("pipeline")["refused"].mean().round(3).to_string())
print("\nNote: 'untraceable number' is the rule layer's own objective, so a low rate for C and D"
      " is expected and is not independent evidence of accuracy.")
