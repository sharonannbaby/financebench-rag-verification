"""
Labels (type exactly one of these in the 'label' column):
  refusal        says "not stated" although the answer exists in the filing
  wrong_number   a number that contradicts the filing (intrinsic hallucination)
  wrong_period   right kind of figure but wrong year / row / column / company
  unit_scale     million vs billion or % vs absolute
  invented       adds facts that are not in the filing (extrinsic hallucination)
  reasoning      right inputs, wrong arithmetic or logic
  judge_error    the answer is actually correct; the judge was wrong
  other          anything else (explain in 'note')
"""
import argparse
import math
import os

import pandas as pd

LABELS = ["refusal", "wrong_number", "wrong_period", "unit_scale", "invented",
          "reasoning", "judge_error", "other"]
HALLUC = {"wrong_number": "intrinsic", "invented": "extrinsic"}


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def make(results, outdir, seed=0):
    df = pd.read_csv(results)
    a = df[df["pipeline"].str.startswith("A")].copy()
    a = a[a["correctness"] < 1].copy()
    other = {}
    for key in ("B", "C", "D"):
        s = df[df["pipeline"].str.startswith(key)].set_index("question")["response"]
        other[key] = s
    a["B_response"] = a["question"].map(other["B"])
    a["D_response"] = a["question"].map(other["D"])
    cols = ["financebench_id"] if "financebench_id" in a.columns else []
    cols += ["question", "reference", "response", "correctness", "refused",
             "gold_page_retrieved", "B_response", "D_response"]
    sheet = a[cols].rename(columns={"response": "A_response"}).sample(frac=1, random_state=seed)
    sheet["label"] = ""
    sheet["note"] = ""
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "labelling_sheet.csv")
    sheet.to_csv(path, index=False)
    print(f"{len(sheet)} imperfect answers written to {path}")
    print("Fill the 'label' column using:", ", ".join(LABELS))


def report(sheet, outdir):
    df = pd.read_csv(sheet)
    df["label"] = df["label"].fillna("").astype(str).str.strip().str.lower()
    done = df[df["label"].isin(LABELS)]
    bad = df[(df["label"] != "") & ~df["label"].isin(LABELS)]
    if len(bad):
        print("Unknown labels (fix these):", sorted(bad["label"].unique()))
    n = len(done)
    print(f"{n} of {len(df)} rows labelled")
    rows = []
    for lab in LABELS:
        k = int((done["label"] == lab).sum())
        lo, hi = wilson(k, n)
        rows.append({"label": lab, "count": k, "share": round(k / n, 3) if n else None,
                     "ci95_low": round(lo, 3), "ci95_high": round(hi, 3),
                     "type": HALLUC.get(lab, "")})
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    if "gold_page_retrieved" in done:
        print("\nBy whether the gold page was retrieved:")
        print(pd.crosstab(done["label"], done["gold_page_retrieved"]).to_string())
    h = done["label"].isin(HALLUC).sum()
    print(f"\nTrue hallucinations (wrong_number + invented): {h} of {n} labelled failures"
          f" ({h / n:.1%})" if n else "")
    out.to_csv(os.path.join(outdir, "label_summary.csv"), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--results", required=True)
    m.add_argument("--outdir", default=".")
    r = sub.add_parser("report")
    r.add_argument("--sheet", required=True)
    r.add_argument("--outdir", default=".")
    a = ap.parse_args()
    make(a.results, a.outdir) if a.cmd == "make" else report(a.sheet, a.outdir)
