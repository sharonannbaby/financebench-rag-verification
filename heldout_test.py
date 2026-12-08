"""
Held-out test of the refusal-recovery fix (see FROZEN_SPEC.md).

Dataset: T2-RAGBench, FinQA subset (G4KMU/t2-ragbench). Every question comes with its own short
document (text plus table), so retrieval is scoped to that document, as in the main run.

Pipeline = the frozen one, imported (not copied) from the main scripts:
  condition A      rag_verification_experiment.py  (1200/150 chunks, bge-small, FAISS, top 6,
                   gpt-4o-mini, temperature 0, ANSWER_PROMPT)
  retry of refusals  recovery_test.py  RECOVERY_PROMPT, variant R1 (same chunks, new prompt)
  judge            rag_verification_experiment.py  CORRECT_PROMPT
RAGAS is skipped (slow, not needed for this question).

Usage (Colab):
    python heldout_test.py --n 10  --outdir results/heldout_trial     # trial
    python heldout_test.py --n 300 --outdir results/heldout           # full run

The first --n questions of the same seeded sample are used, so the trial is a prefix of the full run.
"""
import argparse
import math
import os
import random
import re

import pandas as pd

import rag_verification_experiment as m
import recovery_test as rt

DATASET = "G4KMU/t2-ragbench"
CONFIG = "FinQA"
SPLIT = "test"
SAMPLE_SIZE = 300
SEED = 0


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def table_text(tbl):
    """The table field as plain text (it may be a string or a list of rows)."""
    if not tbl:
        return ""
    if isinstance(tbl, str):
        return tbl
    try:
        return "\n".join(" | ".join(str(c) for c in row) if isinstance(row, (list, tuple))
                         else str(row) for row in tbl)
    except TypeError:
        return str(tbl)


def table_in_context(ctx, tbl):
    """True if the numbers of the table already appear in the context text."""
    nums = []
    for tok in re.findall(r"\d[\d,]*\.?\d*", tbl):
        if len(tok) >= 3 and tok not in nums:
            nums.append(tok)
        if len(nums) == 5:
            break
    return bool(nums) and all(n in ctx for n in nums)


def document_text(r):
    """The question's document: its context field; the table is appended only if the context
    does not already contain it."""
    ctx = r.get("context") or ""
    tbl = table_text(r.get("table"))
    if tbl and not table_in_context(ctx, tbl):
        return ctx + "\n\nTable:\n" + tbl, True
    return ctx, False


def load_sample(n):
    """Seeded sample of SAMPLE_SIZE questions from the test split; the first n are returned."""
    from datasets import load_dataset
    ds = load_dataset(DATASET, CONFIG, split=SPLIT)
    idx = random.Random(SEED).sample(range(len(ds)), min(SAMPLE_SIZE, len(ds)))[:n]
    return [ds[i] for i in idx]


def adapt(raw_rows):
    """Convert dataset rows to the row format the main script expects, plus Documents."""
    from langchain_core.documents import Document
    rows, docs, seen, appended = [], [], set(), 0
    for r in raw_rows:
        text, added = document_text(r)
        appended += added
        if r["context_id"] not in seen:
            seen.add(r["context_id"])
            docs.append(Document(page_content=text,
                                 metadata={"doc": r["context_id"], "page": 0}))
        rows.append({"id": r["id"], "question": r["question"], "doc_name": r["context_id"],
                     "answer": str(r["program_answer"]),
                     "evidence": [{"evidence_page_num": 0}]})
    print(f"{len(rows)} questions, {len(docs)} distinct documents; "
          f"table appended to the context in {appended} of them")
    return rows, docs


def build_chunks(docs):
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(chunk_size=m.CHUNK_SIZE,
                                              chunk_overlap=m.CHUNK_OVERLAP)
    return splitter.split_documents(docs)


# --------------------------------------------------------------------------- #
# Retry of A's refusals (variant R1 of recovery_test.py)
# --------------------------------------------------------------------------- #
def retry_refusals(refused, llm):
    out = []
    for i, r in enumerate(refused.to_dict("records")):
        tracker = m.Tracker()
        ctx = m.JOIN.join(list(r["retrieved_contexts"]))
        answer = m.ask(llm, rt.RECOVERY_PROMPT.format(context=ctx, question=r["question"]),
                       tracker)
        res = m.rule_check(r["question"], answer, ctx)
        out.append({
            "question": r["question"], "reference": r["reference"], "draft_A": r["draft"],
            "response": answer, "refused": m.is_refusal(answer),
            "untraceable_number": res["status"] == "fail",
            "extra_tokens": tracker.total,
        })
        print(f"[retry] {i + 1}/{len(refused)}  {tracker.total} tokens"
              f"{'  (still refused)' if out[-1]['refused'] else ''}")
    return pd.DataFrame(out)


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


# --------------------------------------------------------------------------- #
# Whole run (llm and judge are passed in so it can be tested without an API key)
# --------------------------------------------------------------------------- #
def run(rows, retrieve, llm, judge, outdir, tag):
    def cached(step, build):
        path = os.path.join(outdir, f"ckpt_heldout_{tag}_{step}.pkl")
        if os.path.exists(path):
            print(f"Resuming: loaded '{step}' from {path}")
            return pd.read_pickle(path)
        res = build()
        res.to_pickle(path)
        return res

    df_a = cached("A", lambda: m.run_baseline(rows, retrieve, llm))
    df_a = cached("A_scored", lambda: m.dedupe_score(
        df_a, lambda u: m.add_correctness(u, judge), ["correctness"]))

    refused = df_a[df_a["refused"].astype(bool)]
    retry = cached("retry", lambda: retry_refusals(refused, llm)) if len(refused) else \
        pd.DataFrame(columns=["question", "reference", "draft_A", "response", "refused",
                              "untraceable_number", "extra_tokens"])
    if len(retry):
        retry = cached("retry_scored", lambda: m.dedupe_score(
            retry, lambda u: m.add_correctness(u, judge), ["correctness"]))
    else:
        retry["correctness"] = []

    n, n_ref = len(df_a), len(retry)
    rc = int((retry["correctness"] >= 1).sum()) if n_ref else 0
    rp = int(((retry["correctness"] > 0) & (retry["correctness"] < 1)).sum()) if n_ref else 0
    sr = int(retry["refused"].sum()) if n_ref else 0
    wr = n_ref - rc - rp - sr
    lo, hi = wilson(rc, n_ref)
    a_corr = df_a["correctness"].mean()
    after = df_a.set_index("question")["correctness"].copy()
    if n_ref:
        for q, c in zip(retry["question"], retry["correctness"]):
            after[q] = c
    summary = {
        "n_questions": n, "A_correctness": round(a_corr, 3),
        "A_refusals": n_ref, "A_refusal_rate": round(n_ref / n, 3),
        "retry_recovered_correct_judge": rc,
        "retry_recovered_correct_share": round(rc / n_ref, 3) if n_ref else float("nan"),
        "wilson95_low": round(lo, 3), "wilson95_high": round(hi, 3),
        "retry_partial": rp, "retry_still_refused": sr, "retry_wrong_answer": wr,
        "retry_wrong_share": round(wr / n_ref, 3) if n_ref else float("nan"),
        "retry_untraceable_numbers": int(retry["untraceable_number"].sum()) if n_ref else 0,
        "A_plus_retry_correctness": round(after.mean(), 3),
        "avg_extra_tokens_per_retry": round(retry["extra_tokens"].mean(), 1) if n_ref else 0,
    }
    pd.Series(summary).to_csv(os.path.join(outdir, "heldout_summary.csv"), header=False)
    df_a.drop(columns=["retrieved_contexts"]).to_csv(
        os.path.join(outdir, "heldout_A_per_question.csv"), index=False)
    retry.to_csv(os.path.join(outdir, "heldout_retry_details.csv"), index=False)

    # Reading sheet: up to 20 random retried answers that are not refusals, for the user's own
    # strict reading (my_verdict: correct / partial / wrong).
    cand = retry[~retry["refused"]] if n_ref else retry
    pick = cand.sample(n=min(20, len(cand)), random_state=SEED) if len(cand) else cand
    sheet = pick[["question", "reference", "response", "correctness"]].rename(
        columns={"correctness": "judge_score"}).copy()
    sheet["my_verdict"] = ""
    sheet.to_csv(os.path.join(outdir, "heldout_reading_sheet.csv"), index=False)

    print("\n=== HELD-OUT RESULT (T2-RAGBench FinQA) ===")
    for k, v in summary.items():
        print(f"{k:34s} {v}")
    if n_ref < 10:
        print("\nNOTE: A refused fewer than 10 questions, so this test is inconclusive.")
    print(f"\n=== {len(sheet)} retried answers to read yourself (also in heldout_reading_sheet.csv) ===")
    for i, r in enumerate(sheet.to_dict("records"), 1):
        print(f"\n--- {i} ---  judge score: {r['judge_score']}")
        print("Q:        ", r["question"])
        print("REFERENCE:", r["reference"])
        print("ANSWER:   ", str(r["response"])[:700])
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=SAMPLE_SIZE)
    ap.add_argument("--outdir", default=".")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    from langchain_openai import ChatOpenAI
    raw = load_sample(args.n)
    if raw:
        r0 = raw[0]
        print("Row 0 field types:", {k: type(r0[k]).__name__ for k in
                                     ("context", "table", "pre_text", "post_text", "program_answer")})
        print("Row 0 reference:", r0["program_answer"], "| original_answer:", r0["original_answer"])
    rows, docs = adapt(raw)
    chunks = build_chunks(docs)
    print(f"{len(chunks)} chunks indexed")
    retrieve, _ = m.build_retriever(chunks, scoped=True)
    llm = ChatOpenAI(model=m.GEN_MODEL, temperature=0)
    judge = ChatOpenAI(model=m.JUDGE_MODEL, temperature=0)
    run(rows, retrieve, llm, judge, args.outdir, f"n{args.n}")


if __name__ == "__main__":
    main()
