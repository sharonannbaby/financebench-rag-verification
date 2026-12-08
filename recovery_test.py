import argparse
import os
import time

import pandas as pd

import rag_verification_experiment as m

RECOVERY_PROMPT = """You are a financial analyst. A first attempt answered "Not stated in the
provided context." Look again, more carefully, using ONLY the context below.
- The answer may not be written as one sentence. It may have to be read from a table row,
  or calculated from numbers in the context (sums, differences, ratios, percentages, growth).
  If so, calculate it and state the numbers you used.
- Tables may appear flattened: a row label can be followed by its values for several years.
  Take the value for the period the question asks about.
- If the question says what to answer when the item does not apply or there is none
  (for example "state 0", or "state that and explain why"), follow that instruction.
- Do not guess. If the context truly does not contain what is needed, answer exactly
  "Not stated in the provided context."

Context:
{context}

Question: {question}
Answer:"""

VARIANTS = {"R1_prompt_only": None, "R2_prompt_plus_more_chunks": "more"}


def cost_eur(tokens_in, tokens_out):
    return (tokens_in * m.PRICE_IN_USD + tokens_out * m.PRICE_OUT_USD) / 1e6 * m.USD_TO_EUR


def run_recovery(refused, retrieve, llm, k_more):
    """refused: DataFrame of A's refused rows (question, doc_name, retrieved_contexts, ...).
    retrieve(question, doc_name) -> list of chunk objects with .page_content.
    Returns one row per (refused question, variant)."""
    out = []
    for i, r in enumerate(refused.to_dict("records")):
        for name, mode in VARIANTS.items():
            tracker = m.Tracker()
            t0 = time.perf_counter()
            if mode == "more":
                old_k, m.TOP_K = m.TOP_K, k_more
                try:
                    chunks = [d.page_content for d in retrieve(r["question"], r["doc_name"])]
                finally:
                    m.TOP_K = old_k
            else:
                chunks = list(r["retrieved_contexts"])
            ctx = m.JOIN.join(chunks)
            answer = m.ask(llm, RECOVERY_PROMPT.format(context=ctx, question=r["question"]), tracker)
            latency = time.perf_counter() - t0
            res = m.rule_check(r["question"], answer, ctx)
            out.append({
                "question": r["question"],
                "reference": r["reference"],
                "variant": name,
                "draft_A": r["draft"],
                "response": answer,
                "refused": m.is_refusal(answer),
                "untraceable_number": res["status"] == "fail",
                "extra_tokens": tracker.total,
                "extra_cost_eur": cost_eur(tracker.input_tokens, tracker.output_tokens),
                "extra_latency_s": latency,
            })
            print(f"[{name}] {i + 1}/{len(refused)}  {tracker.total} tokens"
                  f"{'  (still refused)' if out[-1]['refused'] else ''}")
    return pd.DataFrame(out)


def classify(row):
    """Outcome of one retry, given whether A's refusal was wrong or correct."""
    if row["a_refusal_was_correct"]:
        if row["refused"] or row["correctness"] >= 1:
            return "kept_correct"      
        return "broken"               
    if row["refused"]:
        return "still_refused"
    if row["correctness"] >= 1:
        return "recovered_correct"
    if row["correctness"] > 0:
        return "recovered_partial"
    return "wrong_answer"


def summarize(df):
    rows = []
    for (variant, kind), g in df.groupby(["variant", "a_refusal_kind"]):
        n = len(g)
        row = {"variant": variant, "A_refusal": kind, "n": n}
        for o in ("recovered_correct", "recovered_partial", "still_refused", "wrong_answer",
                  "kept_correct", "broken"):
            row[o] = int((g["outcome"] == o).sum())
        row["untraceable_number"] = int(g["untraceable_number"].sum())
        row["avg_extra_tokens"] = round(g["extra_tokens"].mean(), 1)
        row["cost_per_1000_retries_eur"] = round(g["extra_cost_eur"].mean() * 1000, 3)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="ckpt_*_A.pkl written by the main run")
    ap.add_argument("--results", required=True, help="results_per_question.csv of the same run")
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--k-more", type=int, default=12, help="chunks retrieved in variant R2")
    ap.add_argument("--chunking", choices=["recursive", "page"], default="recursive",
                    help="must match the main run")
    ap.add_argument("--no-scope", action="store_true", help="must match the main run")
    ap.add_argument("--limit", type=int, default=None, help="retry only this many (cheap trial)")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(model=m.GEN_MODEL, temperature=0)
    judge = ChatOpenAI(model=m.JUDGE_MODEL, temperature=0)

    df_a = pd.read_pickle(args.ckpt)
    df_a = df_a[df_a["pipeline"] == m.ARM_A] if "pipeline" in df_a else df_a
    res = pd.read_csv(args.results)
    a_scores = (res[res["pipeline"].str.startswith("A")][["question", "correctness"]]
                .drop_duplicates("question").rename(columns={"correctness": "a_correctness"}))
    refused = df_a[df_a["refused"].astype(bool)].merge(a_scores, on="question", how="left")
    if args.limit:
        refused = refused.head(args.limit)
    print(f"A refused {len(refused)} questions")

    rows, chunks = m.load_data(len(df_a), args.chunking)
    retrieve, _ = m.build_retriever(chunks, scoped=not args.no_scope)

    long = run_recovery(refused, retrieve, llm, args.k_more)
    long = long.merge(refused[["question", "a_correctness"]], on="question", how="left")
    long["a_refusal_was_correct"] = long["a_correctness"] >= 1
    long["a_refusal_kind"] = long["a_refusal_was_correct"].map(
        {True: "correct_abstention", False: "wrong_refusal"})

    long = m.dedupe_score(long, lambda u: m.add_correctness(u, judge), ["correctness"])
    long["outcome"] = long.apply(classify, axis=1)

    summ = summarize(long)
    long.to_csv(os.path.join(args.outdir, "recovery_details.csv"), index=False)
    summ.to_csv(os.path.join(args.outdir, "recovery_summary.csv"), index=False)
    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 30)
    print("\n=== Refusal recovery (exploratory) ===")
    print(summ.to_string(index=False))
    print("\nBenefit: recovered_correct among wrong_refusal rows.")
    print("Harm: broken among correct_abstention rows, and untraceable_number counts.")
    print("Only refused drafts are retried, so no other answer of A changes.")


if __name__ == "__main__":
    main()
