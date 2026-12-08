
import argparse
import itertools
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
import pandas as pd


GEN_MODEL = "gpt-4o-mini"                
JUDGE_MODEL = "gpt-4o-mini"               
EMBED_MODEL = "BAAI/bge-small-en-v1.5"    
TOP_K = 6
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150
CODE_VERSION = "v5"                      


PRICE_IN_USD = 0.15
PRICE_OUT_USD = 0.60
USD_TO_EUR = 0.87

REFUSAL_TEXT = "not stated in the provided context"
ABSTAIN = "Not stated in the provided context."

ARM_A = "A: Basic RAG"
ARM_B = "B: Prompt verification"
ARM_C = "C: Rule verification"
ARM_D = "D: Combined verification"

JOIN = "\n\n---\n\n"



def evidence_pages(ds):
    seen, pages = set(), []
    for r in ds:
        for ev in r["evidence"]:
            text = ev.get("evidence_text_full_page") or ev.get("evidence_text")
            if not text:
                continue
            page = ev.get("evidence_page_num")
            key = (r["doc_name"], page, text)
            if key in seen:
                continue
            seen.add(key)
            pages.append((text, r["doc_name"], page))
    return pages


def load_data(n, chunking="recursive"):
    from datasets import load_dataset
    from langchain_core.documents import Document

    ds = load_dataset("PatronusAI/financebench", split="train")
    rows = list(ds)[:n]
    docs = [Document(page_content=text, metadata={"doc": doc, "page": page})
            for text, doc, page in evidence_pages(list(ds))]
    if chunking == "page":
        return rows, docs
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    return rows, splitter.split_documents(docs)


def build_retriever(chunks, scoped):
    from langchain_community.vectorstores import FAISS
    from langchain_huggingface import HuggingFaceEmbeddings

    emb = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    store = FAISS.from_documents(chunks, emb)
    n = len(chunks)

    def retrieve(question, doc_name):
        if scoped:
            # fetch_k = whole index so the metadata filter can always find matches
            return store.similarity_search(
                question, k=TOP_K, filter={"doc": doc_name}, fetch_k=n
            )
        return store.similarity_search(question, k=TOP_K)

    return retrieve, emb


class Tracker:
    def __init__(self):
        self.input_tokens = 0
        self.output_tokens = 0
        self.calls = 0

    @property
    def total(self):
        return self.input_tokens + self.output_tokens


def ask(llm, prompt, tracker):
    msg = llm.invoke(prompt)
    usage = getattr(msg, "usage_metadata", None) or {}
    tracker.input_tokens += usage.get("input_tokens", 0)
    tracker.output_tokens += usage.get("output_tokens", 0)
    tracker.calls += 1
    return msg.content.strip()


def is_refusal(text):
    return REFUSAL_TEXT in str(text).lower()

ANSWER_PROMPT = """You are a financial analyst. Answer the question using ONLY the context.
- Quote numbers exactly as written, including units.
- Pay close attention to the fiscal year / period the question asks about; tables
  often show several years side by side, so take the value from the right column.
- You may do simple arithmetic (sums, differences, ratios) using numbers in the
  context. State the numbers you used.
- If the question itself says what to answer when the information is missing or
  the metric does not apply (for example "state 0", "state that and explain why"),
  follow that instruction using what the context does show.
- Otherwise, if the context truly does not contain what is needed, say
  "Not stated in the provided context."

Context:
{context}

Question: {question}
Answer:"""

AUDIT_PROMPT = """You are a strict financial auditor. Check the DRAFT ANSWER against the SOURCE.

SOURCE:
{context}

QUESTION: {question}
DRAFT ANSWER: {draft}
{extra}
Step 1: List every factual claim and number in the draft.
Step 2: For each, write a verification question and answer it using ONLY the source.
        For numbers, check that the value belongs to the fiscal year / period the
        QUESTION asks about (not a different year's column).
Step 3: Mark each claim SUPPORTED, CONTRADICTED, or UNSUPPORTED.

Return ONLY valid JSON, no markdown:
{{"claims": [{{"claim": "...", "verification": "...", "status": "SUPPORTED|CONTRADICTED|UNSUPPORTED", "correct_value": "..."}}]}}"""

REWRITE_PROMPT = """Rewrite the draft answer so every statement is supported by the source.
- Fix CONTRADICTED claims using the correct value.
- Remove UNSUPPORTED claims.
- Keep it concise and directly answer the question.
- Do not add new claims that were not in the draft unless needed to fix a wrong value.
- If nothing supportable remains, say "Not stated in the provided context."

SOURCE:
{context}

QUESTION: {question}
DRAFT: {draft}
AUDIT: {audit}
{extra}
Final answer:"""

NUM_RE = re.compile(r"\d[\d,]*\.?\d*")
LIST_MARKER_RE = re.compile(r"(?m)^\s*(?:[-*]\s+)?\d{1,2}[.)]\s+")
UNIT_SCALES = (1.0, 1e3, 1e-3, 1e6, 1e-6)
DERIVED_SCALES = (1.0, 1e3, 1e-3)
DERIVED_MULTIPLIERS = (1.0, 100.0, 365.0)
MAX_INPUTS = 10


def parse_numbers(text):
    text = LIST_MARKER_RE.sub("", str(text))
    out = []
    for m in NUM_RE.finditer(text):
        raw = m.group(0).rstrip(".,")
        clean = raw.replace(",", "")
        if not clean:
            continue
        try:
            value = float(clean)
        except ValueError:
            continue
        decimals = len(clean.split(".")[1]) if "." in clean else 0
        out.append((abs(value), decimals, raw))
    return out


def is_year(v, d, raw):
    return d == 0 and "," not in raw and 1990 <= v <= 2040


def is_small_count(v, d, raw):
    return d == 0 and "," not in raw and 1 <= v <= 12


def _rounds_to(precise, shown, decimals):
    return abs(precise - shown) <= 0.5 * 10 ** (-decimals) + 1e-9 * max(1.0, abs(shown))


def _in_pool(v, d, pool):
    if v == 0:
        return any(p == 0 for p in pool)
    for p in pool:
        for f in UNIT_SCALES:
            if _rounds_to(p * f, v, d):
                return True
    return False


def _derived_results(ins):
    for a, b in itertools.permutations(ins, 2):
        yield a + b
        yield a - b
        yield a * b
        if b:
            yield a / b
            yield (a - b) / b
    for a, b in itertools.combinations(ins, 2):
        yield (a + b) / 2
    for a, b, c in itertools.permutations(ins, 3):
        yield a + b - c
        yield a + b + c
        if c:
            yield (a - b) / c
            yield a * b / c
            yield (a + b) / c
        avg = (b + c) / 2
        if avg:
            yield a / avg


def _derivable(v, d, inputs):
    ins = inputs[:MAX_INPUTS]
    if len(ins) < 2:
        return False
    for r in _derived_results(ins):
        r = abs(r)
        for m in DERIVED_MULTIPLIERS:
            for f in DERIVED_SCALES:
                if _rounds_to(r * m * f, v, d):
                    return True
    return False


def _unique(values):
    seen, out = set(), []
    for v in values:
        key = round(v, 9)
        if key not in seen:
            seen.add(key)
            out.append(v)
    return out


def rule_check(question, answer, context):
    pool = _unique([v for v, _, _ in parse_numbers(context)]
                   + [v for v, _, _ in parse_numbers(question)])
    supported, pending = [], []
    for v, d, raw in parse_numbers(answer):
        if is_year(v, d, raw) or is_small_count(v, d, raw):
            continue
        if _in_pool(v, d, pool):
            supported.append(v)
        else:
            pending.append((v, d, raw))
    inputs = _unique(supported)

    derived_ok = []
    for _ in range(3):  
        progress, still = False, []
        for v, d, raw in pending:
            if _derivable(v, d, inputs):
                derived_ok.append(raw)
                inputs.append(v)
                progress = True
            else:
                still.append((v, d, raw))
        pending = still
        if not progress:
            break

    unsupported, unverified = [], []
    for v, d, raw in pending:
        (unverified if len(inputs) >= 2 else unsupported).append(raw)

    status = "fail" if unsupported else ("unverified" if unverified else "pass")
    return {"status": status, "unsupported": unsupported,
            "unverified": unverified, "derived_ok": derived_ok}


def rule_report(res):
    if res["status"] == "pass":
        return "no problems found"
    parts = []
    if res["unsupported"]:
        parts.append("numbers that are NOT in the source and cannot be derived from other "
                     "numbers in the answer: " + ", ".join(res["unsupported"]))
    if res["unverified"]:
        parts.append("calculated numbers that could not be reproduced from the numbers given "
                     "in the answer: " + ", ".join(res["unverified"]))
    return "; ".join(parts)


def reference_number(ref):
    """The reference's single number, or None if it is not a clean numeric reference."""
    s = str(ref).strip()
    if len(s) > 100:
        return None
    nums = [n for n in parse_numbers(s) if not is_year(*n)]
    if len(nums) != 1:
        return None
    v, d, _ = nums[0]
    return v, d


def numeric_match(ref, answer, final_only=False):
    r, rd = ref
    cands = [c for c in parse_numbers(answer) if not is_year(*c)]
    if final_only:
        cands = cands[-1:]
    for v, _, _ in cands:
        if r == 0:
            if v == 0:
                return True
            continue
        for f in (1.0, 1e3, 1e-3, 1e6, 1e-6, 100.0, 0.01):
            tol = max(0.5 * 10 ** (-rd), 0.01 * r) if f == 1.0 else 0.01 * r
            if abs(v * f - r) <= tol + 1e-12:
                return True
    return False



def audit_all_supported(audit_text):
    try:
        cleaned = re.sub(r"^```(?:json)?|```$", "", audit_text.strip()).strip()
        claims = json.loads(cleaned)["claims"]
        return bool(claims) and all(c["status"] == "SUPPORTED" for c in claims)
    except Exception:
        return False


def check_prompt(question, draft, chunks, llm, tracker):
    if is_refusal(draft):
        return draft
    ctx = JOIN.join(chunks)
    audit = ask(llm, AUDIT_PROMPT.format(context=ctx, question=question,
                                         draft=draft, extra=""), tracker)
    if audit_all_supported(audit):
        return draft
    return ask(llm, REWRITE_PROMPT.format(context=ctx, question=question, draft=draft,
                                          audit=audit, extra=""), tracker)


def check_rules(question, draft, chunks, llm, tracker):
    if is_refusal(draft):
        return draft
    res = rule_check(question, draft, JOIN.join(chunks))
    return ABSTAIN if res["status"] == "fail" else draft


def check_combined(question, draft, chunks, llm, tracker):
    if is_refusal(draft):
        return draft
    ctx = JOIN.join(chunks)
    pre = rule_check(question, draft, ctx)
    extra = ("Automated number check (a script, not an LLM): " + rule_report(pre) + "\n")
    audit = ask(llm, AUDIT_PROMPT.format(context=ctx, question=question,
                                         draft=draft, extra=extra), tracker)
    if audit_all_supported(audit) and pre["status"] != "fail":
        return draft
    final = ask(llm, REWRITE_PROMPT.format(context=ctx, question=question, draft=draft,
                                           audit=audit, extra=extra), tracker)
    post = rule_check(question, final, ctx)
    return ABSTAIN if post["status"] == "fail" else final


ARMS = [(ARM_B, check_prompt), (ARM_C, check_rules), (ARM_D, check_combined)]


def run_baseline(rows, retrieve, llm):
    records = []
    for i, r in enumerate(rows):
        tracker = Tracker()
        t0 = time.perf_counter()
        docs = retrieve(r["question"], r["doc_name"])
        ctx = JOIN.join(d.page_content for d in docs)
        answer = ask(llm, ANSWER_PROMPT.format(context=ctx, question=r["question"]), tracker)
        latency = time.perf_counter() - t0

        gold_pages = {ev.get("evidence_page_num") for ev in r["evidence"]}
        gold_hit = any(
            d.metadata.get("doc") == r["doc_name"] and d.metadata.get("page") in gold_pages
            for d in docs
        )
        records.append({
            "pipeline": ARM_A,
            "doc_name": r["doc_name"],
            "question": r["question"],
            "reference": r["answer"],
            "draft": answer,
            "response": answer,
            "refused": is_refusal(answer),
            "changed": False,
            "abstained": False,
            "retrieved_contexts": [d.page_content for d in docs],
            "gold_page_retrieved": gold_hit,
            "input_tokens": tracker.input_tokens,
            "output_tokens": tracker.output_tokens,
            "total_tokens": tracker.total,
            "llm_calls": tracker.calls,
            "latency_s": latency,
        })
        print(f"[{ARM_A}] {i + 1}/{len(rows)}  {latency:.1f}s  {tracker.total} tokens"
              f"{'  (refused)' if answer and is_refusal(answer) else ''}")
    return pd.DataFrame(records)


def apply_checker(df_a, name, fn, llm, workers=1):
    records = df_a.to_dict("records")

    def work(item):
        i, a = item
        tracker = Tracker()
        t0 = time.perf_counter()
        final = fn(a["question"], a["draft"], a["retrieved_contexts"], llm, tracker)
        extra_latency = time.perf_counter() - t0
        b = dict(a)
        b.update({
            "pipeline": name,
            "response": final,
            "refused": is_refusal(final),
            "changed": final.strip() != str(a["draft"]).strip(),
            "abstained": is_refusal(final) and not is_refusal(a["draft"]),
            "input_tokens": a["input_tokens"] + tracker.input_tokens,
            "output_tokens": a["output_tokens"] + tracker.output_tokens,
            "total_tokens": a["total_tokens"] + tracker.total,
            "llm_calls": a["llm_calls"] + tracker.calls,
            "latency_s": a["latency_s"] + extra_latency,
        })
        print(f"[{name}] {i + 1}/{len(records)}  +{extra_latency:.1f}s  +{tracker.total} tokens"
              f"{'  (changed)' if b['changed'] else ''}"
              f"{'  (abstained)' if b['abstained'] else ''}")
        return b

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        out = list(ex.map(work, enumerate(records)))
    return pd.DataFrame(out)


def add_rule_and_numeric_metrics(df):
    df = df.copy()
    statuses, num_ref, any_m, final_m = [], [], [], []
    for row in df.itertuples():
        res = rule_check(row.question, row.response, JOIN.join(row.retrieved_contexts))
        statuses.append(res["status"])
        ref = reference_number(row.reference)
        num_ref.append(ref is not None)
        if ref is None:
            any_m.append(float("nan"))
            final_m.append(float("nan"))
        else:
            any_m.append(float(numeric_match(ref, row.response)))
            final_m.append(float(numeric_match(ref, row.response, final_only=True)))
    df["rule_status"] = statuses
    df["unsupported_number"] = [s == "fail" for s in statuses]
    df["unverified_number"] = [s == "unverified" for s in statuses]
    df["num_ref"] = num_ref
    df["num_match_any"] = any_m
    df["num_match_final"] = final_m
    return df


def evaluate_ragas(df, embeddings):
    from langchain_openai import ChatOpenAI
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, ResponseRelevancy

    data = EvaluationDataset.from_list([
        {
            "user_input": row.question,
            "retrieved_contexts": row.retrieved_contexts,
            "response": row.response,
            "reference": row.reference,
        }
        for row in df.itertuples()
    ])
    judge = LangchainLLMWrapper(ChatOpenAI(model=JUDGE_MODEL, temperature=0))
    emb = LangchainEmbeddingsWrapper(embeddings)
    result = evaluate(data, metrics=[Faithfulness(), ResponseRelevancy()],
                      llm=judge, embeddings=emb)
    scores = result.to_pandas()
    df = df.reset_index(drop=True).copy()
    df["faithfulness"] = scores["faithfulness"].values
    df["answer_relevancy"] = scores["answer_relevancy"].values
    return df


CORRECT_PROMPT = """Compare the MODEL ANSWER with the REFERENCE ANSWER for the question.

QUESTION: {question}
REFERENCE ANSWER: {reference}
MODEL ANSWER: {response}

Reply with exactly one word:
CORRECT - the model answer gives the same key fact(s) or conclusion as the reference.
          Numbers may differ by rounding or units; extra supporting detail is fine.
PARTIAL - some key facts match but others are missing or wrong.
WRONG   - it contradicts the reference or misses the key fact (a refusal is WRONG)."""


def add_correctness(df, judge_llm):
    scores = []
    for row in df.itertuples():
        out = ask(judge_llm,
                  CORRECT_PROMPT.format(question=row.question, reference=row.reference,
                                        response=row.response),
                  Tracker()).strip().upper()
        scores.append(1.0 if out.startswith("CORRECT")
                      else 0.5 if out.startswith("PARTIAL") else 0.0)
    df = df.copy()
    df["correctness"] = scores
    return df


def dedupe_score(df, score_fn, cols):
    key = df["question"].astype(str) + "␟" + df["response"].astype(str)
    uniq = df.loc[~key.duplicated()].reset_index(drop=True)
    scored = score_fn(uniq)
    ukey = scored["question"].astype(str) + "␟" + scored["response"].astype(str)
    lookup = {k: i for i, k in enumerate(ukey)}
    out = df.copy()
    for c in cols:
        vals = scored[c].to_numpy()
        out[c] = [vals[lookup[k]] for k in key]
    return out


def summarize(df):
    df = df.copy()
    df["cost_eur"] = (df["input_tokens"] * PRICE_IN_USD
                      + df["output_tokens"] * PRICE_OUT_USD) / 1e6 * USD_TO_EUR
    g = df.groupby("pipeline")
    s = g.agg(
        faithfulness=("faithfulness", "mean"),
        answer_relevancy=("answer_relevancy", "mean"),
        correctness=("correctness", "mean"),
        coverage=("refused", lambda x: 1 - x.mean()),
        answers_changed=("changed", "sum"),
        abstained_by_layer=("abstained", "sum"),
        avg_tokens=("total_tokens", "mean"),
        avg_llm_calls=("llm_calls", "mean"),
        avg_latency_s=("latency_s", "mean"),
        cost_per_1000_eur=("cost_eur", lambda x: x.mean() * 1000),
    )
    answered = df[~df["refused"]].groupby("pipeline").agg(
        correctness_answered=("correctness", "mean"),
        faithfulness_answered=("faithfulness", "mean"),
        untraceable_number_rate=("unsupported_number", "mean"),
        n_answered=("refused", "count"),
    )
    numeric = df[df["num_ref"]].groupby("pipeline").agg(
        numeric_acc_any=("num_match_any", "mean"),
        numeric_acc_final=("num_match_final", "mean"),
        n_numeric=("num_ref", "count"),
    )
    numeric_answered = df[df["num_ref"] & ~df["refused"]].groupby("pipeline").agg(
        numeric_acc_final_answered=("num_match_final", "mean"),
    )
    return s.join(answered).join(numeric).join(numeric_answered).round(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30, help="number of questions to evaluate")
    ap.add_argument("--no-scope", action="store_true",
                    help="search the whole corpus instead of only the question's filing")
    ap.add_argument("--chunking", choices=["recursive", "page"], default="recursive",
                    help="recursive = 1200/150 splitter (main run); page = one chunk per page")
    ap.add_argument("--outdir", default=".",
                    help="folder for results and checkpoints (use Google Drive in Colab)")
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel verification calls; 1 keeps latency measurements clean")
    args = ap.parse_args()
    scoped = not args.no_scope
    os.makedirs(args.outdir, exist_ok=True)
    tag = f"{CODE_VERSION}_n{args.n}_{'scoped' if scoped else 'noscope'}"
    if args.chunking != "recursive":
        tag += f"_{args.chunking}"

    def out(name):
        return os.path.join(args.outdir, name)

    def cached(step, build):
        path = out(f"ckpt_{tag}_{step}.pkl")
        if os.path.exists(path):
            print(f"Resuming: loaded saved step '{step}' from {path}")
            return pd.read_pickle(path)
        result = build()
        result.to_pickle(path)
        print(f"Checkpoint saved: {path}")
        return result

    from langchain_openai import ChatOpenAI

    rows, chunks = load_data(args.n, args.chunking)
    print(f"{len(rows)} questions, {len(chunks)} chunks indexed ({args.chunking} chunking), "
          f"retrieval scoped to filing: {scoped}")
    retrieve, embeddings = build_retriever(chunks, scoped)
    llm = ChatOpenAI(model=GEN_MODEL, temperature=0)

    df_a = cached("A", lambda: run_baseline(rows, retrieve, llm))
    frames = [df_a]
    for name, fn in ARMS:
        frames.append(cached(name[0], lambda n=name, f=fn: apply_checker(
            df_a, n, f, llm, args.workers)))
    df = pd.concat(frames, ignore_index=True)

    df = cached("metrics", lambda: add_rule_and_numeric_metrics(df))
    df = cached("ragas", lambda: dedupe_score(
        df, lambda u: evaluate_ragas(u, embeddings), ["faithfulness", "answer_relevancy"]))
    judge = ChatOpenAI(model=JUDGE_MODEL, temperature=0)
    df = cached("final", lambda: dedupe_score(
        df, lambda u: add_correctness(u, judge), ["correctness"]))

    df.drop(columns=["retrieved_contexts"]).to_csv(out("results_per_question.csv"), index=False)
    summary = summarize(df)
    summary.to_csv(out("results_summary.csv"))

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print("\n=== SUMMARY ===")
    print(summary.T.to_string())

    print("\n=== Overhead vs A (cost and latency multiples) ===")
    base = summary.loc[ARM_A]
    for arm in summary.index:
        if arm == ARM_A:
            continue
        s = summary.loc[arm]
        print(f"{arm:28s} tokens x{s.avg_tokens / base.avg_tokens:.2f}   "
              f"cost x{s.cost_per_1000_eur / base.cost_per_1000_eur:.2f}   "
              f"latency x{s.avg_latency_s / base.avg_latency_s:.2f}")

    print("\n=== Pipeline A: refusal rate by whether the gold evidence page was retrieved ===")
    a_rows = df[df["pipeline"] == ARM_A]
    print(a_rows.groupby("gold_page_retrieved")["refused"].agg(["mean", "count"]).round(3)
          .rename(columns={"mean": "refusal_rate", "count": "n_questions"}).to_string())

    print(f"\nSaved: {out('results_per_question.csv')} and {out('results_summary.csv')}")


if __name__ == "__main__":
    main()
