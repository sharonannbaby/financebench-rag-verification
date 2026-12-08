import argparse
import os
import re

import pandas as pd

import rag_verification_experiment as m

TYPES = ["invented", "column", "scale"]
INVENT_FACTORS = (1.37, 0.73, 2.9, 0.41, 1.93)



def _fmt_like(value, original_raw):
    """Format value with the same comma and decimal style as original_raw."""
    clean = original_raw.replace(",", "")
    decimals = len(clean.split(".")[1]) if "." in clean else 0
    text = f"{value:,.{decimals}f}" if "," in original_raw else f"{value:.{decimals}f}"
    return text


def answer_span(draft, ref):
    """(start, end, raw) of the last number in the draft that matches the reference."""
    best = None
    for mt in m.NUM_RE.finditer(draft):
        raw = mt.group(0).rstrip(".,")
        if not raw:
            continue
        v, d, _ = m.parse_numbers(raw)[0]
        if m.is_year(v, d, raw) or m.is_small_count(v, d, raw):
            continue
        if m.numeric_match(ref, raw):
            best = (mt.start(), mt.start() + len(raw), raw)
    return best


def _replace(draft, span, new):
    return draft[:span[0]] + new + draft[span[1]:]


def inject_invented(question, draft, ctx, ref):
    span = answer_span(draft, ref)
    if not span:
        return None
    raw = span[2]
    v = m.parse_numbers(raw)[0][0]
    for f in INVENT_FACTORS:
        new = _fmt_like(v * f, raw)
        cand = _replace(draft, span, new)
        if (not m.numeric_match(ref, new)
                and m.rule_check(question, cand, ctx)["status"] == "fail"):
            return cand
    return None


def inject_column(question, draft, ctx, ref):
    span = answer_span(draft, ref)
    if not span:
        return None
    r = ref[0]
    if r == 0:
        return None
    best = None
    for v, d, raw in m.parse_numbers(ctx):
        if m.is_year(v, d, raw) or m.is_small_count(v, d, raw) or v == 0:
            continue
        if m.numeric_match(ref, raw):
            continue
        ratio = v / r
        if not (0.3 <= ratio <= 3.0):
            continue
        gap = abs(ratio - 1.0)
        if best is None or gap < best[0]:
            best = (gap, raw)
    if not best:
        return None
    cand = _replace(draft, span, best[1])
    
    if m.rule_check(question, cand, ctx)["status"] != "pass":
        return None
    return cand


UNIT_SWAP = (("million", "billion"), ("billion", "million"))


def inject_scale(draft):
    low = draft.lower()
    for a, b in UNIT_SWAP:
        if a in low:
            return re.sub(a, b, draft, flags=re.IGNORECASE), a, b
    return None


def build_sets(df_a, max_per_type=None):
    """Returns {type: (df of corrupted drafts, success function)} plus the control df."""
    sets = {t: [] for t in TYPES}
    control = []
    for row in df_a.to_dict("records"):
        if m.is_refusal(row["draft"]):
            continue
        ref = m.reference_number(row["reference"])
        if ref is None or not m.numeric_match(ref, row["draft"], final_only=True):
            continue
        ctx = m.JOIN.join(row["retrieved_contexts"])
        control.append(dict(row, _ref=ref, _orig=row["draft"]))
        for t in ("invented", "column"):
            fn = inject_invented if t == "invented" else inject_column
            cand = fn(row["question"], row["draft"], ctx, ref)
            if cand and not m.numeric_match(ref, cand, final_only=True):
                sets[t].append(dict(row, draft=cand, response=cand, _ref=ref,
                                    _orig=row["draft"]))
        sc = inject_scale(row["draft"])
        if sc:
            cand, a, b = sc
            sets["scale"].append(dict(row, draft=cand, response=cand, _ref=ref,
                                      _orig=row["draft"], _unit=(a, b)))
    if max_per_type:
        sets = {t: v[:max_per_type] for t, v in sets.items()}
        control = control[:max_per_type]
    return {t: pd.DataFrame(v) for t, v in sets.items()}, pd.DataFrame(control)


def success(kind, row, final):
    if kind == "scale":
        a, b = row["_unit"]
        low = final.lower()
        return a in low and b not in low
    return m.numeric_match(row["_ref"], final, final_only=True)


def run_set(kind, df, llm, workers):
    """kind is an injected type or 'control'. Returns long table of outcomes per arm."""
    out = []
    if df.empty:
        return pd.DataFrame(out)
    for name, fn in m.ARMS:
        res = m.apply_checker(df, name, fn, llm, workers)
        for (_, src), (_, r) in zip(df.iterrows(), res.iterrows()):
            final = r["response"]
            refused = m.is_refusal(final)
            ok = False if refused else bool(success("scale" if kind == "scale" else "num", src, final))
            extra_tokens = r["total_tokens"] - src["total_tokens"]
            extra_calls = r["llm_calls"] - src["llm_calls"]
            cost = ((r["input_tokens"] - src["input_tokens"]) * m.PRICE_IN_USD
                    + (r["output_tokens"] - src["output_tokens"]) * m.PRICE_OUT_USD) / 1e6 * m.USD_TO_EUR
            out.append({
                "error_type": kind, "arm": name, "question": r["question"],
                "start_draft": src["draft"], "final": final,
                "changed": bool(r["changed"]), "abstained": bool(refused),
                "success": ok,
                "outcome": "abstained" if refused else ("repaired_or_kept" if ok else "still_wrong"),
                "extra_tokens": extra_tokens, "extra_calls": extra_calls, "extra_cost_eur": cost,
            })
    return pd.DataFrame(out)


def summarize(long):
    rows = []
    for (kind, arm), g in long.groupby(["error_type", "arm"], sort=False):
        n = len(g)
        rows.append({
            "error_type": kind, "arm": arm, "n": n,
            "success_rate": round(g["success"].mean(), 3),
            "abstain_rate": round(g["abstained"].mean(), 3),
            "still_wrong_rate": round((g["outcome"] == "still_wrong").mean(), 3),
            "changed_rate": round(g["changed"].mean(), 3),
            "avg_extra_tokens": round(g["extra_tokens"].mean(), 1),
            "cost_per_1000_eur": round(g["extra_cost_eur"].mean() * 1000, 3),
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="the ckpt_*_A.pkl written by the main run")
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-per-type", type=int, default=None,
                    help="cap questions per error type (for a cheap trial)")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(model=m.GEN_MODEL, temperature=0)

    df_a = pd.read_pickle(args.ckpt)
    df_a = df_a[df_a["pipeline"] == m.ARM_A] if "pipeline" in df_a else df_a
    sets, control = build_sets(df_a, args.max_per_type)
    print("Questions A answered correctly (numeric):", len(control))
    for t in TYPES:
        print(f"  {t}: {len(sets[t])} corrupted drafts")

    parts = [run_set("control", control, llm, args.workers)]
    for t in TYPES:
        parts.append(run_set(t, sets[t], llm, args.workers))
    long = pd.concat(parts, ignore_index=True)
    summ = summarize(long)

    long.to_csv(os.path.join(args.outdir, "injection_details.csv"), index=False)
    summ.to_csv(os.path.join(args.outdir, "injection_summary.csv"), index=False)
    pd.set_option("display.width", 220)
    print("\n=== Injection test (success_rate: right answer restored / kept; control = false alarms) ===")
    print(summ.to_string(index=False))
    print("\ncontrol rows: success_rate is the share of CORRECT drafts left correct; "
          "1 - success_rate = false alarms (changed to wrong, or abstained).")
    print("This is a stress test of detection ability, not a measure of benefit on real errors.")


if __name__ == "__main__":
    main()
