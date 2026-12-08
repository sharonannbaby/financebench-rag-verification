# Cheap verification layers for RAG over SEC filings (FinanceBench)

Thesis code and Results: does low-cost output verification reduce hallucination
in a small retrieval-augmented generation (RAG) system for financial documents,
and what actually causes the errors?

Data: the 150 public FinanceBench questions (SEC filings), answered with
gpt-4o-mini. Everything is built to be cheap: one small embedding model, one
cheap generator, no graph index.

## What is compared

| Condition | Description |
|---|---|
| A | Basic vector RAG: retrieve top-6 chunks, answer. |
| B | A, then an LLM audit of the draft; rewrite only if a claim is unsupported. |
| C | A, then a rule-based numeric check (no LLM); abstain if a number is unsupported. |
| D | Rules, then audit told the rule findings, rewrite if needed, final rule check. |

B, C and D start from A's saved draft and chunks (paired design), so any
difference is caused by the layer alone.

## Pipeline settings (all untuned defaults)

- Chunking: recursive splitter, 1200 characters, 150 overlap (`--chunking page` for page-level)
- Embeddings: BAAI/bge-small-en-v1.5, FAISS, top-6
- Retrieval scoped to the question's own filing (`--no-scope` removes this)
- Generator, auditor and judge: gpt-4o-mini, temperature 0
- Prices used: $0.15 / $0.60 per 1M input / output tokens, USD to EUR 0.87

## Files

| File | Purpose |
|---|---|
| `rag_verification_experiment.py` | Main experiment: conditions A to D, metrics, checkpoints. |
| `paired_analysis.py` | Paired bootstrap 95% intervals, changed-answer counts, cost multiples. |
| `compare_runs.py` | Compares condition A across two runs (e.g. scoped vs page-level). |
| `labelling_tools.py` | Builds the sheet of imperfect answers for hand labelling, and summarises labels. |
| `injection_test.py` | Plants known errors in correct answers to test what each layer can detect. |
| `recovery_test.py` | Retries A's refusals with a revised prompt (variants R1, R2). |
| `heldout_test.py` | Held-out test of the refusal retry on T2-RAGBench FinQA. |
| `EXPERIMENT_DESIGN.md` | Design, GraphRAG fairness criteria, limitations. |
| `FROZEN_SPEC.md` | Method fixed before the held-out test (git tag `frozen-before-heldout`). |
| `Results/` | Outputs of every run. |

## Setup

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=...       
```

The scripts were run in Google Colab with checkpoints saved to Google Drive.

## Reproducing the runs

```bash
# main run (scoped retrieval, recursive chunks)
python rag_verification_experiment.py --n 150 --workers 4 --outdir Results/scoped

# harder retrieval: search across all filings
python rag_verification_experiment.py --n 150 --workers 4 --no-scope --outdir Results/noscope

# page-level chunking
python rag_verification_experiment.py --n 150 --workers 4 --chunking page --outdir Results/scoped_page

# identical rerun, to measure run-to-run noise
python rag_verification_experiment.py --n 150 --workers 4 --outdir Results/scoped_rerun

# paired statistics
python paired_analysis.py Results/scoped/results_per_question.csv
python compare_runs.py Results/scoped/results_per_question.csv Results/scoped_page/results_per_question.csv

# manual labelling of imperfect answers
python labelling_tools.py make   --Results Results/scoped/results_per_question.csv --outdir Results/labelling
python labelling_tools.py report --sheet Results/labelling/labelling_sheet.csv --outdir Results/labelling

# planted-error test (needs the checkpoint written by the main run)
python injection_test.py --ckpt <ckpt_..._A.pkl> --outdir Results/injection

# refusal recovery
python recovery_test.py --ckpt <ckpt_..._A.pkl> --Results Results/scoped/results_per_question.csv --outdir Results/recovery
```

The `.pkl` checkpoints are not in the repository. Rerunning the main script
recreates them. LLM calls are not perfectly repeatable even at temperature 0
(the identical rerun differs slightly), so exact numbers can move by a small
amount; the rerun in `Results/scoped_rerun` shows the size of that noise.

## Metrics

RAGAS faithfulness and answer relevancy; LLM-judged correctness (1 / 0.5 / 0);
numeric accuracy on the numeric questions; coverage; untraceable-number rate;
tokens, euros per 1000 questions, latency. Statistics: paired bootstrap 95%
intervals (5,000 resamples, seed 0) and Wilson intervals.

## Limitations (short)

Single annotator for the hand labels; one generator model; 150 questions, so
small differences are within noise; the rule layer cannot catch wrong-but-present
numbers, sign errors or scale errors; planted errors in the injection test are
likely easier than natural ones. See `EXPERIMENT_DESIGN.md` for the full list.

## Data

FinanceBench: https://huggingface.co/datasets/PatronusAI/financebench

## Held-out test (T2-RAGBench FinQA)

The refusal-recovery fix was tested on a second dataset after the method was frozen
(git tag `frozen-before-heldout`, see FROZEN_SPEC.md).

    python heldout_test.py --n 10  --outdir Results/heldout_trial   # trial
    python heldout_test.py --n 300 --outdir Results/heldout         # full run

300 random questions (seed 0) from the test split of the FinQA subset of T2-RAGBench
(G4KMU/t2-ragbench). Choices made before the first real run, not stated in FROZEN_SPEC.md:
the test split was used, and the judge sees the reference as the numeric answer plus the
original FinQA answer. The full test was run three times; results are in Results/heldout*/
and summarised in RUNS.md. Result: the retry recovered 2 to 3 of 19 to 20 refusals, much
less than on FinanceBench; it also produced some wrong answers. See the thesis, Section 4.7.

