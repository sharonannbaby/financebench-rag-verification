# Experiment design (v5): does a verification layer improve SEC-filing QA?

## Conditions

All conditions use the same retrieval (top 6 chunks), the same generator (`gpt-4o-mini`, temperature 0) and the **same draft answer**. Conditions B, C and D start from the exact draft that A produced, so any difference from A is caused by the verification layer, not by re-sampling a new answer.

| | Condition | What it does | Extra LLM calls |
|---|---|---|---|
| A | Basic vector RAG | Retrieve, answer. No verification. | 0 |
| B | Prompt-based verification | An LLM auditor checks every claim against the source (including that numbers belong to the right fiscal year); if anything is not supported, the answer is rewritten. | 1-2 |
| C | Rule-based numerical verification | Deterministic checks on every number in the answer. If a number cannot be traced to the source, the answer is replaced by "Not stated in the provided context." | 0 |
| D | Combined verification | Rules run first; the LLM audit is told what the rules found; rewrite if needed; a final rule check abstains if a number still cannot be traced. | 1-2 |

B and D use the same audit and rewrite prompts. The only difference is that D also receives the rule findings and is guarded by the rules afterwards, so the B-vs-D comparison isolates what the rules add on top of the LLM audit.

Refusals ("Not stated...") are passed through unchanged by every layer.

## The rule layer (condition C, and the first and last step of D)

For each number in an answer (years, list markers and counts 1 to 12 are ignored):

1. **Supported:** it appears in the retrieved text or the question, allowing rounding and millions/billions changes.
2. **Derived:** it can be reproduced from at least two other supported numbers in the answer by simple arithmetic (sum, difference, product, ratio, growth, average, percent, x365).
3. **Unverified:** other numbers were given but the calculation cannot be reproduced.
4. **Unsupported:** it cannot be traced at all. A stated 0 must be an actual 0 in the source.

The rules abstain only on *unsupported* numbers. They cannot catch a wrong sign, a wrong label, or a wrong-but-present number (for example the wrong year's column). Those are what the LLM audit is for.

## Metrics

- **Correctness** (LLM judge, 1 / 0.5 / 0 against the reference). A refusal counts as wrong.
- **Numeric accuracy** (rule-based, no LLM): for questions whose reference is a single clean number, does the answer's number match within rounding or 1%? Reported for the answer's final number (strict) and for any number (lenient). Sign is ignored.
- **Faithfulness and answer relevancy** (RAGAS).
- **Coverage** (share of questions answered) and **correctness among answered**: a layer that abstains more can look more accurate, so read these together with overall correctness.
- **Untraceable-number rate**: share of answered questions containing a number that fails the rule check. This is the rule layer's own objective, so a low value for C and D is expected and is not independent evidence of accuracy.
- **Tokens, euro cost per 1,000 queries, latency.** A condition's cost and latency are A's plus the layer's own.

Identical (question, answer) pairs are scored once and the score is copied, so an unchanged answer gets the same score in every condition and judge noise cannot create fake differences.

## Statistics

`paired_analysis.py` compares each condition with A (and D with B and with C) question by question, with bootstrap 95% confidence intervals. If an interval contains 0, the data do not show a real difference.

## GraphRAG fairness

**Decision: GraphRAG is not part of the main experiment.** A comparison is fair only if all of these hold:

1. The same corpus (the same chunks) and the same scoping as the other conditions.
2. The same generator model and the same answer instructions.
3. The same questions, scored by the same judge and metrics, with the contexts GraphRAG actually passes to the generator used for faithfulness.
4. Indexing (graph build) cost and per-query cost reported separately, with the same token accounting and price table.
5. A maintained implementation (for example Microsoft GraphRAG or LightRAG) in default settings, with no benchmark-specific tuning for either side; any tuning done on a held-out split.
6. The same hardware and run conditions, documented.

It is not currently a *fair and informative* test, even if all six are met:

- FinanceBench questions are mostly single-number lookups or short calculations from one page. GraphRAG is designed for multi-hop and corpus-wide questions, so this benchmark does not exercise its strengths and would understate it.
- Entity-and-relation extraction from financial tables (numbers in rows and columns) is lossy.
- The corpus is small (a few hundred chunks), where graph-building overhead is large and the scaling benefit is absent.
- Published GraphRAG figures come from other data, models and metrics, so they cannot be compared with these results.
- No GraphRAG integration has been tested in this project, and these libraries' interfaces change often.

If your supervisor requires it, run it as a separate, clearly labelled experiment that meets points 1 to 6, ideally with questions that need several documents or several hops. Otherwise, treat GraphRAG as related work and future work.

## Corpus

The searchable corpus is the evidence pages of all 150 FinanceBench questions (150 distinct questions, 84 filings). 21 of the 189 evidence pages are shared between questions; from v5 each distinct (filing, page) is indexed once, so the same text cannot occupy two of the six retrieved slots. Runs from v4 indexed shared pages twice (v4 results are not comparable with v5 on retrieval).

## Chunking sensitivity run

The main run uses a recursive character splitter (1,200 characters, 150 overlap), chosen as a standard baseline and not tuned. It can cut a financial table in two, separating a row label from its numbers. To test whether chunking matters, run the same experiment with `--chunking page` (one chunk per evidence page, tables never cut) in its own output folder and compare it with the main run using the same analysis. Chunking is held constant across conditions A to D within a run, so it cannot bias the comparison of the verification layers. Page-level chunks send more tokens per query, so report cost per setting. Only two settings are tested, so this shows whether chunking matters here, not the best chunking.

## Limitations

- Chunk size and overlap were not tuned; tables can be split across chunks.
- One generator model also audits and judges, which can bias the scores.
- The corpus is FinanceBench's evidence pages, not full filings; scoped retrieval uses the dataset's label for the filing, which a deployed system would have to infer.
- The correctness judge is an LLM on a 3-level scale; the numeric-accuracy metric is rule-based but lenient (sign ignored, scale and percent forms accepted).
- 150 questions give wide uncertainty; run-to-run variation exists even at temperature 0.
- The answer prompt includes arithmetic and "state 0" instructions that were added during the project; condition A's results are therefore for that prompt.
