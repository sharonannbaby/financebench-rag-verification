# Frozen specification: held-out test of the refusal-recovery fix

Written before running on the new dataset. No edits after this commit.

- Dataset: T2-RAGBench, FinQA subset. Sample: 300 random questions, seed 0.
- Pipeline: identical to the main run (1200/150 chunks, bge-small-en-v1.5, FAISS, top 6, gpt-4o-mini, temperature 0, scoped to the question's own document).
- Answer prompt and retry prompt (R1) exactly as in rag_verification_experiment.py v5 and recovery_test.py. No edits after this commit.
- Primary outcome: share of A's refusals recovered with a correct answer (95% Wilson interval), reported both by the judge and by my own strict reading of 20 recovered answers.
- Harm check: share of retried answers that are wrong, and number of untraceable numbers.
- Whatever the result, it is reported.
