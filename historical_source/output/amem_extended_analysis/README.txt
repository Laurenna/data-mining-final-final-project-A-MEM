Offline interpretation of the fixed final90 Flash/Pro experiments

Run run_analysis.sh in the project Python environment. No API requests.
Outputs: results/summary.json and evidence_per_question.csv.

Every memory index is mapped to its original conversation turn by checking exact
speaker-prefixed content, optional image caption, timestamp, count and stored order.
For each question, count annotated source turns included among selected notes.
Report per-question recall averaged over66 eligible questions, and fraction with
all annotated turns included. Exclude24 category5 questions; no other annotations
were missing/unmapped in this set. Coverage is not proof that the evidence suffices,
or that a model uses it; evolved metadata may contain additional indirect evidence.
Flash and Pro receive identical contexts, so coverage applies to both.

Paired bootstrap resamples9 conversation clusters with replacement20000 times,
keeping all questions in each selected cluster together. Seed20261130. Recompute
question-weighted mean differences for F1 and BLEU. Report percentile95% intervals.
Only9 clusters: approximate and potentially unstable. Intervals are descriptive,
not multiplicity-adjusted; model-generation variability is not estimated. Do not
claim universal significance or equivalence. All input/code hashes are recorded.
Evidence labels are only used after retrieval for analysis, never to select memories.
Tests: python -m unittest discover -s output/amem_extended_analysis -p test_analysis.py
