A-Mem hybrid pipeline: exact-ID deduplication with budget refill

Scope: original 200 development questions only. Neither held-out90 set is read.
Control: A-Mem keyword query, dense top10 + BM25 top10, RRF c=60 top10,
original link expansion, 24,000 UTF-8 byte budget with whole-note packing.
Treatment: identical candidates and order, but keep the first occurrence of each
memory ID before packing. Continue scanning later candidates to fill freed space.
No near-duplicate removal, recency weighting, new retrieval or new embeddings.
This is a quality-at-fixed-budget experiment, not a guaranteed token-saving experiment.

Historical keyword queries are recovered from upstream logs only if exactly one
query reproduces the complete saved original retrieval context. All 200 matched.
The same recovered query is shared by both variants. Existing complete memory
checkpoints, cached embeddings and link behavior are reused. References and
predictions are not used for ranking or selecting a deduplication threshold.

Run from the activated project Python environment with DEEPSEEK_API_KEY set:
  bash /absolute/path/to/run_dedup.sh
Offline preview only. To make paid calls:
  bash /absolute/path/to/run_dedup.sh --run
Normally 400 answer calls (200 per variant), excluding retries. No keyword calls
or memory construction. Cap: 250 cumulative calls per variant. Repeating the
same command resumes saved progress. All prompts are rerun in both arms, including
identical prompt pairs; these can reveal answer variability. No historical score
is substituted for the fresh matched control. No paid calls during preparation.

Optional smoke run: append --run --max-new-questions 5. Then omit the latter flag
to finish. Do not tune from smoke scores. Keyboard interruption can incur a charge
for an unsaved response; completed answers are checkpointed.

prepare_dedup.py: --amem-dir, --pilot-dir, --output-dir (offline preparation).
verify_plans.py: --prepared-dir, --amem-dir, --dataset (offline verification).
run_experiments.py: checkpointed paid evaluation; offline unless --run.
analyze.sh: independent score audits followed by paired comparison; no API calls.
All scripts and analysis outputs can be submitted. Never submit an API key or .env.

Results are exploratory, one stochastic generation per question and variant.
Do not claim generalization or statistically established gains from this alone.
Usage phase full_history_qa is a historical shared-runner label; these contexts
contain retrieved A-Mem notes, not complete raw histories.
