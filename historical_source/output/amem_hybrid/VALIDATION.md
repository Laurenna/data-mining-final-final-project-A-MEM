# Frozen question-held-out evaluation

Use `run_validation.sh`. It defaults to an offline preview. Add `--run` for paid requests; optionally add `--max-new-questions 5` for five new answers per variant. Re-run without that option to finish. Results are checkpointed in validation90/results. Each variant has a cumulative cap of 120 calls including retries. Normal completion requires 270 calls across the three variants, excluding retries. No memories are rebuilt.

The active plans are in validation90/prepared_v2. The earlier prepared directory is an unused draft superseded after exact prompt whitespace verification. Do not use it.

Selection: the previously reserved 90 questions, ten each from conversations 2–10. All exploratory questions and the entire previously evaluated first conversation are excluded. Dataset and exclusion hashes are checked. This is question-held-out evaluation within seen conversations, not unseen-conversation generalization. Once results are inspected, do not tune on these questions and describe them as untouched test data.

Frozen settings: BM25 k1=1.2, b=0.75; RRF c=60; 40 candidates per variant; 24,000 UTF-8 context bytes; original-question retrieval; no link expansion. Existing memory embeddings and full conversation memories are reused. DeepSeek model, temperatures, category-5 reference and JSON adapter remain unchanged. Retrieval uses no reference answers or evidence annotations. Category-5 prompts retain the protocol's adversarial multiple-choice option.

prepare_validation.py prepares plans offline. verify_validation.py checks exact prompt compatibility against all 200 previous prompts, question pairing and context limits. Both scripts accept --help. All 270 plans passed these checks. No paid API requests were made during preparation.

After completion, audit each variant with audit_evaluation.py using --answers, --dataset and --output-dir. Then use summarize_validation.py --results-dir validation90/results --output-dir validation90/analysis/comparison (paths relative to this directory). Keep these results separate from the exploratory 200-question results. Do not pool scores from the two sets.
