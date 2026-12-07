DeepSeek Pro answering-only cross-model comparison

Model: deepseek-v4-pro, official endpoint, thinking disabled. Existing DeepSeek key.
Reuse exactly the three Flash final90 prepared prompt/context streams. Temperatures,
output cap, schema, corrected category5 reference, questions and retrieved notes stay
unchanged. Both memory construction and keyword generation were performed by Flash.
This is NOT end-to-end Pro A-Mem replication and NOT a new unseen test set. Do not
change retrieval settings based on Pro scores and call this a held-out comparison.

prepare_pro.py verifies all270 inputs against the actual saved Flash answers and
stores source hashes. Outputs contain references for scoring only; prompts unchanged.
No new memory construction, keyword generation, embeddings, retrieval or paid calls.

Activate existing Python environment and set DEEPSEEK_API_KEY. Run run_pro.sh without
flags for offline preview. First append --run --max-new-questions 3 (up to9 paid calls).
After confirming valid responses, use --run alone to finish. Normal270 answer calls
in total, excluding retries. Cap120 per variant, cumulative across invocations.
Existing responses are skipped. Interrupted requests may incur charges before saving.
The adapter supports bounded retries and output-cap recovery; compare recorded usage.

Results in results/{variant}. Each answer records api_call_id and api_usage. Ledger
records returned_model and usage. Audit with audit_evaluation.py, then compare using
summarize_results.py. Token counts/costs depend on model and caching; no fixed fee promise.
Do not submit keys. All existing Flash experiments remain unchanged.
