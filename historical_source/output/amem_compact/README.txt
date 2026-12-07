Compact A-Mem hybrid contexts: development200 only

Treatment: remove repeated memory IDs from the matched control's already packed
context. Retain the first occurrence and original ordering. Do not refill, retrieve
new notes, modify links, regenerate keywords, or rebuild memories. The set of unique
memories is exactly preserved. Original answer instructions/settings are unchanged.

Control reused: ../amem_pipeline_dedup/results/hybrid_budget (200 completed answers).
No final90 results are accessed. Only the compact arm requires 200 new answer calls,
excluding retries. This is exploratory and uses a historical matched control, not
concurrent repeated trials. No equivalence or cost-savings claims before measurement.

Run run_compact.sh for offline preview; add --run for paid answering. Activate the
project Python environment and set DEEPSEEK_API_KEY first. Default cumulative cap250.
Repeat the same command after interruption to resume. Never commit keys or .env.

prepare_compact.py accepts --baseline-plan, --amem-dir and --output-dir. It verifies
source hashes, exact saved context reconstruction, unique-memory set preservation,
prompt substitution, and non-increasing context bytes for all 200 questions.
Byte reduction is 15.4947%; actual token reduction must be measured after answering.
run_full_history.py is shared infrastructure; full_history_qa is a historical phase
label and does not mean these prompts contain the entire raw conversation.

analyze_compact.py --dataset /path/to/locomo10.json independently audits both arms,
checks pairing and reports F1/BLEU and aggregate response-reported input tokens,
including retries. The new arm additionally stores api_call_id and api_usage per
saved answer. Failed/interrupted requests may incur unreported provider charges.
Cached-token billing differs from uncached billing; use provider bills for currency.
