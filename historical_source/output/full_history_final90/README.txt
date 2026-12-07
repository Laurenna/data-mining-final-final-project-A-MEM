Full-history control on final90, Flash and Pro

This is a post-hoc added comparator on the previously evaluated fixed90 questions.
No selection or retrieval tuning. All raw history turns, dates, speakers and image
captions included. No memory creation, keyword generation, retrieval or truncation.
The original category-specific question prompt wrapper, reference, temperature and
output caps are preserved. Thinking disabled for both models. This is a custom paired
full-history control, not an exact reproduction of the paper's LoCoMo baseline.

Run run_control.sh for offline preview. Add --run --max-new-questions 3 for3 questions
per model (6 requests); then --run alone to finish. Normal180 answer calls total,
excluding retries. Existing DeepSeek key and project environment. Cap120 per model.
Full-history inputs are larger than retrieved contexts, so per-request costs differ.
Repeat the same command to resume. Previous experiments remain unchanged.

prepare_control.py validates dataset hash, question set, sample IDs, references,
exact prompt-wrapper preservation and full history serialization. All180 plans passed.
Record per-answer api_usage and aggregate usage including retries. Do not equate
answer-stage savings with end-to-end savings: A-Mem memory construction and shared
keyword-generation costs must be reported separately. No keys in source or results.
