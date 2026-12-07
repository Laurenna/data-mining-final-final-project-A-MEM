# Paired full-history control

This experiment uses the exact 200 saved A-Mem questions (20 per conversation) and all turns from all 10 conversations. It makes one answer request per question; it does not build memories, retrieve memories, or generate search keywords. It is a paired control, not a claim of exact replication of the paper's original LoCoMo baseline implementation.

## Protocol

- Read the original sampling manifest and saved answers, verify dataset hashes and exact question membership.
- Replace only the retrieved context in each saved A-Mem prompt. Preserve question wording, category-specific instructions and category-5 option order.
- Full history retains dates, source session order, speakers, every turn, and the same image-caption conversion as the original loader. No summaries, annotated evidence, or reference answers are added to history. Category 5 retains the original two answer options intentionally.
- Same model alias `deepseek-flash`, official endpoint, thinking disabled, temperatures 0.7 / 0.5 for category 5, initial output cap 1500 and bounded truncation retries up to 6000.
- Same JSON schema, set-token F1 and NLTK BLEU-1 with smoothing method 1. Category 5 uses the corrected reference `Not mentioned in the conversation`.
- API alias equality does not guarantee immutable provider weights across dates. Usage logs record the returned model name.
- Context sizing uses UTF-8 bytes plus an 8192 reserve as a conservative proxy against the documented 1M window (checked 2026-11-12). This is not exact token counting. No input is silently truncated. Server rejection stops the run.

## Files

Keep this entire directory together: `run_full_history.py`, `deepseek_adapter.py`, `audit_evaluation.py`, `test_full_history.py`, `run_baseline.sh`, this README and requirements.txt. The source A-Mem `answers.jsonl` and `sampling_manifest.json`, and LoCoMo dataset, are required inputs. A-Mem memory pickle files are not used.

The convenience shell script has this user's absolute paths. For another machine, use the Python CLI with explicit --dataset, --amem-dir and --output-dir arguments. Default invocation is offline. Add --run to enable paid requests. The environment variable DEEPSEEK_API_KEY must be set only for paid runs.

- Offline plan: `bash run_baseline.sh`
- Optional first 5 questions: `bash run_baseline.sh --run --max-calls 300 --max-new-questions 5`
- Finish/resume: `bash run_baseline.sh --run --max-calls 300`
- Offline tests: `python -m unittest test_full_history.py`

The first-5 run uses the same output directory and will not repeat completed questions. The 300 request limit is cumulative, including retries; it is not a currency budget. Ctrl+C preserves completed answers. A request interrupted before saving may be charged and repeated on resume. Outputs: manifest.json, answers.jsonl, usage.jsonl and summary.json. A partial mean is not the final 200-question score. Source code/settings changes are rejected on resume.

## Audit after completion

Run audit_evaluation.py with --answers pointing at the control answers.jsonl, --dataset pointing at locomo10.json, and --output-dir pointing at an analysis directory. This recomputes saved F1 and BLEU-1 without API calls. Its evidence-presence field checks literal substrings only; it is not a semantic retrieval metric. Pair the control and A-Mem results by (sample_index, qa_index) for subsequent comparison, and report the sampled evaluation scope and category counts.

## Timing

200 successful requests are expected, plus any retries. Previous A-Mem QA times include keyword generation, retrieval, and answer generation, so they are not direct measurements of this control. Use the first five saved elapsed_seconds values to update the estimate: mean seconds per question multiplied by remaining questions. Server load, prompt length, retries and caching can change the estimate. No paid test was performed during code preparation.
