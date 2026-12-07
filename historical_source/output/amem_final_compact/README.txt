Fresh validation of the frozen A-Mem compact extension

Selection seed20261130: 90 fresh questions, 10 from each of conversations 2-10.
Excluded: exploratory200, complete first conversation, retrieval validation90,
and pipeline final90. Other development experiments reused exploratory200.
This remains held-out questions in seen conversations, not unseen conversations.
Selection and exclusion-file hashes are verified before any API request.

Three paired arms: matched-budget A-Mem; A-Mem + BM25/RRF; the same hybrid
context with repeated memory IDs removed after packing, without refill.
No new unique memories are introduced by compaction. Unique-memory sets match.
All arms share cached keyword queries, checkpoints, model, prompt instructions,
and category-5 corrected reference. Original link expansion is preserved.
The baseline and hybrid cap is24,000 UTF-8 bytes; compact deliberately uses less.
No memory rebuilding. Normal calls90 shared keywords +270 answers, excluding retries.
Cumulative cap120 for keywords and120 per answer arm. Repeat command to resume.

Activate Python environment and set DEEPSEEK_API_KEY. run_validation.sh defaults
to offline inspection; add --run for paid evaluation. analyze.sh performs offline
score audits and comparison after all arms complete. Saved answers additionally
record api_call_id and api_usage for input-token analysis. Provider billing is
needed for monetary cost claims because caching and retries affect charges.

Settings are frozen before viewing new scores. Do not tune using this set and
subsequently call it untouched. One stochastic run per arm; no significance or
quality-equivalence claim from mean scores alone. Previous experiments unchanged.
Keep scripts, protocol, selection and results for reproducibility. Never store keys.
