Two-conversation end-to-end Pro pilot

Selection frozen by random.Random(20261130).sample(range(1,10),2): zero-based[1,3],
displayed conversations2 and4. Full369+629=998 turns. Reuse the existing C-set10
questions per conversation,20 total. Selection is random, not based on scores, but
this is a post-hoc pilot on already inspected conversations/questions, not a new test.

Pro performs all LLM stages: note construction, link decisions, memory evolution,
search-keyword generation and answers. Fixed all-MiniLM-L6-v2 embeddings remain the
same embedding model, as in the original pipeline. No Flash memories are reused.
Cached Pro memory construction is shared across the three retrieval variants.
Settings: k10, existing deferred embedding refresh, non-thinking Pro, temperature.7
and.5 for category5, initial output1500 with existing bounded truncation recovery.
Same matched-budget A-Mem, hybrid, and compact variants as earlier experiments.

Step1: activate environment and set DEEPSEEK_API_KEY. bash build.sh is offline.
Add --run to build both histories. Default cumulative cap1800 calls PER conversation,
up to3600 total. Rough planning count is ~2 requests per turn (~1996) but evolution
and retries can change this. It is NOT a billing guarantee or currency cap. No QA
in this stage. The completed checkpoint is written after every successful turn.
Ctrl+C then rerun the same command to resume. Keep the laptop awake and connected.

Step2 after both histories finish: bash evaluate.sh --run. Generates20 Pro keyword
queries and60 Pro answers (3 arms x20), excluding retries. Does not rebuild histories.
Separate default cap120 for keywords and120 per answer arm. No paid calls during setup.

Step3 audit evaluation20/results/{variant}/answers.jsonl with audit_evaluation.py,
then python compare_subset.py. Compare only the20 matched questions with existing
Pro full-history and Flash-memory/Pro-answer results. Never compare these20 means to
previous90-question means. Memory cost and answering cost must be reported separately.
This comparison changes builder AND query generator; it does not isolate either alone.

All core source files are copied locally and hashed. Existing experiments unchanged.
Do not edit scripts while the run is in progress: fingerprints protect saved work.
Never store or submit API keys. Runtime logs may contain dataset-derived note text.
