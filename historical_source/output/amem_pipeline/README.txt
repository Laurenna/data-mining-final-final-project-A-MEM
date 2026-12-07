A-Mem pipeline improvement: frozen final90 comparison

Run run_final90.sh for an offline preview. Add --run for paid API calls.
Activate the existing Python environment and set DEEPSEEK_API_KEY in the terminal first.

Both variants reuse complete saved A-Mem memories, generate the original keyword query,
retrieve ten seed memories, expand stored links using the original local implementation,
and answer with the original category-specific prompts. The same generated keywords are
cached and shared across variants. The improvement adds positive-IDF BM25 over the saved
corpus, combines dense and lexical top-ten lists using RRF c=60, and retains ten seeds.
No lexical hits fall back to the original dense order. References and evidence annotations
are never used in keyword generation or ranking. Category-5 retains the original multiple
choice protocol with the corrected abstention reference.

Both variants preserve duplicates from link expansion and use a 24,000 UTF-8 byte cap
with whole-note greedy packing. Thus amem_budget is the original local A-Mem QA pipeline
under a matched context budget, not an exact reproduction of the paper's configuration.
The upstream implementation permits k+1 valid neighbors per seed; this behavior is
preserved and regression-tested rather than silently fixed in only one arm.

Original checkpoint cached embeddings and corpus are reused, including deferred refresh.
No memory evolution, embedding refresh, link rewriting, training or history rebuilding.
Model: deepseek-flash; thinking disabled; temperature .7 and .5 for category 5.
Output cap 1500 with the existing bounded truncation recovery adapter.

protocol.json freezes settings before the new question selection is evaluated.
selection.json records seed 20261128, dataset hash and all exclusion-file hashes.
90 questions are held out from the previously evaluated 200 questions, the full first
conversation (199), and the development90. Ten questions each from conversations 2-10.
This is question-held-out evaluation in previously seen conversations, not unseen chats.
Do not tune on final90 results and subsequently claim final90 is untouched.

Normal cost: 90 keyword requests + 180 answer requests, excluding bounded retries.
Caps default to 120 cumulative calls for keywords and 120 per answer variant.
All completed keyword responses and answers are saved. Repeat the same command to resume.
A request interrupted before its result is saved can still be charged. No automatic paid
calls are performed by preparation, tests or the offline preview.

Results: final90/keywords; final90/prepared; final90/results/{variant}.
Original result files are preserved. Question IDs use canonical dataset sample IDs.
The shared usage phase label full_history_qa is historical; contexts here are retrieved
A-Mem memories, not full raw conversation histories.

Tests: python -m unittest discover -s output/amem_pipeline -p test_pipeline.py
The upstream-comparison test reads the original local memory_layer.py path.
Submit the Python sources, protocol, selection, README and results; never include API keys.
