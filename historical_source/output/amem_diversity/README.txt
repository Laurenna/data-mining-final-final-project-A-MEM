Development-only relevance/diversity ablation on A-Mem hybrid candidates

Both arms preserve A-Mem memories, previously recovered keyword queries, dense/BM25
seed selection, RRF and linked-memory expansion. Exact IDs are deduplicated.
Compare relevance-only reranking with relevance-plus-Jaccard-diversity reranking.
Both rank the same complete unique expanded candidate pool and pack whole notes
under24,000 UTF-8 bytes. This is not the previously validated compact no-refill arm.
Use the new relevance-only arm to isolate the added redundancy penalty.

Fixed initial score: .8 * normalized cosine relevance - .2 * maximum guarded
Jaccard similarity to an already ranked note. Control uses relevance alone.
Jaccard uses 3-word shingles on original note content, not generated metadata.
No near-duplicate is deleted. Different timestamp, numeric signature or capitalized
word sets disable the redundancy penalty. These are conservative heuristics, not
NER, temporal understanding or guaranteed contradiction protection. Negation or
subtle semantic differences may still be missed. MinHash is unnecessary at this scale.
The .7 threshold is only for diagnostic reporting, not filtering or scoring.

Only original development200 is read. No validation90 results, evidence labels or
reference answers guide ranking. All prepared prompts/settings are paired, with
only context selection/order changing. No training or memory rebuild needed.
Settings are initial hypotheses, not claims of effectiveness.

prepare_diversity.py creates plans and similar_pairs.json/diagnostics.json offline.
test_diversity.py checks protected differences and the soft redundancy penalty.
run_diversity.sh defaults to offline inspection. Add --run for paid calls after
activating the Python environment and setting DEEPSEEK_API_KEY. Normal400 answers,
cap250 per arm. Repeating the command resumes; previous result files are unchanged.
Audit each results/{variant}/answers.jsonl with audit_evaluation.py then run
summarize_ablation.py --results-dir results --output-dir analysis/comparison.
No paid calls were made during preparation. Do not commit keys.
