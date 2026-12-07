BM25-only seed ablation within the full locally used A-Mem QA pipeline

Only original development200; same saved keyword queries, memory corpus, checkpoints,
original links (including duplicates and up to11 valid neighbors per seed), prompt,
temperatures, model and24,000-byte budget as the matched hybrid arm. Replace RRF-fused
seeds with lexical BM25 top10. BM25 k1=1.2,b=.75, same positive-IDF implementation.
Preparation verifies exact agreement with the hybrid arm's saved BM25 seed list.
No new keyword requests or memory rebuild. No zero-score lexical fallback.

Activate environment, set DEEPSEEK_API_KEY; run run_bm25.sh for an offline preview.
Add --run for200 answer requests excluding retries. Cumulative cap250. Repeat to
resume. Prior experiments are unchanged. This is a late development ablation, not
a new held-out result. Compare to ../amem_pipeline_dedup/results/hybrid_budget with
paired metadata and prompt-wrapper checks; do not substitute the earlier simplified
BM25 experiment. A lexical improvement alone would not establish fusion benefit.

After completion audit results/amem_bm25_only/answers.jsonl using audit_evaluation.py.
Submit scripts, prepared fingerprints and results; never submit API keys.
