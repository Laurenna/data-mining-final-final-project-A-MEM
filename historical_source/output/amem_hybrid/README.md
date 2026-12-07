# BM25 and dense retrieval with reciprocal rank fusion

## Scope

This exploratory experiment uses the original 200 questions and the existing complete A-Mem memories. The separately selected validation90 questions are not read. No memory rebuilding, model training, or paid keyword generation is needed. Retrieval preparation runs offline using an already cached all-MiniLM-L6-v2 model.

## Controlled comparison

- `dense_budget`: original question embedding versus every checkpoint memory embedding; top 40.
- `bm25_budget`: BM25 on all stored checkpoint corpus strings; up to 40 positive-score results.
- `hybrid_rrf_budget`: union the above lists and deduplicate by memory index; RRF with c=60 and ranks starting at 1; retain the top 40 fused candidates.

All variants pack whole notes into the same maximum **24,000 UTF-8 context bytes**, skipping notes that do not fit. Actual token counts and numbers of selected notes can differ. A missing list entry contributes zero to RRF. Ties are resolved by note index. BM25 uses k1=1.2, b=0.75, positive IDF log(1+(N-df+0.5)/(df+0.5)), lowercase Unicode word tokens, no stopword removal, and one contribution per unique query token. Preparation rejects queries without any lexical match rather than arbitrarily selecting zero-score records.

Both retrievers use the same saved corpus representation: BM25 reads its strings and dense retrieval uses its corresponding cached embeddings. These can reflect deferred updates from the original system. Final answer contexts use the current saved structured notes. The configuration is deliberate and recorded; fresh embedding refresh is not mixed into this ablation.

No link expansion is used in any of these three variants. This compares retrieval channels directly and is not a rerun of the original A-Mem keyword-query-plus-link pipeline. Compare hybrid against the new dense and BM25 controls, not only historical scores. Hybrid searches two lists of 40 before reducing to 40; it therefore uses more retrieval work than either standalone method. The final candidate cap and context budget are matched, not total retrieval computation.

Parameters are initial fixed settings, not selected to maximize the held-out score. New candidate IDs do not prove higher evidence recall. Reference answers and evidence annotations are never used in retrieval; only the question is used. Original answer instructions, references, category-specific temperatures, output caps and JSON validation are retained. Plans and results record hashes and full candidate/selected-note traces.

## Run from the workspace root

Use the existing project Python environment. Keep the Python files in this directory together; `prepare_variants.py` provides utility functions and `run_full_history.py` provides generic checkpointed answering only. The latter does NOT supply full histories here. `full_history_qa` in the shared usage ledger is a historical phase label; the variant is identified by the directory and manifest.

Offline preparation (already performed for the current experiment):

```bash
python output/amem_hybrid/prepare_hybrid.py \
  --amem-dir output/deepseek_setup/outputs/sampled20_seed20261110 \
  --output-dir output/amem_hybrid/prepared
```

Inspect the execution plan without API calls:

```bash
python output/amem_hybrid/run_experiments.py \
  --prepared-dir output/amem_hybrid/prepared \
  --output-dir output/amem_hybrid/results \
  --max-new-questions 5 --max-calls-per-variant 20
```

Add `--run` to answer up to five NEW questions per variant, normally 15 paid requests. Set DEEPSEEK_API_KEY in your terminal. Each variant has its own cumulative cap of 20 requests, including retries. No API key is stored in these files. Completed answers are saved and skipped on resume. Failure/interruption can still incur provider charges. To finish all 200 questions per variant later, omit --max-new-questions and use --max-calls-per-variant 250. Do not run the full experiment merely because preparation passed.

## Offline verification and analysis

```bash
python -m unittest discover -s output/amem_hybrid -p 'test_*.py'
python output/amem_hybrid/summarize_ablation.py \
  --results-dir output/amem_hybrid/results \
  --output-dir output/amem_hybrid/analysis/comparison
```

After answering, audit each answers.jsonl with audit_evaluation.py, --dataset pointing to locomo10.json and --output-dir pointing to a separate audit directory. Summaries are descriptive single-run results, not statistical significance or unseen-conversation validation. Reuse of the model alias does not guarantee unchanged weights between dates.
