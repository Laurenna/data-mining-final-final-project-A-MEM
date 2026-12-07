# Frozen-candidate A-Mem selection experiments

## What this experiment changes

This first exploratory ablation reuses completed local A-Mem checkpoints and the contexts saved for the original 200 questions. It does not rebuild memories, regenerate query keywords, or repeat the initial search. Each original context must be reconstructed exactly from the frozen checkpoint's notes before any variant can be prepared. Ambiguous or unmatched notes stop preparation.

The original 200 questions have already been inspected. They are an exploratory sample, not a held-out test set. Do not tune parameters here and then claim unbiased test performance. No development or new test questions have been sampled by these scripts.

## Three variants

1. `original_budget`: original candidate order, including repeated notes, packed into a common context budget. This is a NEW budget-controlled control, not the historical unbounded A-Mem run.
2. `dedup_budget`: remove repeated note identifiers, keeping the first occurrence, then pack under the same budget.
3. `rerank_budget`: deduplicate the same candidates, rank by cosine similarity between the original question embedding and unchanged checkpoint note embeddings, then pack under the same budget. Ties use note index.

All variants share the same candidate pool, answer prompt outside the context, model, schema, temperatures and scoring rules. References and category labels are not used in ranking. The reranker cannot recover a missing note outside the cached candidate pool. It uses the original question rather than regenerating keyword queries. This choice and the cached (potentially deferred-refresh) embeddings are part of the experimental definition.

The default budget is **24,000 UTF-8 bytes of context**, not 24,000 tokens. This is an initial fixed engineering setting, not a tuned optimum. Whole notes are greedily included if they fit; notes that do not fit are skipped, and no note is truncated. All variants have the same maximum budget but need not have equal realized lengths or token counts. The API usage ledger measures actual input tokens. If no note fits for any question, preparation stops before any paid calls.

The old unbounded A-Mem result (F1 0.4860) remains useful background but must not replace `original_budget` when attributing gains to deduplication or reranking: budget changes and new stochastic answers are additional differences.

Jaccard redundancy selection, MinHash, recency, MemoryBank and legacy category-5 rescoring are not implemented here.

## Files and dependencies

Keep all Python files in this directory together. The reused `run_full_history.py` supplies generic resumable answering; it does not supply full history in these experiments. The plans generated here contain selected memory contexts. `deepseek_adapter.py` and `audit_evaluation.py` are copied from the completed control experiment. The original source scripts and checkpoints are left unchanged.

Use the existing project Python environment, including numpy, sentence-transformers, openai, jsonschema and NLTK. Preparation loads the already cached all-MiniLM-L6-v2 model with `local_files_only=True`, on CPU. It performs no API calls and downloads nothing. Only load pickle checkpoints created by your own trusted experiment.

## Offline preparation

Run from the original project workspace root (or replace relative paths):

```bash
python output/amem_improvements/prepare_variants.py \
  --amem-dir output/deepseek_setup/outputs/sampled20_seed20261110 \
  --output-dir output/amem_improvements/prepared \
  --inspect-only

python output/amem_improvements/prepare_variants.py \
  --amem-dir output/deepseek_setup/outputs/sampled20_seed20261110 \
  --output-dir output/amem_improvements/prepared
```

The prepared directory contains a plan for each variant, `inspection_summary.json`, and per-question candidate statistics. Every answer row will also retain the original candidates, selected/skipped note indices, cosine scores and context byte count. Plan hashes bind the data and checkpoints. Checkpoint files are never modified.

## Smoke run and continuation

Set DEEPSEEK_API_KEY in the terminal environment. Without --run the following command only reports the plan. With --run it may send paid requests.

```bash
python output/amem_improvements/run_experiments.py \
  --prepared-dir output/amem_improvements/prepared \
  --output-dir output/amem_improvements/results \
  --max-new-questions 5 --max-calls-per-variant 20 --run
```

This requests up to five new answers per variant: normally 15 requests total. The cap is 20 cumulative attempts PER variant (60 across three variants), allowing bounded retries; it is not a currency limit. A validation failure stops the batch rather than saving an invalid answer. Ctrl+C preserves completed answers. Failed or interrupted requests may be billed. Repeating with --max-new-questions 5 adds five NEW answers per variant; it is not a fixed total target.

After checking the smoke output, remove --max-new-questions and increase --max-calls-per-variant to 250 to complete all 200 questions per variant (600 answers across three variants). This is an optional later step, not required for the initial smoke test. A model alias may change between dates; returned model names are logged. Repeating an unchanged completed run skips saved questions. Changing code/configuration requires a new output directory.

For one variant only, add --variant original_budget, dedup_budget or rerank_budget.

## Verification and analysis

```bash
python -m unittest discover -s output/amem_improvements -p 'test_*.py'
```

Use the existing `audit_evaluation.py` on each variant's answers.jsonl and locomo10.json to recompute scores. The existing `compare_results.py` can compare any two completed variants with --amem and --full-history paths; those option/column names are historical labels, so identify the actual methods correctly when reporting. Its direction is always second input minus first input. Do not present the first five answers as final performance evidence.
