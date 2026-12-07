# Improving A-Mem Memory Selection

Data Mining project: baseline reproduction, lexical/semantic retrieval fusion,
exact deduplication, diversity experiments, and model-transfer checks.

## Scope and result interpretation

All ten LoCoMo histories were retained (5,882 turns). QA was sampled, not history.
The original development set has 200 questions (20 per conversation). A90, B90,
and C90 are different 90-question batches (10 per conversation, excluding the
already extensively evaluated first conversation). A90 evaluated simplified
retrieval and later became development evidence; B90 restored the A-Mem pipeline;
C90 evaluated the final three configurations. Their exposure history must not
be described as a single untouched test set. The end-to-end Pro pilot uses 20
existing C90 questions from conversations 2 and 4, not 20 new questions.

See `all_results.csv` and `experiments.json` for all 32 saved result records.
The first-20 pilot is a subset of the first-199 run, not an independent run.
Numbers from different splits or different experimental controls are not directly
comparable. Original reproduction and budget-controlled baselines are distinct.

| C90 method (Flash-built memory) | Flash F1 | Pro answering-only F1 |
|---|---:|---:|
| A-Mem, matched budget | 0.3934 | 0.4435 |
| BM25 + dense retrieval + RRF | 0.4787 | 0.5526 |
| Hybrid + exact deduplication, no refill | 0.5116 | 0.5388 |
| Full raw history control | 0.5395 | 0.6562 |

Full-history controls do not use memory. Pro answering-only shares Flash-built
memories and Flash-generated keyword queries. The two-conversation end-to-end
Pro pilot changes both the memory builder and keyword generator: it cannot
isolate either change. On that pilot, original A-Mem F1 is 0.6453, hybrid 0.4905,
compact hybrid 0.6342, and full-history Pro 0.6442. These are small exploratory
results, not universal rankings.

Fixed retrieval budget is 24,000 UTF-8 bytes, not tokens. Compact dedup removes
repeated note IDs after packing and does not refill. Answer input savings are
not end-to-end cost savings. Shingles/Jaccard diversity changed only one of
200 prompts (order only); its score difference is not evidence of efficacy.
MinHash, recency, MemoryBank and legacy-category-5 rescoring were not performed.

## Contents

- `reproduce_tables.py`: portable, offline recomputation of all saved F1/BLEU-1
  values, within-split question-set checks, per-conversation/category tables,
  and a paired 20-question Pro comparison.
- `audit_evaluation.py`: original independent scorer and dataset audit.
- `results/`: compressed saved answers, prompts, retrieval traces when recorded,
  and historical summaries/manifests. Dataset-derived text is included; the
  original full dataset is not bundled. Respect the upstream dataset terms.
- `replay_answers.py`: portable replay of a selected experiment's exact saved
  prompts, without rebuilding memory. Paid calls require explicit `--run`.
- `baseline/`: adapted upstream A-Mem, model adapter and checkpointed sampled
  memory-building runner; includes original requirements and MIT license.
- `historical_source/output/`: preserved experiment implementations, analysis,
  protocols, selection files and available small analysis artifacts. See the
  directory map below. Separate adapter versions must remain separate.
- `data/`: instructions for obtaining the original dataset.

The old proposal PDF is intentionally not included as the final report. Add the
reviewed final PDF/LaTeX later. No virtual environment, keys, raw API ledgers or
pickle memory caches are submitted. No pretrained model weights are included.

## Recompute results (no API key or paid requests)

Run from this repository root, using Python 3.12:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m nltk.downloader punkt punkt_tab
python reproduce_tables.py
```

This decompresses answer files in memory and checks every recorded score against
the submitted scoring implementation. To also check against original references:

```bash
python reproduce_tables.py --dataset data/locomo10.json
```

Outputs: `recomputed/all_results.csv`, `by_group_and_category.csv`, and
`paired_pro20.csv`. Conversation indices in the detailed table start at zero.
F1 is set-token overlap, not semantic correctness or exact-match accuracy.
BLEU-1 uses NLTK 3.10.4 tokenization and smoothing method 1. Category 5 reference
is `Not mentioned in the conversation`. Equivalent phrases can score differently.

## Replay fixed prompts (optional, paid only with --run)

Read a valid experiment ID from `experiments.json`. Example offline preview:

```bash
python replay_answers.py --experiment pro_answer_C__amem_budget \
  --model deepseek-v4-pro --output-dir reruns/pro_amem --max-calls 120
```

Set `DEEPSEEK_API_KEY` in your shell, then append `--run --max-new-questions 3`
for a small paid run. Reuse the output directory to resume. Omitting the
new-question limit completes the remaining answers up to the cumulative call
cap. This is answer replay, not a fresh full-pipeline reproduction. Model aliases,
provider changes, and stochastic generation prevent guarantees of identical scores.

## Rebuild baseline memories

Install `baseline/requirements.txt` in addition to root requirements and obtain
the original dataset. The embedding model may download on first use.

```bash
python baseline/run_sampled_locomo.py --source-dir baseline \
  --dataset data/locomo10.json --output-dir reruns/baseline_memories \
  --max-total-calls 1000
```

This is an offline plan; add `--run` for paid construction. The starting cap is
not enough for all histories and is not a currency budget. Preserve checkpoints
and explicitly raise the cumulative cap to continue. Rebuilt memories will differ
from historical caches. Exact historical fingerprints cannot be reused with new
checkpoints. Do not edit scripts while a checkpointed run is in progress.

## Historical source map and reproducibility boundary

| Directory | Purpose |
|---|---|
| deepseek_setup | API adaptation, checkpointed memory building, sampled QA |
| full_history_baseline / full_history_final90 | Full raw-history controls |
| amem_evaluation | Independent scoring/reference audits |
| amem_improvements | Frozen-candidate original/dedup/rerank experiments |
| amem_hybrid | Early simplified dense/BM25/RRF exploration and A90 |
| amem_pipeline | Full A-Mem keyword/link pipeline and B90 |
| amem_pipeline_dedup / amem_compact | Refill versus no-refill dedup experiments |
| amem_final_compact | C90 matched A-Mem/hybrid/compact comparison |
| amem_bm25_ablation | Full-pipeline BM25-only comparison |
| amem_diversity | Shingles/Jaccard diversity and matched relevance control |
| amem_pro | Pro answer-only transfer on C90 |
| amem_pro_endtoend | Two Pro-built histories, 20 questions, detailed comparisons |
| amem_extended_analysis | Source evidence coverage and conversation bootstrap |
| amem_dedup_diagnostics | Duplicate counts, byte use, selected-note changes |

Historical source is preserved for review, including old path literals and
hash-locked manifests. Its shell wrappers are NOT portable one-command entry
points. Preparations that read original pickle caches, keyword caches, or prepared
plans require those local artifacts or a new preparation run with new manifests.
Do not bypass fingerprint checks to force a new run into an old output directory.
Evidence/selection analysis cannot be fully reconstructed from answer scores alone;
its source and saved analysis are included, but original memory caches remain local.
Use the root portable tools for immediate score reproduction and fixed-prompt replay.

Each experiment's saved answers are retained intact, including historical metadata
quirks. In early A90 files, sample IDs were serialized as numeric values; the
original analysis documents their normalization. Root reproduction pairs by
sample index and QA index and validates question/reference/category against data.

## Limitations and attribution

This is a method reproduction under modified settings, not exact reproduction of
all paper results. Most conditions have one stochastic generation per question.
Bootstrap intervals use nine conversation clusters, are exploratory and unadjusted
for multiple comparisons. Previously inspected data is not a newly unseen test.

Upstream A-Mem: https://github.com/WujiangXu/AgenticMemory

Paper: https://arxiv.org/abs/2502.12110

LoCoMo: https://github.com/snap-research/locomo

Upstream MIT license is retained in `LICENSE-upstream-A-Mem` and `baseline/LICENSE`.
Do not present upstream implementation as original student work. Codex/ChatGPT
assisted with implementation, debugging, analysis and writing; the student reviews
and takes responsibility for the submitted results and conclusions.
