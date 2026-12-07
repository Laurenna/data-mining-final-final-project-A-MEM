# Full-history, sampled-QA evaluation

Use run_sampled_locomo.py alongside run_locomo_pilot.py and deepseek_adapter.py. Original source files and locomo10.json are supplied via command-line paths. Requires the existing Python environment, jsonschema, and DEEPSEEK_API_KEY for paid execution. All original source and dataset files are read-only inputs.

## Protocol
DeepSeek Flash, non-thinking mode; k=10; initial output limit 1500, truncation retries up to 6000. Preserve each conversation's complete history. Select 20 QA indices per group uniformly without replacement using Python random.Random with seed string 20261110:<group_index>. No category stratification; aggregate scores describe the equal-size sampled benchmark, not all original questions. The original generation seed remains 42.

Without --run, print an offline plan. With --run, build or resume each group's memory and answer only the sampled questions. --max-total-calls limits cumulative NEW API attempts across this batch, not monetary spending and not attempts in the reused experiment. Increase this cap and repeat the identical command to resume. The first group's existing memory and selected answers may be imported through --reuse-first; this is not a new independent repeat and incurs no new calls for that group.

## Outputs
sampling_manifest.json records selected original QA indices, model configuration and source hashes. Each group_XX directory stores checkpoint, answers, logs and usage. After all groups finish, the root answers.jsonl contains exactly the selected answers and summary.json reports their mean metrics. Pass this combined answers.jsonl and the original dataset to audit_evaluation.py for offline checks. Individual groups have separate memories.

Sampling QA reduces answering cost, not the cost of building full-history memories. Do not truncate history or change model or k within this experiment. Do not treat the 20 sampled answers as representative of every category without inspecting category counts. The first group was previously inspected; sampling it now does not make it an unseen test set.

Keep a copy of all three runners, this protocol, the manifest and evaluation outputs for submission. A later direct-full-history comparison must use the same selected question indices and evaluation reference rules. API model aliases may change remotely; usage logs preserve returned model identifiers when available.

## Offline test
python test_sampled_runner.py /path/to/original/source /path/to/locomo10.json

This test replaces model execution with synthetic answers in a temporary directory. It checks deterministic selection, stopping at a global request cap, resumption, completed-group reuse and unique final answer indices. It sends no API requests.
