"""Summarize saved ablation results offline; no API requests. Audit scores first."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

NAMES = ('amem_budget', 'amem_bm25_rrf_budget', 'amem_bm25_rrf_compact')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-dir', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    a = p.parse_args()
    data, hashes = {}, {}
    for name in NAMES:
        path = a.results_dir/name/'answers.jsonl'
        rows = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
        data[name] = {(r['sample_index'], r['qa_index']): r for r in rows}
        if len(rows) != len(data[name]) or not rows:
            raise ValueError('Duplicate or empty results: '+name)
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    keys = set(data[NAMES[0]])
    if len(keys) != 90:
        raise ValueError("Expected all 90 validation questions before comparison")
    if any(set(data[n]) != keys for n in NAMES):
        raise ValueError('Question sets differ')
    for k in keys:
        rows = [data[n][k] for n in NAMES]
        for field in ('question','reference','category','sample_id'):
            if any(r[field] != rows[0][field] for r in rows):
                raise ValueError('Metadata mismatch')
        wrappers = []
        for r in rows:
            if not r['raw_context'] or r['prompt'].count(r['raw_context']) != 1:
                raise ValueError('Ambiguous context')
            wrappers.append(r['prompt'].replace(r['raw_context'], '<CONTEXT>', 1))
        if len(set(wrappers)) != 1:
            raise ValueError('Prompt mismatch')
    groups = defaultdict(list)
    for k in sorted(keys):
        r = data[NAMES[0]][k]
        for group in ('overall', f"category_{r['category']}", f"conversation_{r['sample_index']+1}"):
            groups[group].append(k)
    table = []
    for group, subset in groups.items():
        for name in NAMES:
            rows = [data[name][k] for k in subset]
            row = {'group':group,'variant':name,'questions':len(rows)}
            for metric in ('f1','bleu1'):
                row[metric] = sum(r['metrics'][metric] for r in rows)/len(rows)
                base = sum(data[NAMES[0]][k]['metrics'][metric] for k in subset)/len(subset)
                row['delta_'+metric+'_vs_amem'] = row[metric]-base
            row['mean_context_bytes'] = sum(len(r['raw_context'].encode()) for r in rows)/len(rows)
            row['mean_elapsed_seconds'] = sum(r['elapsed_seconds'] for r in rows)/len(rows)
            table.append(row)
    a.output_dir.mkdir(parents=True,exist_ok=True)
    with (a.output_dir/'comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    overall=[r for r in table if r['group']=='overall']
    summary={'questions':len(keys),'pairing_verified':True,'input_sha256':hashes,
             'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             'overall':overall,'results':table,
             'limitations':['Answering-only cross-model evaluation on previously evaluated final90; Flash memories and keyword queries reused; one stochastic run per variant.',
                            'Equal maximum context bytes, not equal token counts.',
                            'Scores are read from saved answers; use audit_evaluation.py for independent score recomputation.',
                            'Elapsed time covers successful saved-question execution, not all retries or offline preparation.']}
    (a.output_dir/'summary.json').write_text(json.dumps(summary,indent=2))
    lines=['Question-held-out A-Mem pipeline evaluation','',f'Paired questions: {len(keys)}',
           'Context budget: 24,000 UTF-8 bytes in the prepared experiment.',
           'F1 and BLEU-1 are overlap scores, not exact-answer accuracy.','']
    for r in overall:
        lines.append(f"{r['variant']}: F1={r['f1']:.4f}; BLEU-1={r['bleu1']:.4f}; F1 difference vs control={r['delta_f1_vs_amem']:+.4f}")
    lines += ['', 'Compare the matched-budget A-Mem pipeline with its BM25/RRF extension.',
              'Inspect category-specific tradeoffs; no improvement is assumed in advance.',
              'The reference control is dense_budget, not the historical A-Mem pipeline.',
              'No statistical significance or held-out generalization is claimed.']
    (a.output_dir/'findings.txt').write_text('\n'.join(lines)+'\n')
    print(json.dumps(overall,indent=2))


if __name__=='__main__':main()
