"""Offline paired analysis of the fixed 20-question Pro pilot. No API calls."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'analysis'
VARIANTS = ('amem_budget', 'amem_bm25_rrf_budget', 'amem_bm25_rrf_compact')

def write_csv(name, rows):
    with (OUT / name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def main():
    selection = json.loads((ROOT / 'selection.json').read_text())
    keys = {(g['sample_index'], q) for g in selection['groups'] for q in g['selected_question_indices']}
    assert len(keys) == 20
    sources = {'full_history': ROOT.parent / 'full_history_final90/results/full_history_pro/answers.jsonl'}
    for variant in VARIANTS:
        sources['flash_memory/' + variant] = ROOT.parent / 'amem_pro/results' / variant / 'answers.jsonl'
        sources['pro_memory/' + variant] = ROOT / 'evaluation20/results' / variant / 'answers.jsonl'
    methods = {}
    for name, path in sources.items():
        selected = [r for line in path.read_text().splitlines() if line.strip()
                    for r in [json.loads(line)] if (r['sample_index'], r['qa_index']) in keys]
        assert len(selected) == 20, (name, 'Missing or duplicate answers')
        methods[name] = {(r['sample_index'], r['qa_index']): r for r in selected}
        assert set(methods[name]) == keys
        for key, r in methods[name].items():
            ref = methods['full_history'][key]
            assert all(r[f] == ref[f] for f in ('question', 'category', 'reference', 'temperature', 'max_output_tokens'))
            assert r['prompt'].replace(r['raw_context'], '<CTX>', 1) == ref['prompt'].replace(ref['raw_context'], '<CTX>', 1)
    grouped = []
    for name, rows in methods.items():
        for dimension in ('sample_index', 'category'):
            for value in sorted({r[dimension] for r in rows.values()}):
                subset = [r for r in rows.values() if r[dimension] == value]
                grouped.append(dict(method=name, dimension=dimension, value=value,
                                    questions=len(subset),
                                    f1=sum(r['metrics']['f1'] for r in subset)/len(subset),
                                    bleu1=sum(r['metrics']['bleu1'] for r in subset)/len(subset)))
    pairs = [('flash_memory/'+v, 'pro_memory/'+v) for v in VARIANTS]
    pairs += [('pro_memory/amem_budget', 'pro_memory/amem_bm25_rrf_budget'),
              ('pro_memory/amem_bm25_rrf_budget', 'pro_memory/amem_bm25_rrf_compact'),
              ('full_history', 'pro_memory/amem_budget')]
    changes, summaries = [], []
    for before, after in pairs:
        current = []
        for key in sorted(keys):
            a, b = methods[before][key], methods[after][key]
            delta = b['metrics']['f1'] - a['metrics']['f1']
            row = dict(before=before, after=after, conversation=key[0]+1,
                       sample_id=b['sample_id'], qa_index=key[1], category=b['category'],
                       question=b['question'], reference=b['reference'],
                       before_answer=a['prediction'], after_answer=b['prediction'],
                       before_f1=a['metrics']['f1'], after_f1=b['metrics']['f1'], delta_f1=delta,
                       delta_bleu1=b['metrics']['bleu1']-a['metrics']['bleu1'],
                       outcome='better' if delta>1e-12 else 'worse' if delta < -1e-12 else 'tied')
            current.append(row)
        changes.extend(current)
        summaries.append(dict(before=before, after=after,
                              **{x:sum(r['outcome']==x for r in current) for x in ('better','worse','tied')},
                              delta_f1=sum(r['delta_f1'] for r in current)/20))
    write_csv('by_group_and_category.csv', grouped)
    write_csv('question_changes.csv', changes)
    write_csv('paired_change_summary.csv', summaries)
    metadata = dict(source_sha256={n:hashlib.sha256(p.read_bytes()).hexdigest() for n,p in sources.items()},
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    limitations=['Two conversations, 20 previously evaluated questions; exploratory only.',
                                 'Memory builder and keyword generator change together.',
                                 'Single stochastic answer per condition; score changes are not causal proof.'])
    (OUT/'details_metadata.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps({'by_conversation':[r for r in grouped if r['dimension']=='sample_index'],
                      'paired_changes':summaries}, indent=2))

if __name__ == '__main__':
    main()
