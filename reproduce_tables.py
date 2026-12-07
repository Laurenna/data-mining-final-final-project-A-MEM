"""Recompute every saved F1/BLEU score and export overall/group/category tables offline."""
import argparse, csv, gzip, json, math
from pathlib import Path
from audit_evaluation import score
ROOT=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,help='Optional original locomo10.json for reference validation')
    p.add_argument('--output-dir',type=Path,default=ROOT/'recomputed')
    a=p.parse_args();data=json.loads(a.dataset.read_text()) if a.dataset else None
    entries=json.loads((ROOT/'experiments.json').read_text());table=[];split_keys={};saved={}
    for entry in entries:
        with gzip.open(ROOT/entry['file'],'rt') as f:rows=[json.loads(line) for line in f if line.strip()]
        keys={(r['sample_index'],r['qa_index']) for r in rows}
        assert len(keys)==len(rows)==entry['questions'],entry['experiment']
        if entry['split'] in split_keys:assert keys==split_keys[entry['split']],entry['experiment']
        split_keys[entry['split']]=keys
        saved[entry['experiment']]=rows
        for r in rows:
            if data:
                qa=data[r['sample_index']]['qa'][r['qa_index']]
                ref='Not mentioned in the conversation' if int(qa['category'])==5 else qa['answer']
                assert r['question']==qa['question'] and str(r['reference'])==str(ref)
                assert int(r['category'])==int(qa['category'])
            metrics=score(r['prediction'],r['reference'])
            assert all(math.isclose(metrics[k],r['metrics'][k],abs_tol=1e-12) for k in metrics),entry['experiment']
            r['metrics']=metrics
        subsets=[('overall','all',rows)]
        for field in ('sample_index','category'):
            subsets.extend((field,v,[r for r in rows if r[field]==v]) for v in sorted({r[field] for r in rows}))
        for dimension,value,subset in subsets:
            table.append(dict(experiment=entry['experiment'],split=entry['split'],dimension=dimension,value=value,
                questions=len(subset),f1=sum(r['metrics']['f1'] for r in subset)/len(subset),
                bleu1=sum(r['metrics']['bleu1'] for r in subset)/len(subset)))
    a.output_dir.mkdir(parents=True,exist_ok=True)
    subset_table=[]
    pilot_keys=split_keys['C20_subset']
    for entry in entries:
        name=entry['experiment']
        if entry['split']=='C20_subset' or name.startswith('pro_answer_C__') or name=='full_history_C__full_history_pro':
            rows=[r for r in saved[name] if (r['sample_index'],r['qa_index']) in pilot_keys]
            assert len(rows)==20
            subset_table.append(dict(experiment=name,questions=20,
                f1=sum(r['metrics']['f1'] for r in rows)/20,bleu1=sum(r['metrics']['bleu1'] for r in rows)/20))
    with (a.output_dir/'paired_pro20.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(subset_table[0]));w.writeheader();w.writerows(subset_table)
    for name,subset in [('all_results.csv',[r for r in table if r['dimension']=='overall']),('by_group_and_category.csv',table)]:
        with (a.output_dir/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(subset[0]));w.writeheader();w.writerows(subset)
    print(f'PASS: {len(entries)} experiment records; all saved scores recomputed; within-split question sets match.')
    print('Dataset references verified.' if data else 'Saved references used; pass --dataset to validate against original data.')
    print(f'Output: {a.output_dir}')
if __name__=='__main__':main()
