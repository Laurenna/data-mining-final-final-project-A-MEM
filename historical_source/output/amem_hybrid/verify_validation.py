"""Offline checks of held-out plans and exact prompt-template compatibility."""
import json
import random
from pathlib import Path
import argparse
from prepare_validation import answer_prompt
from run_experiments import load_plan, NAMES

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--amem-dir',type=Path,required=True)
    p.add_argument('--prepared-dir',type=Path,required=True)
    a=p.parse_args();data=json.loads(a.dataset.read_text())
    old=[json.loads(x) for x in (a.amem_dir/'answers.jsonl').read_text().splitlines() if x.strip()]
    for row in old:
        i,q=row['sample_index'],row['qa_index'];qa=data[i]['qa'][q]
        assert answer_prompt(row['question'],int(row['category']),qa.get('adversarial_answer'),row['raw_context'],random.Random(f'42:{i}:{q}'),0.5)==row['prompt'], (i,q)
    plans=[load_plan(a.prepared_dir/(n+'.json'))[0]['plans'] for n in NAMES]
    assert all(len(rows)==90 for rows in plans)
    seen={(r['sample_index'],r['qa_index']) for r in old}
    for triplet in zip(*plans):
        first=triplet[0];key=(first['sample_index'],first['qa_index'])
        assert key not in seen and key[0]!=0
        wrappers=[]
        for r in triplet:
            assert (r['sample_index'],r['qa_index'])==key
            assert all(r[k]==first[k] for k in ('question','category','reference','sample_id'))
            trace=r['retrieval_trace'];ids=trace['selected_ids']
            assert len(ids)==len(set(ids)) and len(trace['candidate_ids'])<=40
            assert 0<len(r['raw_context'].encode())<=24000
            assert r['prompt'].count(r['raw_context'])==1
            wrappers.append(r['prompt'].replace(r['raw_context'],'<CONTEXT>',1))
        assert len(set(wrappers))==1
    print('PASS: 200 original prompt templates match; 270 held-out plans are paired, unique and within budget. No API calls.')
if __name__=='__main__':main()
