"""Offline paired-plan verification. No model calls."""
import argparse
import json
import pickle
from pathlib import Path
from run_experiments import load_plan
from prepare_variants import serialize, select

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared-dir',type=Path,required=True)
    p.add_argument('--amem-dir',type=Path,required=True)
    p.add_argument('--dataset',type=Path,required=True)
    a=p.parse_args();data=json.loads(a.dataset.read_text())
    baseline=load_plan(a.prepared_dir/'hybrid_budget.json')[0]['plans']
    dedup=load_plan(a.prepared_dir/'hybrid_dedup_refill_budget.json')[0]['plans']
    assert len(baseline)==len(dedup)==200
    cache={};seen=set();identical=0
    for b,d in zip(baseline,dedup):
        i,q=b['sample_index'],b['qa_index'];key=(i,q)
        assert key not in seen;seen.add(key)
        qa=data[i]['qa'][q]
        assert b['sample_id']==data[i]['sample_id'] and b['question']==qa['question']
        ref='Not mentioned in the conversation' if int(qa['category'])==5 else qa.get('answer')
        assert str(b['reference'])==str(ref)
        for field in ('sample_index','sample_id','qa_index','question','category','reference','temperature','max_output_tokens'):
            assert b[field]==d[field]
        for field in ('query','dense_seed_ids','bm25_seed_ids','fused_seed_ids','expanded_ids'):
            assert b['retrieval_trace'][field]==d['retrieval_trace'][field]
        if i not in cache:
            with (a.amem_dir/f'group_{i:02d}'/'memory_checkpoint.pkl').open('rb') as f:state=pickle.load(f)
            cache[i]=[serialize(n) for n in state['memories'].values()]
        for plan in (b,d):
            t=plan['retrieval_trace'];order=t['expanded_ids']
            if plan is d:order=list(dict.fromkeys(order))
            kept,skipped,context=select(order,cache[i],24000)
            assert t['packing_order']==order and t['selected_ids']==kept and t['skipped_ids']==skipped
            assert context==plan['raw_context'] and len(context.encode())<=24000
        assert len(d['retrieval_trace']['selected_ids'])==len(set(d['retrieval_trace']['selected_ids']))
        assert b['prompt'].replace(b['raw_context'],'<CONTEXT>',1)==d['prompt'].replace(d['raw_context'],'<CONTEXT>',1)
        identical+=b['prompt']==d['prompt']
    print(f'PASS: 200 paired questions; shared queries, seeds and links; only deduplication before packing differs. {identical} identical prompt pairs retained as controls.')
if __name__=='__main__':main()
