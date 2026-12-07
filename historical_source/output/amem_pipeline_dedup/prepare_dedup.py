"""Offline development-only duplicate audit. Does not read final90 results.
Recover keyword queries only when they uniquely reproduce an original saved context.
"""
import argparse
import csv
import json
import os
import pickle
from pathlib import Path
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from prepare_variants import sha, digest, serialize, recover_ids, select
def expand(seeds, notes, k):
    """Mirror upstream ordering, duplicate handling and k+1 neighbor limit."""
    ids = []
    for i in seeds:
        ids.append(int(i))
        j = 0
        for neighbor in notes[i]['links']:
            if not isinstance(neighbor, (int, np.integer)) or isinstance(neighbor, bool) or (not 0 <= neighbor < len(notes)):
                continue
            ids.append(int(neighbor))
            if j >= k:
                break
            j += 1
    return ids
from prepare_hybrid import BM25,rrf


def measure(ids,texts,budget):
    kept,_,context=select(ids,texts,budget)
    unique=list(dict.fromkeys(ids));dedup,_,newcontext=select(unique,texts,budget)
    seen=set();duplicate_bytes=0
    for i in kept:
        if i in seen:duplicate_bytes+=len(texts[i].encode())
        seen.add(i)
    return dict(expanded_occurrences=len(ids),expanded_unique=len(set(ids)),
        packed_occurrences=len(kept),packed_unique=len(set(kept)),
        packed_bytes=len(context.encode()),duplicate_bytes=duplicate_bytes,
        duplicate_byte_fraction=duplicate_bytes/len(context.encode()),
        dedup_packed_unique=len(dedup),dedup_bytes=len(newcontext.encode()),
        additional_unique=len(set(dedup)-set(kept)),lost_unique=len(set(kept)-set(dedup)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--amem-dir',type=Path,required=True)
    p.add_argument('--pilot-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args()
    rows=[json.loads(s) for s in (a.amem_dir/'answers.jsonl').read_text().splitlines() if s.strip()]
    if len(rows)!=200:raise ValueError('Expected exploratory 200 only')
    os.environ['HF_HUB_OFFLINE']='1'
    from sentence_transformers import SentenceTransformer
    model=SentenceTransformer('all-MiniLM-L6-v2',local_files_only=True,device='cpu')
    variants={'hybrid_budget':[], 'hybrid_dedup_refill_budget':[]}
    manifest=json.loads((a.amem_dir/'sampling_manifest.json').read_text())
    hashes={'answers':sha(a.amem_dir/'answers.jsonl'),'manifest':sha(a.amem_dir/'sampling_manifest.json')}
    for group in sorted(set(r['sample_index'] for r in rows)):
        folder=a.amem_dir/f'group_{group:02d}'
        checkpoint=folder/'memory_checkpoint.pkl'
        with checkpoint.open('rb') as f:state=pickle.load(f)
        notes=list(state['memories'].values());texts=[serialize(n) for n in notes]
        log=(a.pilot_dir if group==0 else folder)/'upstream.log'
        hashes[str(group)]={'checkpoint':sha(checkpoint),'log':sha(log)}
        queries=[]
        for line in log.read_text().splitlines():
            if line.startswith('response:'):
                try:value=json.loads(line[len('response:'):])['keywords']
                except (ValueError,KeyError,TypeError):continue
                if isinstance(value,str) and value.strip() and value not in queries:queries.append(value)
        vectors=model.encode(queries,show_progress_bar=False)
        sims=cosine_similarity(vectors,state['embeddings'])
        expanded=[expand(np.argsort(s)[-10:][::-1].tolist(),notes,10) for s in sims]
        lexical=BM25(state['corpus'])
        for r in (r for r in rows if r['sample_index']==group):
            ids=recover_ids(r['raw_context'],texts)
            base={'sample_index':group,'qa_index':r['qa_index'],'category':r['category']}
            candidates=[j for j,e in enumerate(expanded) if e==ids]
            if len(candidates)!=1:raise ValueError(f'Query recovery not unique for {group}:{r["qa_index"]}')
            j=candidates[0];query=queries[j];dense=np.argsort(sims[j])[-10:][::-1].tolist()
            scores=lexical.scores(query)
            bm=sorted((i for i,s in enumerate(scores) if s>0),key=lambda i:(-float(scores[i]),i))[:10]
            seeds=rrf([dense,bm],60)[0][:10] if bm else dense
            expanded_ids=expand(seeds,notes,10)
            config=next(g['configuration'] for g in manifest['groups'] if g['configuration']['sample_index']==group)
            for name,order in [('hybrid_budget',expanded_ids),('hybrid_dedup_refill_budget',list(dict.fromkeys(expanded_ids)))]:
                kept,skipped,context=select(order,texts,24000)
                old=r['raw_context']
                if not old or r['prompt'].count(old)!=1:raise ValueError('Ambiguous prompt replacement')
                plan={k:r[k] for k in ('sample_index','sample_id','qa_index','question','category','reference')}
                plan.update(raw_context=context,prompt=r['prompt'].replace(old,context,1),
                    temperature=config['temperature_c5'] if int(r['category'])==5 else config['temperature'],
                    max_output_tokens=config['max_output_tokens'],retrieval_trace={
                    'query':query,'dense_seed_ids':dense,'bm25_seed_ids':bm,'fused_seed_ids':seeds,
                    'expanded_ids':expanded_ids,'packing_order':order,'selected_ids':kept,'skipped_ids':skipped,
                    'context_bytes':len(context.encode())})
                variants[name].append(plan)
    identity={'scope':'Original exploratory200; no final90 results read',
        'input_hashes':hashes,'code_sha256':{name:sha(Path(__file__).parent/name) for name in ('prepare_dedup.py','prepare_variants.py','prepare_hybrid.py')},
        'model':'deepseek-flash','thinking':'disabled','retrieval_k':10,'rrf_c':60,'bm25_k1':1.2,'bm25_b':0.75,
        'context_budget_bytes':24000,'query_policy':'Uniquely recovered logged keywords verified by exact reproduction of saved original context',
        'link_policy':'Original expansion and order, up to k+1 valid neighbors',
        'treatment':'Deduplicate by memory index, retaining first occurrence, BEFORE whole-note greedy packing. Refill from same candidate list; no new retrieval.',
        'caveat':'Same byte cap, not fewer input tokens guaranteed; one stochastic answer per variant.'}
    a.output_dir.mkdir(parents=True,exist_ok=True)
    for name,plans in variants.items():
        if len(plans)!=200:raise ValueError('Expected 200 plans')
        payload={'identity':dict(identity,variant=name),'plans':plans};payload['fingerprint']=digest(payload)
        path=a.output_dir/(name+'.json')
        if path.exists() and json.loads(path.read_text())['fingerprint']!=payload['fingerprint']:raise ValueError('Plan changed; use a new directory')
        path.write_text(json.dumps(payload,ensure_ascii=False))
    print('Prepared 200 paired questions per variant. Keywords uniquely recovered for all questions. No API calls.')

if __name__=='__main__':main()
