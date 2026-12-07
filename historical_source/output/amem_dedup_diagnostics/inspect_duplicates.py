"""Offline development-only duplicate audit. Does not read final90 results.
Recover keyword queries only when they uniquely reproduce an original saved context.
"""
import argparse
import csv
import json
import os
import pickle
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "amem_pipeline"))
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from prepare_variants import sha, serialize, recover_ids, select
from run_pipeline import expand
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
    stats=[];mapping=[];hashes={'answers':sha(a.amem_dir/'answers.jsonl')}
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
            stats.append(dict(base,variant='original_pipeline',**measure(ids,texts,24000)))
            candidates=[j for j,e in enumerate(expanded) if e==ids]
            mapping.append(dict(base,matching_queries=len(candidates)))
            if len(candidates)!=1:continue
            j=candidates[0];query=queries[j];dense=np.argsort(sims[j])[-10:][::-1].tolist()
            scores=lexical.scores(query)
            bm=sorted((i for i,s in enumerate(scores) if s>0),key=lambda i:(-float(scores[i]),i))[:10]
            seeds=rrf([dense,bm],60)[0][:10] if bm else dense
            stats.append(dict(base,variant='hybrid_pipeline',**measure(expand(seeds,notes,10),texts,24000)))
    a.output_dir.mkdir(parents=True,exist_ok=True)
    with (a.output_dir/'per_question.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(stats[0]));w.writeheader();w.writerows(stats)
    summary={'scope':'Exploratory200 only; final90 never read. No API calls. No answer-quality inference.',
        'budget_bytes':24000,'input_hashes':hashes,'script_sha256':sha(__file__),'query_recovery':mapping,'variants':{}}
    for variant in ('original_pipeline','hybrid_pipeline'):
        subset=[r for r in stats if r['variant']==variant];n=len(subset)
        summary['variants'][variant]={'questions':n,'questions_with_packed_duplicates':sum(r['duplicate_bytes']>0 for r in subset),
            'questions_gaining_unique_notes':sum(r['additional_unique']>0 for r in subset),
            'questions_losing_some_unique_notes':sum(r['lost_unique']>0 for r in subset),
            'aggregate_duplicate_byte_fraction':sum(r['duplicate_bytes'] for r in subset)/sum(r['packed_bytes'] for r in subset) if n else None,
            **{'mean_'+k:sum(r[k] for r in subset)/n if n else None for k in ('packed_unique','dedup_packed_unique','additional_unique','lost_unique')}}
    (a.output_dir/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary['variants'],indent=2))

if __name__=='__main__':main()
