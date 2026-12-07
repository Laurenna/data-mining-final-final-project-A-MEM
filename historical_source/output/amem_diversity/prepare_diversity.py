"""Offline development200: cosine relevance plus guarded lexical redundancy penalty.
No automatic near-duplicate deletion, new retrieval, or final-validation access.
"""
import argparse,csv,json,os,pickle,re,sys
from pathlib import Path
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'amem_pipeline_dedup'))
from prepare_variants import sha,digest,serialize,select


def shingles(text):
    tokens=re.findall(r'\w+',text.lower())
    return set(zip(tokens,tokens[1:],tokens[2:])) if len(tokens)>=3 else set()

def guards(note):
    text=note['content']
    # Conservative heuristics, NOT named-entity recognition or contradiction detection.
    numbers=tuple(re.findall(r'\d+(?:[./:-]\d+)*',text))
    names=tuple(sorted(set(re.findall(r'\b[A-Z][a-z]+\b',text))))
    return str(note.get('timestamp','')),numbers,names

def similarity(a,b):
    sa,sb=shingles(a['content']),shingles(b['content'])
    return len(sa&sb)/len(sa|sb) if sa and sb else 0.

def redundancy(a,b):
    return similarity(a,b) if guards(a)==guards(b) else 0.

def rank(ids,relevance,notes,weight):
    chosen=[];remaining=set(ids);trace=[]
    while remaining:
        values=[]
        for i in remaining:
            red=max((redundancy(notes[i],notes[j]) for j in chosen),default=0.)
            score=weight*relevance[i]-(1-weight)*red
            values.append((score,i,red))
        score,i,red=max(values,key=lambda v:(v[0],-v[1]))
        chosen.append(i);remaining.remove(i)
        trace.append({'id':i,'relevance':relevance[i],'redundancy':red,'selection_score':score})
    return chosen,trace

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-plan',type=Path,required=True);p.add_argument('--amem-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    source=json.loads(a.source_plan.read_text());fp=source.pop('fingerprint');assert digest(source)==fp
    rows=source['plans'];assert len(rows)==200
    os.environ['HF_HUB_OFFLINE']='1'
    from sentence_transformers import SentenceTransformer
    model=SentenceTransformer('all-MiniLM-L6-v2',local_files_only=True,device='cpu')
    # Rank by the already shared keyword query; references and predictions are not inputs.
    vectors=model.encode([r['retrieval_trace']['query'] for r in rows],show_progress_bar=False)
    variants={'relevance_budget':[],'diversity_budget':[]};stats=[];pairs=[];cache={}
    for r,v in zip(rows,vectors):
        i=r['sample_index'];q=r['qa_index']
        if i not in cache:
            path=a.amem_dir/f'group_{i:02d}'/'memory_checkpoint.pkl'
            assert sha(path)==source['identity']['input_hashes'][str(i)]['checkpoint']
            with path.open('rb') as f:cache[i]=pickle.load(f)
        state=cache[i];notes=list(state['memories'].values());texts=[serialize(n) for n in notes]
        ids=list(dict.fromkeys(r['retrieval_trace']['expanded_ids']))
        cos=cosine_similarity([v],state['embeddings'])[0]
        relevance={j:float((np.clip(cos[j],-1,1)+1)/2) for j in ids}
        high=eligible=0
        for pos,j in enumerate(ids):
            for k in ids[pos+1:]:
                sim=similarity(notes[j],notes[k]);guard=guards(notes[j])==guards(notes[k])
                if sim>=.7:
                    high+=1;eligible+=guard
                    pairs.append({'sample_index':i,'qa_index':q,'id_a':j,'id_b':k,'jaccard':sim,'guard_match':guard,'content_a':notes[j]['content'],'content_b':notes[k]['content']})
        packed={}
        for name,weight in [('relevance_budget',1.),('diversity_budget',.8)]:
            order,trace=rank(ids,relevance,notes,weight);kept,skipped,context=select(order,texts,24000)
            old=r['raw_context'];assert r['prompt'].count(old)==1
            plan={k:r[k] for k in ('sample_index','sample_id','qa_index','question','category','reference','temperature','max_output_tokens')}
            plan.update(prompt=r['prompt'].replace(old,context,1),raw_context=context,retrieval_trace=dict(r['retrieval_trace'],candidate_ids=ids,ranking_trace=trace,selected_ids=kept,skipped_ids=skipped,context_bytes=len(context.encode()),diversity_weight=weight))
            variants[name].append(plan);packed[name]=kept
        stats.append({'sample_index':i,'qa_index':q,'candidate_count':len(ids),'high_similarity_pairs':high,'guard_eligible_high_pairs':eligible,'selected_set_changed':set(packed['relevance_budget'])!=set(packed['diversity_budget']),'order_changed':packed['relevance_budget']!=packed['diversity_budget']})
    a.output_dir.mkdir(parents=True,exist_ok=True)
    for name,plans in variants.items():
        identity={'scope':'Exploratory200 only','source_plan_sha256':sha(a.source_plan),'preparation_sha256':sha(__file__),'variant':name,'budget_bytes':24000,'relevance':'(cosine(shared keyword query, cached note embedding)+1)/2','redundancy':'3-word shingle Jaccard of raw note content, only when timestamp, numeric and capitalized-token signatures match','lambda':1. if name=='relevance_budget' else .8,'policy':'Soft penalty only. No near-duplicate deletion. Same unique expanded A-Mem candidate pool in both arms.','caveat':'Heuristic guards cannot guarantee preservation of semantic distinctions; shared budget differs from prior compact arm.'}
        payload={'identity':identity,'plans':plans};payload['fingerprint']=digest(payload)
        path=a.output_dir/(name+'.json')
        if path.exists():assert json.loads(path.read_text())['fingerprint']==payload['fingerprint']
        path.write_text(json.dumps(payload,ensure_ascii=False))
    for name,values in [('diagnostics',stats),('similar_pairs',pairs)]:
        (a.output_dir/(name+'.json')).write_text(json.dumps(values,ensure_ascii=False,indent=2))
    summary={'questions':200,'questions_with_high_similarity_pairs':sum(r['high_similarity_pairs']>0 for r in stats),'questions_with_guard_eligible_high_pairs':sum(r['guard_eligible_high_pairs']>0 for r in stats),'questions_with_selected_set_change':sum(r['selected_set_changed'] for r in stats),'questions_with_order_change':sum(r['order_changed'] for r in stats),'paid_calls':0}
    (a.output_dir/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
