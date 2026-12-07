"""Paired A-Mem pipeline evaluation. Offline preview unless --run is given."""
import argparse
import json
import os
from pathlib import Path
import pickle
import random
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from prepare_variants import sha, digest, serialize, select
from prepare_hybrid import BM25, rrf
from prompts import keyword_prompt, answer_prompt
import run_full_history as engine

ROOT=Path(__file__).resolve().parent
SCHEMA={'type':'json_schema','json_schema':{'name':'keywords','schema':{'type':'object','properties':{'keywords':{'type':'string','minLength':1}},'required':['keywords'],'additionalProperties':False},'strict':True}}

def expand(seeds,notes,k):
    """Mirror upstream ordering, duplicate handling and k+1 neighbor limit."""
    ids=[]
    for i in seeds:
        ids.append(int(i));j=0
        for neighbor in notes[i]['links']:
            if not isinstance(neighbor,(int,np.integer)) or isinstance(neighbor,bool) or not 0<=neighbor<len(notes):continue
            ids.append(int(neighbor))
            if j>=k:break
            j+=1
    return ids

def orders(state,query,vector,config):
    k=config['retrieval_k']
    scores=cosine_similarity([vector],state['embeddings'])[0]
    # Preserve upstream np.argsort tie behavior exactly.
    dense=np.argsort(scores)[-k:][::-1].tolist()
    bm=BM25(state['corpus'],config['bm25_k1'],config['bm25_b']).scores(query)
    lexical=sorted((i for i in range(len(bm)) if bm[i]>0),key=lambda i:(-float(bm[i]),i))[:k]
    # No lexical matches: use dense seeds unchanged, without arbitrary zero-score hits.
    hybrid=rrf([dense,lexical],config['rrf_c'])[0][:k] if lexical else dense
    return {'amem_budget':dense,'amem_bm25_rrf_budget':hybrid},lexical

def prepare(a):
    config=json.loads((ROOT/'protocol.json').read_text());selection=json.loads((ROOT/'selection.json').read_text())
    if sha(a.dataset)!=selection['dataset_sha256']:raise ValueError('Dataset hash mismatch')
    data=json.loads(a.dataset.read_text());manifest=json.loads((a.amem_dir/'sampling_manifest.json').read_text())
    exposed=set()
    for name,expected_hash in selection['excluded_files_sha256'].items():
        path=Path(name)
        if not path.is_absolute():path=ROOT.parent.parent/path
        if sha(path)!=expected_hash:raise ValueError('Exclusion source changed')
        exposed.update((r['sample_index'],r['qa_index']) for r in engine.read_rows(path))
    states={};hashes={};questions=[]
    for group in selection['groups']:
        i=group['sample_index']
        if not group['selected_question_indices']:continue
        path=a.amem_dir/f'group_{i:02d}'/'memory_checkpoint.pkl'
        hashes[str(i)]=sha(path)
        with path.open('rb') as f:state=pickle.load(f) # Trusted local experiment checkpoints only.
        original=next(g for g in manifest['groups'] if g['configuration']['sample_index']==i)
        if not state['complete'] or state['fingerprint']!=original['fingerprint']:raise ValueError('Checkpoint mismatch')
        if not(len(state['memories'])==len(state['corpus'])==len(state['embeddings'])==original['complete_history_turns']):raise ValueError('Memory alignment mismatch')
        states[i]=state
        for q in group['selected_question_indices']:
            if (i,q) in exposed:raise ValueError('Question already exposed')
            qa=data[i]['qa'][q];category=int(qa['category'])
            questions.append(dict(sample_index=i,sample_id=data[i]['sample_id'],qa_index=q,question=qa['question'],category=category,
                reference='Not mentioned in the conversation' if category==5 else qa['answer'],adversarial_answer=qa.get('adversarial_answer')))
    if len(questions)!=20 or len({(r['sample_index'],r['qa_index']) for r in questions})!=20:raise ValueError('Expected 20 unique questions')
    identity={'configuration':config,'selection_sha256':sha(ROOT/'selection.json'),'checkpoint_sha256':hashes,
              'code_sha256':{p.name:sha(p) for p in ROOT.glob('*.py')}}
    return config,questions,states,digest(identity),identity

def keywords(a,config,questions,fingerprint):
    folder=a.output_dir/'keywords';folder.mkdir(parents=True,exist_ok=True)
    saved=engine.read_rows(folder/'keywords.jsonl') if (folder/'keywords.jsonl').exists() else []
    allowed={(q['sample_index'],q['qa_index']):q for q in questions};lookup={}
    for r in saved:
        key=(r['sample_index'],r['qa_index'])
        if key not in allowed or key in lookup or r['fingerprint']!=fingerprint or r['question']!=allowed[key]['question'] or not r['keywords'].strip():raise ValueError('Incompatible keyword checkpoint')
        lookup[key]=r['keywords']
    if len(lookup)==len(questions):return lookup
    import deepseek_adapter as adapter
    session=adapter.configure_session(folder/'usage.jsonl',a.max_keyword_calls,config['max_output_tokens']);session.phase='keyword_generation'
    status='completed';reason=''
    try:
        controller=adapter.DeepSeekController(config['model'])
        for q in questions:
            key=(q['sample_index'],q['qa_index'])
            if key in lookup:continue
            prompt=keyword_prompt(q['question'])
            value=json.loads(controller.get_completion(prompt,SCHEMA,0.7))['keywords']
            if not value.strip():raise adapter.RunStopped('Empty keywords; stopped without saving')
            row={k:q[k] for k in ('sample_index','sample_id','qa_index','question')}
            row.update(fingerprint=fingerprint,keywords=value,prompt=prompt)
            with (folder/'keywords.jsonl').open('a') as f:
                f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
            lookup[key]=value;print(f'Saved keywords {len(lookup)}/{len(questions)}',flush=True)
    except (adapter.RunStopped,KeyboardInterrupt) as exc:
        status='stopped';reason=str(exc) or 'Interrupted by user'
    finally:
        summary={'status':status,'reason':reason,'saved_keywords':len(lookup),'usage':session.summary()}
        engine.atomic_json(folder/'summary.json',summary);print(json.dumps(summary,indent=2))
    return lookup if status=='completed' else None

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--amem-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,default=ROOT/'final90')
    p.add_argument('--max-keyword-calls',type=int,default=120)
    p.add_argument('--max-calls-per-variant',type=int,default=120)
    p.add_argument('--run',action='store_true');a=p.parse_args()
    if min(a.max_keyword_calls,a.max_calls_per_variant)<1:p.error('Caps must be positive')
    config,questions,states,fingerprint,identity=prepare(a)
    print('20 existing C-set questions; complete A-Mem memories reused. Shared keywords + original link expansion.')
    print('Normally 20 Pro keyword calls + 60 Pro answer calls. Separate cumulative caps include retries.')
    if not a.run:
        print('OFFLINE ONLY. Selection, exclusions and memory checkpoints verified. No API calls.');return
    # Check offline dependencies before any paid request.
    import nltk
    nltk.word_tokenize('Readiness check')
    os.environ['HF_HUB_OFFLINE']='1'
    from sentence_transformers import SentenceTransformer
    model=SentenceTransformer('all-MiniLM-L6-v2',local_files_only=True,device='cpu')
    lookup=keywords(a,config,questions,fingerprint)
    if lookup is None:return
    vectors=model.encode([lookup[q['sample_index'],q['qa_index']] for q in questions],show_progress_bar=True)
    plans={n:[] for n in config['variants']}
    for q,vector in zip(questions,vectors):
        i=q['sample_index'];qi=q['qa_index'];state=states[i];notes=list(state['memories'].values());texts=[serialize(n) for n in notes]
        query=lookup[i,qi];rankings,lexical=orders(state,query,vector,config)
        for name,seeds in rankings.items():
            expanded=expand(seeds,notes,config['retrieval_k']);kept,skipped,context=select(expanded,texts,config['context_budget_bytes'])
            row={k:q[k] for k in ('sample_index','sample_id','qa_index','question','category','reference')}
            row.update(raw_context=context,prompt=answer_prompt(q['question'],q['category'],q['adversarial_answer'],context,random.Random(f"{config['seed']}:{i}:{qi}"),config['temperature_c5']),
                temperature=config['temperature_c5'] if q['category']==5 else config['temperature'],max_output_tokens=config['max_output_tokens'],
                retrieval_trace={'query':query,'seed_ids':seeds,'bm25_ids':lexical,'expanded_ids':expanded,'selected_ids':kept,'skipped_ids':skipped,'context_bytes':len(context.encode())})
            plans[name].append(row)
            if name=='amem_bm25_rrf_budget':
                unique=list(dict.fromkeys(kept))
                compact_context=''.join(texts[j] for j in unique)
                assert set(unique)==set(kept) and len(compact_context.encode())<=len(context.encode())
                compact=dict(row, raw_context=compact_context,
                    prompt=row['prompt'].replace(context,compact_context,1),
                    retrieval_trace=dict(row['retrieval_trace'],selected_ids=unique,
                        baseline_selected_ids=kept,context_bytes=len(compact_context.encode()),policy='No refill'))
                plans['amem_bm25_rrf_compact'].append(compact)

    for name,rows in plans.items():
        payload={'identity':identity,'variant':name,'plans':rows};prepared=a.output_dir/'prepared'/f'{name}.json'
        if prepared.exists() and digest(json.loads(prepared.read_text()))!=digest(payload):raise ValueError('Prepared inputs changed; refusing to overwrite')
        prepared.parent.mkdir(parents=True,exist_ok=True)
        engine.atomic_json(prepared,payload)
        manifest={'configuration':dict(config,variant=name),'fingerprint':digest(payload),'protocol':identity,'questions':20}
        summary=engine.execute(rows,manifest,a.output_dir/'results'/name,a.max_calls_per_variant)
        if summary['status']!='completed':print('Stopped. Re-run the same command to resume.');return

if __name__=='__main__':main()
