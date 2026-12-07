"""Offline preparation of the frozen question-held-out 90-QA evaluation."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import pickle
import re
import random
import numpy as np
from prepare_variants import sha,digest,serialize,select,rank_candidates

ROOT=Path(__file__).resolve().parent
NAMES=('dense_budget','bm25_budget','hybrid_rrf_budget')


def tokenize(text):
    return re.findall(r"\w+",text.lower())


class BM25:
    """Positive-IDF BM25 matching the course formula; unique query terms."""
    def __init__(self,documents,k1=1.2,b=0.75):
        self.docs=[Counter(tokenize(x)) for x in documents]
        self.lengths=[sum(d.values()) for d in self.docs]
        self.avg=sum(self.lengths)/len(self.docs) if self.docs else 0
        self.df=Counter(t for d in self.docs for t in d)
        self.k1,self.b=k1,b
    def scores(self,query):
        n=len(self.docs);out=np.zeros(n)
        if not self.avg:return out
        for t in set(tokenize(query)):
            df=self.df[t]
            if not df:continue
            idf=math.log(1+(n-df+0.5)/(df+0.5))
            for i,d in enumerate(self.docs):
                tf=d[t]
                if tf:
                    out[i]+=idf*tf*(self.k1+1)/(tf+self.k1*(1-self.b+self.b*self.lengths[i]/self.avg))
        return out


def rrf(lists,c=60):
    scores={}
    for ids in lists:
        if len(ids)!=len(set(ids)):raise ValueError('Duplicate IDs in input ranking')
        for rank,i in enumerate(ids,1):scores[i]=scores.get(i,0)+1/(c+rank)
    return sorted(scores,key=lambda i:(-scores[i],i)),scores


def answer_prompt(question, category, answer, context, rng, temperature_c5):
    assert category in [1, 2, 3, 4, 5]
    user_prompt = f'Context:\n                {context}\n\n                Question: {question}\n\n                Answer the question based only on the information provided in the context above.'
    temperature = 0.7
    if category == 5:
        answer_tmp = list()
        if (rng or random).random() < 0.5:
            answer_tmp.append('Not mentioned in the conversation')
            answer_tmp.append(answer)
        else:
            answer_tmp.append(answer)
            answer_tmp.append('Not mentioned in the conversation')
        user_prompt = f'\n                            Based on the context: {context}, answer the following question. {question} \n                            \n                            Select the correct answer: {answer_tmp[0]} or {answer_tmp[1]}  Short answer:\n                            '
        temperature = temperature_c5
    elif category == 2:
        user_prompt = f'\n                            Based on the context: {context}, answer the following question. Use DATE of CONVERSATION to answer with an approximate date.\n                            Please generate the shortest possible answer, using words from the conversation where possible, and avoid using any subjects.   \n\n                            Question: {question} Short answer:\n                            '
    elif category == 3:
        user_prompt = f'\n                            Based on the context: {context}, write an answer in the form of a short phrase for the following question. Answer with exact words from the context whenever possible.\n\n                            Question: {question} Short answer:\n                            '
    else:
        user_prompt = f'Based on the context: {context}, write an answer in the form of a short phrase for the following question. Answer with exact words from the context whenever possible.\n\n                            Question: {question} Short answer:\n                            '
    return user_prompt

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--amem-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--selection',type=Path,required=True)
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--excluded-pilot',type=Path,required=True)
    p.add_argument('--candidate-k',type=int,default=40)
    p.add_argument('--rrf-c',type=float,default=60)
    p.add_argument('--context-budget-bytes',type=int,default=24000)
    a=p.parse_args()
    if min(a.candidate_k,a.rrf_c,a.context_budget_bytes)<=0:p.error('Parameters must be positive')
    m=json.loads((a.amem_dir/'sampling_manifest.json').read_text())
    rows=[json.loads(x) for x in (a.amem_dir/'answers.jsonl').read_text().splitlines() if x.strip()]
    selection=json.loads(a.selection.read_text())
    if sha(a.dataset)!=selection['dataset_sha256']:raise ValueError('Dataset changed')
    pilot=[json.loads(x) for x in a.excluded_pilot.read_text().splitlines() if x.strip()]
    known_hashes=set(selection['excluded_files_sha256'].values())
    if {sha(a.excluded_pilot),sha(a.amem_dir/'answers.jsonl')}!=known_hashes:raise ValueError('Exclusion sources changed')
    exposed={(r['sample_index'],r['qa_index']) for r in rows+pilot}
    data=json.loads(a.dataset.read_text())
    selected={g['sample_index']:g for g in selection['groups']}
    rows=[]
    for group in m['groups']:
        i=group['configuration']['sample_index']
        group['selected_question_indices']=selected[i]['selected_question_indices']
        if selected[i]['sample_id']!=data[i]['sample_id']:raise ValueError('Conversation ID mismatch')
        for q in group['selected_question_indices']:
            if (i,q) in exposed:raise ValueError('Validation overlaps exposed questions')
            qa=data[i]['qa'][q];category=int(qa['category'])
            context='__VALIDATION_CONTEXT_PLACEHOLDER__'
            config=group['configuration']
            prompt=answer_prompt(qa['question'],category,qa.get('adversarial_answer'),context,
                random.Random(f"{config['seed']}:{i}:{q}"),config['temperature_c5'])
            rows.append(dict(sample_index=i,sample_id=str(i),qa_index=q,question=qa['question'],
                category=category,reference='Not mentioned in the conversation' if category==5 else qa['answer'],
                raw_context=context,prompt=prompt,fingerprint=group['fingerprint']))
    keyed={(r['sample_index'],r['qa_index']):r for r in rows}
    if len(keyed)!=90 or len(rows)!=90:raise ValueError('Expected 90 distinct held-out questions')
    os.environ['HF_HUB_OFFLINE']='1'
    from sentence_transformers import SentenceTransformer
    model=SentenceTransformer('all-MiniLM-L6-v2',local_files_only=True,device='cpu')
    ordered=sorted(keyed)
    query_vectors=model.encode([keyed[k]['question'] for k in ordered],show_progress_bar=True)
    vectors=dict(zip(ordered,query_vectors))
    variants={n:[] for n in NAMES};checks={};diagnostics=[]
    for group in m['groups']:
        config=group['configuration'];i=config['sample_index']
        if not group['selected_question_indices']:continue
        if config['model']!='deepseek-flash' or config['thinking']!='disabled':raise ValueError('Unexpected model configuration')
        path=a.amem_dir/f'group_{i:02d}'/'memory_checkpoint.pkl'
        checks[str(i)]=sha(path)
        # Only unpickle trusted checkpoints produced by the local experiment.
        with path.open('rb') as f:state=pickle.load(f)
        if not state['complete'] or state['fingerprint']!=group['fingerprint']:raise ValueError('Invalid checkpoint')
        notes=list(state['memories'].values());texts=[serialize(n) for n in notes]
        documents=state['corpus']
        if not(len(documents)==len(notes)==len(state['embeddings'])==group['complete_history_turns']):raise ValueError('Checkpoint alignment mismatch')
        lexical=BM25(documents)
        for q in group['selected_question_indices']:
            row=keyed[i,q]
            if row['fingerprint']!=group['fingerprint']:raise ValueError('Answer fingerprint mismatch')
            dense,ds=rank_candidates(list(range(len(notes))),state['embeddings'],vectors[i,q]);dense=dense[:a.candidate_k]
            bs=lexical.scores(row['question'])
            bm=sorted((j for j in range(len(notes)) if bs[j]>0),key=lambda j:(-float(bs[j]),j))[:a.candidate_k]
            if not bm:raise ValueError(f'No lexical matches for {i}:{q}; no arbitrary zero-score fallback')
            fused,fs=rrf([dense,bm],a.rrf_c)
            orders={'dense_budget':dense,'bm25_budget':bm,'hybrid_rrf_budget':fused[:a.candidate_k]}
            for name,order in orders.items():
                kept,skipped,context=select(order,texts,a.context_budget_bytes)
                old=row['raw_context']
                if not old or row['prompt'].count(old)!=1:raise ValueError('Ambiguous prompt replacement')
                record={k:row[k] for k in ('sample_index','sample_id','qa_index','question','category','reference')}
                record.update(prompt=row['prompt'].replace(old,context,1),raw_context=context,
                    temperature=config['temperature_c5'] if int(row['category'])==5 else config['temperature'],
                    max_output_tokens=config['max_output_tokens'],retrieval_trace={
                    'variant':name,'dense_top_ids':dense,'bm25_top_ids':bm,'candidate_ids':order,
                    'selected_ids':kept,'skipped_ids':skipped,'context_bytes':len(context.encode()),
                    'dense_scores':{str(j):ds[str(j)] for j in fused},
                    'bm25_scores':{str(j):float(bs[j]) for j in fused},
                    'rrf_scores':{str(j):fs[j] for j in fused}})
                variants[name].append(record)
            diagnostics.append({'sample_index':i,'qa_index':q,'dense_count':len(dense),'bm25_count':len(bm),
                'union_count':len(fused),'bm25_only_candidates':len(set(bm)-set(dense))})
    identity={'protocol':'hybrid_retrieval_v1','scope':'90 held-out questions within previously seen conversations; not unseen-conversation testing',
        'selection_sha256':sha(a.selection),'dataset_sha256':sha(a.dataset),'excluded_pilot_sha256':sha(a.excluded_pilot),
        'answers_sha256':sha(a.amem_dir/'answers.jsonl'),'sampling_manifest_sha256':sha(a.amem_dir/'sampling_manifest.json'),
        'checkpoints_sha256':checks,'candidate_k':a.candidate_k,'rrf_c':a.rrf_c,
        'context_budget_bytes':a.context_budget_bytes,'bm25_k1':1.2,'bm25_b':0.75,
        'bm25_idf':'ln(1+(N-df+0.5)/(df+0.5))','lexical_tokenizer':'lowercase Unicode word tokens; unique query terms; no stopword removal',
        'retrieval_text':'Same checkpoint corpus for BM25 and cached dense embeddings; deferred-refresh representations preserved',
        'query':'Original question; no LLM keyword rewriting','link_expansion':False,
        'final_candidate_limit':'k per variant; RRF union up to 2k, then fused top k',
        'code_sha256':{n:sha(ROOT/n) for n in ('prepare_validation.py','prepare_variants.py')}}
    a.output_dir.mkdir(parents=True,exist_ok=True)
    for name,plans in variants.items():
        payload={'identity':dict(identity,variant=name),'plans':plans};payload['fingerprint']=digest(payload)
        path=a.output_dir/(name+'.json')
        if path.exists() and json.loads(path.read_text())['fingerprint']!=payload['fingerprint']:raise ValueError('Plan changed; use new output directory')
        path.write_text(json.dumps(payload,ensure_ascii=False))
    (a.output_dir/'retrieval_diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
    print(json.dumps({'questions':len(rows),'variants':list(variants),'paid_calls':0,
        'questions_with_bm25_only_candidates':sum(x['bm25_only_candidates']>0 for x in diagnostics),
        'note':'Extra candidates do not establish higher evidence recall or answer quality.'},indent=2))


if __name__=='__main__':main()
