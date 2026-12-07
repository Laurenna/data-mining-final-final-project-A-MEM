"""Offline evidence coverage and paired conversation-cluster bootstrap.
Evidence annotations are used for analysis only, never retrieval or tuning.
"""
import argparse,csv,json,pickle,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'amem_pipeline_dedup'))
from prepare_variants import sha,serialize

NAMES=('amem_budget','amem_bm25_rrf_budget','amem_bm25_rrf_compact')

def load(path):return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]

def mapping(sample,state):
 turns=[]
 for key,values in sample['conversation'].items():
  if key.startswith('session_') and isinstance(values,list) and sample['conversation'].get(key+'_date_time'):
   for t in values:
    text=t.get('text','')
    if 'img_url' in t and 'blip_caption' in t:
     text=f"[Image: {t['blip_caption']}]"+(' '+text if text else '')
    turns.append((t['dia_id'],'Speaker '+t['speaker']+'says : '+text,sample['conversation'][key+'_date_time']))
 notes=list(state['memories'].values());assert len(notes)==len(turns)
 for note,(eid,text,date) in zip(notes,turns):
  assert note['content']==text and note['timestamp']==date,'Memory-source mapping failed'
 assert len({t[0] for t in turns})==len(turns)
 return {j:t[0] for j,t in enumerate(turns)},notes

def bootstrap(deltas,groups,rng,reps=20000):
 ids=sorted(set(groups));arrays=[np.array([d for d,g in zip(deltas,groups) if g==i]) for i in ids]
 sums=np.array([a.sum() for a in arrays]);sizes=np.array([len(a) for a in arrays]);idx=rng.integers(0,len(ids),size=(reps,len(ids)))
 draws=sums[idx].sum(axis=1)/sizes[idx].sum(axis=1)
 return {'mean_delta':float(np.mean(deltas)),'percentile_95_ci':np.quantile(draws,[.025,.975]).tolist(),'conversation_count':len(ids),'replicates':reps,'positive_conversations':int(sum(a.mean()>0 for a in arrays)),'negative_conversations':int(sum(a.mean()<0 for a in arrays))}

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--amem-dir',type=Path,required=True);p.add_argument('--flash-results',type=Path,required=True);p.add_argument('--pro-results',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
 data=json.loads(a.dataset.read_text());results={};hashes={};evidence=[];maps={};summaries={}
 for model,folder in [('flash',a.flash_results),('pro',a.pro_results)]:
  results[model]={}
  for name in NAMES:
   path=folder/name/'answers.jsonl';rows=load(path);assert len(rows)==90
   hashes[f'{model}/{name}']=sha(path);results[model][name]={(r['sample_index'],r['qa_index']):r for r in rows}
   assert len(results[model][name])==90
   if model=='pro':
    for key,r in results[model][name].items():assert r['prompt']==results['flash'][name][key]['prompt']
    continue
   for r in rows:
    i,q=r['sample_index'],r['qa_index']
    if i not in maps:
     path=a.amem_dir/f'group_{i:02d}'/'memory_checkpoint.pkl';hashes[f'checkpoint_{i}']=sha(path)
     with path.open('rb') as f:maps[i]=mapping(data[i],pickle.load(f))
    idmap,notes=maps[i];selected=r['retrieval_trace']['selected_ids']
    assert ''.join(serialize(notes[j]) for j in selected)==r['raw_context']
    qa=data[i]['qa'][q];assert r['question']==qa['question']
    ev=list(dict.fromkeys(qa.get('evidence',[])));unknown=[e for e in ev if e not in set(idmap.values())]
    eligible=int(qa['category'])!=5 and bool(ev) and not unknown
    hits=len(set(ev)&{idmap[j] for j in selected})
    evidence.append(dict(variant=name,sample_index=i,qa_index=q,category=qa['category'],evaluable=eligible,annotated_count=len(ev),unknown_evidence=json.dumps(unknown),selected_evidence_count=hits,evidence_recall=hits/len(ev) if eligible else None,all_evidence_covered=(hits==len(ev)) if eligible else None))
  keys=set(results[model][NAMES[0]])
  assert all(set(results[model][n])==keys for n in NAMES)
  summaries[model]={};rng=np.random.default_rng(20261130)
  for base,new in [(NAMES[0],NAMES[1]),(NAMES[1],NAMES[2]),(NAMES[0],NAMES[2])]:
   pair={}
   for metric in ('f1','bleu1'):
    delta=[results[model][new][k]['metrics'][metric]-results[model][base][k]['metrics'][metric] for k in sorted(keys)]
    pair[metric]=bootstrap(delta,[k[0] for k in sorted(keys)],rng)
   summaries[model][new+' minus '+base]=pair
 coverage={}
 for name in NAMES:
  subset=[e for e in evidence if e['variant']==name];valid=[e for e in subset if e['evaluable']]
  coverage[name]={'eligible_questions':len(valid),'excluded_category5':sum(int(e['category'])==5 for e in subset),'excluded_other_missing_or_invalid_evidence':sum(not e['evaluable'] and int(e['category'])!=5 for e in subset),'mean_question_evidence_recall':sum(e['evidence_recall'] for e in valid)/len(valid),'all_evidence_covered_fraction':sum(e['all_evidence_covered'] for e in valid)/len(valid)}
 a.output_dir.mkdir(parents=True,exist_ok=True)
 with (a.output_dir/'evidence_per_question.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(evidence[0]));w.writeheader();w.writerows(evidence)
 report={'input_hashes':hashes,'dataset_sha256':sha(a.dataset),'script_sha256':sha(__file__),'evidence':coverage,'paired_cluster_bootstrap':summaries,'limitations':['Only 9 conversation clusters; percentile intervals are approximate and may be unstable.','Paired resampling preserves questions within each conversation; one model generation per arm, no estimate of repeated-generation variability.','Intervals are descriptive and unadjusted for multiple comparisons; no definitive significance claims.','Evidence coverage measures inclusion of annotated source turns, not sufficient reasoning or semantic coverage in evolved notes.','Unknown or missing evidence annotations excluded and counted; category5 excluded.','Pro shares the same contexts so evidence results apply to both models.']}
 (a.output_dir/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps({'evidence':coverage,'paired_cluster_bootstrap':summaries},indent=2))
if __name__=='__main__':main()
