"""Development200 BM25-only seed retrieval with original A-Mem link expansion."""
import argparse,json,pickle
from pathlib import Path
from prepare_variants import sha,digest,serialize,select
from prepare_hybrid import BM25
import numpy as np

def expand(seeds,notes,k=10):
 ids=[]
 for i in seeds:
  ids.append(i);j=0
  for n in notes[i]['links']:
   if not isinstance(n,(int,np.integer)) or isinstance(n,bool) or not 0<=n<len(notes):continue
   ids.append(int(n))
   if j>=k:break
   j+=1
 return ids

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source-plan',type=Path,required=True);p.add_argument('--amem-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
 source=json.loads(a.source_plan.read_text());fp=source.pop('fingerprint');assert digest(source)==fp
 cache={};plans=[]
 for r in source['plans']:
  i=r['sample_index']
  if i not in cache:
   path=a.amem_dir/f'group_{i:02d}'/'memory_checkpoint.pkl';assert sha(path)==source['identity']['input_hashes'][str(i)]['checkpoint']
   with path.open('rb') as f:cache[i]=pickle.load(f)
  state=cache[i];notes=list(state['memories'].values());query=r['retrieval_trace']['query'];scores=BM25(state['corpus']).scores(query)
  seeds=sorted((j for j,s in enumerate(scores) if s>0),key=lambda j:(-float(scores[j]),j))[:10]
  if not seeds:raise ValueError('No lexical matches; stop rather than silently use dense retrieval')
  assert seeds==r['retrieval_trace']['bm25_seed_ids']
  ids=expand(seeds,notes);kept,skipped,context=select(ids,[serialize(n) for n in notes],24000)
  assert r['prompt'].count(r['raw_context'])==1
  row=dict(r,prompt=r['prompt'].replace(r['raw_context'],context,1),raw_context=context,retrieval_trace={'query':query,'seed_ids':seeds,'expanded_ids':ids,'selected_ids':kept,'skipped_ids':skipped,'context_bytes':len(context.encode())})
  plans.append(row)
 assert len(plans)==200
 identity={'scope':'Development200; full local A-Mem QA pipeline with BM25-only seed retrieval','source_plan_sha256':sha(a.source_plan),'preparation_sha256':sha(__file__),'k':10,'bm25_k1':1.2,'bm25_b':.75,'budget_bytes':24000,'link_policy':'Original expansion with duplicates; k+1 valid neighbors per seed','query':'Same recovered keywords as hybrid control','model':'deepseek-flash','thinking':'disabled'}
 out={'identity':identity,'plans':plans};out['fingerprint']=digest(out);a.output_dir.mkdir(parents=True,exist_ok=True)
 path=a.output_dir/'amem_bm25_only.json'
 if path.exists():assert json.loads(path.read_text())['fingerprint']==out['fingerprint']
 path.write_text(json.dumps(out,ensure_ascii=False));print('PASS: 200 BM25-only plans; exact same lexical seeds as hybrid arm; only seed fusion removed. No API calls.')
if __name__=='__main__':main()
