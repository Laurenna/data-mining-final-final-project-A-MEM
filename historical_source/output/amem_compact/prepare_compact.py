"""Remove duplicate IDs from already packed development contexts, without refill."""
import argparse,json,pickle
from pathlib import Path
from prepare_variants import sha,digest,serialize

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--baseline-plan',type=Path,required=True);p.add_argument('--amem-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
 a=p.parse_args();payload=json.loads(a.baseline_plan.read_text());fp=payload.pop('fingerprint');assert digest(payload)==fp
 plans=[];states={};before=after=0
 for row in payload['plans']:
  i=row['sample_index'];trace=row['retrieval_trace'];ids=trace['selected_ids']
  if i not in states:
   path=a.amem_dir/f'group_{i:02d}'/'memory_checkpoint.pkl'
   assert sha(path)==payload['identity']['input_hashes'][str(i)]['checkpoint']
   with path.open('rb') as f:states[i]=list(pickle.load(f)['memories'].values())
  texts=[serialize(n) for n in states[i]];old=''.join(texts[j] for j in ids)
  assert old==row['raw_context'] and row['prompt'].count(old)==1
  kept=list(dict.fromkeys(ids));context=''.join(texts[j] for j in kept)
  assert set(kept)==set(ids) and len(context.encode())<=len(old.encode())
  result=dict(row,raw_context=context,prompt=row['prompt'].replace(old,context,1),retrieval_trace=dict(trace,selected_ids=kept,baseline_selected_ids=ids,context_bytes=len(context.encode()),policy='Deduplicate already packed context; no refill or new memories'))
  plans.append(result);before+=len(old.encode());after+=len(context.encode())
 assert len(plans)==200
 identity=dict(payload['identity'],variant='hybrid_dedup_compact',baseline_plan_sha256=sha(a.baseline_plan),preparation_sha256=sha(__file__),treatment='Keep first occurrence of each already packed memory ID. No refill.')
 out={'identity':identity,'plans':plans};out['fingerprint']=digest(out)
 a.output_dir.mkdir(parents=True,exist_ok=True);path=a.output_dir/'hybrid_dedup_compact.json'
 if path.exists():assert json.loads(path.read_text())['fingerprint']==out['fingerprint']
 path.write_text(json.dumps(out,ensure_ascii=False))
 print(json.dumps({'questions':len(plans),'original_context_bytes':before,'compact_context_bytes':after,'byte_reduction_fraction':1-after/before,'paid_calls':0},indent=2))
if __name__=='__main__':main()
