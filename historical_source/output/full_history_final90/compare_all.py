"""Offline final90 comparison: full history and three A-Mem variants."""
import csv,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def main():
 table=[]
 for model,source in [('flash',ROOT.parent/'amem_final_compact/final90/results'),('pro',ROOT.parent/'amem_pro/results')]:
  paths={'full_history':ROOT/'results'/('full_history_'+model),**{n:source/n for n in ('amem_budget','amem_bm25_rrf_budget','amem_bm25_rrf_compact')}}
  data={}
  for method,folder in paths.items():
   rows=[json.loads(s) for s in (folder/'answers.jsonl').read_text().splitlines() if s.strip()]
   keyed={(r['sample_index'],r['qa_index']):r for r in rows};assert len(rows)==len(keyed)==90;data[method]=keyed
   usage=json.loads((folder/'summary.json').read_text())['usage']
   table.append({'model':model,'method':method,'questions':90,'f1':sum(r['metrics']['f1'] for r in rows)/90,'bleu1':sum(r['metrics']['bleu1'] for r in rows)/90,'answer_prompt_tokens_including_retries':usage['prompt_tokens'],'calls':usage['attempts']})
  base=data['full_history']
  for keyed in data.values():
   assert keyed.keys()==base.keys()
   for k,r in keyed.items():
    b=base[k];assert all(r[f]==b[f] for f in ('question','reference','category','sample_id','temperature','max_output_tokens'))
    assert r['prompt'].replace(r['raw_context'],'<CTX>',1)==b['prompt'].replace(b['raw_context'],'<CTX>',1)
 out=ROOT/'analysis';out.mkdir(exist_ok=True)
 with (out/'all_methods.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
 result={'pairing_verified':True,'results':table,'limitations':['Answer-stage input tokens only; exclude memory construction and keyword generation. Not end-to-end cost savings.','Post-hoc full-history comparator on same fixed90; one stochastic run per arm.','Pro uses Flash-built memories and queries; answering-only cross-model comparison.']}
 (out/'all_methods.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
