"""Paired development comparison of full-pipeline BM25-only and RRF. No API calls."""
import json,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def main():
 paths={'bm25_only':ROOT/'results/amem_bm25_only/answers.jsonl','hybrid_rrf':ROOT.parent/'amem_pipeline_dedup/results/hybrid_budget/answers.jsonl'}
 data={name:{(r['sample_index'],r['qa_index']):r for r in [json.loads(s) for s in path.read_text().splitlines() if s.strip()]} for name,path in paths.items()}
 assert all(len(v)==200 for v in data.values())
 assert data['bm25_only'].keys()==data['hybrid_rrf'].keys()
 paired=[]
 for key,b in data['bm25_only'].items():
  h=data['hybrid_rrf'][key]
  assert all(b[k]==h[k] for k in ('question','reference','category','temperature','max_output_tokens'))
  assert b['retrieval_trace']['query']==h['retrieval_trace']['query']
  assert b['retrieval_trace']['seed_ids']==h['retrieval_trace']['bm25_seed_ids']
  assert b['prompt'].replace(b['raw_context'],'<CTX>',1)==h['prompt'].replace(h['raw_context'],'<CTX>',1)
  paired.append(dict(sample_index=key[0],qa_index=key[1],category=b['category'],bm25_f1=b['metrics']['f1'],hybrid_f1=h['metrics']['f1'],delta_f1=h['metrics']['f1']-b['metrics']['f1']))
 result={'questions':200,'pairing_verified':True,'metrics':{n:{m:sum(r['metrics'][m] for r in rows.values())/200 for m in ('f1','bleu1')} for n,rows in data.items()},'limitations':['Development200, one stochastic run; historical paired hybrid answers reused.','No statistical significance claim from mean differences.']}
 out=ROOT/'analysis';out.mkdir(exist_ok=True)
 (out/'comparison.json').write_text(json.dumps(result,indent=2))
 with (out/'paired_comparison.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(paired[0]));w.writeheader();w.writerows(paired)
 print(json.dumps(result,indent=2))
if __name__=='__main__':main()
