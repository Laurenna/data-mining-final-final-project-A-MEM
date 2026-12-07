"""Freeze the existing Flash final90 inputs for a Pro answering-only comparison."""
import argparse,json
from pathlib import Path
from prepare_variants import sha,digest
NAMES=('amem_budget','amem_bm25_rrf_budget','amem_bm25_rrf_compact')
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
 a.output_dir.mkdir(parents=True,exist_ok=True)
 for name in NAMES:
  path=a.source_dir/'prepared'/(name+'.json');source=json.loads(path.read_text())
  plans=source['plans'];answers=[json.loads(s) for s in (a.source_dir/'results'/name/'answers.jsonl').read_text().splitlines() if s.strip()]
  keyed={(r['sample_index'],r['qa_index']):r for r in answers}
  assert len(plans)==len(answers)==len(keyed)==90
  for plan in plans:
   r=keyed[plan['sample_index'],plan['qa_index']]
   assert all(plan[k]==r[k] for k in ('prompt','raw_context','reference','question','category','temperature','max_output_tokens'))
  identity={'variant':name,'answer_model':'deepseek-v4-pro','thinking':'disabled','memory_and_keyword_model':'deepseek-flash','source_plan_sha256':sha(path),'flash_answers_sha256':sha(a.source_dir/'results'/name/'answers.jsonl'),'scope':'Answering-only cross-model evaluation on fixed previously evaluated final90. Not end-to-end Pro replication or new unseen test selection.','preparation_sha256':sha(__file__)}
  payload={'identity':identity,'plans':plans};payload['fingerprint']=digest(payload)
  target=a.output_dir/(name+'.json')
  if target.exists():assert json.loads(target.read_text())['fingerprint']==payload['fingerprint']
  target.write_text(json.dumps(payload,ensure_ascii=False))
 print('PASS: 270 plans match actual saved Flash inputs exactly. Only answering model changes. No API calls.')
if __name__=='__main__':main()
