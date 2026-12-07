"""Audit both arms and compare quality plus aggregate reported token consumption."""
import argparse,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,required=True);a=p.parse_args()
 folders={'baseline':ROOT.parent/'amem_pipeline_dedup/results/hybrid_budget','compact':ROOT/'results/hybrid_dedup_compact'}
 rows={};report={};out=ROOT/'analysis';out.mkdir(exist_ok=True)
 for name,folder in folders.items():
  subprocess.run([sys.executable,str(ROOT/'audit_evaluation.py'),'--answers',str(folder/'answers.jsonl'),'--dataset',str(a.dataset),'--output-dir',str(out/name)],check=True)
  values=[json.loads(s) for s in (folder/'answers.jsonl').read_text().splitlines() if s.strip()]
  rows[name]={(r['sample_index'],r['qa_index']):r for r in values};assert len(values)==len(rows[name])==200
  events=[json.loads(s) for s in (folder/'usage.jsonl').read_text().splitlines() if s.strip()]
  responses=[e for e in events if e['event']=='response'];assert all(e.get('usage') for e in responses)
  report[name]={'f1':sum(r['metrics']['f1'] for r in values)/200,'bleu1':sum(r['metrics']['bleu1'] for r in values)/200,
    'reported_prompt_tokens_including_retries':sum(e['usage']['prompt_tokens'] for e in responses),
    'response_count':len(responses),'mean_context_bytes':sum(len(r['raw_context'].encode()) for r in values)/200}
 assert rows['baseline'].keys()==rows['compact'].keys()
 for key,b in rows['baseline'].items():
  c=rows['compact'][key]
  assert all(b[k]==c[k] for k in ('question','reference','category'))
  assert b['prompt'].replace(b['raw_context'],'<CTX>',1)==c['prompt'].replace(c['raw_context'],'<CTX>',1)
  assert c['retrieval_trace']['selected_ids']==list(dict.fromkeys(b['retrieval_trace']['selected_ids']))
 report['caveats']=['Development200; single stochastic run. Historical matched control reused.', 'Token totals include retries; no monetary savings claim without provider billing and cache accounting.','No statistical equivalence claim from similar scores.']
 (out/'comparison.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
