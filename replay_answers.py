"""Replay fixed saved prompts using the submitted adapter; no requests without --run."""
import argparse, gzip, hashlib, json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'historical_source/output/amem_pro'))
import run_full_history as engine
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',required=True)
    p.add_argument('--model',required=True,help='Explicit API model ID; see original protocol for historical setting')
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--max-calls',type=int,default=120)
    p.add_argument('--max-new-questions',type=int)
    p.add_argument('--run',action='store_true');a=p.parse_args()
    entry=next(e for e in json.loads((ROOT/'experiments.json').read_text()) if e['experiment']==a.experiment)
    with gzip.open(ROOT/entry['file'],'rt') as f:rows=[json.loads(x) for x in f if x.strip()]
    fields=('sample_index','sample_id','qa_index','question','category','reference','raw_context','prompt','temperature','max_output_tokens')
    plans=[{k:r[k] for k in fields} for r in rows]
    identity={'experiment':entry,'model':a.model,'adapter_sha256':hashlib.sha256((ROOT/'historical_source/output/amem_pro/deepseek_adapter.py').read_bytes()).hexdigest()}
    fingerprint=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    print(f'{len(plans)} fixed prompts; model={a.model}; cumulative cap={a.max_calls}. Memory construction is not rerun.')
    if not a.run:print('OFFLINE PREVIEW ONLY');return
    assert a.max_calls>0
    engine.execute(plans,{'configuration':{'model':a.model},'fingerprint':fingerprint,'identity':identity},a.output_dir,a.max_calls,a.max_new_questions)
if __name__=='__main__':main()
