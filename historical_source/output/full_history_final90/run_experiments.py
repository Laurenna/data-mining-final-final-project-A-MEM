"""Evaluate prepared exploratory ablations. Default is offline inspection only."""
import argparse
import json
from pathlib import Path
import run_full_history as engine
from prepare_variants import digest, sha

ROOT=Path(__file__).resolve().parent
NAMES=('full_history_flash','full_history_pro')


def load_plan(path):
    payload=json.loads(path.read_text())
    fingerprint=payload.pop('fingerprint')
    if digest(payload)!=fingerprint:
        raise ValueError('Prepared plan integrity mismatch')
    return payload, fingerprint


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--variant',choices=('all',)+NAMES,default='all')
    p.add_argument('--max-calls-per-variant',type=int,default=20)
    p.add_argument('--max-new-questions',type=int,help='New answers per variant in this invocation; use 5 for smoke test')
    p.add_argument('--run',action='store_true')
    a=p.parse_args()
    if a.max_calls_per_variant<1 or (a.max_new_questions is not None and a.max_new_questions<1):
        p.error('Limits must be positive')
    names=NAMES if a.variant=='all' else (a.variant,)
    tasks=[]
    for name in names:
        payload, prepared_hash=load_plan(a.prepared_dir/(name+'.json'))
        config={'model':payload['identity']['answer_model'],'thinking':'disabled','prepared_fingerprint':prepared_hash,
                'variant':name,'source_sha256':{f:sha(ROOT/f) for f in (
                    'run_experiments.py','run_full_history.py','deepseek_adapter.py','audit_evaluation.py')}}
        manifest={'fingerprint':digest(config),'configuration':config,'protocol':payload['identity'],
                  'questions':len(payload['plans'])}
        folder=a.output_dir/name
        if (folder/'manifest.json').exists():
            if json.loads((folder/'manifest.json').read_text())['fingerprint']!=manifest['fingerprint']:
                raise ValueError('Existing experiment differs; choose a new output directory')
        rows,_=engine.load_existing(folder,manifest['fingerprint'],payload['plans'])
        remaining=len(payload['plans'])-len(rows)
        print(f'{name}: saved {len(rows)}/{len(payload["plans"])}; next {min(remaining,a.max_new_questions or remaining)} questions; cumulative cap {a.max_calls_per_variant}')
        tasks.append((payload['plans'],manifest,folder))
    if not a.run:
        print('OFFLINE ONLY. No paid requests. All conversation turns are included; no retrieval or context-budget packing.')
        return 0
    for plans,manifest,folder in tasks:
        summary=engine.execute(plans,manifest,folder,a.max_calls_per_variant,a.max_new_questions)
        if summary['status'] in ('stopped','failed'):
            print('Stopped the batch; completed answers remain saved. Resolve the cause before resuming.')
            return 2
    return 0


if __name__=='__main__':
    raise SystemExit(main())
