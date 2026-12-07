"""Build two complete histories with Pro. Default offline; never reuse Flash notes."""
import argparse,json,sys,pickle
from pathlib import Path
from types import SimpleNamespace
import run_locomo_pilot as pilot
from prepare_variants import sha,digest
ROOT=Path(__file__).resolve().parent

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--max-calls-per-group',type=int,default=1800);p.add_argument('--run',action='store_true');a=p.parse_args()
 selection=json.loads((ROOT/'selection.json').read_text());assert sha(a.dataset)==selection['dataset_sha256']
 pilot.SOURCE_ROOT=ROOT;plans=[]
 for g in selection['groups']:
  if not g['selected_question_indices']:continue
  args=SimpleNamespace(dataset=str(a.dataset.resolve()),sample_index=g['sample_index'],questions=0,model='deepseek-v4-pro',max_output_tokens=1500,retrieve_k=10,temperature_c5=.5,seed=42,refresh_index=False,legacy_c5_reference=False,max_calls=a.max_calls_per_group)
  plan,sample=pilot.make_plan(args);plan['selected_question_indices']=[]
  plan['fingerprint']=digest({'config':plan['configuration'],'code':{n:sha(ROOT/n) for n in ('build_memories.py','run_locomo_pilot.py','deepseek_adapter.py')}})
  plan['run_directory']=str(ROOT/'memories'/f'group_{g["sample_index"]:02d}')
  folder=Path(plan['run_directory'])
  if (folder/'manifest.json').exists():assert json.loads((folder/'manifest.json').read_text())['fingerprint']==plan['fingerprint'],'Existing configuration changed'
  plans.append((args,plan,sample));print(f'Conversation {g["sample_index"]+1}: {plan["complete_history_turns"]} complete turns; Pro memory build only; cumulative cap {a.max_calls_per_group}')
 if not a.run:print('OFFLINE ONLY. No paid requests.');return
 import deepseek_adapter as adapter
 (ROOT/'memories').mkdir(exist_ok=True)
 manifest={'dataset_sha256':sha(a.dataset),'groups':[plan for _,plan,_ in plans]}
 pilot.atomic_json(ROOT/'memories/sampling_manifest.json',manifest)
 for args,plan,sample in plans:
  folder=Path(plan['run_directory']);folder.mkdir(exist_ok=True)
  if (folder/'memory_checkpoint.pkl').exists():
   with (folder/'memory_checkpoint.pkl').open('rb') as f:state=pickle.load(f)
   assert state['fingerprint']==plan['fingerprint']
   if state['complete']:print('Reusing completed Pro history '+str(args.sample_index+1));continue
  pilot.atomic_json(folder/'manifest.json',plan)
  session=adapter.configure_session(folder/'usage.jsonl',a.max_calls_per_group,1500)
  status='completed';reason=''
  try:pilot.run_pilot(args,plan,sample,session,adapter.RunStopped)
  except (adapter.RunStopped,KeyboardInterrupt) as exc:status='stopped';reason=str(exc) or 'Interrupted by user'
  except Exception as exc:status='failed';reason=f'{type(exc).__name__}: {exc}'
  summary={'status':status,'reason':reason,'usage':session.summary()};pilot.atomic_json(folder/'summary.json',summary);print(json.dumps(summary,indent=2))
  if status!='completed':return
 print('Both Pro histories complete. Next run evaluate.sh to generate Pro keywords and answer the fixed20 questions.')
if __name__=='__main__':main()
