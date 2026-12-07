"""Prepare full-history controls on the exact final90 question/prompt stream."""
import argparse,json
from pathlib import Path
from prepare_variants import sha,digest
from run_full_history import full_history

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--source-dir',type=Path,required=True);p.add_argument('--selection',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
 selection=json.loads(a.selection.read_text());assert sha(a.dataset)==selection['dataset_sha256']
 data=json.loads(a.dataset.read_text());source=a.source_dir/'prepared/amem_budget.json';rows=json.loads(source.read_text())['plans']
 expected={(g['sample_index'],q) for g in selection['groups'] for q in g['selected_question_indices']}
 assert len(rows)==len(expected)==90 and {(r['sample_index'],r['qa_index']) for r in rows}==expected
 contexts={};plans=[]
 for r in rows:
  i,q=r['sample_index'],r['qa_index'];qa=data[i]['qa'][q]
  assert r['question']==qa['question'] and r['sample_id']==data[i]['sample_id']
  reference='Not mentioned in the conversation' if int(qa['category'])==5 else qa.get('answer')
  assert str(r['reference'])==str(reference)
  if i not in contexts:contexts[i]=full_history(data[i])
  context,count=contexts[i];assert r['prompt'].count(r['raw_context'])==1
  plan={k:r[k] for k in ('sample_index','sample_id','qa_index','question','category','reference','temperature','max_output_tokens')}
  plan.update(raw_context=context,prompt=r['prompt'].replace(r['raw_context'],context,1),full_history_turns=count)
  assert plan['prompt'].replace(context,'<CTX>',1)==r['prompt'].replace(r['raw_context'],'<CTX>',1)
  # Conservative sizing guard, not an exact tokenizer count.
  assert len(plan['prompt'].encode())<900000
  plans.append(plan)
 a.output_dir.mkdir(parents=True,exist_ok=True)
 for name,model in [('full_history_flash','deepseek-flash'),('full_history_pro','deepseek-v4-pro')]:
  identity={'answer_model':model,'thinking':'disabled','scope':'Post-hoc full-history control on previously evaluated final90, fixed inputs and no tuning.','dataset_sha256':sha(a.dataset),'source_plan_sha256':sha(source),'selection_sha256':sha(a.selection),'preparation_sha256':sha(__file__),'policy':'All original turns with dates, speakers and image captions; no memory, retrieval, summaries or truncation. Only replace the context in the saved A-Mem prompt.'}
  out={'identity':identity,'plans':plans};out['fingerprint']=digest(out);path=a.output_dir/(name+'.json')
  if path.exists():assert json.loads(path.read_text())['fingerprint']==out['fingerprint']
  path.write_text(json.dumps(out,ensure_ascii=False))
 print('PASS: 90 paired questions x 2 models, complete histories, unchanged prompt wrappers and scoring settings. No API calls.')
 print('History turn counts: '+str({i+1:count for i,(text,count) in contexts.items()}))
if __name__=='__main__':main()
