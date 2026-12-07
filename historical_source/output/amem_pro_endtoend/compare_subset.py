"""Compare exactly the selected20 questions; never compare with whole90 means."""
import json,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parent
NAMES=('amem_budget','amem_bm25_rrf_budget','amem_bm25_rrf_compact')
def main():
 selection=json.loads((ROOT/'selection.json').read_text());keys={(g['sample_index'],q) for g in selection['groups'] for q in g['selected_question_indices']};assert len(keys)==20
 sources={'pro_full_history':ROOT.parent/'full_history_final90/results/full_history_pro/answers.jsonl'}
 for n in NAMES:
  sources['flash_memory_pro_answer/'+n]=ROOT.parent/'amem_pro/results'/n/'answers.jsonl'
  sources['pro_end_to_end/'+n]=ROOT/'evaluation20/results'/n/'answers.jsonl'
 table=[];reference=None
 for name,path in sources.items():
  allrows=[json.loads(s) for s in path.read_text().splitlines() if s.strip()]
  rows={(r['sample_index'],r['qa_index']):r for r in allrows if (r['sample_index'],r['qa_index']) in keys};assert set(rows)==keys
  if reference is None:reference=rows
  for k,r in rows.items():
   b=reference[k];assert all(r[f]==b[f] for f in ('question','category','reference','temperature','max_output_tokens'))
   assert r['prompt'].replace(r['raw_context'],'<CTX>',1)==b['prompt'].replace(b['raw_context'],'<CTX>',1)
  table.append({'method':name,'questions':20,'f1':sum(r['metrics']['f1'] for r in rows.values())/20,'bleu1':sum(r['metrics']['bleu1'] for r in rows.values())/20})
 out=ROOT/'analysis';out.mkdir(exist_ok=True)
 with (out/'comparison20.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
 (out/'comparison20.json').write_text(json.dumps({'pairing_verified':True,'results':table,'limitations':['Post-hoc two-conversation pilot; not broad generalization.','End-to-end Pro changes memory construction and query generation together; cannot isolate their individual effects.','Same fixed source histories and C questions; all comparisons restricted to20 matching questions.']},indent=2))
 print(json.dumps(table,indent=2))
if __name__=='__main__':main()
