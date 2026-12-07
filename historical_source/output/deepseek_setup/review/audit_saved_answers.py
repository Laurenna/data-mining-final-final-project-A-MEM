import ast, json, math, statistics
from pathlib import Path
from collections import Counter, defaultdict
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
ROOT=Path(__file__).resolve().parents[1]
run=ROOT/'outputs/pilot/917e68bafbba7981e077'
source=Path('/Users/linwanqing/Desktop/data mining/final project')
rows=[json.loads(x) for x in (run/'answers.jsonl').read_text().splitlines()]
data=json.loads((source/'locomo10.json').read_text())[0]
tree=ast.parse((source/'utils.py').read_text())
ns={'nltk':nltk,'sentence_bleu':sentence_bleu,'SmoothingFunction':SmoothingFunction,'Dict':dict}
for name in ['simple_tokenize','calculate_bleu_scores']:
 node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
 exec(compile(ast.Module(body=[node],type_ignores=[]),'utils_extracted','exec'),ns)
turns={t['dia_id']:t for k,v in data['conversation'].items() if k.startswith('session_') and isinstance(v,list) for t in v}
lines=['# 已保存20题的离线核查','', '未调用 API；未加载评价或生成模型。直接执行 utils.py 中提取的分词及 BLEU 函数，独立重算 F1。','']
checks=[]; cats=defaultdict(list)
for r in rows:
 i=r['qa_index']; q=data['qa'][i]
 assert r['question']==q['question'] and str(r['reference'])==str(q.get('answer')),i
 a=set(ns['simple_tokenize'](str(r['prediction']).strip())); b=set(ns['simple_tokenize'](str(r['reference']).strip()))
 f=2*len(a&b)/(len(a)+len(b)) if a and b else 0
 bleu=ns['calculate_bleu_scores'](str(r['prediction']).strip(),str(r['reference']).strip())['bleu1']
 assert math.isclose(f,r['metrics']['f1'],abs_tol=1e-12),i
 assert math.isclose(bleu,r['metrics']['bleu1'],abs_tol=1e-12),i
 cats[r['category']].append(r)
 evidence=[]
 for eid in q.get('evidence',[]):
  t=turns.get(eid)
  evidence.append({'id':eid,'text':t['text'] if t else None,'raw_text_in_context': t['text'] in r['raw_context'] if t else None})
 checks.append({'qa_index':i,'evidence':evidence,'context_chars':len(r['raw_context'])})
 lines.extend([f'## 第{i+1}题（类别{r["category"]}）',f'- 问题：{r["question"]}',f'- 回答：{r["prediction"]}',f'- 参考：{r["reference"]}',f'- F1：{f:.4f}；BLEU-1：{bleu:.4f}',f'- 上下文字符数：{len(r["raw_context"])}'])
 for e in evidence: lines.append(f'- 标注证据 {e["id"]}（原文完整出现在检索上下文：{e["raw_text_in_context"]}）：{e["text"]}')
 lines.append('')
assert len(rows)==20 and len({r['qa_index'] for r in rows})==20
summary={'count':len(rows),'mean_metrics':{k:statistics.mean(r['metrics'][k] for r in rows) for k in ['f1','bleu1']},'categories':{str(k):{'n':len(v),'f1':statistics.mean(r['metrics']['f1'] for r in v)} for k,v in cats.items()},'all_metric_checks_passed':True,'evidence_checks':checks}
(ROOT/'review/audit.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
(ROOT/'review/20题核查.md').write_text('\n'.join(lines))
print(json.dumps({k:v for k,v in summary.items() if k!='evidence_checks'},ensure_ascii=False,indent=2))
for c in checks:
 if c['qa_index'] in [0,1,5,6,7,8,11,16]:print(json.dumps(c,ensure_ascii=False))
