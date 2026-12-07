"""Export every temporal QA and explicitly selected manual-review candidates. No API calls."""
import argparse
import csv
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--answers',type=Path,required=True)
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args()
    rows=[json.loads(s) for s in a.answers.read_text().splitlines() if s.strip()]
    data=json.loads(a.dataset.read_text())
    temporal=[r for r in rows if int(r['category'])==2]
    a.output_dir.mkdir(parents=True,exist_ok=True)
    fields=['sample_index','qa_index','question','prediction','reference','f1','bleu1','manual_error_type','manual_explanation']
    with (a.output_dir/'temporal_questions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in temporal:
            w.writerow({**{k:r[k] for k in fields[:5]},**r['metrics'],
                        'manual_error_type':'','manual_explanation':''})
    (a.output_dir/'temporal_contexts.jsonl').write_text('\n'.join(json.dumps(r,ensure_ascii=False) for r in temporal)+'\n')
    comments={0:('Unresolved relative date','The conversation is dated 2023-05-08. Both the source and prediction say yesterday; the prediction does not resolve this to May 7, as the reference does.'),
              16:('Incorrect date resolution','The source says yesterday. The prediction gives the conversation date, July 3, rather than July 2 in the reference.'),
              12:('Lexical metric limitation','The phrases ten years ago and 10 years ago are semantically equivalent, but the metrics do not normalize number expressions.'),
              8:('Possible retrieval miss; equivalent evidence needs review','The annotated source text is not fully present in the retrieved context, and the model reports insufficient information. Literal absence alone does not establish the absence of equivalent evidence.'),
              5:('Potential reference inconsistency','The annotated source says last Saturday, whereas the reference says Sunday. Review the full conversation and annotation before attributing this discrepancy to the model.')}
    lines=['# Temporal QA Case Review','', 'These five cases were selected during qualitative review. Their preliminary labels are not automated classifications and must not be used to estimate error prevalence.',
           'The script extracts saved results, annotated evidence, and context excerpts. The analyst-written interpretations require reviewer verification. Full contexts are available in temporal_contexts.jsonl.','']
    for r in temporal:
        if r['sample_index']!=0 or r['qa_index'] not in comments:continue
        idx=r['qa_index']; sample=data[0]; q=sample['qa'][idx]; kind,note=comments[idx]
        turns={t['dia_id']:(sample['conversation'].get(k+'_date_time'),t) for k,v in sample['conversation'].items()
               if k.startswith('session_') and isinstance(v,list) for t in v}
        lines += [f'## QA {idx} (zero-based index)',f'Question: {r["question"]}',f'Prediction: {r["prediction"]}',
                  f'Reference: {r["reference"]}',f'F1: {r["metrics"]["f1"]:.4f}; BLEU-1: {r["metrics"]["bleu1"]:.4f}']
        for eid in q.get('evidence',[]):
            if eid not in turns:lines.append(f'Evidence ID not found: {eid}');continue
            date,t=turns[eid]; text=t.get('text',''); pos=r['raw_context'].find(text)
            lines += [f'Evidence {eid}; conversation date: {date}',f'Source text: {text}',f'Full source text found verbatim: {bool(text) and pos>=0}']
            if pos>=0:lines.append('Retrieved excerpt: '+r['raw_context'][max(0,pos-130):pos+len(text)+60])
        lines += [f'Preliminary qualitative label: {kind}',f'Analyst interpretation: {note}','']
    (a.output_dir/'selected_cases.md').write_text('\n'.join(lines))
    print(f'Exported {len(temporal)} temporal questions and five qualitative-review candidates.')
    print('Output directory: ',a.output_dir.resolve())


if __name__=='__main__':main()
