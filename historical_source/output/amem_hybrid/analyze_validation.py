"""Audit validation results, explicitly normalize numeric sample IDs, then compare.
Original answers, prompts, scores and run manifests are never modified.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
NAMES=('dense_budget','bm25_budget','hybrid_rrf_budget')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--run-dir',type=Path,default=ROOT/'validation90')
    a=p.parse_args()
    dataset=json.loads(a.dataset.read_text())
    selection=json.loads((ROOT.parent/'amem_improvements/validation/selection.json').read_text())
    assert hashlib.sha256(a.dataset.read_bytes()).hexdigest()==selection['dataset_sha256']
    expected={(g['sample_index'],q) for g in selection['groups'] for q in g['selected_question_indices']}
    normalized=a.run_dir/'analysis'/'normalized_results'
    changes={}
    for name in NAMES:
        source=a.run_dir/'results'/name/'answers.jsonl'
        rows=[json.loads(x) for x in source.read_text().splitlines() if x.strip()]
        assert len(rows)==90 and {(r['sample_index'],r['qa_index']) for r in rows}==expected
        edits=[]
        for r in rows:
            i=r['sample_index'];q=dataset[i]['qa'][r['qa_index']]
            reference='Not mentioned in the conversation' if int(q['category'])==5 else q.get('answer')
            assert r['question']==q['question'] and str(r['reference'])==str(reference) and int(r['category'])==int(q['category'])
            canonical=dataset[i]['sample_id']
            assert r['sample_id'] in (str(i),canonical), 'Unexpected sample ID; do not normalize'
            if r['sample_id']!=canonical:
                edits.append(dict(sample_index=i,qa_index=r['qa_index'],old=r['sample_id'],new=canonical))
                r['sample_id']=canonical
        target=normalized/name/'answers.jsonl';target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
        changes[name]={'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'sample_id_corrections':edits}
        subprocess.run([sys.executable,str(ROOT/'audit_evaluation.py'),'--answers',str(target),'--dataset',str(a.dataset),'--output-dir',str(a.run_dir/'analysis'/name)],check=True)
    (a.run_dir/'analysis'/'metadata_corrections.json').write_text(json.dumps(changes,indent=2))
    subprocess.run([sys.executable,str(ROOT/'summarize_validation.py'),'--results-dir',str(normalized),'--output-dir',str(a.run_dir/'analysis'/'comparison')],check=True)
    print('All 270 answers audited. Only numeric sample IDs were normalized in analysis copies. Original results unchanged. No API calls.')

if __name__=='__main__':main()
