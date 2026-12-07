"""Select unseen QA indices for validation; no API calls, predictions or reference inspection."""
import argparse
import hashlib
import json
import random
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--exclude-answers',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--per-group',type=int,default=10)
    p.add_argument('--seed',type=int,default=20261126)
    a=p.parse_args()
    if a.per_group<1:p.error('per-group must be positive')
    data=json.loads(a.dataset.read_text())
    used=set()
    for f in a.exclude_answers:
        for line in f.read_text().splitlines():
            if line.strip():
                r=json.loads(line);used.add((r['sample_index'],r['qa_index']))
    groups=[]
    for i,sample in enumerate(data):
        eligible=[q for q in range(len(sample['qa'])) if (i,q) not in used]
        chosen=sorted(random.Random(f'{a.seed}:{i}').sample(eligible,min(a.per_group,len(eligible))))
        groups.append({'sample_index':i,'sample_id':sample.get('sample_id'),
                       'eligible_questions':len(eligible),'selected_question_indices':chosen})
    result={'seed':a.seed,'per_group':a.per_group,'total_questions':sum(len(g['selected_question_indices']) for g in groups),
            'groups':groups,'dataset_sha256':hashlib.sha256(a.dataset.read_bytes()).hexdigest(),
            'excluded_files_sha256':{str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in a.exclude_answers},
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scope':'Question-held-out within previously seen conversations; not unseen-conversation generalization.',
            'status':'Selection only; no retrieval or answering has been run.'}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    if a.output.exists() and json.loads(a.output.read_text())!=result:
        raise ValueError('Selection differs; refusing to overwrite existing manifest')
    a.output.write_text(json.dumps(result,indent=2))
    print(f"Saved {result['total_questions']} new question indices; no API calls.")


if __name__=='__main__':main()
