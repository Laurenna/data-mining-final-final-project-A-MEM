"""Offline frozen-candidate ablations. Reads only trusted local pickle checkpoints.
No API calls or embedding downloads. The original 200 QA are exploratory only.
"""
import argparse
import csv
import hashlib
import json
import pickle
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def serialize(note):
    return ('talk start time:' + note['timestamp'] + 'memory content: ' + note['content']
            + 'memory context: ' + note['context'] + 'memory keywords: ' + str(note['keywords'])
            + 'memory tags: ' + str(note['tags']) + '\n')


def recover_ids(context, texts):
    """Recover exact saved note order, including duplicates; reject ambiguity/mismatch."""
    buckets = defaultdict(list)
    for i, text in enumerate(texts):
        buckets[text[:80]].append(i)
    pos, ids = 0, []
    while pos < len(context):
        matches = [i for i in buckets[context[pos:pos+80]] if context.startswith(texts[i], pos)]
        if len(matches) != 1:
            raise ValueError(f'Cannot uniquely reconstruct saved context at offset {pos}: {len(matches)} matches')
        i = matches[0]
        ids.append(i)
        pos += len(texts[i])
    if ''.join(texts[i] for i in ids) != context:
        raise ValueError('Context reconstruction failed')
    return ids


def select(ids, texts, budget):
    """Greedy whole-note packing, skipping notes that do not fit. No note truncation."""
    kept, used, skipped = [], 0, []
    for i in ids:
        size = len(texts[i].encode('utf-8'))
        if used + size <= budget:
            kept.append(i)
            used += size
        else:
            skipped.append(i)
    if not kept:
        raise ValueError('No whole note fits the context budget; increase it before running any variant')
    return kept, skipped, ''.join(texts[i] for i in kept)


def rank_candidates(ids, embeddings, query):
    import numpy as np
    matrix = np.asarray(embeddings, dtype=float)
    query = np.asarray(query, dtype=float)
    denom = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query)
    scores = np.divide(matrix @ query, denom, out=np.zeros(len(matrix)), where=denom > 0)
    return sorted(ids, key=lambda i: (-float(scores[i]), i)), {str(i): float(scores[i]) for i in ids}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--amem-dir', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--context-budget-bytes', type=int, default=24000)
    p.add_argument('--inspect-only', action='store_true', help='Reconstruct all contexts and print statistics; do not load embedding model or write files')
    a = p.parse_args()
    if a.context_budget_bytes < 1:
        p.error('Budget must be positive')
    manifest = json.loads((a.amem_dir/'sampling_manifest.json').read_text())
    rows = [json.loads(x) for x in (a.amem_dir/'answers.jsonl').read_text().splitlines() if x.strip()]
    by_key = {(r['sample_index'], r['qa_index']): r for r in rows}
    expected = {(g['configuration']['sample_index'], q) for g in manifest['groups'] for q in g['selected_question_indices']}
    if len(by_key) != len(rows) or set(by_key) != expected:
        raise ValueError('Saved answers do not match selection manifest')
    cases, stats, checkpoints = [], [], {}
    for g in manifest['groups']:
        i = g['configuration']['sample_index']
        path = a.amem_dir / f'group_{i:02d}' / 'memory_checkpoint.pkl'
        checkpoints[str(i)] = sha(path)
        # Trusted locally created files only. Never unpickle an untrusted download.
        with path.open('rb') as f:
            state = pickle.load(f)
        if (not state['complete'] or state['fingerprint'] != g['fingerprint']
                or state['processed_turns'] != g['complete_history_turns']):
            raise ValueError('Incomplete or incompatible checkpoint')
        notes = list(state['memories'].values())
        if len(notes) != len(state['embeddings']):
            raise ValueError('Memory/embedding alignment mismatch')
        texts = [serialize(n) for n in notes]
        for q in g['selected_question_indices']:
            row = by_key[i,q]
            if row['fingerprint'] != g['fingerprint']:
                raise ValueError('Answer fingerprint mismatch')
            ids = recover_ids(row['raw_context'], texts)
            unique = list(dict.fromkeys(ids))
            stats.append({'sample_index': i, 'qa_index': q, 'category': row['category'],
                          'candidate_occurrences': len(ids), 'unique_candidates': len(unique),
                          'duplicate_occurrences': len(ids)-len(unique),
                          'original_context_bytes': len(row['raw_context'].encode())})
            cases.append((row, g['configuration'], texts, ids, unique, state['embeddings']))
    report = {'questions': len(cases), 'all_contexts_reconstructed_exactly': True,
              'candidate_occurrences': sum(x['candidate_occurrences'] for x in stats),
              'unique_candidates_summed_per_question': sum(x['unique_candidates'] for x in stats),
              'duplicate_occurrences': sum(x['duplicate_occurrences'] for x in stats),
              'questions_with_duplicates': sum(x['duplicate_occurrences'] > 0 for x in stats)}
    print(json.dumps(report, indent=2))
    if a.inspect_only:
        return
    import os
    os.environ['HF_HUB_OFFLINE'] = '1'
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer('all-MiniLM-L6-v2', local_files_only=True, device='cpu')
    queries = model.encode([c[0]['question'] for c in cases], show_progress_bar=True)
    variants = {k: [] for k in ('original_budget', 'dedup_budget', 'rerank_budget')}
    for index, (row, config, texts, ids, unique, embeddings) in enumerate(cases):
        ranked, scores = rank_candidates(unique, embeddings, queries[index])
        for name, order in [('original_budget', ids), ('dedup_budget', unique), ('rerank_budget', ranked)]:
            kept, skipped, context = select(order, texts, a.context_budget_bytes)
            old = row['raw_context']
            if not old or row['prompt'].count(old) != 1:
                raise ValueError('Cannot replace original prompt context uniquely')
            record = {k: row[k] for k in ('sample_index','sample_id','qa_index','question','category','reference')}
            record.update(prompt=row['prompt'].replace(old, context, 1), raw_context=context,
                          temperature=config['temperature_c5'] if int(row['category']) == 5 else config['temperature'],
                          max_output_tokens=config['max_output_tokens'],
                          retrieval_trace={'candidate_ids_with_duplicates': ids, 'selected_ids': kept,
                                           'skipped_ids': skipped, 'candidate_query_scores': scores,
                                           'context_bytes': len(context.encode()), 'variant': name})
            variants[name].append(record)
    identity = {'protocol': 'frozen_candidates_v1', 'answers_sha256': sha(a.amem_dir/'answers.jsonl'),
                'sampling_manifest_sha256': sha(a.amem_dir/'sampling_manifest.json'), 'checkpoint_sha256': checkpoints,
                'context_budget_bytes': a.context_budget_bytes, 'embedding': 'all-MiniLM-L6-v2',
                'ranking_query': 'original question', 'ranking_embeddings': 'unchanged cached checkpoint embeddings',
                'prepare_script_sha256': sha(__file__),
                'scope': 'Exploratory original 200 QA; no new development or held-out evaluation'}
    a.output_dir.mkdir(parents=True, exist_ok=True)
    for name, plans in variants.items():
        payload = {'identity': dict(identity, variant=name), 'plans': plans}
        payload['fingerprint'] = digest(payload)
        path = a.output_dir/(name+'.json')
        if path.exists() and json.loads(path.read_text())['fingerprint'] != payload['fingerprint']:
            raise ValueError('Prepared plan differs; choose a new directory')
        path.write_text(json.dumps(payload, ensure_ascii=False))
    (a.output_dir/'inspection_summary.json').write_text(json.dumps(report, indent=2))
    with (a.output_dir/'candidate_statistics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(stats[0]));w.writeheader();w.writerows(stats)
    print('Prepared three frozen-candidate variants. No API requests were sent.')


if __name__ == '__main__':
    main()
