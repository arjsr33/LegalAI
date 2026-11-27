#!/usr/bin/env python3
"""Read-only functional scenario checks. No legal-relevance accuracy claim."""
import hashlib
import json
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bharat_legal_ai.database import ResearchStore


def get(route, params=None):
    url = 'http://127.0.0.1:3000' + route
    if params:
        url += '?' + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=30) as response:
        return json.load(response)


def main():
    output = ROOT / 'reports/application/scenario_functional_v1.json'
    if output.exists():
        raise SystemExit('A receipt already exists; preserve it and document a new version before rerunning.')
    source = ROOT / 'data/evaluation/scenario_functional_v1.json'
    definitions = json.loads(source.read_text())
    store = ResearchStore()
    before = get('/api/workspace')
    records = []
    for definition in definitions['scenarios']:
        params = {'q': definition['query'], 'limit': 20}
        if definition['category']:
            params['category'] = definition['category']
        started = time.perf_counter()
        data = get('/api/scenario', params)
        elapsed = time.perf_counter() - started
        assert data['retrieval']['fine_tuned_on_this_corpus'] is False
        assert data['retrieval']['score_kind'] == 'cosine_similarity'
        assert len({row['passage_id'] for row in data['results']}) == len(data['results'])
        for row in data['results']:
            original = store.passage(row['passage_id'])
            assert all(original[key] == row[key] for key in ['text','document_id','page_number','start','end','page_start','page_end','predicted_role','prediction_model_sha256'])
            assert row['region'] == 'judgment'
            if definition['category']:
                assert row['document']['category'] == definition['category']
        cases = []
        for row in data['results']:
            if row['document_id'] not in {item['id'] for item in cases}:
                cases.append({'id': row['document_id'], 'title': row['document']['title'], 'page': row['page_number'], 'similarity': row['semantic_similarity']})
        records.append({'id': definition['id'], 'query': definition['query'], 'category': definition['category'], 'seconds': elapsed,
                        'total_ranked_candidates': data['total'], 'first_distinct_cases_in_20_passages': cases[:5],
                        'first_three_passages': data['results'][:3], 'all_returned_source_checks_passed': True})
        print(definition['id'], f'{elapsed:.3f}s', [(case['title'], case['page']) for case in cases[:3]], flush=True)
    # Filtering after Mongo overrides must work on the whole ranked candidate set.
    filtered = get('/api/scenario', {'q': 'defective appliance warranty repair', 'category': 'goods_warranty', 'role': 'RPC', 'date_from': '2000-01-01', 'date_to': '2025-01-01', 'limit': 3})
    assert all(row['role'] == 'RPC' and '2000-01-01' <= row['document']['date'] <= '2025-01-01' for row in filtered['results'])
    statute = get('/api/scenario', {'q': 'time allowed for a consumer complaint after discovering a fault', 'category': 'statute', 'limit': 3})
    assert statute['results'] and all(row['region'] == 'statute' and row['predicted_role'] is None for row in statute['results'])
    after = get('/api/workspace')
    assert before == after, 'Read-only search changed the workspace'
    checks = {'role_and_date_filter': True, 'statute_region_not_court_role': True, 'workspace_unchanged': True}
    receipt = {'checked_at': datetime.now(timezone.utc).isoformat(), 'scope': definitions['purpose'], 'definition_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
               'semantic_model': get('/api/scenario/model'), 'scenarios': records, 'additional_checks': checks,
               'legal_relevance_accuracy_claimed': False, 'independent_evaluation': False, 'passed': True,
               'automated_suite_receipt': 'reports/application/revision_2026_11_27.json'}
    output.write_text(json.dumps(receipt, indent=2) + '\n')
    print(output.relative_to(ROOT))


if __name__ == '__main__':
    main()
