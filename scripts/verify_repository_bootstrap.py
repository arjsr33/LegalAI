#!/usr/bin/env python3
"""Check an isolated evidence/index bootstrap without gated training data.

This uses already-restored public PDFs and the selected trained classifier. It
performs extraction and inference, never fitting and never copying personal work.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(variable, '2')

from bharat_legal_ai.database import ResearchStore
from bharat_legal_ai.ingestion import build_corpus, load_sources
from scripts.build_index import build_index


def verify():
    started = time.perf_counter()
    selection = json.loads((ROOT / 'reports/role_v2/selection.json').read_text())
    files = ['models/current_model.json', 'models/role_v2/role_classifier.joblib',
             'reports/role_v2/selection.json', *selection['code_sha256']]
    sources, manifests = load_sources(ROOT)
    files += [manifest['path'] for manifest in manifests] + [source.local_pdf for source in sources]
    (ROOT / 'tmp').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='fresh-runtime-', dir=ROOT / 'tmp') as temporary:
        isolated = Path(temporary)
        for relative in files:
            destination = isolated / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / relative, destination)
        assert not (isolated / 'data/raw/build').exists()
        corpus = build_corpus(isolated)
        assert corpus['status'] == 'complete'
        indexed = build_index(project_root=isolated)
        assert indexed['documents'] == 55 and indexed['pages'] == 1254
        assert indexed['predictions'] == 2601
        workspace = ResearchStore(isolated / 'data/app/research.db').workspace()
        assert not workspace['pins'] and not workspace['notes']
        indexed.pop('database', None)
        return {'kind': 'isolated local bootstrap, not a published remote clone',
                'status': 'passed', 'source_pdf_count': len(sources),
                'gated_build_annotations_present': False, 'existing_workspace_copied': False,
                'corpus_counts': corpus['counts'], 'index': indexed,
                'empty_new_workspace': True, 'seconds': time.perf_counter() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'reports/application/fresh_runtime_bootstrap.json')
    args = parser.parse_args()
    result = verify()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
