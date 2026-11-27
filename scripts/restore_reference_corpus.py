#!/usr/bin/env python3
"""Restore only the 55 public reference PDFs listed in the saved manifests.

The gated BUILD training annotations are deliberately outside this downloader.
Existing files and all downloads must match the recorded SHA-256. Manifests are
never edited, and mismatching originals are never replaced.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = (
    'data/raw/consumer_cases/housing/manifest.json',
    'data/raw/consumer_cases/goods_warranty/source_manifest.json',
    'data/raw/consumer_cases/insurance/source_manifest.json',
    'data/raw/statutes/manifest.json',
)


def references():
    for relative in MANIFESTS:
        manifest = ROOT / relative
        data = json.loads(manifest.read_text(encoding='utf-8'))
        for row in data.get('documents', data.get('records', [])):
            filename = row['local_filename']
            if Path(filename).name != filename or not filename.endswith('.pdf'):
                raise ValueError(f'Invalid reference filename in {relative}')
            destination = manifest.parent / filename
            url = row.get('download_url') or row.get('final_url') or row['source_url']
            if not url.startswith('https://'):
                raise ValueError(f'Expected a public HTTPS source: {filename}')
            yield destination, url, row['sha256']


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def restore(destination: Path, url: str, expected: str, download: bool) -> str:
    if destination.exists():
        if sha256(destination) != expected:
            raise ValueError('Existing file differs from the recorded source; preserve it for review')
        return 'verified'
    if not download:
        raise FileNotFoundError('Missing; use --download to restore from the attributed public source')
    temporary = destination.with_suffix('.pdf.part')
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        request = urllib.request.Request(url, headers={'User-Agent': 'BharatLegalAI-reference-restorer/1.0'})
        with urllib.request.urlopen(request, timeout=90) as response, temporary.open('wb') as output:
            if response.status != 200:
                raise OSError(f'HTTP {response.status}')
            for chunk in iter(lambda: response.read(1024 * 1024), b''):
                output.write(chunk)
        if sha256(temporary) != expected:
            raise ValueError('Downloaded bytes differ from the recorded source; source version may have changed')
        with temporary.open('rb') as check:
            if check.read(5) != b'%PDF-':
                raise ValueError('Source is not a PDF')
        temporary.replace(destination)
        return 'downloaded and verified'
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true', help='download missing public references and verify hashes')
    parser.add_argument('--verify-only', action='store_true', help='verify existing files without network access (default)')
    args = parser.parse_args()
    if args.download and args.verify_only:
        parser.error('Choose --download or --verify-only')
    failures = []
    count = 0
    for destination, url, expected in references():
        try:
            status = restore(destination, url, expected, args.download)
            print(f'{status}: {destination.relative_to(ROOT)}')
            count += 1
        except (OSError, ValueError) as error:
            failures.append((destination, str(error)))
            print(f'FAILED: {destination.name}: {error}', file=sys.stderr)
        if args.download:
            time.sleep(0.1)
    print(f'{count}/55 reference PDFs verified; {len(failures)} failure(s).')
    return bool(failures)


if __name__ == '__main__':
    raise SystemExit(main())
