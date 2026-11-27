import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from bharat_legal_ai.ingestion import (
    PAGE_SEPARATOR, assemble_pages, build_corpus, chunk_spans,
    document_regions, load_sources, make_passages, validate_document,
)


def tiny_pdf():
    """A real three-page PDF; the last page is intentionally blank."""
    contents = [
        b'BT /F1 12 Tf 20 260 Td (IN THE SUPREME COURT) Tj 0 -25 Td '
        b'(JUDGMENT) Tj 0 -25 Td (1. The buyer said "refund the price".) Tj ET',
        b'BT /F1 12 Tf 20 260 Td (2. The appeal is allowed.) Tj ET',
        b'',
    ]
    objects = [b'<< /Type /Catalog /Pages 2 0 R >>',
               b'<< /Type /Pages /Kids [3 0 R 5 0 R 7 0 R] /Count 3 >>']
    for index, content in enumerate(contents):
        objects.append((f'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 300] '
                        f'/Resources << /Font << /F1 9 0 R >> >> /Contents {4 + index * 2} 0 R >>').encode())
        objects.append(f'<< /Length {len(content)} >>\nstream\n'.encode() + content + b'\nendstream')
    objects.append(b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>')
    result, offsets = b'%PDF-1.4\n', [0]
    for index, obj in enumerate(objects, 1):
        offsets.append(len(result))
        result += f'{index} 0 obj\n'.encode() + obj + b'\nendobj\n'
    xref = len(result)
    result += f'xref\n0 {len(objects) + 1}\n0000000000 65535 f \n'.encode()
    result += b''.join(f'{offset:010d} 00000 n \n'.encode() for offset in offsets[1:])
    result += (f'trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n'
               f'startxref\n{xref}\n%%EOF\n').encode()
    return result


class IngestionOffsetTests(unittest.TestCase):
    def test_unicode_newlines_quotes_and_empty_page_offsets(self):
        source_pages = ['  “Buyer’s claim”: ₹५००.\n\nExact  spaces remain.\n', '',
                        'निर्णय — refund “allowed”.\n']
        text, pages = assemble_pages('fixture', source_pages)
        self.assertEqual(text, PAGE_SEPARATOR.join(source_pages))
        self.assertEqual(pages[2]['start'], len(source_pages[0]) + 2 * len(PAGE_SEPARATOR))
        passages = make_passages('fixture', text, pages, [(0, len(text), 'judgment')])
        document = {'id': 'fixture', 'page_count': 3, 'char_count': len(text)}
        self.assertEqual(validate_document(document, text, pages, passages), [])
        for passage in passages:
            self.assertEqual(text[passage['start']:passage['end']], passage['text'])
        self.assertIn('  spaces', passages[0]['text'])
        self.assertIn('₹५००', passages[0]['search_text'])
        self.assertNotIn('\n', passages[0]['search_text'])
        self.assertEqual([p['page_number'] for p in passages], [1, 3])

    def test_long_paragraph_sentence_cuts_preserve_all_nonwhitespace(self):
        text = ('Mr. Rao said, “The device failed.”  It was returned for repair.\n' * 37
                + 'unbroken' * 170 + '\n\nFinal order: refund the cost.')
        spans = list(chunk_spans(text, 0, len(text), min_chars=100, max_chars=240))
        self.assertGreater(len(spans), 5)
        self.assertTrue(all(0 < b - a <= 240 for a, b in spans))
        reconstructed = ''.join(text[a:b] for a, b in spans)
        self.assertEqual(''.join(reconstructed.split()), ''.join(text.split()))
        self.assertTrue(all(text[a:b] == text[a:b].strip() for a, b in spans))

    def test_scr_headnotes_are_not_judgment_reasoning(self):
        source_pages = ['HEADNOTES\nHeld: compensation should be paid.\n',
                        'Counsel appeared.\n\nThe Judgments of the Court were delivered by\n'
                        'RAO, J.\n1. We disagree with that submission.\n']
        text, pages = assemble_pages('scr', source_pages)
        regions, flags = document_regions(text, pages, 'judgment', scr_report=True)
        passages = make_passages('scr', text, pages, regions, max_chars=140)
        self.assertEqual(flags, [])
        self.assertTrue(all(p['region'] == 'report_material' for p in passages if 'Held:' in p['text']))
        self.assertTrue(all(p['region'] == 'judgment' for p in passages if 'We disagree' in p['text']))
        self.assertFalse(any('Held:' in p['text'] and 'We disagree' in p['text'] for p in passages))
        self.assertEqual(validate_document({'id': 'scr', 'page_count': 2, 'char_count': len(text)},
                                           text, pages, passages), [])

    def test_uncertain_scr_boundary_is_unclassified(self):
        text, pages = assemble_pages('unknown', ['HEADNOTES\nThe judgment discusses a refund.\n'
                                                 'The quoted word “JUDGMENT” is not a boundary.'])
        regions, flags = document_regions(text, pages, 'judgment', scr_report=True)
        self.assertEqual(regions, [(0, len(text), 'unclassified')])
        self.assertIn('judgment_boundary_not_found', flags)

    def test_observed_ocr_delivery_phrase_and_cautious_author_fallback(self):
        for body in ['The Judgment of the Court was de! ivered by\nRAO, J. Reasons follow.',
                     'S.B. SINHA, J. Leave granted.\nThe telephone system was defective.']:
            with self.subTest(body=body):
                prefix = ('HEADNOTES\nS.B. SINHA, J. was cited in the summary.\n'
                          'CIVIL APPELLATE JURISDICTION : Appeal 1.\nCounsel appeared.\n\n')
                text, pages = assemble_pages('ocr', [prefix + body])
                regions, flags = document_regions(text, pages, 'judgment', scr_report=True)
                self.assertFalse(flags)
                self.assertEqual(regions[-1], (len(prefix), len(text), 'judgment'))

    def test_heading_on_second_page_and_appended_court_record(self):
        text, pages = assemble_pages('official', [
            'IN THE SUPREME COURT\nA v. B\n',
            '   J U D G M E N T\n\n1. The appeal is allowed.\n',
            'ITEM NO. 10\nRECORD OF PROCEEDINGS\nUPON hearing the counsel.\n',
        ])
        regions, flags = document_regions(text, pages, 'judgment')
        passages = make_passages('official', text, pages, regions)
        self.assertEqual([p['region'] for p in passages], ['report_material', 'judgment', 'report_material'])
        self.assertIn('appended_record_of_proceedings', flags)

    def test_statute_region_ignores_judgment_word_and_has_exact_offsets(self):
        text, pages = assemble_pages('act', ['Section 1.\nJUDGMENT\nSection 2. “Consumer” means...'])
        regions, flags = document_regions(text, pages, 'statute')
        self.assertEqual(regions, [(0, len(text), 'statute')])
        self.assertFalse(flags)
        passages = make_passages('act', text, pages, regions)
        damaged = {**passages[0], 'page_start': 1}
        self.assertTrue(validate_document({'id': 'act', 'page_count': 1, 'char_count': len(text)},
                                          text, pages, [damaged]))


@unittest.skipUnless(shutil.which('pdftotext') and Path('/usr/bin/pdfinfo').exists(), 'Poppler required')
class IngestionBuildTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.folder = self.root / 'data/raw/fixtures'
        self.folder.mkdir(parents=True)
        data = tiny_pdf()
        (self.folder / 'fixture.pdf').write_bytes(data)
        self.record = {'title': 'Fixture v. Source', 'date': '2020-01-01',
                       'source_url': 'https://example.test/official.pdf', 'local_filename': 'fixture.pdf',
                       'sha256': hashlib.sha256(data).hexdigest(), 'pages': 3,
                       'terms_availability': {'note': 'Fixture attribution must be retained.'},
                       'scope_note': 'This is a version-specific fixture.'}
        self.manifest = self.folder / 'manifest.json'
        self.write_manifest()
        self.collections = [('housing', 'data/raw/fixtures/manifest.json')]

    def write_manifest(self):
        self.manifest.write_text(json.dumps({'documents': [self.record]}), encoding='utf-8')

    def test_real_pdf_build_is_idempotent_and_preserves_provenance(self):
        first = build_corpus(self.root, collections=self.collections)
        self.assertEqual(first['status'], 'complete', first['failures'])
        self.assertEqual(first['counts']['documents'], 1)
        self.assertEqual(first['counts']['pages'], 3)
        output = self.root / 'data/processed/corpus'
        snapshot = {p.relative_to(self.root).as_posix(): p.read_bytes() for p in output.rglob('*') if p.is_file()}
        second = build_corpus(self.root, collections=self.collections)
        self.assertEqual(first, second)
        self.assertEqual(snapshot, {p.relative_to(self.root).as_posix(): p.read_bytes()
                                    for p in output.rglob('*') if p.is_file()})
        document = json.loads((output / 'documents.jsonl').read_text())
        self.assertEqual(document['terms'], self.record['terms_availability'])
        self.assertIn(self.record['scope_note'], document['version_note'])
        self.assertIn('empty_pages', document['quality_flags'])
        text = (self.root / document['text_path']).read_text()
        self.assertIn('"refund the price"', text)
        self.assertEqual(len(text), document['char_count'])

    def test_hash_mismatch_is_reported_without_dropping_document(self):
        self.record['sha256'] = 'a' * 64
        self.write_manifest()
        result = build_corpus(self.root, collections=self.collections)
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(result['counts']['documents'], 1)
        self.assertEqual(result['counts']['extraction_status'], {'failed': 1})
        self.assertTrue(any('SHA-256' in item['error'] for item in result['failures']))
        self.assertFalse(result['checks']['source_sha256_verified'])

    def test_manifest_cannot_escape_its_folder_and_unlisted_pdf_is_not_ignored(self):
        self.record['local_filename'] = '../outside.pdf'
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, 'Unsafe local_filename'):
            load_sources(self.root, self.collections)
        self.record['local_filename'] = 'fixture.pdf'
        self.write_manifest()
        self.assertEqual(build_corpus(self.root, collections=self.collections)['status'], 'complete')
        (self.folder / 'unlisted.pdf').write_bytes(tiny_pdf())
        result = build_corpus(self.root, collections=self.collections)
        self.assertEqual(result['status'], 'failed')
        self.assertIn('absent from', result['failures'][0]['error'])
        published = json.loads((self.root / 'data/processed/corpus/manifest.json').read_text())
        self.assertEqual(published['status'], 'failed')


if __name__ == '__main__':
    unittest.main()
