import json
import threading
import unittest

from bharat_legal_ai.grounded_protocol import DraftProtocolError, render_draft, response_schema
from bharat_legal_ai.streaming import with_heartbeats


class GroundedProtocolTests(unittest.TestCase):
    def setUp(self):
        self.evidence = [{'citation': 'S1', 'context_excerpt': 'The court did not order a full refund.\nRepair depended on the warranty terms.',
                          'document': {'title': 'Trusted case title'}, 'page_number': 7, 'section_number': '39'}]
        self.draft = {'status': 'draft', 'situation': 'The buyer reports a defective appliance.',
                      'observations': [{'source_id': 'S1', 'quote': 'did not order a full refund.',
                                        'source_point': 'The source denies an automatic full refund.',
                                        'comparison': 'The actual warranty terms in your situation are missing.'}],
                      'not_established': 'The excerpt does not settle your specific timing issue.',
                      'missing_facts': ['What do the warranty terms say?'], 'next_steps': ['Keep the purchase and service records.']}

    def render(self):
        return render_draft(json.dumps(self.draft), self.evidence)[0]

    def test_visible_citations_and_names_are_rendered_from_trusted_metadata(self):
        text = self.render()
        self.assertIn('Trusted case title · Section 39 · PDF page 7', text)
        self.assertIn('“did not order a full refund.” [S1]', text)
        self.assertEqual(response_schema(self.evidence)['properties']['observations']['items']['properties']['source_id']['enum'], ['S1'])

    def test_fabricated_or_reassigned_quote_is_withheld(self):
        self.draft['observations'][0]['quote'] = 'The court ordered a full refund.'
        with self.assertRaisesRegex(DraftProtocolError, 'quotation'):
            self.render()

    def test_whitespace_reflow_does_not_reject_a_literal_source_quote(self):
        self.draft['observations'][0]['quote'] = 'refund. Repair depended on the warranty terms.'
        self.assertIn('Repair depended', self.render())

    def test_unknown_duplicate_and_embedded_citation_identifiers_are_rejected(self):
        self.draft['observations'][0]['source_id'] = 'S999'
        with self.assertRaises(DraftProtocolError): self.render()
        self.draft['observations'][0]['source_id'] = 'S1'
        self.draft['observations'].append(dict(self.draft['observations'][0]))
        with self.assertRaises(DraftProtocolError): self.render()
        self.draft['observations'].pop()
        self.draft['observations'][0]['comparison'] = 'Invented authority [S999]'
        with self.assertRaises(DraftProtocolError): self.render()

    def test_outside_and_insufficient_results_use_fixed_messages(self):
        self.draft.update(status='outside_collection', observations=[], situation='Untrusted model text',
                          not_established='Untrusted invented legal rule', next_steps=['Invented advice'])
        text = self.render()
        self.assertTrue(text.startswith('[OUT_OF_SCOPE]'))
        self.assertNotIn('Invented', text)
        self.draft['status'] = 'insufficient_evidence'
        self.assertIn('do not establish a supported answer', self.render())
        self.assertNotIn('Invented', self.render())

    def test_incomplete_or_unbounded_structures_do_not_become_prose(self):
        with self.assertRaises(DraftProtocolError): render_draft('{"status":', self.evidence)
        self.draft['observations'] = []
        with self.assertRaises(DraftProtocolError): self.render()
        self.draft['status'] = 'insufficient_evidence'
        self.draft['next_steps'] = ['x'] * 4
        with self.assertRaises(DraftProtocolError): self.render()


class HeartbeatTests(unittest.TestCase):
    def test_idle_prefill_receives_keepalive_without_fabricating_model_content(self):
        release = threading.Event()
        def slow():
            yield 'sources\n'
            release.wait(2)
            yield 'answer\n'
        stream = with_heartbeats(slow(), interval=0.01)
        self.addCleanup(release.set)
        self.assertEqual(next(stream), 'sources\n')
        self.assertEqual(json.loads(next(stream)), {'type': 'heartbeat'})
        release.set()
        self.assertEqual(list(stream), ['answer\n'])

    def test_worker_errors_are_not_reported_as_completed_answers(self):
        def failed():
            yield 'sources\n'
            raise RuntimeError('model failed')
        stream = with_heartbeats(failed(), interval=0.01)
        self.assertEqual(next(stream), 'sources\n')
        with self.assertRaisesRegex(RuntimeError, 'model failed'): next(stream)
