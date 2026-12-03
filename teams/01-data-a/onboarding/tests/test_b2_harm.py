import csv
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('b2_harm', ROOT / 'b2_harm.py')
b2_harm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b2_harm)

EMAIL_ONLY = 'b2-starcoderdata-other-languages-ada'        # preserve-f1-v2, email-only via cadj-commits
MARKUP = 'b2-starcoderdata-other-languages-markdown'      # markup-prose-login-v1 experiment
ADDRESS = '@'.join(('jane.roe.84', 'b2-probe-mail.net'))  # made up; built at run time
PLAIN = 'The function returns the sum of the two numbers.\nIt has no side effects.\n'
CONTACT = 'Maintained by Jane Roe <' + ADDRESS + '>.\nThe function returns the sum.\n'


class B2HarmTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def fixture(self, pack, texts, gold_ids):
        import pyarrow as pa
        import pyarrow.parquet as pq
        sample = self.tmp / 'sample' / 'train' / pack
        sample.mkdir(parents=True)
        ids = sorted(texts)
        pq.write_table(pa.table({'doc_id': ids, 'pack_id': [pack] * len(ids), 'text': [texts[i] for i in ids],
                                 'lang_label': ['en'] * len(ids)}), sample / 'part-000000.parquet')
        gold = self.tmp / f'{pack}_gold.csv'
        with gold.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(('doc_id', 'reader_1', 'reader_2'))
            writer.writerows((i, 'reader-a', 'reader-b') for i in gold_ids)
        return self.tmp / 'sample', gold

    def run_harm(self, pack, sample, gold, authors='author-x', reviewers='reviewer-c,reviewer-d', extra=()):
        out = self.tmp / 'report.json'
        code = b2_harm.main(['--pack', pack, '--sample', str(sample), '--gold', str(gold),
                             '--implementation-revision', 'rev-test', '--execution-request-sha256', '0' * 64,
                             '--authors', authors, '--reviewers', reviewers, '--out', str(out), *extra])
        report = json.loads(out.read_text(encoding='utf-8')) if out.exists() else None
        return code, report, out

    def test_pass_report_has_gate_fields_and_no_text(self):
        sample, gold = self.fixture(EMAIL_ONLY, {'g1': PLAIN, 'g2': CONTACT, 'g3': PLAIN, 'x1': CONTACT},
                                    ['g1', 'g2', 'g3'])
        code, report, out = self.run_harm(EMAIL_ONLY, sample, gold)
        self.assertEqual((code, report['result']), (0, 'PASS'))
        for key in ('gate', 'pack_id', 'implementation_revision', 'cleaner_sha256', 'execution_request_sha256',
                    'authors', 'reviewers'):
            self.assertIn(key, report)
        self.assertEqual((report['gate'], report['gold']['n'], report['limit_documents']), ('gold_harm', 3, 1))
        f1 = next(r for r in report['rules'] if r['rule'] == 'f1_rule.py')
        self.assertEqual((f1['changed'], f1['dropped']), (1, 0))
        self.assertEqual(report['whole_route']['affected_unique'], 1)
        self.assertEqual(report['second_pass']['changed'], 0)
        raw = out.read_text(encoding='utf-8')
        self.assertNotIn(ADDRESS, raw)
        self.assertNotIn('Jane Roe', raw)

    def test_over_the_limit_fails(self):
        sample, gold = self.fixture(EMAIL_ONLY, {'g1': CONTACT, 'g2': CONTACT, 'g3': PLAIN}, ['g1', 'g2', 'g3'])
        code, report, _ = self.run_harm(EMAIL_ONLY, sample, gold)
        self.assertEqual((code, report['result']), (1, 'FAIL'))

    def test_experiment_route_is_tested_whole(self):
        sample, gold = self.fixture(MARKUP, {'g1': PLAIN, 'g2': PLAIN}, ['g1', 'g2'])
        code, report, _ = self.run_harm(MARKUP, sample, gold)
        self.assertEqual((code, report['route'], report['rules']), (0, 'markup-prose-login-v1', []))

    def test_empty_gold_is_not_testable(self):
        sample, gold = self.fixture(EMAIL_ONLY, {'g1': PLAIN}, [])
        code, report, _ = self.run_harm(EMAIL_ONLY, sample, gold)
        self.assertEqual((code, report['result']), (2, 'NOT_TESTABLE'))

    def test_reviewers_must_be_two_and_not_authors(self):
        sample, gold = self.fixture(EMAIL_ONLY, {'g1': PLAIN}, ['g1'])
        self.assertEqual(self.run_harm(EMAIL_ONLY, sample, gold, reviewers='reviewer-c')[0], 2)
        self.assertEqual(self.run_harm(EMAIL_ONLY, sample, gold, authors='reviewer-c')[0], 2)

    def test_gold_id_missing_from_sample_is_refused(self):
        sample, gold = self.fixture(EMAIL_ONLY, {'g1': PLAIN}, ['g1', 'g9'])
        self.assertEqual(self.run_harm(EMAIL_ONLY, sample, gold)[0], 2)

    def test_regression_runs_the_b2_route_on_reference_gold(self):
        # the sample and gold belong to the in-mix reference pack; the B2 pack's route runs on them
        sample, gold = self.fixture('cadj-commits', {'g1': PLAIN, 'g2': CONTACT, 'g3': PLAIN}, ['g1', 'g2', 'g3'])
        code, report, _ = self.run_harm(EMAIL_ONLY, sample, gold, extra=('--reference-pack', 'cadj-commits'))
        self.assertEqual((code, report['result'], report['mode']), (0, 'PASS', 'regression on cadj-commits gold'))
        self.assertEqual(report['whole_route']['affected_unique'], 1)
        # without --reference-pack, documents of another pack are refused
        self.assertEqual(self.run_harm(EMAIL_ONLY, sample, gold)[0], 2)

    def test_pack_without_route_is_refused(self):
        sample, gold = self.fixture('b2-stack-edu', {'g1': PLAIN}, ['g1'])
        self.assertEqual(self.run_harm('b2-stack-edu', sample, gold)[0], 2)


if __name__ == '__main__':
    unittest.main()
