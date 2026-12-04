import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import readiness_gate as gate


class GateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.request = gate.read(gate.ROOT / 'contracts/execution-request.example.json')
        self.request.update(implementation_revision='a' * 40, cleaner_sha256='b' * 64)
        self.request['resources'] = dict.fromkeys(self.request['resources'], 1)
        self.request['outputs'].update(root='/tmp/b2-local', conversion_manifest='manifest.json')
        source = self.request['sources'][0]
        source.update(source_id='synthetic-source', pack_id='b2-synthetic', revision='c' * 40,
                      selection='proposed', assets=[{'path': 'train.parquet', 'sha256': 'd' * 64}])
        source['volume']['limit'] = 10
        self.request['decision_references'] = {k: k for k in gate.APPROVALS}
        self.path = self.root / 'request.json'
        self.path.write_text(json.dumps(self.request))
        scope = gate.digest(self.path)
        pack = {'pack_id': 'b2-synthetic', 'implementation_revision': 'a' * 40,
                'gates': {}, 'approvals': {}}
        self.reports = {}
        for name in gate.GATES:
            report = {'result': 'PASS', 'gate': name, 'pack_id': 'b2-synthetic',
                      'implementation_revision': 'a' * 40, 'cleaner_sha256': 'b' * 64,
                      'execution_request_sha256': scope,
                      'reviewers': ['reader1', 'reader2'], 'authors': ['author']}
            self.reports[name] = report
            path = self.root / (name + '.json')
            path.write_text(json.dumps(report))
            pack['gates'][name] = {'status': 'PASS', 'blockers': [],
                'evidence': [{'path': path.name, 'sha256': gate.digest(path)}]}
        self.reports['gold_harm']['tier'] = 'T'
        harm_path = self.root / 'gold_harm.json'
        harm_path.write_text(json.dumps(self.reports['gold_harm']))
        reference_path = self.root / 'gold_harm_reference.json'
        reference = dict(self.reports['gold_harm'], tier='R')
        reference.pop('reviewers')
        reference.pop('authors')
        reference_path.write_text(json.dumps(reference))
        pack['gates']['gold_harm']['evidence'] = [
            {'path': artifact.name, 'sha256': gate.digest(artifact)}
            for artifact in (harm_path, reference_path)
        ]
        self.decisions = {'schema_version': 1, 'decisions': []}
        for name in gate.APPROVALS:
            pack['approvals'][name] = {'status': 'APPROVED', 'decision_reference': name}
            self.decisions['decisions'].append({'id': name, 'kind': name, 'status': 'APPROVED',
                'execution_request_sha256': scope, 'pack_ids': ['b2-synthetic'],
                'authority': 'synthetic-only', 'reference': 'synthetic decision'})
        self.adoption = next(d for d in self.decisions['decisions'] if d['kind'] == 'cleaner_adoption')
        self.adoption['gold_harm_tiers'] = {'b2-synthetic': ['R', 'T']}
        self.pack = pack
        self.assessment = {'schema_version': 1, 'execution_request_sha256': scope, 'packs': [pack]}

    def validate(self, stage='training'):
        return gate.validate(self.path, self.assessment, self.decisions, self.root, stage)

    def replace_report(self, name, **changes):
        report = self.reports[name]
        report.update(changes)
        path = self.root / (name + '.json')
        path.write_text(json.dumps(report))
        self.pack['gates'][name]['evidence'][0]['sha256'] = gate.digest(path)

    def test_complete_synthetic_preflight(self):
        self.assertEqual(self.validate()['result'], 'PASS')

    def test_pending_and_revoked_approvals(self):
        for status in ('PENDING', 'REVOKED'):
            with self.subTest(status=status):
                self.decisions['decisions'][0]['status'] = status
                with self.assertRaises(ValueError):
                    self.validate()

    def test_missing_gate_or_evidence(self):
        for change in ({'status': 'NOT_APPLICABLE'}, {'evidence': []}, {'blockers': ['open']}):
            original = copy.deepcopy(self.pack['gates']['conversion'])
            self.pack['gates']['conversion'].update(change)
            with self.assertRaises(ValueError):
                self.validate()
            self.pack['gates']['conversion'] = original

    def test_changed_input_scope(self):
        self.request['sources'][0]['volume']['limit'] = 20
        self.path.write_text(json.dumps(self.request))
        with self.assertRaisesRegex(ValueError, 'stale'):
            self.validate()

    def test_stale_reports(self):
        for field in ('implementation_revision', 'cleaner_sha256', 'execution_request_sha256'):
            original = self.reports['conversion'][field]
            self.replace_report('conversion', **{field: 'wrong'})
            with self.assertRaises(ValueError):
                self.validate()
            self.replace_report('conversion', **{field: original})

    def test_tampered_and_missing_reports(self):
        path = self.root / 'conversion.json'
        path.write_text('{}')
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            self.validate()
        path.unlink()
        with self.assertRaises(ValueError):
            self.validate()

    def test_path_escape_and_symlink(self):
        reference = self.pack['gates']['conversion']['evidence'][0]
        for path in ('../outside', '/tmp/outside'):
            reference['path'] = path
            with self.assertRaises(ValueError):
                self.validate()
        (self.root / 'escape').symlink_to('/etc/passwd')
        reference['path'] = 'escape'
        with self.assertRaises(ValueError):
            self.validate()

    def test_gold_independence(self):
        for reviewers in (['reader1', 'reader1'], ['author', 'reader2']):
            self.replace_report('gold_harm', reviewers=reviewers)
            with self.assertRaises(ValueError):
                self.validate()

    def test_reference_pass_alone_cannot_clear_gold_harm(self):
        self.pack['gates']['gold_harm']['evidence'].pop(0)
        for stage in ('production', 'training'):
            with self.subTest(stage=stage), self.assertRaisesRegex(ValueError, 'approved tier'):
                self.validate(stage)

    def test_gold_harm_requires_the_approved_pack_tier(self):
        self.adoption['gold_harm_tiers']['b2-synthetic'] = ['R', 'N']
        with self.assertRaisesRegex(ValueError, 'approved tier'):
            self.validate()
        self.replace_report('gold_harm', tier='N')
        self.assertEqual(self.validate()['result'], 'PASS')
        self.adoption['gold_harm_tiers']['b2-synthetic'] = ['R']
        with self.assertRaisesRegex(ValueError, 'approved R'):
            self.validate()

    def test_legacy_gold_harm_pass_blocks(self):
        self.reports['gold_harm'].pop('tier')
        self.replace_report('gold_harm', mode='regression on reference gold')
        with self.assertRaisesRegex(ValueError, 'approved tier'):
            self.validate()

    def test_stage_separation(self):
        self.pack['approvals']['training_admission']['status'] = 'PENDING'
        self.assertEqual(self.validate('production')['result'], 'PASS')
        with self.assertRaises(ValueError):
            self.validate()

    def test_pack_scope_and_duplicate_keys(self):
        self.assessment['packs'].append(copy.deepcopy(self.pack))
        with self.assertRaises(ValueError):
            self.validate()
        self.path.write_text('{"x":1,"x":2}')
        with self.assertRaises(ValueError):
            gate.read(self.path)

    def test_wrong_decision_scope(self):
        self.decisions['decisions'][0]['execution_request_sha256'] = '0' * 64
        with self.assertRaises(ValueError):
            self.validate()

    def test_cli_registry_pin_and_exit_status(self):
        import subprocess
        assessment = self.root / 'assessment.json'
        decisions = self.root / 'decisions.json'
        assessment.write_text(json.dumps(self.assessment))
        decisions.write_text(json.dumps(self.decisions))
        command = [sys.executable, str(gate.ROOT / 'readiness_gate.py'),
                   '--request', str(self.path), '--assessment', str(assessment),
                   '--decisions', str(decisions), '--evidence-root', str(self.root),
                   '--stage', 'training', '--decisions-sha256']
        for pin, code, result in ((gate.digest(decisions), 0, 'PASS'),
                                  ('0' * 64, 1, 'BLOCKED')):
            run = subprocess.run(command + [pin], capture_output=True, text=True)
            self.assertEqual(run.returncode, code, run.stderr)
            self.assertEqual(json.loads(run.stdout)['result'], result)


if __name__ == '__main__':
    unittest.main()
