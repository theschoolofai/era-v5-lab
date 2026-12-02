"""Native stage declarations, hash binding and transition boundaries.

Uses tiny synthetic native-format fixtures; the separate integration check runs
the actual trainer with real p1536/pilot text and the #913+#899 dependency snapshot.
"""
import copy
import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM/'harness'))
from week2.growth_native import convert_native_stage, file_sha256, read_stage
from week2.growth_optimizer import audit_optimizer, tree_sha256
from week2.team7_checkpoints import write_native_checkpoint
from growth_recovery_fixture import identity_for, model_for, optimizer_for, settings, stream_for, update, progress


class NativeGrowthTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1234)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.parent, self.template = self.root/'parent', self.root/'template'
        model = model_for('dense')
        rows, lengths = model.embedding.rows.numpy(), model.embedding.lengths.numpy()
        class Artifacts:
            bytes = rows
            def identity(self):
                return {'fixture': 'tiny-native-unit-table'}
        self.artifacts = Artifacts()
        self.artifacts.lengths = lengths
        optimizer, stream, state = optimizer_for(model), stream_for(), progress()
        for _ in range(2):
            update(model, optimizer, stream, state, 'dense')
        self.snapshot(self.parent, model, optimizer, stream, state, dict(schema_version=1, kind='dense',stage_id='dense'))
        self.stage = dict(schema_version=1, kind='upcycle', stage_id='sparse',
                          parent=dict(checkpoint_sha256=file_sha256(self.parent/'checkpoint.pt'),
                                      manifest_sha256=file_sha256(self.parent/'manifest.json')),
                          conversion=dict(seed=101234))
        target = model_for('upcycle')
        self.snapshot(self.template,target,optimizer_for(target),stream_for(),progress(),self.stage)

    def snapshot(self, directory, model, optimizer, stream, state, stage):
        directory.mkdir()
        identity = dict(config=dict(model=copy.deepcopy(model.spec),optim=settings(),run=dict(seed=1234)),
                        artifacts=self.artifacts.identity(),train_sha256='train',heldout_sha256='validation',
                        sources={'test-code':'fixed'},device='cpu',torch=str(torch.__version__),smoke=True,growth_stage=stage)
        digest = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
        checkpoint = dict(identity_sha256=digest,run_id=stage['stage_id'],model=model.state_dict(),optimizer=optimizer.state_dict(),
                          stream=stream.state_dict(),torch_rng=torch.get_rng_state(),cuda_rng=None,
                          python_rng=random.getstate(),numpy_rng=np.random.get_state(),step=state['step'],
                          rows=[{'train/scored_tokens':state['scored_tokens']}] if state['step'] else [],
                          trace=[1.0]*state['step'],ntp_trace=[1.0]*state['step'],wall_seconds=0.0,
                          growth_native=dict(schema_version=1,identity=identity,optimizer_layout=audit_optimizer(model,optimizer)['layout'],lineage={}))
        write_native_checkpoint(checkpoint,directory/'checkpoint.pt')
        (directory/'manifest.json').write_text(json.dumps({**identity,'identity_sha256':digest,'run_id':stage['stage_id']}),encoding='utf-8')

    def convert(self):
        with patch('week2.kas_v2.initialize_prior',return_value={'test_only':True}), \
             patch('week2.growth_native.checked_native_optimizer',side_effect=lambda model,opts:optimizer_for(model)):
            return convert_native_stage(self.parent,self.template,self.root/'converted',self.artifacts)

    def test_step_zero_conversion_retains_data_rng_and_records_lineage(self):
        result = self.convert()
        self.assertEqual(result['status'],'PREPARED_NOT_TRAINED')
        source = torch.load(self.parent/'checkpoint.pt',weights_only=False)
        target = torch.load(self.root/'converted/checkpoint.pt',weights_only=False)
        self.assertEqual(target['step'],0)
        self.assertEqual(target['rows'],[])
        self.assertEqual(target['trace'],[])
        self.assertEqual(tree_sha256(target['stream']),tree_sha256(source['stream']))
        self.assertTrue(torch.equal(target['torch_rng'],source['torch_rng']))
        self.assertGreater(target['growth_native']['lineage']['source_cumulative_tokens'],0)
        self.assertEqual(target['identity_sha256'],json.loads((self.template/'manifest.json').read_text())['identity_sha256'])

    def test_parent_checksum_change_rejected(self):
        with (self.parent/'checkpoint.pt').open('ab') as stream:
            stream.write(b'changed')
        with self.assertRaisesRegex(ValueError,'Pinned parent'):
            self.convert()
        self.assertFalse((self.root/'converted').exists())

    def test_companion_manifest_change_rejected(self):
        (self.parent/'manifest.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'Pinned parent'):
            self.convert()

    def test_reusing_output_rejected(self):
        self.convert()
        with self.assertRaisesRegex(ValueError,'fresh directory'):
            self.convert()

    def test_stage_schema_requires_explicit_parent_and_conversion(self):
        path = self.root/'stage.json'
        for stage in ([],dict(schema_version=1,kind='upcycle',stage_id='x'),
                      dict(schema_version=1,kind='dense',stage_id='x',conversion={'seed':1}),
                      {**self.stage,'conversion':{'seed':1,'unexpected':True}},
                      {**self.stage,'conversion':{}},
                      {**self.stage,'kind':'depth','conversion':{}}):
            path.write_text(json.dumps(stage))
            with self.subTest(stage=stage),self.assertRaises((ValueError, AttributeError)):
                read_stage(path)

    def test_declared_stage_roundtrip(self):
        path = self.root/'stage.json'
        path.write_text(json.dumps(self.stage))
        self.assertEqual(read_stage(path),self.stage)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
