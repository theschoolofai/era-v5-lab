"""Study pins, exact paired exposure, restart accounting and fail-closed launch gates."""
import copy
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
import uuid

import torch

TEAM=Path(__file__).resolve().parents[1]
REPO=TEAM.parents[1]
sys.path.insert(0,str(TEAM/'harness'))
from week2.growth_study import (StudyError,freeze,load_frozen,sampler_hash,expected_sampler)
from week2.data import BatchStream
from week2.shard_windows import ShardWindows
from test_shard_windows import Artifacts,fixture
from launch_growth_study import execute

def model(layers=2,experts=1):
    return dict(vocab_size=31,n_embd=16,n_layer=layers,n_head=4,n_kv_head=2,block_size=2,
        attn_pattern=['G']*layers,moe=dict(num_experts=experts,top_k=1 if experts==1 else 2,
                                       num_shared=0,ffn_hidden=32 if experts==1 else 4))

class StudyTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.names=[]
        fixture(self.root)
        for name in ['validation.jsonl','tokenizer.json','table.npz']:(self.root/name).write_text('{}',encoding='utf8')
        self.plan=dict(schema='g5-growth-study/1',study_id='test-'+uuid.uuid4().hex[:12],mode='engineering',
            seeds=[1234,1235],sequence_length=2,batch_size=2,micro_batch_size=1,
            inputs=dict(train='train.shard-windows.json',heldout='validation.jsonl',tokenizer='tokenizer.json',byte_table='table.npz'),
            protocol=dict(boundary_policy='bos_then_text_and_eos',token_unit='loss_targets_including_eos',
                          rounding='complete_batch_ceiling',device='cpu'),
            acceptance=dict(strict_keys=True,exact_resume=True),stages=[
                dict(id='dense',kind='dense',model=model(),tokens=4),
                dict(id='control',kind='continue',parent='dense',model=model(),tokens=4,comparison='upcycle'),
                dict(id='moe',kind='upcycle',parent='dense',model=model(experts=8),tokens=4,
                     conversion=dict(seed_offset=1000),comparison='upcycle')])

    def tearDown(self):
        for name in self.names:
            arm=(TEAM/'configs/arms'/('study-'+name)).resolve()
            if arm.exists():
                assert arm.is_relative_to((TEAM/'configs/arms').resolve()) and arm.name.startswith('study-test-')
                shutil.rmtree(arm)
            runtime=TEAM/'configs'/('runtime-study-'+name+'.yaml')
            if runtime.exists():runtime.unlink()
        self.temp.cleanup()

    def frozen(self,plan=None):
        plan=plan or self.plan;self.names.append(plan['study_id'])
        path=self.root/(plan['study_id']+'.json');path.write_text(json.dumps(plan),encoding='utf8')
        out=self.root/(plan['study_id']+'-frozen')
        return freeze(path,REPO,out),out/'frozen-study.json'

    def test_two_seed_paired_exposures_and_native_sampler_match(self):
        manifest,_=self.frozen()
        self.assertEqual(len(manifest['payload']['stages']),6)
        with ShardWindows(self.root/'train.shard-windows.json',Artifacts(),2,engineering=True) as data:
            for s in manifest['payload']['stages']:
                sampler=BatchStream(data,2,s['seed'])
                sampler.load_state_dict({k:(v.tolist() if k=='order' else v) for k,v in expected_sampler(manifest,s['key']).items()})
                targets=eos=0
                for _ in range(s['budget']['steps']):
                    _,y,_=sampler.next('cpu');targets+=int((y!=-100).sum());eos+=int((y==10).sum())
                self.assertEqual(targets,s['budget']['loss_targets'])
                self.assertEqual(eos,s['budget']['eos_targets'])
                self.assertEqual(sampler_hash(sampler.state_dict()),s['budget']['final_sampler_sha256'])
                self.assertEqual(sampler_hash(sampler.state_dict()),sampler_hash(expected_sampler(manifest,s['key'],s['budget']['steps'])))

    def test_changed_input_and_changed_seal_are_rejected(self):
        manifest,path=self.frozen();load_frozen(path)
        (self.root/'validation.jsonl').write_text('{"changed":true}',encoding='utf8')
        with self.assertRaisesRegex(StudyError,'input changed'):load_frozen(path)
        manifest['payload']['seeds']=[99];path.write_text(json.dumps(manifest),encoding='utf8')
        with self.assertRaisesRegex(StudyError,'seal'):load_frozen(path)

    def test_changed_generated_config_is_rejected(self):
        manifest,path=self.frozen()
        arm=Path(manifest['payload']['stages'][0]['arm']['path']);arm.write_text(arm.read_text()+'\n# changed\n')
        with self.assertRaisesRegex(StudyError,'input changed'):load_frozen(path)

    def test_unmatched_comparison_and_bad_graph_fail(self):
        plan=copy.deepcopy(self.plan);plan['stages'][2]['tokens']=100
        with self.assertRaisesRegex(StudyError,'limited|Unmatched'):self.frozen(plan)
        plan=copy.deepcopy(self.plan);plan['stages'][1]['parent']='future'
        with self.assertRaisesRegex(StudyError,'parent'):self.frozen(plan)

    def test_scientific_gate_stops_before_creating_a_run(self):
        plan=copy.deepcopy(self.plan);plan['mode']='scientific';plan['protocol']['budget_scope']='per_stage';plan['protocol']['device']='cuda'
        manifest,path=self.frozen(plan)
        self.assertIn('Training input is an engineering fixture',manifest['payload']['launch_blockers'])
        self.assertTrue(any('Team7' in b for b in manifest['payload']['launch_blockers']))
        with self.assertRaisesRegex(StudyError,'Scientific launch blocked'):execute(path,self.root/'run',device='cuda')
        self.assertFalse((self.root/'run').exists())

    def test_scientific_single_seed_is_rejected(self):
        plan=copy.deepcopy(self.plan);plan.update(mode='scientific',seeds=[1234])
        with self.assertRaisesRegex(StudyError,'two seeds'):self.frozen(plan)

if __name__=='__main__':unittest.main()


def test_growth_tools_preparation_retains_native_conversion_contract(tmp_path, monkeypatch, capsys):
    import growth_tools
    import week2.artifacts as artifacts
    import week2.growth_native as native
    sentinel=object();calls=[]
    def checked(*args, **kwargs):
        assert kwargs['expected_tokenizer_sha']==artifacts.P1536_SHA256
        return sentinel
    monkeypatch.setattr(artifacts,'Artifacts',checked)
    def convert(*args):calls.append(args);return {'status':'PREPARED_NOT_TRAINED'}
    monkeypatch.setattr(native,'convert_native_stage',convert)
    growth_tools.main(['prepare-stage','--parent',str(tmp_path/'parent'),'--template',str(tmp_path/'template'),'--out',str(tmp_path/'out'),'--tokenizer','tokenizer.json','--byte-table','bytes.npz'])
    assert calls==[(tmp_path/'parent',tmp_path/'template',tmp_path/'out',sentinel)]
    assert 'PREPARED_NOT_TRAINED' in capsys.readouterr().out
    assert not (tmp_path/'out').exists()  # Only the native converter owns publication.


def test_growth_tools_help_and_unknown_command(capsys):
    import growth_tools
    import pytest
    for command in growth_tools.COMMANDS:
        with pytest.raises(SystemExit) as stopped:growth_tools.main([command,'--help'])
        assert stopped.value.code==0
    with pytest.raises(SystemExit) as stopped:growth_tools.main(['unknown-command'])
    assert stopped.value.code==2
