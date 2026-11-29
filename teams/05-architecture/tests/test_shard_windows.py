"""EOS-target accounting, integrity and replay for the engineering shard bridge."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'harness'))
from week2.data import BatchStream, WINDOW_DTYPE
from week2.shard_windows import ShardWindows

class Artifacts:
    lengths=np.full(11,2,dtype=np.int16)
    pad_id=0
    class Tokenizer:
        def token_to_id(self,name):return 10
    tokenizer=Tokenizer()
    def identity(self):return {'test_artifacts':True}

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def fixture(root):
    cache=root/'windows';cache.mkdir()
    np.array([1,2,10,3,10],dtype='<u4').tofile(cache/'tokens.bin')
    np.array([(0,2,0,0),(2,1,2,0),(3,2,0,0)],dtype=WINDOW_DTYPE).tofile(cache/'windows.bin')
    (cache/'document_hashes.bin').write_bytes(b'a'*32+b'b'*32)
    identity={'artifacts':Artifacts().identity(),'seq_len':2,'boundary_policy':'bos_then_text_and_eos'}
    metadata={'identity':identity,'summary':{'tokens':5,'windows':3,'raw_bytes':6,'document_count':2,'slice_raw_bytes':{}},
        'slice_names':[None],'files':{name:{'sha256':digest(cache/name),'bytes':(cache/name).stat().st_size}
        for name in ['tokens.bin','windows.bin','document_hashes.bin']}}
    (cache/'metadata.json').write_text(json.dumps(metadata),encoding='utf8')
    declaration={'schema':'g5-shard-windows/1','purpose':'engineering_preflight_only',
        'boundary_policy':'bos_then_text_and_eos','eos_id':10,'seq_len':2,
        'cache_directory':'windows','metadata_sha256':digest(cache/'metadata.json')}
    path=root/'train.shard-windows.json';path.write_text(json.dumps(declaration),encoding='utf8')
    return path

class ShardTests(unittest.TestCase):
    def test_eos_is_a_scored_target_with_zero_bytes_and_no_cross_document_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=fixture(Path(tmp));data=ShardWindows(path,Artifacts(),2,engineering=True)
            self.assertEqual(data.windows[0],([0,1],[1,2],[2,2]))
            self.assertEqual(data.windows[1],([2],[10],[0]))
            self.assertEqual(data.windows[2],([0,3],[3,10],[2,0]))
            x,y,lengths=data.batch([1,2],torch.device('cpu'))
            self.assertEqual(y.tolist(),[[10,-100],[3,10]])
            self.assertEqual(int(lengths.sum()),2)
            self.assertEqual(int((y!=-100).sum()),3)
            logits=torch.zeros(2,2,11,requires_grad=True)
            loss=torch.nn.functional.cross_entropy(logits.flatten(0,1),y.flatten(),ignore_index=-100,reduction='sum')
            loss.backward()
            self.assertLess(float(logits.grad[0,0,10]),0)
            self.assertEqual(float(logits.grad[0,1].abs().sum()),0)
            data.close()

    def test_unapproved_mode_and_sequence_mismatch_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=fixture(Path(tmp))
            with self.assertRaisesRegex(ValueError,'engineering-only'):ShardWindows(path,Artifacts(),2)
            with self.assertRaisesRegex(ValueError,'mismatch'):ShardWindows(path,Artifacts(),3,engineering=True)

    def test_payload_corruption_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path=fixture(root)
            with (root/'windows/tokens.bin').open('r+b') as stream:stream.write(b'\x03')
            with self.assertRaisesRegex(ValueError,'checksum'):ShardWindows(path,Artifacts(),2,engineering=True)

    def test_sampler_resume_preserves_eos_and_piece_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=fixture(Path(tmp));data=ShardWindows(path,Artifacts(),2,engineering=True)
            first=BatchStream(data,2,1234);first.next('cpu');state=first.state_dict()
            expected=[first.next('cpu') for _ in range(4)]
            resumed=BatchStream(data,2,1235);resumed.load_state_dict(state)
            for batch in expected:
                for a,b in zip(batch,resumed.next('cpu')):self.assertTrue(torch.equal(a,b))
            data.close()

if __name__=='__main__':unittest.main()
