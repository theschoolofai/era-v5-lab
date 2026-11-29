"""Tiny CPU checks of the new trained-state replay loop, not trained evidence."""
import copy
from pathlib import Path
import sys
import numpy as np
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"harness"))
from test_week2_model import fixture
from trained_recovery_runner import capture, restore, step_once
from week2.model import LanguageModel
from week2.optim import build_optimizer
from week2.data import BatchStream
from week2.growth_optimizer import tree_sha256

class Dataset:
    windows=list(range(7))
    def batch(self,indices,device):
        x=torch.tensor([[2+i%5,3,4,5] for i in indices],device=device)
        return x,x.roll(-1,1),torch.ones_like(x)

def host():
    cfg,rows,lengths=fixture(); cfg['optim'].update(name='muon',muon_lr=.006,head_sgd=False,weight_decay=0.)
    m=LanguageModel(cfg['model'],rows,lengths)
    return m,build_optimizer(m,cfg['optim']),BatchStream(Dataset(),2,1234)

def test_partial_backward_is_discarded_and_replay_preserves_full_state():
    torch.set_num_threads(1);torch.manual_seed(1234)
    m,o,s=host();step_once(m,o,s,'cpu',1.,1,1.)
    source=copy.deepcopy(capture(m,o,s,0,[],{'test':'trained-proxy'}))
    for step in range(1,7):step_once(m,o,s,'cpu',min(step/2,1.),1,1.)
    full=capture(m,o,s,6,[],{'test':'trained-proxy'})
    a,b,c=host();restore(source,a,b,c)
    for step in range(1,3):step_once(a,b,c,'cpu',min(step/2,1.),1,1.)
    committed=copy.deepcopy(capture(a,b,c,2,[],{'test':'trained-proxy'}))
    def crash():raise RuntimeError('interruption after backward')
    with pytest.raises(RuntimeError,match='after backward'):step_once(a,b,c,'cpu',1.,1,1.,crash)
    a,b,c=host();restore(committed,a,b,c)
    for step in range(3,7):step_once(a,b,c,'cpu',1.,1,1.)
    resumed=capture(a,b,c,6,[],{'test':'trained-proxy'})
    assert {k:tree_sha256(v) for k,v in full.items()}=={k:tree_sha256(v) for k,v in resumed.items()}
    assert tree_sha256(full['model'])!=tree_sha256(source['model'])

def test_zero_target_batch_is_rejected_before_update():
    class Empty(Dataset):
        def batch(self,indices,device):
            x,y,z=super().batch(indices,device);y.fill_(-100);return x,y,z
    m,o,s=host();s=BatchStream(Empty(),2,1234);before=tree_sha256(m.state_dict())
    with pytest.raises(ValueError,match='Empty'):step_once(m,o,s,'cpu',1.,1,1.)
    assert tree_sha256(m.state_dict())==before
