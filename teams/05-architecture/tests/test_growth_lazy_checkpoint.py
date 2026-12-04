"""Public G7 checkpoint round trips; saved-state corruption is covered by T34.

DCP may materialize pristine optimizer state during save. Compare the public
checkpoint boundary and future updates, not a private lazy-inspection helper.
"""
from pathlib import Path
import sys
import tempfile

import pytest
import torch

TEAM=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(TEAM/'harness'),str(TEAM.parent/'07-infrastructure')]
from week2.optim import build_optimizer
from week2.growth_optimizer import tree_sha256
from ckpt import ckpt

DEVICES=['cpu']+(['cuda'] if torch.cuda.is_available() else [])

class Model(torch.nn.Module):
    def __init__(self,device):
        super().__init__();self.used=torch.nn.Linear(3,3);self.idle=torch.nn.Linear(3,3);self.to(device)
    def forward(self):return self.used(torch.ones(2,3,device=self.used.weight.device)).square().mean()

class Loader:
    def __init__(self):self.offset=2
    def state_dict(self):return {'offset':self.offset}
    def load_state_dict(self,state):self.offset=state['offset']
    def next_batch_id(self):return {'position':self.offset,'sha256':'fixed-batch'}

def optimizer(model):
    return build_optimizer(model,dict(name='muon',lr=0.001,muon_lr=0.006,betas=[0.9,0.999],eps=1e-8,
                                     weight_decay=0.1,head_sgd=False))

def update(model,opt):
    opt.zero_grad(set_to_none=True);model.forward().backward();opt.step()

def checkpointer(root,local):
    pointer=ckpt.Checkpointer('lazy-test',str(root/local),str(root/'store'),
        code_paths=(__file__,str(TEAM/'harness/week2/optim.py')))
    pointer.async_save=False
    return pointer

@pytest.mark.parametrize('device',DEVICES)
def test_public_save_preserves_model_rng_and_populated_optimizer_state(device):
    model=Model(device);opt=optimizer(model)
    update(model,opt)
    before_grads=tree_sha256({n:p.grad for n,p in model.named_parameters()})
    before_model=tree_sha256(model.state_dict());before_opt=tree_sha256(opt.state_dict());rng=torch.get_rng_state().clone()
    with tempfile.TemporaryDirectory() as temp:
        source=checkpointer(Path(temp), 'public-save')
        assert source.save(0,model,tuple(o for _,o in opt.named),Loader(),
                           lambda m:float(m.forward()),tokens=0)
        assert source.wait()
    assert tree_sha256(model.state_dict())==before_model
    assert tree_sha256(opt.state_dict())==before_opt
    assert torch.equal(torch.get_rng_state(),rng)
    assert tree_sha256({n:p.grad for n,p in model.named_parameters()})==before_grads

@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('warm',[False,True])
def test_lazy_hybrid_roundtrip_is_exact_and_next_updates_match(device,warm):
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp);torch.manual_seed(1234);model=Model(device);opt=optimizer(model)
        if warm:update(model,opt)
        before=tree_sha256(opt.state_dict())
        source=checkpointer(root,'a');loader=Loader()
        assert source.save(int(warm),model,tuple(o for _,o in opt.named),loader,lambda m:float(m.forward()),tokens=6)
        assert source.wait()
        # A pristine save may materialize zero state; the saved public boundary
        # is authoritative. Warm saves must preserve populated state exactly.
        if warm: assert tree_sha256(opt.state_dict())==before
        before=tree_sha256(opt.state_dict())
        restored=Model(device);other=optimizer(restored);target=checkpointer(root,'b')
        target.restore(restored,tuple(o for _,o in other.named),Loader(),lambda m:float(m.forward()))
        assert tree_sha256(other.state_dict())==before
        if warm:
            assert all(not inner.state.get(restored.idle.weight,{}) for _,inner in other.named)
            assert all(not inner.state.get(restored.idle.bias,{}) for _,inner in other.named)
        for _ in range(2):update(model,opt);update(restored,other)
        assert tree_sha256(model.state_dict())==tree_sha256(restored.state_dict())
        assert tree_sha256(opt.state_dict())==tree_sha256(other.state_dict())

# Saved-state corruption rejection is exercised through G7 T34 in the
# readiness command, before DCP applies an invalid checkpoint.
