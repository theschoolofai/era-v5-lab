"""Family diagnostics must observe actual choices without altering routing or RNG."""
import copy
import torch
from growth_recovery_fixture import model_for
from week2.growth_diagnostics import family_counts
from week2.growth_runtime import enable_growth_runtime

def test_family_counts_ignore_padding_and_count_sibling_choices():
 choice=torch.tensor([[0,8],[1,2],[9,1],[3,11]])
 counts,siblings,tokens=family_counts(choice,torch.tensor([True,True,True,False]),list(range(8))*2)
 assert counts.tolist()==[2,3,1,0,0,0,0,0]
 assert siblings.item()==2 and tokens.item()==3

def test_measurement_does_not_change_output_gradient_or_rng():
 torch.set_num_threads(1);torch.manual_seed(12)
 a=model_for('expert_warm');b=copy.deepcopy(a)
 for block in b.blocks:
  enable_growth_runtime(block.moe)
  block.moe._growth_parent_map=list(range(8))*2
 x=torch.arange(16).reshape(2,8)%31;valid=torch.ones_like(x,dtype=torch.bool);valid[1,-2:]=False
 outputs=[];grads=[];rngs=[]
 for m in [a,b]:
  torch.manual_seed(87);m.train();m.start_expert_load();m.set_route_sampling(True)
  y=m(x,valid);y.sum().backward();outputs.append(y.detach());grads.append([p.grad for p in m.parameters()]);rngs.append(torch.get_rng_state())
 assert torch.equal(outputs[0],outputs[1]) and torch.equal(rngs[0],rngs[1])
 for u,v in zip(*grads):
  assert (u is None and v is None) or torch.equal(u,v)
 for block in b.blocks:
  counts,siblings,tokens=block.moe._growth_family_stats
  assert tokens.item()==14 and counts.sum().item()==28
