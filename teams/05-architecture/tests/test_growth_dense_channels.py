"""Full dense shared inheritance, strict transfer and optimizer state tests."""
import copy
from unittest.mock import patch
import pytest,torch
from growth_recovery_fixture import model_for,optimizer_for,stream_for,progress,update
from week2.model import LanguageModel
from week2.growth_dense_channels import build_dense_channel_upcycle,load_dense_channel_upcycle
from week2.growth_optimizer import migrate_optimizer_state,tree_sha256
from week2.growth_experts import build_expert_growth,load_expert_growth

def setup():
 torch.set_num_threads(1);torch.manual_seed(7)
 src=model_for('dense');opt=optimizer_for(src);stream=stream_for();status=progress();update(src,opt,stream,status,'dense')
 spec=copy.deepcopy(src.spec);spec['moe'].update(num_experts=8,top_k=2,num_shared=1,ffn_hidden=4,shared_ffn_hidden=4)
 with patch('week2.kas_v2.initialize_prior',return_value={'test_only':True}):dst=LanguageModel(spec,src.embedding.rows.numpy(),src.embedding.lengths.numpy())
 return src,opt,dst

def test_full_shared_copy_optimizer_and_expansion():
 src,opt,dst=setup();before=tree_sha256(src.state_dict());rng=torch.get_rng_state().clone()
 weights,r=build_dense_channel_upcycle(src,dst,seed=11);assert torch.equal(rng,torch.get_rng_state())
 load_dense_channel_upcycle(src,dst,weights,r,seed=11)
 for a,b in zip(src.blocks,dst.blocks):
  for name in ['gate','up','down']:assert torch.equal(getattr(a.moe.experts[0],name).weight[:,:4] if name=='down' else getattr(a.moe.experts[0],name).weight[:4,:],getattr(b.moe.shared[0],name).weight)
  assert b.moe.shared[0].up.weight.shape[0]==4
 new=optimizer_for(dst);migration=migrate_optimizer_state(src,dst,opt,new,r);assert migration['copied_parameters']>0
 assert tree_sha256(src.state_dict())==before
 dst.zero_grad(set_to_none=True);dst(torch.arange(8).reshape(1,8),torch.ones(1,8,dtype=torch.bool)).sum().backward()
 assert all(p.grad is not None for block in dst.blocks for p in block.moe.shared[0].parameters())
 dst.clear_router_bias_load()
 for block in dst.blocks:block.moe.expert_load=None
 spec=copy.deepcopy(dst.spec);spec['moe']['num_experts']=16
 with patch('week2.kas_v2.initialize_prior',return_value={'test_only':True}):grown=LanguageModel(spec,src.embedding.rows.numpy(),src.embedding.lengths.numpy())
 w,receipt=build_expert_growth(dst,grown,seed=12);load_expert_growth(dst,grown,w,receipt,seed=12)
 for key,value in dst.state_dict().items():
  if '.shared.' in key:assert torch.equal(value,grown.state_dict()[key])

def test_tamper_missing_key_and_wrong_shared_width_rejected():
 src,opt,dst=setup();weights,r=build_dense_channel_upcycle(src,dst,seed=11);before=tree_sha256(dst.state_dict())
 bad=copy.deepcopy(weights);bad['blocks.0.moe.shared.0.up.weight'][0,0]+=1
 with pytest.raises(ValueError):load_dense_channel_upcycle(src,dst,bad,r,seed=11)
 bad=copy.deepcopy(weights);bad.pop('blocks.0.moe.shared.0.up.weight')
 with pytest.raises(ValueError):load_dense_channel_upcycle(src,dst,bad,r,seed=11)
 assert tree_sha256(dst.state_dict())==before
 dst.spec['moe']['shared_ffn_hidden']=33
 with pytest.raises(ValueError):build_dense_channel_upcycle(src,dst,seed=11)
