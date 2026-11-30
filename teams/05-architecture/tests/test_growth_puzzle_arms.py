"""A-D components: training-only selection, family window and paired initialization."""
import copy
from unittest.mock import patch
import pytest
import torch
from growth_recovery_fixture import prepare,settings
from week2.growth_runtime import GrowthMoE as MoE
from week2.growth_selection import select_shared_channels,rank_common_channels
from week2.growth_family_routing import sample_distinct_families
from week2.growth_arms import prepare_puzzle_arm,apply_arm_runtime
from week2.growth_optimizer import tree_sha256
from week2.growth_checkpoint import _capture_rng

PIN={'role':'training_calibration','heldout_used':False,'pool_sha256':'a'*64}

def source_and_calibration():
    torch.set_num_threads(1);torch.manual_seed(1234)
    src,opt,_,_,_=prepare('upcycle')
    # Explicit common sampling policy; it is inactive in the inherited parent and calibration.
    src.spec['moe']['route_sample_bias']=True
    for b in src.blocks:b.moe.route_sample_bias=True
    x=torch.arange(16).reshape(2,8)%31;valid=torch.ones_like(x,dtype=torch.bool)
    batches=[dict(domain='code',sample_ids=['code:0','code:1'],x=x,valid=valid),dict(domain='english',sample_ids=['english:0','english:1'],x=x.flip(1),valid=valid)]
    selection,receipt=select_shared_channels(src,batches,domains=['code','english'],training_pin=PIN)
    return src,opt,batches,selection,receipt

def test_common_ranking_rewards_cross_domain_contribution_with_stable_ties():
    e=torch.tensor([[[[9.,0.],[4.,0.]],[[0.,9.],[4.,0.]]]])
    selection,_=rank_common_channels(e,1);assert selection==[[[1,0]]]
    ties=torch.ones(1,2,2,2);selection,_=rank_common_channels(ties,2);assert selection==[[[0,0],[0,1]]]

def test_selector_is_reproducible_and_preserves_weights_rng_mode_and_grads():
    src,opt,batches,selection,r=source_and_calibration()
    before=tree_sha256((src.state_dict(),opt.state_dict(),_capture_rng()));flags=[m.training for m in src.modules()]
    gradients=[None if p.grad is None else p.grad.clone() for p in src.parameters()]
    again,receipt=select_shared_channels(src,batches,domains=['code','english'],training_pin=PIN)
    assert again==selection and receipt==r
    assert tree_sha256((src.state_dict(),opt.state_dict(),_capture_rng()))==before
    assert flags==[m.training for m in src.modules()]
    for p,g in zip(src.parameters(),gradients):assert (p.grad is None and g is None) or torch.equal(p.grad,g)

def test_selector_rejects_heldout_missing_domain_duplicates_and_unbounded_work():
    src,_,batches,_,_=source_and_calibration()
    for pin in [{**PIN,'role':'heldout'},{**PIN,'heldout_used':True}]:
        with pytest.raises(ValueError):select_shared_channels(src,batches,domains=['code','english'],training_pin=pin)
    with pytest.raises(ValueError):select_shared_channels(src,batches[:1],domains=['code','english'],training_pin=PIN)
    with pytest.raises(ValueError):select_shared_channels(src,batches*2,domains=['code','english'],training_pin=PIN)
    with pytest.raises(ValueError):select_shared_channels(src,batches,domains=['code','english'],training_pin=PIN,max_batches=1)

def test_family_sampler_excludes_siblings_and_replays_torch_rng():
    weights=torch.ones(128,16);weights[:,[0,8]]=50;families=list(range(8))*2
    torch.manual_seed(7);rng=torch.get_rng_state();choice=sample_distinct_families(weights,2,families)
    assert bool((choice[:,0]%8!=choice[:,1]%8).all())
    torch.set_rng_state(rng);assert torch.equal(choice,sample_distinct_families(weights,2,families))
    for bad in [[0]*16,[-1]*16,list(range(15))]:
        with pytest.raises(ValueError):sample_distinct_families(weights,2,bad)
    with pytest.raises(ValueError):sample_distinct_families(torch.zeros_like(weights),2,families)

def test_family_constraint_is_training_window_only_and_does_not_replace_unbiased_gates():
    config=dict(n_embd=8,moe=dict(ffn_hidden=4,num_experts=16,num_shared=1,top_k=2,bias=False,bias_gamma=.001,route_sample_bias=True))
    m=MoE(config);m._growth_parent_map=list(range(8))*2;m.family_distinct=True;m.train()
    with torch.no_grad():m.router.weight.zero_();m.router_bias.zero_();m.router_bias[[0,8]]=10
    x=torch.randn(2,4,8);valid=torch.ones(2,4,dtype=torch.bool)
    m.route_sample=True;m.expert_load=torch.zeros(16,dtype=torch.long);m(x,valid)
    assert m._growth_family_stats[1].item()==0
    m._growth_family_stats=None;m.route_sample=False;m.expert_load.zero_();m(x,valid)
    assert m._growth_family_stats[1].item()==8 # ordinary routing can select siblings again

def test_four_arm_factory_pairs_weights_and_optimizer_and_preserves_source():
    src,opt,_,_,cal=source_and_calibration();before=tree_sha256((src.state_dict(),opt.state_dict(),_capture_rng()))
    results={}
    with patch('week2.kas_v2.initialize_prior',return_value={'test_only':True}):
        for arm in 'ABCD':results[arm]=prepare_puzzle_arm(src,opt,settings('upcycle'),arm=arm,expansion_seed=9001,calibration=cal,window_steps=6)
    assert tree_sha256((src.state_dict(),opt.state_dict(),_capture_rng()))==before
    for left,right in [('A','C'),('B','D')]:
        assert tree_sha256(results[left][0].state_dict())==tree_sha256(results[right][0].state_dict())
        assert tree_sha256(results[left][1].state_dict())==tree_sha256(results[right][1].state_dict())
    a=results['A'][0].state_dict();b=results['B'][0].state_dict()
    for key in a:
        if '.shared.' not in key:assert torch.equal(a[key],b[key])
    for arm,(m,_,lineage) in results.items():
        assert m.spec['moe']['num_shared']==1 and m.spec['moe']['num_experts']==16
        assert m.route_sampling_active(6) and not m.route_sampling_active(7)
        assert all(block.moe.family_distinct==(arm in 'CD') for block in m.blocks)
        apply_arm_runtime(m,lineage)

def test_informed_arm_rejects_tampered_or_wrong_source_calibration():
    src,opt,_,_,cal=source_and_calibration()
    with patch('week2.kas_v2.initialize_prior',return_value={'test_only':True}):
        with pytest.raises(ValueError):prepare_puzzle_arm(src,opt,settings(),arm='B',expansion_seed=1)
        bad=copy.deepcopy(cal);bad['channel_map'][0][0]=[7,0]
        with pytest.raises(ValueError):prepare_puzzle_arm(src,opt,settings(),arm='D',expansion_seed=1,calibration=bad)
        src.blocks[0].moe.router.weight.data.add_(.1)
        with pytest.raises(ValueError):prepare_puzzle_arm(src,opt,settings(),arm='B',expansion_seed=1,calibration=cal)


def test_prepared_initializer_import_checks_hash_model_policy_and_source_pins(tmp_path):
    import hashlib
    from growth_recovery_fixture import stream_for,optimizer_for
    from week2.growth_arm_import import import_initializer,read_arm
    from week2.growth_reference import state_sha256
    import json,random,numpy as np
    src,opt,_,_,cal=source_and_calibration()
    with patch('week2.kas_v2.initialize_prior',return_value={'test_only':True}):
        model,optimizer,lineage=prepare_puzzle_arm(src,opt,settings(),arm='D',expansion_seed=1,calibration=cal,window_steps=6)
    lineage.update(source_checkpoint_sha256='b'*64,source_manifest_sha256='c'*64)
    lineage.pop('conversion_sha256');lineage['conversion_sha256']=tree_sha256(lineage)
    state=dict(schema='g5-puzzle-initializer/1',model=model.state_dict(),optimizer=optimizer.state_dict(),model_spec=model.spec,optimizer_layout=__import__('week2.growth_optimizer',fromlist=['audit_optimizer']).audit_optimizer(model,optimizer)['layout'],optimizer_settings=settings(),step=0,train_sha256='a'*64,preparation_runtime=str(torch.__version__),source_checkpoint_sha256='b'*64,source_manifest_sha256='c'*64,source_cumulative_tokens=123,stream=stream_for().state_dict(),torch_rng=torch.get_rng_state(),cuda_rng=None,python_rng=random.getstate(),numpy_rng=np.random.get_state())
    path=tmp_path/'initializer.pt';torch.save(state,path)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    desc=dict(schema='g5-puzzle-arm/1',arm='D',initializer={'sha256':sha(path)},parameter_count=model.parameter_count(),lineage=lineage)
    desc['seal']=tree_sha256(desc);dp=tmp_path/'D.json';dp.write_text(json.dumps(desc));assert read_arm(dp)==desc
    identity=dict(train_sha256='a'*64,config={'optim':settings()})
    result=import_initializer(path,desc,model,optimizer,identity,'identity','run',sha)
    altered=copy.deepcopy(state);altered['model']['blocks.0.moe.shared.0.gate.weight'][0,0]+=.5
    altered_path=tmp_path/'wrong-initializer.pt';torch.save(altered,altered_path)
    bad_weights=copy.deepcopy(desc);bad_weights['initializer']['sha256']=sha(altered_path);bad_weights.pop('seal');bad_weights['seal']=tree_sha256(bad_weights)
    with pytest.raises(ValueError,match='weights differ'):
        import_initializer(altered_path,bad_weights,model,optimizer,identity,'identity','run',sha)
    assert result['step']==0 and result['growth_native']['lineage']['source_cumulative_tokens']==123
    bad=copy.deepcopy(desc);bad['initializer']['sha256']='0'*64
    with pytest.raises(ValueError):import_initializer(path,bad,model,optimizer,identity,'identity','run',sha)
    wrong=copy.deepcopy(identity);wrong['config']['optim']['lr']=.2
    with pytest.raises(ValueError):import_initializer(path,desc,model,optimizer,wrong,'identity','run',sha)
    bad=copy.deepcopy(desc);bad['lineage']['source_checkpoint_sha256']='0'*64
    with pytest.raises(ValueError):import_initializer(path,bad,model,optimizer,identity,'identity','run',sha)


def test_disabled_family_constraint_is_exact_and_uses_no_extra_randomness():
    src,opt,_,_,cal=source_and_calibration()
    with patch('week2.kas_v2.initialize_prior',return_value={'test_only':True}):
        a,_,_=prepare_puzzle_arm(src,opt,settings(),arm='A',expansion_seed=9,calibration=cal,window_steps=6)
        c,_,_=prepare_puzzle_arm(src,opt,settings(),arm='C',expansion_seed=9,calibration=cal,window_steps=6)
    x=torch.arange(16).reshape(2,8)%31;valid=torch.ones_like(x,dtype=torch.bool)
    a.set_route_sampling(False);c.set_route_sampling(False)
    rng=torch.get_rng_state();ya=a(x,valid);after=torch.get_rng_state()
    torch.set_rng_state(rng);yc=c(x,valid)
    assert torch.equal(ya,yc) and torch.equal(after,torch.get_rng_state())


def test_descriptor_rejects_relabelled_policy_and_corrupt_lineage(tmp_path):
    import json
    from week2.growth_arm_import import read_arm
    src,opt,_,_,cal=source_and_calibration()
    with patch('week2.kas_v2.initialize_prior',return_value={'test_only':True}):
        _,_,lineage=prepare_puzzle_arm(src,opt,settings(),arm='D',expansion_seed=1,calibration=cal,window_steps=6)
    descriptor=dict(schema='g5-puzzle-arm/1',arm='D',lineage=lineage)
    for change in ['policy','conversion','calibration']:
        d=copy.deepcopy(descriptor)
        if change=='policy':d['lineage']['family_distinct']=False
        elif change=='conversion':d['lineage']['conversion_sha256']='0'*64
        else:d['lineage']['calibration_seal']=None
        d['seal']=tree_sha256(d)
        path=tmp_path/(change+'.json');path.write_text(json.dumps(d))
        with pytest.raises(ValueError):read_arm(path)


def test_family_sampling_keeps_original_router_gate_values():
    from torch.nn import functional as F
    config=dict(n_embd=8,moe=dict(ffn_hidden=4,num_experts=16,num_shared=1,top_k=2,bias=False,bias_gamma=.001,route_sample_bias=True))
    m=MoE(config);m._growth_parent_map=list(range(8))*2;m.family_distinct=True;m.route_sample=True;m.train()
    with torch.no_grad():m.router_bias[0]=10;m.router_bias[9]=5
    x=torch.randn(1,1,8);valid=torch.ones(1,1,dtype=torch.bool)
    scores=F.linear(x.reshape(-1,8),m.router.weight).softmax(-1)
    gates=scores[:,[0,9]];gates=gates/gates.sum(-1,keepdim=True)
    expected=m.experts[0](x)*gates[:,0,None]+m.experts[9](x)*gates[:,1,None]+m.shared[0](x)
    with patch('week2.growth_family_routing.sample_distinct_families',return_value=torch.tensor([[0,9]])):
        actual=m(x,valid)
    torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)
