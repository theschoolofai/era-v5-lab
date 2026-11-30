"""Composable A-D initialization and runtime policy for the G5 growth screen."""
import copy
import torch
from .model import LanguageModel
from .growth_reference import state_sha256
from .growth_optimizer import audit_optimizer,checked_native_optimizer,migrate_optimizer_state,tree_sha256
from .growth_shared import build_shared_growth,load_shared_growth
from .growth_experts import build_expert_growth,load_expert_growth
from .growth_family_routing import validate_family_map

ARMS={
    'A':dict(informed_shared=False,family_distinct=False),
    'B':dict(informed_shared=True,family_distinct=False),
    'C':dict(informed_shared=False,family_distinct=True),
    'D':dict(informed_shared=True,family_distinct=True),
}

def _target(source,spec):
    device=next(source.parameters()).device
    devices=list(range(torch.cuda.device_count())) if device.type=='cuda' else []
    with torch.random.fork_rng(devices=devices):
        return LanguageModel(copy.deepcopy(spec),source.embedding.rows.detach().cpu().numpy(),source.embedding.lengths.detach().cpu().numpy()).to(device)

def prepare_puzzle_arm(source,source_optimizer,optimizer_settings,*,arm,expansion_seed,calibration=None,window_steps=200):
    if arm not in ARMS or type(window_steps) is not int or window_steps<1:raise ValueError('Unknown arm or invalid protection length')
    if source.spec['moe']['num_shared']!=0:raise ValueError('Puzzle arms require the same zero-shared trained parent')
    if not source.spec['moe'].get('route_sample_bias'):raise ValueError('Declare probability-plus-bias as the common source/runtime policy before preparing arms')
    if audit_optimizer(source,source_optimizer)['nonzero_muon_buffers']==0:raise ValueError('Puzzle parent needs populated trained Muon momentum')
    before=state_sha256(source.state_dict());opt_before=tree_sha256(source_optimizer.state_dict());policy=ARMS[arm]
    selected=None
    if policy['informed_shared']:
        if not isinstance(calibration,dict) or calibration.get('kind')!='cross_domain_shared_channel_proxy':raise ValueError('B/D require frozen training-only calibration')
        if calibration.get('seal')!=tree_sha256({k:v for k,v in calibration.items() if k!='seal'}):raise ValueError('Calibration receipt seal differs')
        if calibration['source_state_sha256']!=before:raise ValueError('Calibration is from a different source checkpoint')
        pin=calibration['training_pin']
        if pin.get('role')!='training_calibration' or pin.get('heldout_used') is not False:raise ValueError('Heldout cannot select shared channels')
        selected=calibration['channel_map']
    spec=copy.deepcopy(source.spec);spec['moe']['num_shared']=1
    shared=_target(source,spec)
    weights,shared_receipt=build_shared_growth(source,shared,channel_map=selected)
    load_shared_growth(source,shared,weights,shared_receipt,channel_map=selected)
    shared_opt=checked_native_optimizer(shared,optimizer_settings)
    shared_migration=migrate_optimizer_state(source,shared,source_optimizer,shared_opt,shared_receipt)
    spec['moe']['num_experts']*=2
    target=_target(source,spec)
    weights,expert_receipt=build_expert_growth(shared,target,seed=expansion_seed)
    load_expert_growth(shared,target,weights,expert_receipt,seed=expansion_seed)
    optimizer=checked_native_optimizer(target,optimizer_settings)
    expert_migration=migrate_optimizer_state(shared,target,shared_opt,optimizer,expert_receipt)
    lineage=dict(kind='composed_shared_and_expert_growth',arm=arm,source_model_sha256=before,source_optimizer_sha256=opt_before,shared_receipt=shared_receipt,shared_optimizer_migration=shared_migration,expert_receipt=expert_receipt,expert_optimizer_migration=expert_migration,parent_map=expert_receipt['parent_map'],calibration_seal=calibration['seal'] if policy['informed_shared'] else None,route_window=[0,window_steps],family_distinct=policy['family_distinct'],route_sample_bias=True,intermediate_shared_training_updates=0,scope='Two audited model/state transformations from a trained parent; not a trained intermediate checkpoint or quality result')
    lineage['conversion_sha256']=tree_sha256(lineage)
    apply_arm_runtime(target,lineage)
    if state_sha256(source.state_dict())!=before or tree_sha256(source_optimizer.state_dict())!=opt_before:raise ValueError('Arm preparation changed the paired source')
    return target,optimizer,lineage

def apply_arm_runtime(model,lineage):
    start,end=lineage['route_window']
    if type(start) is not int or type(end) is not int or start<0 or end<=start:raise ValueError('Invalid saved routing window')
    validate_family_map(lineage['parent_map'],model.spec['moe']['num_experts'],model.spec['moe']['top_k'])
    if model.spec['moe']['num_shared']!=1:raise ValueError('Every puzzle arm needs one shared expert')
    model.start_route_sampling(end-start,start)
    from .growth_runtime import enable_growth_runtime
    for block in model.blocks:
        enable_growth_runtime(block.moe)
        block.moe._growth_parent_map=list(lineage['parent_map'])
        block.moe.family_distinct=lineage['family_distinct']
        block.moe.route_sample_bias=True


def prepare_dense_arm(source,source_optimizer,optimizer_settings,*,arm,expansion_seed,calibration=None,window_steps=200):
    """Full dense shared FFN; narrower inherited routed branches; 2x2 routing/LR study."""
    from .growth_dense_shared import build_dense_shared_upcycle,load_dense_shared_upcycle
    if arm not in ARMS or source.spec['moe']['num_experts']!=1:raise ValueError('Dense source and A-D arm required')
    before=state_sha256(source.state_dict());opt_before=tree_sha256(source_optimizer.state_dict())
    spec=copy.deepcopy(source.spec);spec['moe'].update(num_experts=8,top_k=2,num_shared=1,ffn_hidden=128 if spec['n_embd']==768 else source.spec['moe']['ffn_hidden']//16,shared_ffn_hidden=source.spec['moe']['ffn_hidden'])
    shared=_target(source,spec);w,r=build_dense_shared_upcycle(source,shared,seed=expansion_seed)
    load_dense_shared_upcycle(source,shared,w,r,seed=expansion_seed)
    shared_opt=checked_native_optimizer(shared,optimizer_settings);migration=migrate_optimizer_state(source,shared,source_optimizer,shared_opt,r)
    spec['moe']['num_experts']=16;target=_target(source,spec)
    w,e=build_expert_growth(shared,target,seed=expansion_seed+1);load_expert_growth(shared,target,w,e,seed=expansion_seed+1)
    optimizer=checked_native_optimizer(target,optimizer_settings);em=migrate_optimizer_state(shared,target,shared_opt,optimizer,e)
    lineage=dict(kind='dense_full_shared_and_expert_growth',arm=arm,source_model_sha256=before,source_optimizer_sha256=opt_before,shared_receipt=r,shared_optimizer_migration=migration,expert_receipt=e,expert_optimizer_migration=em,parent_map=e['parent_map'],calibration_seal=None,route_window=[0,window_steps],family_distinct=ARMS[arm]['family_distinct'],route_sample_bias=True,lr_warmup_frac=.10 if arm in 'BD' else .05,intermediate_shared_training_updates=0,scope='Direct trained-dense inheritance; untrained intermediate conversion; no function-preservation claim')
    lineage['conversion_sha256']=tree_sha256(lineage);apply_arm_runtime(target,lineage)
    if state_sha256(source.state_dict())!=before or tree_sha256(source_optimizer.state_dict())!=opt_before:raise ValueError('Dense parent mutated')
    return target,optimizer,lineage
