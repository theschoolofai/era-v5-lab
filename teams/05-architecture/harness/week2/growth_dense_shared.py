"""Direct dense-to-MoE conversion with an exact, full-width shared FFN copy.

The shared branch equals the parent FFN; the complete additive MoE need not.
Routed branches use the existing audited partition-and-perturb conversion.
"""
import copy,re
import torch
from .model import LanguageModel,SwiGLU
from .growth_reference import _schema,_static_buffers,state_sha256,tensor_sha256
from .growth_sparse import build_sparse_upcycle
SHARED=re.compile(r'blocks\.(\d+)\.moe\.shared\.0\.(gate|up|down)\.weight')
def build_dense_shared_upcycle(source,target,*,seed,perturbation_rms=0.01,router_std=0.01):
    if source.spec['moe']['num_experts']!=1 or source.spec['moe']['top_k']!=1 or source.spec['moe']['num_shared']!=0:
        raise ValueError('A functional dense source is required')
    if target.spec['moe']['num_shared']!=1 or target.spec['moe'].get('shared_ffn_hidden',target.spec['moe']['ffn_hidden'])!=source.spec['moe']['ffn_hidden']:
        raise ValueError('Exactly one full dense-width shared expert is required')
    _static_buffers(source,target)
    spec=copy.deepcopy(target.spec);spec['moe']['num_shared']=0;spec['moe'].pop('shared_ffn_hidden',None)
    # Reuse the verified destination buffers without rebuilding the KAS prior.
    routed=copy.deepcopy(target)
    partition=source.spec['moe']['ffn_hidden']//spec['moe']['num_experts']
    width=spec['moe']['ffn_hidden']
    if source.spec['moe']['ffn_hidden']%spec['moe']['num_experts'] or not 1<=width<=partition:raise ValueError('Invalid routed channel allocation')
    spec['moe']['ffn_hidden']=partition;routed.spec=spec
    device=next(source.parameters()).device
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count())) if device.type=='cuda' else []):
        for block in routed.blocks:
            block.moe.shared=torch.nn.ModuleList()
            block.moe.experts=torch.nn.ModuleList([SwiGLU(spec['n_embd'],partition,False).to(device) for _ in range(spec['moe']['num_experts'])])
    state,base=build_sparse_upcycle(source,routed,seed=seed,perturbation_rms=perturbation_rms,router_std=router_std)
    entries={e['target_key']:copy.deepcopy(e) for e in base['entries']};original=source.state_dict()
    # Keep a deterministic prefix from each dense partition for narrow routed branches.
    # The full shared branch retains every dense channel, including the remainder.
    for key in list(state):
        if '.moe.experts.' in key:
            axis=1 if '.down.' in key else 0
            state[key]=state[key].narrow(axis,0,width).detach().clone()
            entries[key].update(action='partition_perturb_then_select_trained_prefix',selected_partition_channels=list(range(width)),target_sha256=tensor_sha256(state[key]))
    for key in target.state_dict():
        match=SHARED.fullmatch(key)
        if match:
            origin=f'blocks.{match[1]}.moe.experts.0.{match[2]}.weight'
            state[key]=original[origin].detach().clone()
            entries[key]=dict(target_key=key,source_key=origin,action='copy_full_dense_ffn_to_shared',source_sha256=tensor_sha256(original[origin]),target_sha256=tensor_sha256(state[key]),optimizer_intent='reset_changed_expert_state')
    _schema(state,target.state_dict(),'dense-derived shared upcycle')
    receipt=dict(kind='dense_full_shared_upcycle',schema_version=1,source_spec=copy.deepcopy(source.spec),target_spec=copy.deepcopy(target.spec),source_state_sha256=state_sha256(original),routed_receipt=base,policy=base['policy'],entries=[entries[k] for k in sorted(entries)],limitations=['Shared FFN is an exact full copy; additive MoE output preservation is not claimed','Fresh shared momentum; transformed routed/router momentum reset','Short GPU qualification required before quality training'])
    return state,receipt

def load_dense_shared_upcycle(source,target,state,receipt,**policy):
    expected,r=build_dense_shared_upcycle(source,target,**policy)
    _schema(state,target.state_dict(),'dense full-shared strict load')
    if receipt!=r or any(not torch.equal(state[k].detach().cpu(),v.detach().cpu()) for k,v in expected.items()):raise ValueError('Dense source, tensor mapping or receipt differs')
    target.load_state_dict(state,strict=True)
