"""Direct dense-to-MoE conversion with selected trained dense shared channels.

Every shared channel is copied from the dense source; output preservation is not claimed.
Routed branches use the existing audited partition-and-perturb conversion.
"""
import copy,re
import torch
from .model import LanguageModel,SwiGLU
from .growth_reference import _schema,_static_buffers,state_sha256,tensor_sha256
from .growth_sparse import build_sparse_upcycle
SHARED=re.compile(r'blocks\.(\d+)\.moe\.shared\.0\.(gate|up|down)\.weight')
def build_dense_channel_upcycle(source,target,*,seed,perturbation_rms=0.01,router_std=0.01,channel_map=None):
    if source.spec['moe']['num_experts']!=1 or source.spec['moe']['top_k']!=1 or source.spec['moe']['num_shared']!=0:
        raise ValueError('A functional dense source is required')
    h=target.spec['moe'].get('shared_ffn_hidden',target.spec['moe']['ffn_hidden'])
    if target.spec['moe']['num_shared']!=1:raise ValueError('One always-on shared expert required')
    if channel_map is None:channel_map=[[[0,c] for c in range(h)] for _ in source.blocks]
    if len(channel_map)!=len(source.blocks):raise ValueError('One shared channel map per dense layer required')
    for layer in channel_map:
        if len(layer)!=h or len({tuple(x) for x in layer})!=h or any(len(x)!=2 or type(x[0]) is not int or x[0]!=0 or type(x[1]) is not int or not 0<=x[1]<source.spec['moe']['ffn_hidden'] for x in layer):raise ValueError('Invalid dense-channel selection')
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
    # The shared branch has its own explicit dense-channel map.
    for key in list(state):
        if '.moe.experts.' in key:
            axis=1 if '.down.' in key else 0
            state[key]=state[key].narrow(axis,0,width).detach().clone()
            entries[key].update(action='partition_perturb_then_select_trained_prefix',selected_partition_channels=list(range(width)),target_sha256=tensor_sha256(state[key]))
    for key in target.state_dict():
        match=SHARED.fullmatch(key)
        if match:
            origin=f'blocks.{match[1]}.moe.experts.0.{match[2]}.weight'
            axis=1 if match[2]=='down' else 0
            channels=torch.tensor([c for _,c in channel_map[int(match[1])]],device=original[origin].device)
            state[key]=original[origin].index_select(axis,channels).detach().clone()
            entries[key]=dict(target_key=key,source_key=origin,action='copy_selected_trained_dense_channels_to_shared',selected_dense_channels=[c for _,c in channel_map[int(match[1])]],source_sha256=tensor_sha256(original[origin]),target_sha256=tensor_sha256(state[key]),optimizer_intent='reset_changed_expert_state')
    _schema(state,target.state_dict(),'dense-derived shared upcycle')
    receipt=dict(kind='dense_selected_shared_upcycle',channel_map=copy.deepcopy(channel_map),schema_version=1,source_spec=copy.deepcopy(source.spec),target_spec=copy.deepcopy(target.spec),source_state_sha256=state_sha256(original),routed_receipt=base,policy=base['policy'],entries=[entries[k] for k in sorted(entries)],limitations=['Selected trained dense channels copied exactly; additive MoE output preservation is not claimed','Fresh shared momentum; transformed routed/router momentum reset','Short GPU qualification required before quality training'])
    return state,receipt

def load_dense_channel_upcycle(source,target,state,receipt,**policy):
    expected,r=build_dense_channel_upcycle(source,target,**policy)
    _schema(state,target.state_dict(),'dense selected-shared strict load')
    if receipt!=r or any(not torch.equal(state[k].detach().cpu(),v.detach().cpu()) for k,v in expected.items()):raise ValueError('Dense source, tensor mapping or receipt differs')
    target.load_state_dict(state,strict=True)
