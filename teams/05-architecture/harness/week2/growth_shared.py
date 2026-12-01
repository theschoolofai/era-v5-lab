"""Inherited shared-expert conversions: MoE insertion, full dense copy and selected channels.

Each conversion retains explicit role checks and receipts; additive outputs are not
claimed to preserve the complete parent function.
"""
import copy
import re
import torch
from .model import LanguageModel, SwiGLU
from .growth_sparse import build_sparse_upcycle
from .growth_reference import _schema, _static_buffers, state_sha256, tensor_sha256
from .growth_depth import BLOCK, BLOCK_ROLE, EXTERNAL, _runtime_roles

SHARED=re.compile(r"blocks\.(\d+)\.moe\.shared\.0\.(gate|up|down)\.weight")

def _validate(source,target,channel_map):
    _static_buffers(source,target)
    src,dst=copy.deepcopy(source.spec),copy.deepcopy(target.spec)
    if src['moe'].pop('num_shared')!=0 or dst['moe'].pop('num_shared')!=1:
        raise ValueError('Shared growth requires exactly zero to one shared expert')
    if src!=dst or src['moe']['bias']:
        raise ValueError('Shared growth must preserve every other model role and bias-free FFN shape')
    patterns=src.get('attn_pattern',['G']*src['n_layer'])
    _runtime_roles(source,patterns);_runtime_roles(target,patterns)
    layers,width,experts=src['n_layer'],src['moe']['ffn_hidden'],src['moe']['num_experts']
    if channel_map is None:channel_map=[[[0,c] for c in range(width)] for _ in range(layers)]
    if not isinstance(channel_map,list) or len(channel_map)!=layers:
        raise ValueError('Supply one channel-selection list per layer')
    for selected in channel_map:
        if not isinstance(selected,list) or len(selected)!=width:
            raise ValueError('Shared selection must match the lab shared FFN width')
        for pair in selected:
            if (not isinstance(pair,list) or len(pair)!=2 or any(type(x) is not int for x in pair)
                    or not 0<=pair[0]<experts or not 0<=pair[1]<width):
                raise ValueError('Invalid parent expert/channel identity')
        if len({tuple(x) for x in selected})!=width:
            raise ValueError('Repeated shared channel identity')
    return copy.deepcopy(channel_map)

def build_shared_growth(source,target,*,channel_map=None):
    selection=_validate(source,target,channel_map)
    src=source.state_dict();state={};entries=[];used=set()
    for key,destination in target.state_dict().items():
        match=SHARED.fullmatch(key)
        if match:
            layer,projection=int(match[1]),match[2]
            origins=[dict(source_key=f'blocks.{layer}.moe.experts.{e}.{projection}.weight',source_channel=c) for e,c in selection[layer]]
            pieces=[src[o['source_key']][:,o['source_channel']] if projection=='down' else src[o['source_key']][o['source_channel'],:] for o in origins]
            value=torch.stack(pieces,dim=1 if projection=='down' else 0).detach().clone()
            entry=dict(target_key=key,source_key=None,action='copy_trained_channels_to_new_shared_role',channel_sources=origins,optimizer_intent='reset_changed_expert_state')
        else:
            block=BLOCK.fullmatch(key)
            if key not in src or not ((block and BLOCK_ROLE.fullmatch(block[2])) or key.startswith(EXTERNAL)):
                raise ValueError('Unsupported shared-conversion role: '+key)
            value=src[key].detach().clone();used.add(key)
            entry=dict(target_key=key,source_key=key,action='copy_unchanged_role',source_sha256=tensor_sha256(src[key]),optimizer_intent='copy_source_state')
        if value.shape!=destination.shape or value.dtype!=destination.dtype:
            raise ValueError('Shared conversion shape/dtype mismatch: '+key)
        state[key]=value;entry['target_sha256']=tensor_sha256(value);entries.append(entry)
    if used!=set(src):raise ValueError('Unaccounted source state roles')
    _schema(state,target.state_dict(),'shared converted state')
    receipt=dict(schema_version=1,kind='inherited_shared_channels',source_spec=copy.deepcopy(source.spec),target_spec=copy.deepcopy(target.spec),source_state_sha256=state_sha256(src),channel_map=selection,entries=entries,policy='Always-on additive lab shared expert; existing routed weights/router unchanged; fresh shared optimizer state',limitations=['Not function-preserving','Changes active compute','Selection provenance is required separately for calibrated channels'])
    return state,receipt

def load_shared_growth(source,target,state,receipt,*,channel_map=None):
    expected,expected_receipt=build_shared_growth(source,target,channel_map=channel_map)
    _schema(state,target.state_dict(),'shared strict load')
    if receipt!=expected_receipt or any(not torch.equal(state[k].detach().cpu(),v.detach().cpu()) for k,v in expected.items()):
        raise ValueError('Shared weights or provenance receipt differ from trained-channel mapping')
    target.load_state_dict(state,strict=True)


# Direct dense-to-MoE conversion with an exact, full-width shared FFN copy.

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


# Direct dense-to-MoE conversion with selected trained dense shared channels.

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
