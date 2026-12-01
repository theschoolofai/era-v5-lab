"""Add one always-on lab shared expert by copying explicitly identified trained channels.

The lab sums shared and routed outputs. This transition is intentionally not
function-preserving; it changes active compute and requires measured recovery.
"""
import copy
import re
import torch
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
