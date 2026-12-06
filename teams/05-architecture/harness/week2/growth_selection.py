"""Training-only, cross-domain proxy selection of inherited shared FFN channels.

Ranks channels by their minimum normalized contribution proxy across domains.
This is a calibration heuristic, not a causal importance or quality guarantee.
"""
import re
import torch
from torch.nn import functional as F
from .growth_reference import state_sha256
from .growth_optimizer import tree_sha256
from .growth_depth import _runtime_roles

def rank_common_channels(energies,width):
    # [layers,domains,experts,channels], after per-domain token averaging.
    if energies.ndim!=4 or energies.shape[1]<2 or type(width) is not int or width<1:
        raise ValueError('Cross-domain scoring requires layers/domains/experts/channels and positive width')
    if not bool(torch.isfinite(energies).all()) or bool((energies<0).any()):
        raise ValueError('Invalid channel contribution proxy')
    flat=energies.flatten(2);totals=flat.sum(-1,keepdim=True)
    if bool((totals<=0).any()) or width>flat.shape[-1]:raise ValueError('Calibration has no signal or insufficient channels')
    scores=(flat/totals).amin(dim=1)
    choices=torch.argsort(scores,dim=-1,descending=True,stable=True)[:,:width]
    h=energies.shape[-1]
    channel_map=[[[int(i)//h,int(i)%h] for i in row] for row in choices.tolist()]
    return channel_map,scores

def select_shared_channels(model,batches,*,domains,training_pin,max_batches=128,selection_width=None):
    if (not isinstance(domains,list) or len(domains)<2 or len(set(domains))!=len(domains)
            or any(not isinstance(d,str) or not d for d in domains)):
        raise ValueError('Declare at least two unique calibration domains')
    if (training_pin.get('role')!='training_calibration' or training_pin.get('heldout_used') is not False
            or not re.fullmatch(r'[0-9a-f]{64}',training_pin.get('pool_sha256',''))):
        raise ValueError('Calibration requires a hash-pinned training pool; heldout is forbidden')
    if type(max_batches) is not int or not 1<=max_batches<=512:raise ValueError('Bound calibration batches1..512')
    patterns=model.spec.get('attn_pattern',['G']*model.spec['n_layer']);_runtime_roles(model,patterns)
    device=next(model.parameters()).device
    layers=len(model.blocks);experts=model.spec['moe']['num_experts'];width=model.spec['moe']['ffn_hidden']
    sums=torch.zeros(layers,len(domains),experts,width,dtype=torch.float64)
    counts=torch.zeros(len(domains),dtype=torch.long);records=[];seen=set();current=[None];hooks=[]
    before=state_sha256(model.state_dict());flags={m:m.training for m in model.modules()}
    def hook(layer):
        def collect(module,args):
            x,valid=args;flat=x.reshape(-1,x.shape[-1])[valid.reshape(-1)]
            values=[]
            for expert in module.experts:
                a=F.silu(F.linear(flat.float(),expert.gate.weight.float()))*F.linear(flat.float(),expert.up.weight.float())
                norm=expert.down.weight.float().norm(dim=0)
                values.append(a.abs().double().sum(0)*norm.double())
            sums[layer,current[0]]+=torch.stack(values).cpu()
        return collect
    try:
        model.eval()
        for i,block in enumerate(model.blocks):hooks.append(block.moe.register_forward_pre_hook(hook(i)))
        cuda_devices=list(range(torch.cuda.device_count())) if device.type=='cuda' else []
        with torch.no_grad(),torch.random.fork_rng(devices=cuda_devices),torch.autocast(device_type=device.type,enabled=False):
            for n,b in enumerate(batches):
                if n>=max_batches:raise ValueError('Calibration exceeds frozen batch bound')
                domain=b.get('domain');ids=b.get('sample_ids');x=b['x'];valid=b['valid']
                if domain not in domains or x.ndim!=2 or valid.shape!=x.shape or valid.dtype!=torch.bool or x.dtype!=torch.long:
                    raise ValueError('Invalid calibration domain/tensor shape or dtype')
                if (not isinstance(ids,list) or len(ids)!=len(x) or any(not isinstance(i,str) or not i or i in seen for i in ids) or len(set(ids))!=len(ids)):
                    raise ValueError('Calibration requires unique training window IDs')
                seen.update(ids);current[0]=domains.index(domain)
                amount=int(valid.sum())
                if amount<=0:raise ValueError('Empty calibration batch')
                segments=b.get('segments')
                if segments is not None:
                    if len(segments)!=2 or any(t.shape!=x.shape for t in segments):raise ValueError('Invalid packed calibration segments')
                    segments=tuple(t.to(device) for t in segments)
                records.append(dict(domain=domain,sample_ids=ids,valid_tokens=amount,batch_sha256=tree_sha256((x,valid,b.get('segments')))))
                counts[current[0]]+=amount
                model.hidden(x.to(device),valid.to(device),segments)
    finally:
        for h in hooks:h.remove()
        for m,flag in flags.items():m.training=flag
    if bool((counts==0).any()):raise ValueError('Every declared domain needs calibration samples')
    if state_sha256(model.state_dict())!=before:raise ValueError('Calibration changed model state')
    energies=sums/counts[None,:,None,None]
    selection,scores=rank_common_channels(energies,width if selection_width is None else selection_width)
    receipt=dict(runtime=dict(torch=str(torch.__version__),device=str(device),parameter_dtype=str(next(model.parameters()).dtype),deterministic=torch.are_deterministic_algorithms_enabled(),tf32=torch.backends.cuda.matmul.allow_tf32),schema_version=1,kind='cross_domain_shared_channel_proxy',source_state_sha256=before,training_pin=training_pin,domains=domains,tokens_per_domain=counts.tolist(),batches=records,channel_map=selection,score_sha256=tree_sha256(scores),recipe='mean abs(SiLU(gate(x))*up(x)) times down-column L2 norm; normalize within layer/domain; maximize minimum domain contribution; stable parent/channel tie-break',quality_claim=False)
    receipt["seal"]=tree_sha256(receipt)
    return selection,receipt
