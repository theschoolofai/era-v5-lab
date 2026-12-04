"""96-to-384 closure preflight: audit existing behavior, not approved carry.

No production carry policy, proxy shape or recovery tolerance is invented here.
"""
import argparse
import copy
import json
import math
import re
import sys
import tempfile
from pathlib import Path

TEAM=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.insert(0,str(TEAM/"harness"))
import torch
import check_step0 as proof
from week2.growth_loss_parity import check_recovery
from week2.growth_experts import build_expert_growth,load_expert_growth
from week2.growth_optimizer import optimizer_members,migrate_optimizer_state,tree_sha256,audit_optimizer

EXPERT=re.compile(r"blocks\.(\d+)\.moe\.experts\.(\d+)\.(gate|up|down)\.weight")


def audit_mapping(receipt,source_experts=96,target_experts=384):
    """Audit the existing interleaved family mapping; not a production ruling."""
    if source_experts<2 or target_experts<=source_experts or target_experts%source_experts:
        raise ValueError("Expert counts must form a larger uniform integer multiple")
    factor=target_experts//source_experts
    expected=list(range(source_experts))*factor
    if receipt["parent_map"]!=expected:
        raise ValueError("Parent map differs from existing interleaved conversion")
    seen=set()
    for entry in receipt["entries"]:
        match=EXPERT.fullmatch(entry["target_key"])
        if match:
            layer,child,role=int(match[1]),int(match[2]),match[3]
            key=(layer,child,role)
            if key in seen or not 0<=child<target_experts:
                raise ValueError("Duplicate or invalid expert target")
            parent=child%source_experts
            source=f"blocks.{layer}.moe.experts.{parent}.{role}.weight"
            if entry["source_key"]!=source:
                raise ValueError("Expert inherited from a different parent")
            seen.add(key)
    layers=sorted({x[0] for x in seen})
    if not layers or any((layer,child,role) not in seen for layer in layers
                        for child in range(target_experts) for role in ("gate","up","down")):
        raise ValueError("Incomplete expert-role coverage")
    return dict(source_experts=source_experts,target_experts=target_experts,
                children_per_parent=factor,layers=layers,mapped_expert_matrices=len(seen),
                mapping="child % source_experts; existing lab behavior, production confirmation pending")



def verify_copied_state(source_state,target_state,*,row_map=None,scales=None):
    """Verify a caller-declared transform; never write state or choose policy.

    row_map can describe router rows OR batched expert buffers. Scalar counters
    remain unchanged. Scales are explicit per buffer, not inferred or approved.
    Empty states cannot count as carry. Views sharing source storage are refused.
    """
    if not source_state or set(source_state)!=set(target_state):
        raise ValueError("Carry requires populated matching state keys")
    scales={} if scales is None else dict(scales)
    if set(scales)-set(source_state):
        raise ValueError("Unknown state key in scaling policy")
    if row_map is not None:
        if not row_map or any(type(i) is not int or i<0 for i in row_map):
            raise ValueError("row_map must be a nonempty list of nonnegative integers")
    source_storage={(v.device,v.untyped_storage().data_ptr()) for v in source_state.values()
                    if isinstance(v,torch.Tensor) and v.numel()}
    for key,value in source_state.items():
        actual=target_state[key];scale=scales.get(key,1.0)
        if isinstance(scale,bool) or not isinstance(scale,(int,float)) or not math.isfinite(scale):
            raise ValueError("Invalid buffer scale")
        if key=="step":
            if scale!=1:raise ValueError("Optimizer step counters must not be scaled")
            scalar=float(value) if not isinstance(value,torch.Tensor) or value.ndim==0 else float("nan")
            if isinstance(value,bool) or not math.isfinite(scalar) or scalar<0 or scalar!=int(scalar):
                raise ValueError("Invalid optimizer step counter")
        if not isinstance(value,torch.Tensor):
            if key!="step" or type(actual) is not type(value) or actual!=value:
                raise ValueError("Scalar optimizer counter differs")
            continue
        if not isinstance(actual,torch.Tensor) or not bool(torch.isfinite(value).all()) or not bool(torch.isfinite(actual).all()):
            raise ValueError("Nonfinite or invalid optimizer tensor")
        expected=value.detach()
        if row_map is not None and value.ndim>0:
            if max(row_map)>=value.shape[0]:raise ValueError("State row mapping out of range")
            expected=expected.index_select(0,torch.tensor(row_map,device=value.device))
        if scale!=1:expected=expected*scale
        if actual.shape!=expected.shape or actual.dtype!=value.dtype or actual.dtype!=expected.dtype or not torch.equal(actual.detach().cpu(),expected.cpu()):
            raise ValueError("Optimizer state does not match declared carry")
        if actual.numel() and (actual.device,actual.untyped_storage().data_ptr()) in source_storage:
            raise ValueError("Carried state aliases source storage")
    return dict(verified_keys=sorted(source_state),row_mapping_supplied=row_map is not None,
                policy="caller supplied; verification does not approve a production policy")


def evaluate_recovery_trace(parent_loss,observations,*,atol=None,rtol=None,criterion=None):
    """Reuse #1299; retain BOTH first-return and update-200 outcomes.

    Pending tolerance or criterion yields gate_pass=None, never implicit PASS.
    Even an explicit first-return calculation retains a full-200-trace requirement
    for this closure record. This evaluates loss only, not optimizer carry.
    """
    if (atol is None)!=(rtol is None):
        raise ValueError("Supply both tolerances or leave both pending")
    if criterion not in (None,"first_return","at_200"):
        raise ValueError("Unknown recovery criterion")
    supplied=atol is not None
    rows=[(x["step"],x["loss"]) if isinstance(x,dict) else tuple(x) for x in observations]
    result=check_recovery(parent_loss,rows,max_steps=200,atol=atol if supplied else 0.0,rtol=rtol if supplied else 0.0)
    endpoint=next((loss for step,loss in rows if step==200),None)
    end_pass=None if endpoint is None else endpoint<=result["recovery_threshold"]
    full_trace=[step for step,_ in rows if step<=200]==list(range(201))
    gate=None
    if supplied and criterion is not None and full_trace:
        gate=result["recovery_pass"] if criterion=="first_return" else end_pass
    return dict(loss_trace=result,first_return_step=result["recovered_at_step"],
                loss_at_200=endpoint,endpoint_change=None if endpoint is None else endpoint-parent_loss,
                end_within_threshold=end_pass,full_200_trace=full_trace,endpoint_present=endpoint is not None,
                sampling="every update 0..200" if full_trace else "sparse/incomplete; return step is first observed only",
                tolerance_supplied=supplied,criterion=criterion,gate_pass=gate,
                scope="trace-only calculation; production carry/proxy acceptance is separate",
                threshold_status="caller supplied" if supplied else "provisional zero slack; KE2 tolerance pending")


def audit_current_state(source,target,source_optimizer,target_optimizer,receipt):
    """Inspect real migration without interpreting resets as optimizer carry."""
    mapping=audit_mapping(receipt)
    source_hash=tree_sha256(source_optimizer.state_dict())
    migration=migrate_optimizer_state(source,target,source_optimizer,target_optimizer,receipt)
    if source_hash!=tree_sha256(source_optimizer.state_dict()):
        raise ValueError("Migration mutated source optimizer")
    src,_=optimizer_members(source,source_optimizer);dst,_=optimizer_members(target,target_optimizer)
    copied=reset_experts=reset_routers=0
    for entry in migration["entries"]:
        _,target_opt,target_parameter=dst[entry["target_key"]]
        target_state=target_opt.state.get(target_parameter,{})
        if entry["action"]=="copy":
            _,source_opt,source_parameter=src[entry["source_key"]]
            source_state=source_opt.state.get(source_parameter,{})
            verify_copied_state(source_state,target_state)
            copied+=1
        else:
            if target_state:
                raise ValueError("Reset role unexpectedly retains optimizer state")
            if EXPERT.fullmatch(entry["target_key"]):reset_experts+=1
            elif entry["target_key"].endswith("moe.router.weight"):reset_routers+=1
    return dict(mapping=mapping,unchanged_state_copies=copied,
                expanded_expert_state_resets=reset_experts,router_state_resets=reset_routers,
                source_optimizer_unchanged=True,production_carry_verified=False,
                status="IN PROGRESS: expanded expert/router carry policy and implementation pending",
                source_optimizer_sha256=source_hash,target_optimizer_sha256=tree_sha256(target_optimizer.state_dict()))


def cpu_preflight():
    """Real 96/384 expert counts at tiny dimensions; synthetic gradient priming."""
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as directory:
        spec,art,batches=proof.fixture_inputs(Path(directory),"dense",width=8,layers=1,length=4)
        spec["moe"].update(num_experts=96,top_k=2,num_shared=1,ffn_hidden=4)
        source=proof.model_for(spec,art,1234,"cpu")
        grown_spec=copy.deepcopy(spec);grown_spec["moe"]["num_experts"]=384
        target=proof.model_for(grown_spec,art,1235,"cpu")
        source_optimizer=proof.build_optimizer(source,proof.optimizer_config())
        # Populate every buffer through a real optimizer step; NOT data training.
        for index,parameter in enumerate(source.parameters()):
            parameter.grad=torch.full_like(parameter,0.001*(index+1))
        source_optimizer.step();source_optimizer.zero_grad(set_to_none=True)
        for _,inner,parameter in optimizer_members(source,source_optimizer)[0].values():
            if not inner.state.get(parameter):raise ValueError("Source state was not primed")
        state,receipt=build_expert_growth(source,target,seed=1234,perturbation_rms=0.0)
        load_expert_growth(source,target,state,receipt,seed=1234,perturbation_rms=0.0)
        target_optimizer=proof.build_optimizer(target,proof.optimizer_config())
        result=audit_current_state(source,target,source_optimizer,target_optimizer,receipt)
        options=argparse.Namespace(device="cpu",autocast="none",atol=1e-6,rtol=1e-6)
        measured=proof.measure("96_to_384_cpu_preflight",source,target,batches,options,False,
                              "growth_experts.build_expert_growth/load_expert_growth")
        result.update(torch=str(torch.__version__),seed=1234,dtype="float32",device="cpu",
                      source_spec=proof.public_spec(source.spec),grown_spec=proof.public_spec(target.spec),
                      parent_loss=measured["parent_loss"],grown_loss=measured["grown_loss"],
                      step0_change=measured["grown_loss"]-measured["parent_loss"],
                      absolute_step0_change=measured["absolute_difference"],
                      relative_step0_change=measured["relative_difference"],
                      scored_tokens=measured["scored_tokens"],
                      scope="synthetic-gradient CPU state/mapping preflight; not a trained proxy or recovery run",
                      perturbation_rms=0.0,expansion_perturbation="pending confirmation; dense upcycling recipe is already specified in #1299")
        return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--trace",type=Path,help="JSON with parent_loss and observations; no model training")
    parser.add_argument("--recovery-atol",type=float)
    parser.add_argument("--recovery-rtol",type=float)
    parser.add_argument("--criterion",choices=["first_return","at_200"])
    args=parser.parse_args()
    if args.trace:
        packet=json.loads(args.trace.read_text())
        result=evaluate_recovery_trace(packet["parent_loss"],packet["observations"],
                    atol=args.recovery_atol,rtol=args.recovery_rtol,criterion=args.criterion)
    else:
        if args.recovery_atol is not None or args.recovery_rtol is not None or args.criterion is not None:
            parser.error("Recovery options require --trace")
        result=cpu_preflight()
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_bytes((json.dumps(result,indent=2)+"\n").encode())
    print(json.dumps(result,sort_keys=True))
