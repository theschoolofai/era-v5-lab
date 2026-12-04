"""96-to-384 closure preflight: audit existing behavior, not approved carry.

No production carry policy, proxy shape or recovery tolerance is invented here.
"""
import argparse
import copy
import json
import re
import sys
import tempfile
from pathlib import Path

TEAM=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.insert(0,str(TEAM/"harness"))
import torch
import check_step0 as proof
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
            if not source_state or tree_sha256(source_state)!=tree_sha256(target_state):
                raise ValueError("Unchanged state was not carried exactly")
            for name,value in source_state.items():
                if value.data_ptr()==target_state[name].data_ptr():
                    raise ValueError("Copied optimizer tensors alias the source")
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
    args=parser.parse_args()
    result=cpu_preflight()
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_bytes((json.dumps(result,indent=2)+"\n").encode())
    print(json.dumps(result,sort_keys=True))
