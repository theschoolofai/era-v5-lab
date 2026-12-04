"""Closure preflight uses real lab conversion/migration, no mocked optimizer."""
import copy
import importlib.util
from pathlib import Path
import pytest

TEAM=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("expert_closure",TEAM/"lab5/readiness_r2/expert_closure.py")
proof=importlib.util.module_from_spec(spec);spec.loader.exec_module(proof)


def test_real_96_to_384_mapping_and_current_state_gap():
    result=proof.cpu_preflight()
    assert result["mapping"]["source_experts"]==96
    assert result["mapping"]["target_experts"]==384
    assert result["mapping"]["children_per_parent"]==4
    assert result["mapping"]["mapped_expert_matrices"]==384*3
    assert result["unchanged_state_copies"]>0
    assert result["expanded_expert_state_resets"]==384*3
    assert result["router_state_resets"]==1
    assert result["source_optimizer_unchanged"]
    assert not result["production_carry_verified"]
    print("96 -> 384: 1152 expert matrices mapped; unchanged buffers copied exactly; 1152 expert + 1 router states reset. Production carry NOT verified.")


@pytest.mark.parametrize("kind",["wrong_parent","missing_role","duplicate_role"])
def test_mapping_audit_rejects_bad_receipt(kind):
    entries=[dict(target_key=f"blocks.0.moe.experts.{child}.{role}.weight",
                  source_key=f"blocks.0.moe.experts.{child%96}.{role}.weight")
             for child in range(384) for role in ("gate","up","down")]
    receipt=dict(parent_map=list(range(96))*4,entries=entries)
    if kind=="wrong_parent":receipt["entries"][0]["source_key"]="blocks.0.moe.experts.1.gate.weight"
    elif kind=="missing_role":receipt["entries"].pop()
    else:receipt["entries"].append(copy.deepcopy(receipt["entries"][0]))
    with pytest.raises(ValueError):proof.audit_mapping(receipt)



def test_declared_router_and_batched_expert_state_mapping():
    import torch
    for shape in [(96,2),(96,2,3)]:
        source={"buf":torch.arange(torch.tensor(shape).prod()).reshape(shape).float()}
        rows=list(range(96))*4
        target={"buf":source["buf"][rows].clone()}
        assert proof.verify_copied_state(source,target,row_map=rows)["row_mapping_supplied"]
        target["buf"][-1].add_(1)
        with pytest.raises(ValueError):proof.verify_copied_state(source,target,row_map=rows)


def test_declared_adam_moments_keep_counter_and_explicit_scales():
    import torch
    source={"step":torch.tensor(7.),"exp_avg":torch.arange(6.).reshape(3,2),"exp_avg_sq":torch.ones(3,2)}
    rows=list(range(3))*4
    target={"step":source["step"].clone(),"exp_avg":source["exp_avg"][rows]*0.5,"exp_avg_sq":source["exp_avg_sq"][rows]*0.25}
    # Test-only policy, not a production scaling recommendation.
    proof.verify_copied_state(source,target,row_map=rows,scales={"exp_avg":0.5,"exp_avg_sq":0.25})
    target["step"].zero_()
    with pytest.raises(ValueError):proof.verify_copied_state(source,target,row_map=rows,scales={"exp_avg":0.5,"exp_avg_sq":0.25})


def test_carry_rejects_empty_state_alias_and_wrong_dtype():
    import torch
    with pytest.raises(ValueError):proof.verify_copied_state({},{})
    source={"buf":torch.arange(6.).reshape(3,2)}
    with pytest.raises(ValueError):proof.verify_copied_state(source,source)
    with pytest.raises(ValueError):proof.verify_copied_state(source,{"buf":source["buf"].double()})
    with pytest.raises(ValueError):proof.verify_copied_state(source,{"buf":source["buf"].clone()},row_map=[-1])
    negative={"step":torch.tensor(-1.)}
    with pytest.raises(ValueError):proof.verify_copied_state(negative,{"step":negative["step"].clone()})
    adam={"step":torch.tensor(1.),"exp_avg":torch.zeros(2),"exp_avg_sq":torch.zeros(2)}
    crossed={key:value.clone() for key,value in adam.items()};crossed["exp_avg"]=adam["exp_avg_sq"]
    with pytest.raises(ValueError):proof.verify_copied_state(adam,crossed)


def test_pending_gate_never_becomes_implicit_acceptance():
    trace=[(0,2.1)]+[(step,1.99 if step==1 else 2.2) for step in range(1,201)]
    pending=proof.evaluate_recovery_trace(2.,trace)
    assert pending["first_return_step"]==1
    assert not pending["end_within_threshold"]
    assert pending["gate_pass"] is None and not pending["tolerance_supplied"]
    first=proof.evaluate_recovery_trace(2.,trace,atol=0.,rtol=0.,criterion="first_return")
    end=proof.evaluate_recovery_trace(2.,trace,atol=0.,rtol=0.,criterion="at_200")
    assert first["gate_pass"] and not end["gate_pass"]


def test_missing_endpoint_and_bad_config_do_not_pass():
    assert proof.evaluate_recovery_trace(2.,[(0,2.1),(199,1.9)],atol=0.,rtol=0.,criterion="first_return")["gate_pass"] is None
    sparse=proof.evaluate_recovery_trace(2.,[(0,2.1),(1,1.99),(200,2.2)],atol=0.,rtol=0.,criterion="first_return")
    assert sparse["endpoint_present"] and not sparse["full_200_trace"] and sparse["gate_pass"] is None
    with pytest.raises(ValueError):proof.evaluate_recovery_trace(2.,[(0,2.)],atol=0.)
    with pytest.raises(ValueError):proof.evaluate_recovery_trace(2.,[(0,2.)],criterion="best")
    with pytest.raises(ValueError):proof.evaluate_recovery_trace(2.,[(0,2.),(200,float("nan"))])
