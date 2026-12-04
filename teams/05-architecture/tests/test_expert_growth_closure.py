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
