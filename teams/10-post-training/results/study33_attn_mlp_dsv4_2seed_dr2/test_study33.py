import pytest
import verify_study33 as study


def test_attention_ranking_alone_does_not_enable_attention():
    rows, dose = study.check(study.load())
    assert study.decisions(rows) == (False, False, False, True)
    assert dose == pytest.approx(0.276824, abs=1e-6)


def test_cannot_hide_a_slice_failure_by_editing_the_count():
    data = study.load()
    data["arms"]["AttnHeadwise_MLP_4e3_5pct_s4242"]["checkpoints"][0][
        "slices_over_0.05"
    ] = 1
    with pytest.raises(ValueError, match="slice counts"):
        study.check(data)


def test_one_seed_cannot_promote_pinning():
    rows, _ = study.check(study.load())
    _, control, pin, _, _ = rows.values()
    for k, p in zip(control, pin):
        p["eval_nll"] = k["eval_nll"] - 0.005
        p["max_slice"] = k["max_slice"]
        p["base_probe_kl_nats"] = k["base_probe_kl_nats"]
    assert study.decisions(rows)[0]
    pin[1]["eval_nll"] = control[1]["eval_nll"]
    assert not study.decisions(rows)[0]


def test_cannot_relabel_the_historical_prefix_as_the_configured_eos():
    for field in ("replay_stats", "probe_stats"):
        data = study.load()
        data[field]["eos_id"] = 130822
        with pytest.raises(ValueError, match="historical prefix"):
            study.check(data)


def test_historical_listing_is_complete_and_keeps_the_measured_prefix():
    import hashlib
    from pathlib import Path

    text = Path(__file__).with_name("historical_runner.md").read_text()
    code = text.split("```python\n")[1].split("```")[0]
    assert (
        hashlib.sha256(code.encode()).hexdigest()
        == "234914a081107c0d27060dc27eee1168ca88250db67699f74f00ddc18afa00eb"
    )
    assert 'tok.token_to_id("<|end_of_text|>")' in code
    compile(code, "study_s33.py", "exec")
