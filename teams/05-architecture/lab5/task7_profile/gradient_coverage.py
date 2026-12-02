"""Untimed Rule 6 audit. Inspect gradients immediately after one scored backward."""
import re
import torch

EXPERT = re.compile(r"blocks\.(\d+)\.moe\.experts\.(\d+)\.(gate|up|down)\.weight")


def inspect_gradients(model, loads):
    report = dict(trainable=[], none=[], all_zero=[], nonfinite=[], exceptions={},
                  unexplained=[], routed_scored_tokens_per_layer=loads)
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        report["trainable"].append(name)
        if p.grad is None:
            kind = "none"
        elif not bool(torch.isfinite(p.grad).all()):
            report["nonfinite"].append(name)
            continue
        elif torch.count_nonzero(p.grad).item() == 0:
            kind = "all_zero"
        else:
            continue
        report[kind].append(name)
        expert = EXPERT.fullmatch(name)
        if kind == "all_zero" and expert and loads[int(expert[1])][int(expert[2])] == 0:
            reason = f"Layer {expert[1]}, expert {expert[2]} received zero scored tokens in this forward pass."
        else:
            reason = "Unexplained; inspect this parameter before using the result."
            report["unexplained"].append(name)
        report["exceptions"][name] = reason
    return report


def compare_lists(base, arm):
    differences = {}
    for kind in ("trainable", "none", "all_zero"):
        a, b = set(base[kind]), set(arm[kind])
        differences[kind] = dict(added=sorted(b-a), removed=sorted(a-b))
    same = all(not d["added"] and not d["removed"] for d in differences.values())
    passed = same and all(not r["nonfinite"] and not r["unexplained"] for r in (base, arm))
    return dict(differences=differences, passed=passed)


def audit(build_arm, inp, seed, device, arms, seed_all):
    from train_week2 import scored_ntp_loss
    x, y, count = inp
    x, y = x.to(device), y.to(device)
    reports, checks = {}, {}
    for arm in arms:
        model, opt = build_arm(arm, seed)
        seed_all(seed + 20)
        opt.zero_grad(set_to_none=True)
        model.clear_router_bias_load()
        model.start_expert_load()
        loss = scored_ntp_loss(model, x, y) / count
        loss.backward()
        loads = model.finish_expert_load()
        report = inspect_gradients(model, loads)
        report["scored_tokens"] = count
        report["loss"] = float(loss.detach()) if bool(torch.isfinite(loss)) else None
        reports[arm] = report
        checks[arm] = compare_lists(reports["baseline"], report)
        checks[arm]["passed"] &= report["loss"] is not None and reports["baseline"]["loss"] is not None
        del loss, model, opt
    return dict(arms=reports, versus_baseline=checks, passed=all(c["passed"] for c in checks.values()))
