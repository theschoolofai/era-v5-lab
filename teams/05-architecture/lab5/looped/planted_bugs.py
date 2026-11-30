"""Looped arms: do the checks catch the bugs a loop implementation is likely to have?

Plants one bug at a time in a throwaway copy of the scratch tree that run_checks.sh builds (the base commit with
harness_loop.patch applied and the looped checks copied into tests/), runs the checks that are meant to catch it, and
records whether any of them failed. A bug nothing catches is reported as MISSED and the script exits 1. The scratch tree
itself is never edited.

    bash lab5/looped/run_checks.sh --planted      # builds the scratch tree, runs the checks, then this script
    python lab5/looped/planted_bugs.py <scratch repo root> [results file]    # the same, on a tree you built

Run it with the repository's Python (torch and pytest installed). The results go to lab5/looped/planted_bugs_results.txt
by default, and every number in that file comes from this script's run. LOOPED_BASE_TREE (the unpatched base tree, set by
run_checks.sh) is passed to the switches-off check.

M1-M22 follow the table in the design spec (Inkling 2 loop and attention residuals); M23-M27 are bugs in the parts the
spec's prototype did not cover (config allow-list, trainer telemetry, the early-exit probe, GQA's separate K and V
inputs, the exact-key rule). A pure rescaling of a depth-mix output is not planted: n1, n2 and n_f follow every mix and
RMSNorm removes the scale, so such a bug is nearly invisible in the output and is not a useful test target.
"""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
SIBLINGS = ("04-ke2", "07-infrastructure", "08-monitoring")
SKIP = shutil.ignore_patterns("__pycache__", ".pytest_cache", "jobs", "results", "notebooks", "heldout_v1")

ARMS = "tests/looped_arms_check.py"
OFF = "tests/looped_switches_off_check.py"
RESUME = "tests/looped_resume_check.py"
MODEL = "harness/week2/model.py"
CONFIG = "harness/week2/config.py"
EVAL = "harness/week2/evaluation.py"
TRAIN = "harness/train_week2.py"


def t(path, *names):
    return [f"{path}::{n}" for n in names]


EQ, TEL, CFG, PK = ARMS + "::EquivalenceTests", ARMS + "::TelemetryTests", ARMS + "::ConfigTests", ARMS + "::PackedRowTests"
REF = EQ + "::test_open_gates_match_reference_forward"
CLOSED = EQ + "::test_closed_gates_equal_ar"
COVER = EQ + "::test_gradient_coverage_at_init_and_after_one_step"

# name: (description, [(file, old, new)], [tests that must catch it])
MUTATIONS = {
    "M1": ("Pass k >= 1 starts from the previous pass's output instead of the prelude's (a classic loop)",
           [(MODEL, "                p, keys = prelude_p, list(prelude_keys)\n", "                keys = list(prelude_keys)\n")],
           [CLOSED, REF]),
    "M2": ("Message bank includes the prelude output (keys[len(prelude_keys):])",
           [(MODEL, "keys[len(prelude_keys) + 1:]", "keys[len(prelude_keys):]")], [REF]),
    "M3": ("Message bank built after the reset to the prelude",
           [(MODEL, "                bank = torch.stack(keys[len(prelude_keys) + 1:] + [unit_rms(p, eps)], dim=-2)\n"
                    "                p, keys = prelude_p, list(prelude_keys)\n",
             "                p, keys = prelude_p, list(prelude_keys)\n"
             "                bank = torch.stack(keys[len(prelude_keys):] + [unit_rms(p, eps)], dim=-2)\n")], [REF]),
    "M4": ("Coda and output mix read pass 0's states instead of the last pass's",
           [(MODEL, "            if stats is not None and self.layer_loop is not None:\n                stats.add(f\"pass_rms",
             "            if k == 0:\n                keep = (p, list(keys))\n"
             "            if stats is not None and self.layer_loop is not None:\n                stats.add(f\"pass_rms"),
            (MODEL, "        for i in range(e, n):\n            p = self.blocks[i].forward_ar(",
             "        if self.layer_loop is not None:\n            p, keys = keep\n"
             "        for i in range(e, n):\n            p = self.blocks[i].forward_ar(")], [REF]),
    "M5": ("Forget projection left at nn.Linear's init (only the gain is zeroed)",
           [(MODEL, "        nn.init.zeros_(self.forget.weight)\n", "")], [CLOSED]),
    "M6": ("Gate's down projection also zero-initialised (a dead gate)",
           [(MODEL, "        nn.init.zeros_(self.forget.weight)\n",
             "        nn.init.zeros_(self.forget.weight)\n        nn.init.zeros_(self.down.weight)\n")], [COVER]),
    "M7": ("Gate applied after n1 instead of before",
           [(MODEL, "            u = self.attn(self.n1(xq), segments=segments, kv=(self.n1(xk), self.n1(xv)))",
             "            xq, xk, xv = (gates[c](self.n1(a), messages[c], stats, f'{index}/{c}', valid) for c in ('q', 'k', 'v'))\n"
             "            u = self.attn(xq, segments=segments, kv=(xk, xv))")], [REF]),
    "M8": ("Finished blocks stored raw instead of unit-RMS",
           [(MODEL, "            keys.append(unit_rms(p, eps))  # the finished block joins the sources",
             "            keys.append(p)")], [REF]),
    "M9": ("Softmax over channels instead of depth", [(MODEL, "softmax(dim=-2)", "softmax(dim=-1)")], [REF]),
    "M10": ("Block boundary off by one (index % block == 1)",
            [(MODEL, "        if index % block == 0:\n", "        if index % block == 1:\n")], [REF]),
    "M11": ("Partial block not widened to fp32 at the boundary (p = u)",
            [(MODEL, "            p = u.float()                  # a new block starts with this attention output, in fp32 as Inkling 2",
              "            p = u")], [ARMS + "::EquivalenceTests::test_gates_run_in_fp32_under_autocast"]),
    "M12a": ("segments not passed in passes after the first",
             [(MODEL, "                p = block.forward_ar(p, keys, valid, segments, i, S, gates, messages, stats)",
               "                p = block.forward_ar(p, keys, valid, segments if k == 0 else None, i, S, gates, messages, stats)")],
             [PK + "::test_packed_rows_do_not_leak_across_documents"]),
    "M12b": ("segments not passed to the coda",
             [(MODEL, "            p = self.blocks[i].forward_ar(p, keys, valid, segments, i, S, stats=stats)\n        out, alpha",
               "            p = self.blocks[i].forward_ar(p, keys, valid, None, i, S, stats=stats)\n        out, alpha")],
             [PK + "::test_packed_rows_do_not_leak_across_documents"]),
    "M13": ("Router bias updated once per pass instead of once per step",
            [(MODEL, "            if stats is not None and self.layer_loop is not None:\n                stats.add(f\"pass_rms",
              "            if self.training:\n                self.update_router_bias()\n"
              "            if stats is not None and self.layer_loop is not None:\n                stats.add(f\"pass_rms")],
            [TEL + "::test_router_bias_counts_every_pass_and_updates_once"]),
    "M14": ("Pooled expert load reset on every call instead of added to",
            [(MODEL, "            self.expert_load.add_((selected & active[:, None]).sum(dim=0))",
              "            self.expert_load.copy_((selected & active[:, None]).sum(dim=0))")],
            [TEL + "::test_expert_load_pooled_equals_sum_over_passes"]),
    "M15": ("Loop gates created before the blocks (shifts the random numbers)",
            [(MODEL, "        self.blocks = nn.ModuleList(Block(m, i) for i in range(m[\"n_layer\"]))\n",
              "        self.layer_loop = m.get(\"layer_loop\")\n"
              "        if self.layer_loop is not None and self.layer_loop[\"kind\"] == \"inkling\":\n"
              "            self.loop_gates = nn.ModuleList(\n"
              "                nn.ModuleDict({c: MessageGate(m[\"n_embd\"], self.layer_loop[\"gate_rank\"], m[\"norm_eps\"]) for c in (\"q\", \"k\", \"v\", \"ffn\")})\n"
              "                for _ in range(self.layer_loop[\"start\"], self.layer_loop[\"end\"])\n            )\n"
              "        self.blocks = nn.ModuleList(Block(m, i) for i in range(m[\"n_layer\"]))\n")],
            [EQ + "::test_base_weights_equal_r_at_the_same_seed"]),
    "M16": ("out_res_query created even with the switches off",
            [(MODEL, "        if self.res_block is not None:\n            self.out_res_query",
              "        if True:\n            self.out_res_query")],
            [OFF + "::SwitchesOffTests::test_switches_off_match_main_bit_for_bit",
             ARMS + "::ConfigTests::test_parameter_counts_per_arm"]),
    "M17a": ("SM scale applied only on the second visit",
             [(MODEL, "                x = block.forward_scaled(x, valid, segments, scale)",
               "                x = block.forward_scaled(x, valid, segments, scale if k else 1.0)")],
             [EQ + "::test_repeat_unrolls_to_a_deeper_r"]),
    "M17b": ("SM scale 1/P not applied", [(MODEL, "        scale = 1.0 / loop[\"passes\"]", "        scale = 1.0")],
             [EQ + "::test_repeat_unrolls_to_a_deeper_r"]),
    "M18": ("Message queries stored as one [n_core, 4, C] tensor",
            [(MODEL, "                for _ in range(self.layer_loop[\"start\"], self.layer_loop[\"end\"])\n            )\n",
              "                for _ in range(self.layer_loop[\"start\"], self.layer_loop[\"end\"])\n            )\n"
              "            self.loop_msg_query = nn.Parameter(torch.zeros(self.layer_loop[\"end\"] - self.layer_loop[\"start\"], 4, m[\"n_embd\"]))\n")],
            [CFG + "::test_new_parameters_routed_by_shape"]),
    "M19": ("The early-exit probe runs in train mode (counts router load)",
            [(EVAL, "    training = model.training\n    model.eval()\n    try:\n        x, y, _ = dataset.batch(list(range(min(windows",
              "    training = model.training\n    try:\n        x, y, _ = dataset.batch(list(range(min(windows")],
            [TEL + "::test_loop_stats_and_probe_leave_training_state_alone"]),
    "M20": ("The passes override is ignored",
            [(MODEL, "        for k in range(loop[\"passes\"] if passes is None else passes):\n            if k > 0:",
              "        for k in range(loop[\"passes\"]):\n            if k > 0:")],
            [ARMS + "::ConfigTests::test_layer_applications_per_arm", TEL + "::test_loop_stats_and_probe_leave_training_state_alone"]),
    "M21": ("layer_loop with aux_loss_weight not refused",
            [(CONFIG, "    if \"layer_loop\" in m and type(aux) in (int, float) and aux > 0:", "    if False:")],
            [CFG + "::test_validation_messages"]),
    "M22": ("A one-block core accepted", [(CONFIG, "                        elif b - a < 2 * S:", "                        elif False:")],
            [CFG + "::test_validation_messages"]),
    "M23": ("layer_loop missing from the lead-model allow-list copy (the arm silently loses its loop)",
            [(CONFIG, "            \"attn_res_block\",\n            \"layer_loop\",\n    ]:", "            \"attn_res_block\",\n    ]:")],
            [CFG + "::test_loop_arm_files_resolve_and_validate"]),
    "M24": ("The trainer never starts the loop telemetry",
            [(TRAIN, "                model.start_loop_stats()\n", "")],
            [TEL + "::test_trainer_smoke_rows_per_arm"]),
    "M25": ("The trainer never logs the early-exit probe",
            [(TRAIN, "                    row[\"loop_exit_nll\"] = exit_nll_by_pass(model, val, device, amp)\n",
              "                    pass\n")],
            [TEL + "::test_trainer_smoke_rows_per_arm"]),
    "M26": ("GQA ignores the separate K and V inputs of the looped passes",
            [(MODEL, "        xk, xv = (x, x) if kv is None else kv\n", "        xk, xv = (x, x)\n")],
            [EQ + "::test_gqa_takes_separate_k_and_v_inputs"]),
    "M27": ("Unknown layer_loop keys accepted (exact-key rule dropped)",
            [(CONFIG, "            if sorted(loop) != sorted(keys):", "            if False:")],
            [CFG + "::test_validation_messages"]),
}


def copy_tree(source, dest):
    for name in ("05-architecture", *SIBLINGS):
        shutil.copytree(source / "teams" / name, dest / "teams" / name, ignore=SKIP)
    (dest / "teams" / "05-architecture" / "heldout_v1").mkdir(exist_ok=True)


def pytest(root, tests):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rfE", *["teams/05-architecture/" + x for x in tests]]
    out = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True)
    failed = [token for line in out.stdout.splitlines() if line.startswith(("FAILED", "SUBFAILED", "ERROR"))
              for token in line.split() if "::" in token][:]
    summary = out.stdout.strip().splitlines()[-1] if out.stdout.strip() else out.stderr.strip().splitlines()[-1]
    return out.returncode, failed, summary


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: planted_bugs.py <scratch repo root> [results file]")
    source = Path(sys.argv[1]).resolve()
    dest = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "planted_bugs_results.txt"
    lines, missed = [], []
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        copy_tree(source, root)
        everything = [ARMS, OFF, RESUME]
        code, failed, summary = pytest(root, everything)
        lines.append(f"unmodified copy, tests {', '.join(p.split('/')[-1] for p in everything)}: {summary}")
        if code:
            print("\n".join(lines), file=sys.stderr)
            raise SystemExit("the unmodified copy does not pass; fix that first: " + str(failed))
        for name, (description, edits, tests) in MUTATIONS.items():
            originals = {}
            for path, old, new in edits:
                file = root / "teams" / "05-architecture" / path
                originals.setdefault(path, file.read_text())
                text = file.read_text()
                if text.count(old) != 1:
                    raise SystemExit(f"{name}: the text to replace appears {text.count(old)} times in {path}: {old[:60]!r}")
                file.write_text(text.replace(old, new))
            try:
                code, failed, summary = pytest(root, tests)
            finally:
                for path, text in originals.items():
                    (root / "teams" / "05-architecture" / path).write_text(text)
            caught = code != 0 and bool(failed)
            if not caught:
                missed.append(name)
            short = ", ".join(sorted({f.split("::", 1)[1].split("[")[0] for f in failed}))
            lines.append(f"{'CAUGHT' if caught else 'MISSED'} {name}: {description}\n"
                         f"        run: {len(tests)} test(s); result: {summary}\n"
                         f"        failing: {short or 'none'}")
        code, failed, summary = pytest(root, everything)
        lines.append(f"unmodified copy again after the last restore: {summary}")
    total = len(MUTATIONS)
    lines.append(f"{total - len(missed)}/{total} planted bugs caught" + (f"; MISSED: {', '.join(missed)}" if missed else ""))
    dest.write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines))
    raise SystemExit(1 if missed else 0)


if __name__ == "__main__":
    main()
