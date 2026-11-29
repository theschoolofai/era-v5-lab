"""python mutants.py  (writes mutants.txt here; about a minute)

Plants one bug at a time in a temporary copy of teams/05-architecture and runs tests/test_router_exact_rows.py on it.
Every bug must make at least one test fail. The repository itself is never changed.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TEAM = Path(__file__).resolve().parents[4]
OPT, MODEL, CONF = "harness/week2/optim.py", "harness/week2/model.py", "harness/week2/config.py"
BUGS = [
    (MODEL, "if self.gate_over_chosen:\n            gates = logits.gather(-1, choice).softmax(-1)",
     "if False:\n            gates = logits.gather(-1, choice).softmax(-1)", "gate_over_chosen ignored"),
    (OPT, "        return G.ne(0).any(dim=-1, keepdim=True)",
     "        return G.float().norm(dim=-1, keepdim=True) > 1e-6 * G.float().norm(dim=-1, keepdim=True).amax(dim=1, keepdim=True)",
     "exact uses A7's threshold"),
    (OPT, "        return G.ne(0).any(dim=-1, keepdim=True)", "        return G.float().norm(dim=-1, keepdim=True) > 0",
     "exact uses norm > 0 (tiny rows underflow)"),
    (OPT, "        return G.ne(0).any(dim=-1, keepdim=True)", "        return torch.ones_like(G[..., :1], dtype=torch.bool)",
     "exact masks nothing"),
    (OPT, "U = zeropower_batched(gs * live, group[\"ns_steps\"]) * live",
     "U = zeropower_batched(gs, group[\"ns_steps\"]) * live", "stale momentum reaches Newton-Schulz"),
    (OPT, "B = torch.where(live, B.lerp(G, 1 - group[\"momentum\"]), B)",
     "B = B.lerp(G, 1 - group[\"momentum\"])", "idle rows' momentum decays"),
    (OPT, "row_mask_params=router_rows(named) if o.get(\"mask_idle_rows\") == \"exact\" else None",
     "row_mask_params=None", "exact masks every matrix"),
    (OPT, "masked = bool(self.mask_idle_rows) and (self._row_mask_ids is None or id(p) in self._row_mask_ids)",
     "masked = bool(self.mask_idle_rows)", "router list ignored"),
    (OPT, "self.mask_idle_rows = \"exact\" if mask_idle_rows == \"exact\" else bool(mask_idle_rows)",
     "self.mask_idle_rows = bool(mask_idle_rows)", "exact collapsed to A7"),
    (CONF, "    if o.get(\"mask_idle_rows\") == \"exact\" and goc is not True:", "    if False:",
     "no gate_over_chosen requirement"),
    (CONF, "    if o.get(\"mask_idle_rows\") == \"exact\" and o.get(\"skip_zero_grad\") is not True:", "    if False:",
     "no skip_zero_grad requirement"),
    (CONF, "    if o.get(\"mask_idle_rows\") == \"exact\" and o.get(\"router_on_muon\", True) is not True:", "    if False:",
     "no router-on-Muon requirement"),
]

lines = []
with tempfile.TemporaryDirectory() as tmp:
    for path, old, new, name in BUGS:
        work = Path(tmp) / "team"
        shutil.rmtree(work, ignore_errors=True)
        shutil.copytree(TEAM, work, ignore=shutil.ignore_patterns("__pycache__", "jobs", "lab5", "results", "notebooks"))
        src = (work / path).read_text()
        assert src.count(old) == 1, name
        (work / path).write_text(src.replace(old, new))
        r = subprocess.run([sys.executable, "-m", "pytest", "tests/test_router_exact_rows.py", "-q", "-p", "no:cacheprovider"],
                           cwd=work, capture_output=True, text=True, env={"PYTHONDONTWRITEBYTECODE": "1", "PATH": ""})
        last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr.strip()[-200:]
        lines.append(f"{'CAUGHT' if r.returncode else 'MISSED'}  {name}  ({last})")
        print(lines[-1], flush=True)
Path(__file__).with_name("mutants.txt").write_text("\n".join(lines) + "\n")
