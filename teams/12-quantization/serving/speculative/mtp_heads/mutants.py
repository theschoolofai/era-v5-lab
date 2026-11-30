"""Plant one bug at a time in a copy of mtp_heads.py and check that test_mtp_heads.py fails.

python mutants.py .   (from this folder; writes mutants.txt)"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
SRC = Path(sys.argv[1])
MUT = [
    ("no cache crop on reject", "            out.past_key_values.crop(-1)\n", ""),
    ("wrong hidden state after accept", "h, x1 = hs[:, 1:2], g[1].view(1, 1)", "h, x1 = hs[:, 0:1], g[1].view(1, 1)"),
    ("wrong hidden state after reject", "h, x1 = hs[:, 0:1], g[0].view(1, 1)", "h, x1 = hs[:, 1:2], g[0].view(1, 1)"),
    ("teacher-forced target t+1", "return head(h[:, :-2], ids[:, 1:-1]), ids[:, 2:], h", "return head(h[:, :-2], ids[:, 1:-1]), ids[:, 1:-1], h"),
    ("head sees token t, not t+1", "return head(h[:, :-2], ids[:, 1:-1]), ids[:, 2:], h", "return head(h[:, :-2], ids[:, :-2]), ids[:, 2:], h"),
    ("accept compares the wrong row", "if g[0].item() == d.item():", "if g[1].item() == d.item():"),
    ("bonus token dropped", "toks += [d.item(), g[1].item()]", "toks += [d.item()]"),
    ("accepted not counted", "            accepted += 1\n", ""),
    ("head B block not identity at start", "nn.init.zeros_(self.down.weight)", "pass"),
    ("head B embedding half of W_p not zero at start", "self.proj.weight.zero_()", "self.proj.weight.normal_()"),
    ("head B ignores the next token", "e = self.embed(next_ids).float()", "e = self.embed(next_ids * 0).float()"),
    ("eval loads into a throwaway head", "missing = head.load_state_dict(", "missing = make_head(ck['arm'], base).to(dev).load_state_dict("),
    ("tokens per forward miscounted", '"tokens_per_forward": prompts * (new_tokens - 1) / fw', '"tokens_per_forward": prompts * new_tokens / fw'),
    ("checking-step ratio inverted", '"check_step_vs_plain_step": (t_spec / fw) / (t_plain / (prompts * (new_tokens - 1)))', '"check_step_vs_plain_step": (t_plain / fw) / (t_spec / (prompts * (new_tokens - 1)))'),
    ("speed-up inverted", '"speedup": t_plain / t_spec,', '"speedup": t_spec / t_plain,'),
    ("first difference compares plain with plain", 'enumerate(zip(r["plain"], r["spec"]))', 'enumerate(zip(r["plain"], r["plain"]))'),
    ("base-greedy agreement misaligned", "hit_g += (draft == greedy[:, 1:]).sum().item()", "hit_g += (draft == greedy[:, :-1]).sum().item()"),
    ("head A never trains", "self.W = nn.Parameter(base.lm_head.weight.detach().float().clone())", "self.W = nn.Parameter(base.lm_head.weight.detach().float().clone(), requires_grad=False)"),
    ("checkpoint saves without the trained block", 'items() if not k.startswith(("embed.", "head."))}', 'items() if k.startswith(("embed.", "head."))}'),
]
py = sys.executable
lines = []
for name, old, new in MUT:
    d = Path(tempfile.mkdtemp())
    src = (SRC / "mtp_heads.py").read_text()
    assert src.count(old) >= 1, name
    (d / "mtp_heads.py").write_text(src.replace(old, new, 1))
    shutil.copy(SRC / "test_mtp_heads.py", d)
    r = subprocess.run([py, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "test_mtp_heads.py"], cwd=d, capture_output=True, text=True,
                       env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    lines.append(("caught  " if r.returncode else "MISSED  ") + name)
    print(lines[-1], flush=True)
    shutil.rmtree(d)
(SRC / "mutants.txt").write_text("\n".join(lines) + "\n")
