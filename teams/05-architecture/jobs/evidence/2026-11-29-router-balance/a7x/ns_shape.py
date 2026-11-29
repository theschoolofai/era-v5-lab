"""python ns_shape.py > ns_shape.jsonl

Newton-Schulz on a matrix with one near-zero row: is that row scaled up to full size? Wide vs tall."""
import json, sys
from pathlib import Path
import torch
HARNESS = Path(__file__).resolve().parents[4] / "harness"   # teams/05-architecture/harness
sys.path.insert(0, str(HARNESS))
from week2.optim import zeropower_via_newtonschulz5 as ns
torch.manual_seed(0)
for name, (r, c) in {"router-like wide 16x512": (16, 512), "expert down wide 512x768": (512, 768),
                     "expert gate tall 768x512": (768, 512), "tok_u-like tall 4096x64": (4096, 64)}.items():
    G = torch.randn(r, c)
    for tiny in (1e-8, 1e-3):
        H = G.clone(); H[0] *= tiny
        U = ns(H).float()
        norms = U.norm(dim=1)
        print(json.dumps({"matrix": name, "row0_scaled_by": tiny,
                          "row0_out_over_median_out": round((norms[0] / norms[1:].median()).item(), 6)}))
