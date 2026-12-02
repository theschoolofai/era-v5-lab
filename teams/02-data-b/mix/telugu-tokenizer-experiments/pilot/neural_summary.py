from pathlib import Path
import json
import sys
import numpy as np

folder=Path(__file__).resolve().parent
name=sys.argv[1]
rows=json.loads((folder/"neural-test.json").read_bytes())
b=np.asarray([row["block"] for row in rows])
blocks={int(k):np.flatnonzero(b==k) for k in np.unique(b)}
rng=np.random.default_rng(516)
sample=np.concatenate([rng.choice(i,(5000,len(i))) for i in blocks.values()],axis=1)
report={}
for seed in (1010,2026):
    a,c=[json.loads((folder/f"neural-{tag}-{seed}.json").read_bytes()) for tag in ("frozen",name)]
    for k in ("train_doc_ids","parameters","segment_sha256","test_sha256","test_doc_bytes","train_bytes","vocab"):
        assert a[k]==c[k],k
    base,cand=[r["checkpoints"][-1] for r in (a,c)]
    loss=np.asarray(cand["test_doc_bits"])-np.asarray(base["test_doc_bits"])
    counts=np.asarray(a["test_doc_bytes"])
    report[seed]={"frozen_bpb":base["bpb"],"candidate_bpb":cand["bpb"],"delta":float(loss.sum()/counts.sum()),
                  "ci95":np.quantile(loss[sample].sum(axis=1)/counts[sample].sum(axis=1),[.025,.975]).tolist(),
                  "block_delta":{k:float(loss[i].sum()/counts[i].sum()) for k,i in blocks.items()},
                  "train_targets":[base["train_targets"],cand["train_targets"]]}
(folder/f"neural-summary-{name}.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report,indent=2))
