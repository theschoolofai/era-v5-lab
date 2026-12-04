"""Print an evaluation file's sha256 and the scored held-out tokens per arm.

Each segment is scored on all of its stored ids (BOS is input only), so the scored token count of
an arm is the sum of its id-list lengths. Run it on eval.json from the notebook 01 output
(experiment 1) or from either arm folder of the notebook 05 output (experiment 2):

    python3 count_eval_tokens.py /path/to/eval.json
"""
from hashlib import sha256
from pathlib import Path
import json
import sys

path = Path(sys.argv[1])
data = path.read_bytes()
evaluation = json.loads(data)
arms = sorted(evaluation["segments"][0]["ids"])
print(f"sha256 {sha256(data).hexdigest()}")
print(f"documents {len(evaluation['documents'])}, segments {len(evaluation['segments'])}, "
      f"bytes {sum(s['bytes'] for s in evaluation['segments']):,}")
counts = {arm: sum(len(s["ids"][arm]) for s in evaluation["segments"]) for arm in arms}
for arm in arms:
    print(f"{arm}: {counts[arm]:,} scored tokens")
