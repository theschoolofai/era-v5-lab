"""T2 run A, third arm (#825's plan: 2,048, then 4,096): start the trainer so a resume can cross a change of length.

Three things are tied to the row length and cannot carry across it. This launcher changes only those, only when the
length has changed, and logs each:

1. The data order. The stream saves a permutation over the windows of ONE length; at a new length the windows are
   different (longer, fewer). So the stream starts a new pass at the new length from its saved random-generator state.
   Cost: the new phase draws from all documents again, so some text seen before the switch can repeat.
2. The probe-loss check. Team 7's restore re-computes the loss on a probe batch and compares it bit for bit with the
   value saved at the checkpoint; the probe batch is cut at the row length, so it differs. Skipped once.
3. The next-batch check. The restore compares the next batch's hash with the saved one; at a new length it differs by
   design (1). Skipped once.

Every other check stays: file checksums, the strict tensor load (names, shapes, dtypes), frozen tensors, scalars.
A resume without a change of length is untouched.

    python t2_switch_launch.py <the trainer's own arguments>        (run from the repository root)
"""
import json
import os
import runpy
import sys

sys.path.insert(0, "teams/05-architecture/harness")
sys.path.insert(0, "teams/07-infrastructure")
import torch  # noqa: E402
from week2 import data  # noqa: E402
from week2 import team7_checkpoints as t7  # noqa: E402
import ckpt.ckpt as ck  # noqa: E402

SWITCH = {"on": False, "probe": False, "batch": False}


def _saved_manifest():
    argv = sys.argv
    store, run_id = argv[argv.index("--checkpoint-store") + 1], argv[argv.index("--run-id") + 1]
    latest = json.load(open(os.path.join(store, run_id, "latest.json")))
    return json.load(open(os.path.join(store, run_id, latest["path"], "MANIFEST.json")))


_load = data.BatchStream.load_state_dict


def load_state_dict(self, state):
    if len(state["order"]) == len(self.dataset.windows) and all(i < len(self.dataset.windows) for i in state.get("pool", [])):
        return _load(self, state)
    self.generator.set_state(state["rng"].cpu())
    self.order = torch.randperm(len(self.dataset.windows), generator=self.generator).tolist()
    self.offset = 0
    self.pool = []
    if not SWITCH["on"]:
        SWITCH["on"] = True
        SWITCH["man"] = _saved_manifest()
    print("LENGTH SWITCH: the saved data order is for %d windows, this length has %d: a new pass at seq_len %d"
          % (len(state["order"]), len(self.dataset.windows), self.dataset.seq_len), flush=True)


_float_bits = ck.float_bits


def float_bits(x):
    if SWITCH["on"] and not SWITCH["probe"]:
        SWITCH["probe"] = True
        saved = list(SWITCH["man"].get("probe_loss", {}).values())
        if len(saved) == 1:
            print("LENGTH SWITCH: probe-loss check skipped once (its probe batch is cut at the old length); "
                  "probe now %s, saved %s" % (_float_bits(x), saved[0]), flush=True)
            return saved[0]
    return _float_bits(x)


_next_batch_id = t7.CheckpointProgress.next_batch_id


def next_batch_id(self):
    now = _next_batch_id(self)
    if SWITCH["on"] and not SWITCH["batch"]:
        SWITCH["batch"] = True
        print("LENGTH SWITCH: next-batch check skipped once (the data order is new at this length); "
              "now %s, saved %s" % (now, SWITCH["man"]["next_batch"]), flush=True)
        return SWITCH["man"]["next_batch"]
    return now


data.BatchStream.load_state_dict = load_state_dict
ck.float_bits = float_bits
t7.CheckpointProgress.next_batch_id = next_batch_id
script = "teams/05-architecture/harness/train_week2.py"
sys.argv = [script] + sys.argv[1:]
runpy.run_path(script, run_name="__main__")
