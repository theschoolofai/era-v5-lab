"""Run the same tiny rollout, replay, optimizer and evaluation against either driver."""
import hashlib
from statistics import median
import time

from muon_learner_s24 import tensor_group_sha256
from train_s24 import ARM_CONFIGS, ARMS, SCHEME, MuonLearner, Quantizer, evaluate, make_policy, train_step


class Scorer:
    def score(self, ids, texts):
        return [
            (int(i % 4 == 0), "pass" if i % 4 == 0 else "wrong", True)
            for i, _ in enumerate(zip(ids, texts, strict=True))
        ]


def run():
    model, tokenizer, routers = make_policy(None, dry=True)
    tokenizer.batch_decode = lambda rows, **kwargs: [tokenizer.decode(row, **kwargs) for row in rows]
    learner, quantizer = MuonLearner(model), Quantizer(model)
    quantizer.prepare(SCHEME)
    data = [("a", [2, 3, 4]), ("b", [8, 9])]
    score = Scorer()
    report, weights = [], []
    start = time.perf_counter()
    for arm in ARMS:
        learner.configure(**ARM_CONFIGS[arm])
        if arm != "Base":
            step = train_step(model, routers, tokenizer, score, learner, quantizer, data, 1, horizon=8)
            assert step["mixed_groups"] == 2 and step["optimizer_updates"] == 2
            assert step["teacher_route_flip_rate"] == 0
        ev = evaluate(model, routers, tokenizer, score, quantizer, data, max_new=8)
        assert ev["problems"] == 2 and ev["samples"] == 8 and ev["success_counts"] == [1, 1]
        diag = learner.displacement_and_freeze_report()
        assert diag["frozen_routed_sha256"]["pass"] and diag["frozen_shared_sha256"]["pass"]
        report.append((arm, diag["nonzero_delta_matrices"], ev["success_counts"]))
        weights.append(tensor_group_sha256(list(zip(learner.active_names, learner.masters, strict=True))))
    elapsed = time.perf_counter() - start
    digest = hashlib.sha256(repr((report, weights)).encode()).hexdigest()
    return elapsed, digest, report


if __name__ == "__main__":
    runs = [run() for _ in range(6)]
    assert len({digest for _, digest, _ in runs}) == 1
    print(
        f"STUDY_24_TINY_PASS median_ms={median(elapsed for elapsed, _, _ in runs[1:]) * 1000:.2f} "
        f"sha256={runs[0][1]} report={runs[0][2]}"
    )
