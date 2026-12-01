"""Partition one traced step on the launching thread, and correlate CUDA events to ops."""
from collections import Counter
import heapq


def classify(name, ancestors):
    low = name.lower()
    if "task7.transfer" in ancestors or "memcpy" in low:
        return "transfer"
    if "task7.optimizer" in ancestors:
        return "optimizer"
    if "task7.attention" in ancestors or "attention" in low:
        return "attention"
    if any(k in low for k in ("cross_entropy", "log_softmax", "nll_loss")):
        return "loss"
    if any(k in low for k in ("::mm", "::bmm", "::addmm", "::matmul", "::linear", "::einsum")):
        return "matrix_multiply"
    if any(k in low for k in ("::mul", "::div", "::add", "::sub", "::sqrt", "::rsqrt", "::sigmoid",
                              "::silu", "::pow", "::cos", "::sin", "::lerp", "::neg", "::exp")):
        return "elementwise"
    return "other"


def union_length(intervals):
    total = 0
    end = float("-inf")
    for a, b in sorted(intervals):
        total += max(0, b - max(end, a))
        end = max(end, b)
    return total


def summarize(doc, device):
    events = [e for e in doc["traceEvents"] if e.get("ph") == "X" and e.get("dur", 0) > 0]
    root = next(e for e in events if e["name"] == "task7.step")
    start, end = root["ts"], root["ts"] + root["dur"]
    ops = sorted((e for e in events if e["tid"] == root["tid"] and e["pid"] == root["pid"]
                  and start <= e["ts"] and e["ts"] + e["dur"] <= end
                  and e.get("cat") in ("cpu_op", "user_annotation", "cuda_runtime", "cuda_driver")),
                 key=lambda e: (e["ts"], -e["dur"]))
    heap, edges, stack, external, correlation = [], [], [], {}, {}
    for i, op in enumerate(ops):
        a, b = op["ts"], op["ts"] + op["dur"]
        while stack and stack[-1][0] <= a:
            stack.pop()
        ancestors = [name for stop, name, _ in stack if b <= stop + 0.01]
        group = classify(op["name"], ancestors + [op["name"]])
        if op["cat"] in ("cuda_runtime", "cuda_driver") and stack:
            group = stack[-1][2]
            correlation[op.get("args", {}).get("correlation")] = group
        ext = op.get("args", {}).get("External id")
        if ext is not None:
            external[ext] = group
        stack.append((b, op["name"], group))
        edges.append((a, -i, b, group))
    host = Counter()
    times = sorted({start, end} | {v for a, _, b, _ in edges for v in (a, b)})
    edges.sort()
    pos = 0
    for a, b in zip(times, times[1:]):
        while pos < len(edges) and edges[pos][0] <= a:
            _, priority, stop, label = edges[pos]
            heapq.heappush(heap, (priority, stop, label))
            pos += 1
        while heap and heap[0][1] <= a:
            heapq.heappop(heap)
        host[heap[0][2] if heap else "other"] += b - a
    result = {"traced_wall_ms": root["dur"] / 1000,
              "host_exclusive_ms": {k: v / 1000 for k, v in host.items()},
              "optimizer_host_wall_share": host["optimizer"] / root["dur"],
              "inter_gpu_transfer": "unmeasured (one device)"}
    if device == "cuda":
        busy, durations = [], Counter()
        for e in events:
            cat = e.get("cat", "").lower()
            if cat not in ("kernel", "gpu_memcpy", "gpu_memset"):
                continue
            a, b = max(start, e["ts"]), min(end, e["ts"] + e["dur"])
            if b <= a:
                continue
            args = e.get("args", {})
            label = correlation.get(args.get("correlation"), external.get(args.get("External id"), "other"))
            if cat == "gpu_memcpy":
                label = "transfer"
            durations[label] += b - a
            busy.append((a, b))
        result["device_activity_captured"] = bool(busy)
        if busy:
            result["gpu_summed_activity_ms"] = {k: v / 1000 for k, v in durations.items()}
            result["gpu_activity_gap_ms"] = (root["dur"] - union_length(busy)) / 1000
            result["optimizer_gpu_activity_share"] = durations["optimizer"] / sum(durations.values())
    # Attribute asynchronous kernels by their CPU launch, even if they start after the CPU range.
    # Merge intervals so concurrent streams cannot double count the numerator.
    for key in ("kas_head_forward", "token_nll_forward"):
        ranges = [op for op in ops if op["name"] == "task7." + key]
        stat = {"host_range_ms": sum(op["dur"] for op in ranges) / 1000 if ranges else None,
                "gpu_kernel_active_ms": None, "pct_of_traced_step_wall": None,
                "attributed_kernels": 0}
        if device == "cuda" and ranges:
            inner = [op for op in ops if any(r["ts"] <= op["ts"] and
                     op["ts"] + op["dur"] <= r["ts"] + r["dur"] + 0.01 for r in ranges)]
            ids = {op.get("args", {}).get("External id") for op in inner} - {None, 0, -1}
            launches = {op.get("args", {}).get("correlation") for op in inner
                        if op.get("cat") in ("cuda_runtime", "cuda_driver")} - {None, 0, -1}
            intervals = []
            for event in events:
                tags = event.get("args", {})
                if event.get("cat") != "kernel" or not (
                        tags.get("correlation") in launches or tags.get("External id") in ids):
                    continue
                a, b = max(start, event["ts"]), min(end, event["ts"] + event["dur"])
                if b > a:
                    intervals.append((a, b))
            if intervals:
                active = union_length(intervals)
                stat.update(gpu_kernel_active_ms=active / 1000,
                            pct_of_traced_step_wall=100 * active / root["dur"],
                            attributed_kernels=len(intervals))
        result[key] = stat
    return result
