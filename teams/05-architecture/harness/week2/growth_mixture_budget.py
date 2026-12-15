"""Freeze real packed-loader exposure without training; restore the exact initial state."""
import copy,hashlib,time
from .growth_optimizer import tree_sha256

def plan_mixture_budget(stream,minimum,protection_targets,*,eos_id,max_steps=100000):
    if any(type(v) is not int or v<1 for v in [minimum,protection_targets,max_steps]) or protection_targets>=minimum:
        raise ValueError('Need positive budgets and a shorter protection phase')
    initial=copy.deepcopy(stream.state_dict());digest=hashlib.sha256();steps=tokens=eos=positions=0;window=None;started=time.perf_counter()
    try:
        while tokens<minimum:
            if steps>=max_steps:raise ValueError('Packed budget exceeds bounded prefix length')
            batch=stream.next('cpu');y=batch[1];count=int((y!=-100).sum())
            if count<=0:raise ValueError('Packed prefix has an empty batch')
            for t in batch:digest.update(t.contiguous().numpy().tobytes())
            steps+=1;tokens+=count;eos+=int((y==eos_id).sum());positions+=y.numel()
            if window is None and tokens>=protection_targets:window=steps
        ending=copy.deepcopy(stream.state_dict())
        if window is None or window>=steps:raise ValueError('Need at least one update after protection ends')
    finally:stream.load_state_dict(initial)
    if tree_sha256(stream.state_dict())!=tree_sha256(initial):raise ValueError('Packed prefix failed to restore its initial state')
    seconds=time.perf_counter()-started
    return dict(steps=steps,loss_targets=tokens,content_targets=tokens-eos,eos_targets=eos,requested_minimum=minimum,rounding_overflow=tokens-minimum,sampler_kind='g6-mixture',final_sampler_sha256=tree_sha256(ending),initial_sampler_sha256=tree_sha256(initial),protection_requested_targets=protection_targets,protection_updates=window,prefix_sha256=digest.hexdigest(),fill_fraction=tokens/positions,preparation_seconds=seconds),initial


def mixture_stream(config_path, batch_size, seq_len):
    """Consume #1006's adapter when available; never substitute another loader."""
    try:
        from .mixture_source import data_parallel, rank_stream
    except ModuleNotFoundError as error:
        if error.name != __package__ + ".mixture_source":
            raise
        raise RuntimeError("Packed growth preparation requires Team 5 loader wiring PR #1006 (G6 #991 is its loader dependency); no fallback loader is used") from error
    rank, world = data_parallel()
    if (rank, world) != (0, 1):
        raise ValueError("Growth preparation requires a single process; distributed training needs gradient all-reduce and ownership-aware launch")
    return rank_stream(config_path, batch_size, seq_len, rank=rank, world=world)


def checked_mixture_stream(config_path, batch_size, seq_len, leak_check, heldout_data=None):
    """Use the merged loader and its public leak-coverage check before preparation."""
    import json
    from pathlib import Path
    if leak_check is None or not Path(leak_check).is_file():
        raise ValueError("Packed growth requires --leak-check: Data A leak_summary.json covering these shards")
    if heldout_data is None or not Path(heldout_data).is_file():
        raise ValueError("Packed growth requires the actual scored held-out file for leak-report coverage")
    import hashlib
    heldout_hash = hashlib.sha256(Path(heldout_data).read_bytes()).hexdigest()
    summary = json.loads(Path(leak_check).read_text(encoding="utf8"))
    stream = mixture_stream(config_path, batch_size, seq_len)
    from .mixture_source import check_leak_summary
    problems = check_leak_summary(summary, stream.shards(), stream.shard_manifest(), heldout_sha256=heldout_hash,
                                  dictionary_sha256=stream.dictionary_sha256())
    if problems:
        raise ValueError("--leak-check: " + "; ".join(problems))
    return stream
