"""GPU microbenchmark for one KE-gram and depth-attention forward/backward step.

This is a component-level timing script, not a complete language-model or
optimizer step. It uses a normalized JSON config so the Saturday production
dimensions can be supplied without editing the script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import torch

from ke2.config import FROZEN_TOKENIZER_SHA256
from ke2.tables import ByteTable
from layer_attention import DepthAttention
from production_readiness import ReadinessConfig


def load_review_classes(review_root: Path):
    """Load KEGram and KEGramTables from the supplied public review checkout."""
    sys.path.insert(0, str(review_root.resolve()))
    from v5.model.kegram import KEGram, KEGramTables
    return KEGram, KEGramTables


def benchmark_step(step, device: torch.device, warmup: int, repeats: int) -> list[float]:
    """Measure synchronized forward-plus-backward wall time in milliseconds."""
    for _ in range(warmup):
        step()
    torch.cuda.synchronize(device)
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        step()
        torch.cuda.synchronize(device)
        samples.append((time.perf_counter() - start) * 1000)
    return samples


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-root", type=Path, required=True)
    parser.add_argument("--byte-table", type=Path, required=True,
                        help="raw byte-table .npz with P equal to max_token_bytes")
    parser.add_argument("--config-json", type=Path, required=True,
                        help="normalized ReadinessConfig JSON from the production config")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("needs GPU run: CUDA is unavailable in this environment")
    if args.warmup < 1 or args.repeats < 2:
        raise SystemExit("use at least one warm-up and two measured repetitions")

    device = torch.device("cuda")
    raw = json.loads(args.config_json.read_text(encoding="utf-8"))
    config = ReadinessConfig(**raw)
    if config.sequence_length < 2 or config.n_layers < 2:
        raise SystemExit("the timing config needs sequence_length >= 2 and n_layers >= 2")
    if config.attention_layer is None:
        raise SystemExit("config-json must set attention_layer from the production config")
    KEGram, KEGramTables = load_review_classes(args.review_root)

    import numpy as np

    table = ByteTable.load(args.byte_table, tokenizer_sha256=FROZEN_TOKENIZER_SHA256)
    rows = torch.from_numpy(table.bytes.copy()).to(device)
    lengths = torch.from_numpy(table.lengths.astype(np.int64, copy=True)).to(device)
    if rows.shape[0] != config.vocab_size or rows.shape[1] != config.max_token_bytes:
        raise SystemExit("byte-table vocabulary/byte dimensions do not match config-json")
    tables = KEGramTables(rows, lengths, L=config.max_token_bytes)
    generator = torch.Generator(device="cpu").manual_seed(6404)
    ids = torch.randint(config.vocab_size, (config.batch_size, config.sequence_length),
                        generator=generator).to(device)
    docs = torch.zeros_like(ids)
    docs[:, config.sequence_length // 2:] = 1
    hidden = torch.randn(config.batch_size, config.sequence_length, config.model_width,
                         device=device, dtype=config.torch_dtype)

    records = []
    for order in (2, 3):
        gram = KEGram(torch.eye(256, device=device), torch.eye(config.max_token_bytes, device=device),
                      config.model_width, config.n_layers, order, hash_slots=config.hash_slots).to(device)

        def kegram_step(module=gram):
            module.zero_grad(set_to_none=True)
            memory = module.memory(ids, tables, docs)
            increment = module.gate(hidden, memory)
            (memory.square().mean() + increment.float().square().mean()).backward()

        samples = benchmark_step(kegram_step, device, args.warmup, args.repeats)
        records.append({"component": f"kegram_g{order}", "median_ms_per_forward_backward_step":
                        statistics.median(samples), "samples_ms": samples})

    attention = DepthAttention(config.n_layers, config.model_width, eps=config.norm_eps).to(device)
    with torch.no_grad():
        attention.queries.normal_()
    states = [torch.randn_like(hidden, requires_grad=False) for _ in range(config.n_layers + 1)]
    layer = config.attention_layer

    def attention_step():
        attention.zero_grad(set_to_none=True)
        attention.mix(layer, states).float().square().mean().backward()

    samples = benchmark_step(attention_step, device, args.warmup, args.repeats)
    records.append({"component": "depth_attention", "layer": layer,
                    "median_ms_per_forward_backward_step": statistics.median(samples), "samples_ms": samples})
    kegram_sha = hashlib.sha256((args.review_root / "v5/model/kegram.py").read_bytes()).hexdigest()
    layer_sha = hashlib.sha256(Path(__file__).with_name("layer_attention.py").read_bytes()).hexdigest()
    vram_gb = torch.cuda.get_device_properties(device).total_memory / 1_000_000_000
    hardware_type = f"CUDA GPU ({vram_gb:.0f} GB VRAM)"
    print(json.dumps({"hardware_type": hardware_type, "torch": torch.__version__,
                      "tokenizer_sha256": FROZEN_TOKENIZER_SHA256, "byte_table_sha256": table.sha256(),
                      "kegram_source_sha256": kegram_sha, "depth_attention_source_sha256": layer_sha,
                      "config": raw, "timing_scope": "component forward plus backward; excludes model and optimizer",
                      "warmup": args.warmup, "repeats": args.repeats, "results": records}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
