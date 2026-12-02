# Target growth proposals and memory arithmetic

DT3 proposes an always-on inherited shared expert at each MoE stage. The zero-shared A1/B3 endpoints from #906 remain separately counted references. See [DT3 delivery](../DT3_DELIVERY.md) for every stage and [the growth study](../GROWTH_STUDY.md) for measured proxy results.

## Reproduce

Run `python teams/05-architecture/lab5/growth/target_planning/build_target_paths.py`. It uses standard-library arithmetic and the corrected canonical #906 files under `teams/05-architecture/docs/` and `scripts/`; it does not train or instantiate target models. Outputs are `TARGET_GROWTH_PATHS.md` and `target-paths.json`, including source hashes and all stage maps.

Source provenance: corrected merged #906, revision `8e45f2ab3847bc95911e9a3e8ac9c6cb9ee7f59d`. The calculator reads canonical main files and records their hashes. This is a study reference, not a production-scale decision or demonstrated fit.

Our proposed shared endpoints are A1 29.956B total / 2.777B active and B3 98.760B / 4.388B. They differ from DT2's zero-shared counts. A1 is in the requested active band; B3 is outside 2–3%. No endpoint compliant with the brief's larger-design active band is claimed.

The proposed EP8 layout replicates common and shared weights, partitions complete routed experts across eight GPUs, and assumes 20 decimal GB for activations. Final FP32 estimates are 75.1 GB/GPU for shared A1 and 190.4 GB/GPU for shared B3. A1 has no demonstrated fit margin after scratch/communication; B3 does not fit 80 GB. BF16/offload columns are conditional scenarios, not implemented support or autocast savings.

Unmeasured: target loss/recovery, distributed traffic, optimizer scratch, stage-specific activations, throughput and distributed resume. Target-scale GPU idle is unmeasured; the separate tiny GPU qualification does not measure these target placements. Attention period and target-stage exposure need agreement. Run 2 does not establish a universal map, sharing selector or healthy router. Longer validation remains proposed, to be tested to TSAI's protocol.
