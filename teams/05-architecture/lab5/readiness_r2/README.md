# T05 R2: Growth loss change and recovery

**Ready for review, not production sign-off.** The configurable checker and CPU/GPU evidence are complete. The latest tiny upcycling follow-up recovers at update 2 for both seeds, but one seed later degrades. Earlier failures remain in the evidence. Production-shape and successful depth recovery on the production path are not demonstrated.

## Gate and implementation

TSAI's clarified gate is to record the step-zero loss change and recover to the immediate pre-transition evaluation mean NLL within 200 updates. Recovery uses zero slack: grown loss must be no greater than parent loss. At epsilon zero, the full shared clone must additionally preserve loss to absolute 1e-6. The checker rejects nonfinite losses, unordered steps and incomplete traces. Recovery at 200 passes; first recovery at 201 fails.

`production_upcycle` reuses the existing `growth_dense_shared` builder and strict loader. It creates half-width routed partitions with 1% seeded perturbation, a full unperturbed shared clone and a fresh router. It removes the converter's expert-count scaling from routed W_down, then applies input epsilon. No existing converter or training default changes. A failed upcycle gate blocks downstream depth growth. The initial audit also exercises `growth_native.convert_native_stage`, used by `prepare_growth_stage.py`, and the existing `scored_ntp_loss`.

The production review repository had no growth/model interface; the comparator is standalone and accepts models, frozen batches and the ordinary summed-NLL scorer. Use it at the production scale TSAI sets. Model size, sequence length and production optimizer-state migration are not established by this rehearsal.

## Experiment history

| Evidence | Setup | Finding |
| --- | --- | --- |
| Initial parity audit | Existing native/reference/sparse/shared/depth/expert operators; two seeds; CPU and GPU | Per device: 14 expected-preserving probes pass, 38 function-changing probes fail diagnostic parity. Not a recovery test. |
| First recovery rehearsal | Specified shared-clone/partitioned recipe, epsilon 0 and 0.1; parent trained 2 updates; 2 repeated train batches; constant peak LR | Epsilon 0 has exact sample parity. Epsilon 0.1 fails recovery in both sample seeds; depth results are mixed. Failures retained. |
| Matched setup follow-up | Epsilon 0.1; 256 parent updates; 128 unique train batches; main WSD; unchanged dense control | Both grown runs recover at update 2, but seed 1234 later worsens in both arms. No production stability claim. |

The original 0.014/0.008 sparse loss changes came from the older path WITHOUT the full shared clone and epsilon scaling. They are not measurements of the specified production recipe. Historical parity used `abs(delta) <= 1e-6 + 1e-6*abs(parent)`; that diagnostic tolerance is not the current recovery threshold. Exact top-1 clones preserve the function only while their winning parent is unchanged; cross-parent ties invalidate a general guarantee. Copied depth, sparse selection and perturbation can change the function by design.

### First sample recovery rehearsal

| Seed | Transition | Epsilon | Parent NLL | Step-zero NLL | Recovery |
| --- | --- | --- | --- | --- | --- |
| 1234 | Upcycle | 0 | 11.02340698 | 11.02340698 | At 0 |
| 1235 | Upcycle | 0 | 10.97490120 | 10.97490120 | At 0 |
| 1234 | Upcycle | 0.1 | 11.02340698 | 11.02394295 | FAIL; final 24.02189350 |
| 1235 | Upcycle | 0.1 | 10.97490120 | 10.97772789 | FAIL; final 19.58446884 |

Copied depth after epsilon zero passes immediately for seed 1234, but fails by 200 for seed 1235. Depth after epsilon-0.1 failure is blocked. CPU synthetic recovery also has passes and failures. The slow CPU sample recovery was stopped; no completed CPU sample recovery is claimed.

## Recovery diagnosis and one matched follow-up

![Recovery diagnostic curves](recovery_diagnostics.svg)

The failed validation curves rise well above baseline. Their original training losses and gradient norms were not logged, so those historical training curves cannot be reconstructed. The audit found constant peak LR, fresh optimizer state, only two parent updates and two repeated batches. That identifies weak test conditions, not the exact cause of failure.

| Condition | First recovery rehearsal | Follow-up |
| --- | --- | --- |
| Parent updates | 2 | 256 |
| Unique train batches | 2 | 128, two parent passes |
| Schedule | Constant peak | Main `lr_scale`/`set_lr_scale`; 5% warmup, 10% decay, final scale zero, from `configs/arms/dryrun2.yaml` |
| Peak Muon / AdamW LR | 0.006 / 0.001 | Unchanged |
| Validation / seeds / shape | Fixed validation, seeds 1234/1235, tiny FP32 shape | Unchanged validation hashes, seeds and shape |
| Continuation state | Fresh optimizer | Fresh optimizer in both dense and grown arms; WSD restarts |
| Recovery rule | Immediate parent loss, zero slack, by 200 | Same rule, NEW parent weights and baseline |

This single combined follow-up was declared before training, without an LR/seed search. Several factors and the baseline changed together: it is not a controlled before/after comparison with the failed experiment. Only dense versus grown WITHIN the follow-up is matched in parent, data order and stochastic seed. It cannot identify which factor caused recovery. A longer-trained parent is not automatically better.

| Seed | Arm | Parent NLL | Step-zero NLL | First recovery | Final NLL at 200 |
| --- | --- | --- | --- | --- | --- |
| 1234 | Dense control | 11.71343899 | 11.71343899 | 0 (expected) | 16.61805010 |
| 1234 | Epsilon 0.1 | 11.71343899 | 11.73472023 | 2 | 15.01543236 |
| 1235 | Dense control | 10.85986233 | 10.85986233 | 0 (expected) | 9.98754978 |
| 1235 | Epsilon 0.1 | 10.85986233 | 10.86390018 | 2 | 9.95712090 |

All 200 continuation updates are retained, including after first recovery. The dense control starts at baseline, so its step-zero pass is not a recovery achievement. Seed 1234 later worsens in both arms while training loss falls, consistent with overfitting or continuation instability, without establishing the cause. Seed 1235 finishes below baseline in both arms. Early recovery passes the stated gate for these inputs; sustained quality does not follow.

## Configuration and data limits

Sample rehearsal: 2 layers, width 16, dense FFN 32; 2 routed experts of width 16, 1 full shared expert, top-1; sequence length 8, one row, vocab 131072; FP32 weights, no autocast, TF32 disabled. The public KAS codec retains its normal dtype. Sample parameter counts are 8,590,993 / 8,591,025 / 8,594,161 for the historical dense/sparse/expert-growth lineage; most weights are in the vocabulary head. These are operator rehearsals, not production growth factors.

The supplied sample ZIP and all 240 shard hashes are verified. The normal G6 loader/G5 adapter supplies separate English-only train and validation inputs. Validation has only 16 targets. README and code attribution remain with the temporary sample extraction; no sample data, checkpoints or signed URL is included or re-uploaded. No quality ranking, production-mixture result or production-shape acceptance is supported.

Unit fixtures use vocab 31 and actual KAS codec with synthetic counts, not mocked model/loss code. Config-input tests also vary width and length. The historical parity comparator preserves model state, module modes and Torch RNG, checks each batch and the weighted aggregate, and handles ignored targets/document masks.

## Reproduce

From the repository root with dependencies installed:

```text
python -B -m pytest teams/05-architecture/tests/test_growth_step0_loss.py teams/05-architecture/tests/test_week2_growth_reference.py teams/05-architecture/tests/test_week2_growth_native.py teams/05-architecture/tests/test_week2_growth_sparse.py teams/05-architecture/tests/test_week2_growth_depth.py teams/05-architecture/tests/test_week2_growth_experts.py teams/05-architecture/tests/test_growth_dense_channels.py -q -p no:cacheprovider --disable-warnings
```

Recorded output: **69 passed, 1 warning, 31 subtests passed in 12.55s**. Passing unit tests do not mean every recovery experiment passed.

CPU fixture recovery:

```text
python -B teams/05-architecture/lab5/readiness_r2/check_step0.py --recovery --epsilon 0 0.1 --recovery-steps 200 --device cpu --out recovery_cpu_fixture.json
```

GPU sample recovery and the single matched follow-up use local input variables:

```sh
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -B teams/05-architecture/lab5/readiness_r2/check_step0.py --recovery --epsilon 0 0.1 --recovery-steps 200 --device cuda --out recovery_gpu_final.json --sample-zip "$R2_SAMPLE_ZIP" --tokenizer "$R2_TOKENIZER" --byte-table "$R2_BYTE_TABLE"
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -B teams/05-architecture/lab5/readiness_r2/check_step0.py --followup --device cuda --out matched_followup.json --sample-zip "$R2_SAMPLE_ZIP" --tokenizer "$R2_TOKENIZER" --byte-table "$R2_BYTE_TABLE"
```

Original diagnostic audit: omit `--recovery`/`--followup`, select `--device cpu` or `cuda`, and provide `--out`; optional `--sample-zip`, `--tokenizer`, `--byte-table` add the published sample. Defaults use seeds 1234/1235 and dense/KAS heads. The legacy audit's completion text says CPU even for its GPU run; the JSON device identifies the actual device. BF16 production parity remains untested.

Rebuild the figure with optional matplotlib:

```text
python -B teams/05-architecture/lab5/readiness_r2/check_step0.py --plot-evidence teams/05-architecture/lab5/readiness_r2/cpu_report.json --out teams/05-architecture/lab5/readiness_r2/recovery_diagnostics.svg
```

## File and evidence map

| File | Why kept |
| --- | --- |
| `harness/week2/growth_loss_parity.py` | Standalone comparison and recovery gate interface |
| [check_step0.py](check_step0.py) | Reproduces the historical audit, recovery and matched follow-up; rebuilds figure |
| `tests/test_growth_step0_loss.py` | CPU tests for conversion, gate boundaries and input/state handling |
| This README | Gate, experiment history, results, limits and reproduction |
| [cpu_report.json](cpu_report.json) | Complete configs, hashes and measured traces, including failures |
| [cpu_output.txt](cpu_output.txt) | Experiment commands and original console output |
| [cpu_tests.txt](cpu_tests.txt) | Exact regression command and test output |
| [recovery_diagnostics.svg](recovery_diagnostics.svg) | One figure comparing old failures, matched validation/training and parent training |

JSON sections: `records`/`sample_records` and `gpu_rehearsal` are the initial audit; `recovery_cpu`/`recovery_gpu` are the first recovery rehearsal; `matched_followup` contains the frozen plan and paired continuation traces. Historical source hashes describe their recorded execution, not later documentation edits. No raw evidence was dropped during documentation cleanup.
