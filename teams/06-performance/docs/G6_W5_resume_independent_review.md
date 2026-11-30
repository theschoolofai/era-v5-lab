# G6 Lab 5: Independent loader and resume evidence review

**Review date:** 29 November 2026
**Team 6 loader PR #991 commit:** `adb14dc784f8de05f7181963b434072807d22b1d`
**Team 6 acceptance-test PR #949 commit:** `84e3680106fbe6cb9fb8c6c82416c4cafed3200f`
**Reviewer:** @AJJAPUSIVA, Team 6 Performance
**Scope:** Independent source review and reproducible loader contract / resume verification
**Status:** Source findings confirmed. Independent loader pytest and proof checks PASS; Checkpointer and Muon checks remain NOT RUN.

## Scope and ownership

This is a review note. Team 6 loader implementation remains with the #991 owner. Team 6 acceptance-test integration remains with the #949 owner. Team 7 Infrastructure owns the real Checkpointer kill-and-resume drill. No other team's implementation is changed here.

## Reviewed sources and findings

1. **Acceptance-test interface mismatch (source review):** Team 6 PR #949's `correctness/test_mixloader_contract.py` imports `dataio.mixloader`, calls `make_loader`, and expects a 2-D `[rows, T+1]` batch. Team 6 PR #991 instead exposes `dataio.mixture:contract_factory` and returns `[rows, 5, L]`. Thus the earlier acceptance tests cannot validate the current production loader without an update. Team 6's acceptance-test owner is already handling that alignment.
2. **2-to-1 Checkpointer restore not yet demonstrated:** In PR #991, `jobs/mixture_proofs.py` covers same-world, 4-to-2, and 2-to-4 resume but does not include 2-to-1 in `proof_resume()`. Team 7 owns the real Checkpointer 2-to-1 and kill-and-resume checks. Missing evidence is **NOT RUN**, not FAIL.
3. **Muon checkpoint policy, before PR #919:** On the reviewed Team 6 main commit, `Muon` initializes a missing `buf` to zero. This sentence describes **pre-#919** behavior only and is not validation of later Muon changes. The final shape-based optimizer and MuonAdamW state behavior must be checked against their pinned post-#919 commit. A buffer that never existed for an unstepped parameter may be zero-initialized; an existing momentum buffer must retain its checkpoint value.

## Runtime commands and results

Run on a clean checkout of the **Team 6 PR #991 commit above**, inside `teams/06-performance`. See the separately provided `run_g6_w5_review_checks.sh`, which checks out the exact commit, executes both commands and writes output logs and SHA-256 digests. Replace the NOT RUN entries only after inspecting the actual exit codes and outputs.

```bash
export PYTHONPATH="$PWD"
python -m pytest correctness/test_mixture_*.py -q -rs
python jobs/mixture_proofs.py --synthetic /tmp/g6-review-shards --out /tmp/g6-review-proofs
python -m json.tool /tmp/g6-review-proofs/proofs.json
```

| Check | Acceptance criterion | Independent result | Evidence |
|---|---|---|---|
| Production loader pytest on #991 | Exit 0 and no failing tests | **PASS** | 36 passed in 11.51s; pytest.log SHA-256: 919d150b28d36e1cf638cece4ef91e5946496e4d410ac0d4a201d8fd60c5d6c2 |
| Team 7 loader contract (world sizes 1, 2, 4) | `pass: true` and no problems | **PASS** | proofs.json: contract=true; proof JSON SHA-256: e889fe6f931ddef7d5d043d85ac6169b1b282b20a6167d213cc9391897fe37de |
| Team 7 world size 8 | `pass: true` and no problems | **NOT RUN** | #991 author reports PASS; independently unverified by this script |
| Same-world resumed batches | Global batch hashes equal to uninterrupted reference | **PASS** | proofs.json: resume.B=true |
| 4-to-2 resumed batches | Ordered global batch digests equal uninterrupted reference | **PASS** | proofs.json: resume.C_4_to_2=true |
| 2-to-4 resumed batches | Ordered global batch digests equal uninterrupted reference | **PASS** | proofs.json: resume.C_2_to_4=true |
| 2-to-1 via real Checkpointer | Same resumed batches and correct checkpoint state | **NOT RUN** | Team 7 result pending |
| Cross-machine Mac to Linux restore | Same batches with matching config and manifest | **NOT RUN** | #991 author reports PASS; independent run not performed |
| SIGKILL restore | Last complete checkpoint, correct loader and optimizer state | **NOT RUN** | Team 7 result pending |
| Muon momentum restore (post-#919) | Existing buffers preserved; never-initialized buffer handled per approved policy | **NOT RUN** | Final optimizer commit / test evidence pending |

## Run identification and evidence rules

- **Loader commit tested:** PASS (target: `adb14dc784f8de05f7181963b434072807d22b1d`).
- **Python and dependency versions:** Python 3.11.18; PyTorch 2.15.0; pytest 9.2.0; NumPy 1.26.4; PyYAML 6.0.3.
- **Execution date:** 29 November 2026, 08:49:45 UTC.
- **Pytest log and SHA-256:** PASS, 36 passed in 11.51s; SHA-256 `919d150b28d36e1cf638cece4ef91e5946496e4d410ac0d4a201d8fd60c5d6c2`.
- **Proof JSON and SHA-256:** PASS, SHA-256 `e889fe6f931ddef7d5d043d85ac6169b1b282b20a6167d213cc9391897fe37de`.
- **Source-review result:** The interface mismatch and missing 2-to-1 case were confirmed by reading the pinned sources; this is **not** a runtime PASS.
- If a command fails from missing fixtures or dependencies, record **FAIL (environment/setup)** with its actual stderr instead of claiming a model or loader correctness failure.

## Review decision

**Independent loader verification completed:** Pytest passed (36 tests), and the loader contract, same-world resume, 4-to-2 resume, and 2-to-4 resume proofs passed at the pinned commit.

The real Team 7 Checkpointer recovery and post-#919 Muon restore verification remain **NOT RUN**. These results do not establish real SIGKILL recovery or cross-machine restore correctness.

## Committed verification artifacts

The independent verification artifacts are committed under [`teams/06-performance/docs/g6_w5_review_evidence/`](./g6_w5_review_evidence/).

| Artifact | Purpose |
|---|---|
| `run_g6_w5_review_checks.sh` | Reproduction script using the pinned loader commit |
| `pytest.log` | Pytest output showing 36 passed |
| `proof-command.log` | Synthetic loader proof command output |
| `proofs.json` | Machine-readable contract, resume and share results |
| `environment.txt` | Commit, execution date, Python and dependency versions |

The recorded SHA-256 digests can be reproduced from these committed files using `shasum -a 256`.

**Scope:** The committed evidence supports the PASS rows for the independently executed loader checks. World size 8, real Checkpointer 2-to-1 resume, SIGKILL recovery, cross-machine verification and post-#919 Muon restore remain **NOT RUN**.