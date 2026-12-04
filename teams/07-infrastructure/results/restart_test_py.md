Ran `jobs/restart_test/restart_test.py` on CUDA (`run_id`: `g7-muon-restart-20261130-02`) with `CUBLAS_WORKSPACE_CONFIG=:4096:8` and `torch 2.15.0+cu132` (using a temporary `/tmp` shim for `kronecker_embeddings`, which is missing on `main` in `teams/05-architecture/harness/train.py`, and keeping that shim out of the repo).

### Verification Output
```text
restart_test: run g7-muon-restart-20261130-02, device cuda, steps 200, save every 25, kill after step 140, torch 2.15.0+cu132
[supervisor] attempt 0: exit -9 (crash: killed by SIGKILL) -> restart (crash: retry), latest.json at step 125
[supervisor] attempt 1: exit 0 (done) -> stop (finished)
PASS restart_test cuda: SIGKILL after step 140, restarted from COMPLETE checkpoint step 125, steps 1-200: loss_ntp and loss_mtp bit-equal, data ids equal