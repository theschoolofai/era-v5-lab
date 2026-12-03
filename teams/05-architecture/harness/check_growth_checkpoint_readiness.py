"""Run the real local lazy-state/checkpoint tests and emit a version-bound receipt."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    team=Path(__file__).resolve().parents[1];repo=team.parents[1]
    args.out.parent.mkdir(parents=True,exist_ok=True)
    log=args.out.with_suffix('.tests.txt')
    selected=[str(team/'tests/test_growth_lazy_checkpoint.py'),str(team/'tests/test_week2_team7_checkpoints.py'),
        str(repo/'teams/07-infrastructure/support/tests/test_ckpt.py')+'::test_t31_scalars_restored_and_checked',
        str(repo/'teams/07-infrastructure/support/tests/test_ckpt.py')+'::test_t32_peak_lr_survives_a_restore_in_warmup',
        str(repo/'teams/07-infrastructure/support/tests/test_ckpt.py')+'::test_t33_expert_never_updated_resumes_like_a_first_activation',
        str(repo/'teams/07-infrastructure/support/tests/test_ckpt.py')+'::test_t34_missing_populated_optimizer_state_is_refused']
    command=[sys.executable,'-m','pytest',*selected,'-q']
    with log.open('w',encoding='utf8') as output:
        result=subprocess.run(command,cwd=repo,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8'),
            stdout=output,stderr=subprocess.STDOUT,timeout=180)
    passed=result.returncode==0
    report=dict(status='PASS' if passed else 'BLOCKED',torch=str(torch.__version__),cuda_tested=torch.cuda.is_available(),
        checkpoint_code_sha256=sha(repo/'teams/07-infrastructure/ckpt/ckpt.py'),optimizer_code_sha256=sha(team/'harness/week2/optim.py'),
        checks={'selected_suite_passed':passed},
        check_reporting='Aggregate gate only; individual case outcomes are in the test log.',
        test_log=dict(path=str(log.resolve()),sha256=sha(log)),command=command,
        scope='Single-process CPU and CUDA when available; no multi-node/FSDP correctness claim.')
    args.out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps(report,indent=2),flush=True)
    if not passed:raise SystemExit(2)

if __name__=='__main__':main()
