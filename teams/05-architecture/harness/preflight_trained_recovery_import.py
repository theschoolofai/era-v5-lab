"""CPU-only import preflight: no forward, backward or optimizer update."""
import argparse
import gc
import json
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from week2.artifacts import Artifacts,P1536_SHA256
from week2.growth_native import _restore_model,file_sha256
from week2.growth_optimizer import tree_sha256

def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);a=p.parse_args()
    plan=json.loads(a.plan.read_text(encoding='utf8'));data=Path(plan['data_root'])
    torch.set_num_threads(1)
    artifacts=Artifacts(data/'artifacts/tokenizer_latest.json',data/'artifacts/raw_table_P32.npz',expected_tokenizer_sha=P1536_SHA256)
    for row in plan['checkpoints']:
        path=Path(plan['checkpoint_root'])/row['path']
        assert file_sha256(path)==row['sha256'],str(path)
        state=torch.load(path,map_location='cpu',weights_only=False)
        identity=state['growth_native']['identity']
        assert artifacts.identity()==identity['artifacts']
        model,optimizer=_restore_model(state,identity,artifacts)
        assert tree_sha256(model.state_dict())==tree_sha256(state['model'])
        assert tree_sha256(optimizer.state_dict())==tree_sha256(state['optimizer'])
        print(json.dumps(dict(stage=row['stage'],seed=row['seed'],status='PASS')),flush=True)
        del state,model,optimizer;gc.collect()
    print('All eight CPU import checks PASS; no training performed.',flush=True)

if __name__=='__main__':main()
