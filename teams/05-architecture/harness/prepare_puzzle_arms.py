"""Freeze calibration and prepare the four G5 puzzle arms; does not train.

Only two numeric initializers are stored per seed: A/C share weights, B/D share
weights. Each arm gets its own sealed routing-policy and conversion receipt.
"""
import argparse,copy,hashlib,json,os,sys,time
from pathlib import Path
import numpy as np
import torch
from week2.artifacts import Artifacts,P1536_SHA256
from week2.model import LanguageModel
from week2.optim import build_optimizer
from week2.shard_windows import ShardWindows
from week2.growth_optimizer import audit_optimizer,tree_sha256
from week2.growth_selection import select_shared_channels
from week2.growth_arms import prepare_puzzle_arm,ARMS
from week2.growth_study import advance_budget
from week2.team7_checkpoints import write_native_checkpoint

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def dump(p,v):Path(p).write_text(json.dumps(v,indent=2),encoding='utf8')
def calibration_batches(pool,train,seed,per_domain,length):
    declaration=json.loads(Path(train).read_text());ledger=Path(train).parent/declaration['documents']['path']
    if sha(ledger)!=declaration['documents']['sha256']:raise ValueError('Training document ledger hash differs')
    docs=[json.loads(s) for s in ledger.read_text(encoding='utf8').splitlines()]
    sizes=np.asarray([x['content_tokens']+1 for x in docs],dtype=np.int64);n=(sizes+pool.seq_len-1)//pool.seq_len
    if int(n.sum())!=len(pool.windows) or int(sizes.sum())!=len(pool.windows.tokens):raise ValueError('Document/window accounting differs')
    domain_by_shard={r['shard_id']:r['domain'] for r in declaration['source_shards']}
    domains=sorted({domain_by_shard[d['shard_id']] for d in docs})
    window_docs=np.repeat(np.arange(len(docs)),n);names=np.asarray([domain_by_shard[d['shard_id']] for d in docs]);window_domains=names[window_docs]
    rng=np.random.default_rng(seed+300000);records=[]
    for domain in domains:
        candidates=np.flatnonzero(window_domains==domain)
        if len(candidates)<per_domain:raise ValueError('Insufficient domain calibration windows')
        for index in rng.choice(candidates,per_domain,replace=False).tolist():
            doc=docs[int(window_docs[index])]
            records.append(dict(domain=domain,window_index=index,sample_id=f'{domain}:{index}',document_sha256=doc['sha256'],shard_id=doc['shard_id']))
    def batches():
        for r in records:
            x,y,_=pool.batch([r['window_index']],'cpu')
            yield dict(domain=r['domain'],sample_ids=[r['sample_id']],x=x[:,:length],valid=(y[:,:length]!=-100))
    return domains,records,batches

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['checkpoint','source-manifest','data-root','out']:p.add_argument('--'+key,type=Path,required=True)
    for key in ['checkpoint-sha256','source-manifest-sha256']:p.add_argument('--'+key,required=True)
    p.add_argument('--mixture-config',type=Path);p.add_argument('--leak-check',type=Path);p.add_argument('--protection-targets',type=int,default=300000)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--windows-per-domain',type=int,default=8);p.add_argument('--calibration-length',type=int,default=2048)
    p.add_argument('--continuation-targets',type=int,default=1000000);p.add_argument('--window-steps',type=int,default=200)
    p.add_argument('--allow-cpu-version-change',action='store_true',help='Import-only CPU preflight; never qualifies a GPU run')
    a=p.parse_args();started=time.monotonic()
    if (a.mixture_config is None)!=(a.leak_check is None):p.error('--mixture-config requires --leak-check; JSONL does not use it')
    if a.out.exists() and any(a.out.iterdir()):p.error('Use a fresh preparation directory')
    if not 1<=a.windows_per_domain<=25 or a.continuation_targets<1:p.error('Invalid calibration/budget bound')
    if sha(a.checkpoint)!=a.checkpoint_sha256 or sha(a.source_manifest)!=a.source_manifest_sha256:p.error('Source file hash differs')
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    source=torch.load(a.checkpoint,map_location='cpu',weights_only=False);old=source['growth_native']['identity']
    manifest=json.loads(a.source_manifest.read_text(encoding='utf8'))
    if manifest['identity_sha256']!=source['identity_sha256'] or hashlib.sha256(json.dumps(old,sort_keys=True).encode()).hexdigest()!=source['identity_sha256']:p.error('Source manifest/checkpoint identities differ')
    if str(old['torch'])!=str(torch.__version__) and not (a.device=='cpu' and a.allow_cpu_version_change):p.error('Use the source runtime, or explicitly request import-only CPU preflight')
    cfg=copy.deepcopy(old['config'])
    packed_stream=None
    if a.mixture_config is not None:
        from week2.growth_mixture_budget import checked_mixture_stream
        packed_stream=checked_mixture_stream(a.mixture_config,cfg['run']['batch_size'],cfg['model']['block_size'],a.leak_check,a.data_root/'data/heldout/heldout_v1.jsonl')
    if cfg['run']['seed']!=a.seed or cfg['model']['moe']['num_shared']!=0:p.error('Wrong source seed/shared design')
    if not 1<=a.calibration_length<=cfg['model']['block_size']:p.error('Invalid calibration length')
    # Explicit common new-stage routing policy; learned weights stay unchanged.
    cfg['model']['moe']['route_sample_bias']=True
    artifacts=Artifacts(a.data_root/'artifacts/tokenizer_latest.json',a.data_root/'artifacts/raw_table_P32.npz',expected_tokenizer_sha=P1536_SHA256)
    train=a.data_root/'data/train/train.shard-windows.json'
    if sha(train)!=old['train_sha256'] or artifacts.identity()!=old['artifacts']:p.error('Source training pool/artifacts differ')
    model=LanguageModel(copy.deepcopy(cfg['model']),artifacts.bytes,artifacts.lengths);model.load_state_dict(source['model'],strict=True)
    opt=build_optimizer(model,cfg['optim']);opt.load_state_dict(source['optimizer']);audit_optimizer(model,opt)
    pool=ShardWindows(train,artifacts,cfg['model']['block_size'],engineering=True)
    domains,records,batches=calibration_batches(pool,train,a.seed,a.windows_per_domain,a.calibration_length)
    a.out.mkdir(parents=True,exist_ok=True)
    if a.device=='cuda':
        if not torch.cuda.is_available():p.error('CUDA unavailable')
        cal_model=LanguageModel(copy.deepcopy(cfg['model']),artifacts.bytes,artifacts.lengths).to('cuda');cal_model.load_state_dict(source['model'],strict=True)
    else:cal_model=model
    _,cal=select_shared_channels(cal_model,batches(),domains=domains,training_pin=dict(role='training_calibration',heldout_used=False,pool_sha256=sha(train)),max_batches=128)
    dump(a.out/'calibration.json',cal);dump(a.out/'calibration-windows.json',records)
    if a.device=='cuda':del cal_model;torch.cuda.empty_cache()
    lengths=np.asarray(pool.windows.rows['length'],dtype=np.int64)
    ends=pool.windows.rows['start'].astype(np.int64)+lengths-1;eos=(pool.windows.tokens[ends]==pool.eos_id).astype(np.int64)
    budget_start=copy.deepcopy(source['stream']);budget_start['order']=np.asarray(budget_start['order'],dtype=np.int64)
    target_train_sha=sha(train);target_stream=copy.deepcopy(source['stream']);window_steps=a.window_steps
    mixture_pin=None
    if a.mixture_config is not None:
        from week2.growth_mixture_budget import plan_mixture_budget
        stream=packed_stream
        budget,target_stream=plan_mixture_budget(stream,a.continuation_targets,a.protection_targets,eos_id=pool.eos_id)
        window_steps=budget['protection_updates'];target_train_sha='mixture:'+str(stream.identity())
        mixture_pin=dict(leak_check_sha256=sha(a.leak_check),config_file_sha256=sha(a.mixture_config),config_sha256=stream.identity(),manifest=stream.state_dict()['manifest'],source_training_declaration_sha256=sha(train),new_stage_stream='Fresh position0; legacy window sampler state is not reused')
        dump(a.out/'packed-budget.json',budget)
    else:
        budget,_=advance_budget(lengths,eos,budget_start,cfg['run']['batch_size'],a.continuation_targets)
    cached={};descriptors=[]
    for arm in 'ABCD':
        initialization='informed' if ARMS[arm]['informed_shared'] else 'fixed'
        if initialization not in cached:
            base_arm='B' if initialization=='informed' else 'A'
            target,target_opt,lineage=prepare_puzzle_arm(model,opt,cfg['optim'],arm=base_arm,expansion_seed=a.seed+200000,calibration=cal,window_steps=window_steps)
            payload=dict(schema='g5-puzzle-initializer/1',model=target.state_dict(),optimizer=target_opt.state_dict(),model_spec=target.spec,optimizer_layout=audit_optimizer(target,target_opt)['layout'],optimizer_settings=cfg['optim'],source_step=source['step'],step=0,source_checkpoint_sha256=a.checkpoint_sha256,source_manifest_sha256=a.source_manifest_sha256,train_sha256=target_train_sha,source_cumulative_tokens=source['growth_native']['lineage'].get('source_cumulative_tokens',0)+sum(r.get('train/scored_tokens',0) for r in source['rows']),source_runtime=str(old['torch']),preparation_runtime=str(torch.__version__),scope='New screening stage initialization, not historical resume or trained quality')
            for key in ['stream','torch_rng','cuda_rng','python_rng','numpy_rng']:payload[key]=copy.deepcopy(source[key])
            payload['stream']=copy.deepcopy(target_stream)
            path=a.out/(initialization+'-initializer.pt');write_native_checkpoint(payload,path)
            cached[initialization]=(path,sha(path),copy.deepcopy(lineage),target.parameter_count())
            del target,target_opt,payload
        path,payload_sha,lineage,params=cached[initialization];lineage=copy.deepcopy(lineage)
        lineage.update(arm=arm,family_distinct=ARMS[arm]['family_distinct'],source_checkpoint_sha256=a.checkpoint_sha256,source_manifest_sha256=a.source_manifest_sha256);lineage.pop('conversion_sha256',None);lineage['conversion_sha256']=tree_sha256(lineage)
        if mixture_pin is not None:
            lineage['mixture_pin']=mixture_pin;lineage.pop('conversion_sha256');lineage['conversion_sha256']=tree_sha256(lineage)
        desc=dict(schema='g5-puzzle-arm/1',arm=arm,seed=a.seed,initializer={'path':path.name,'sha256':payload_sha},lineage=lineage,parameter_count=params,budget=budget,quality_eligible=False,GPU_qualification_required=True,overnight_launch_enabled=False)
        desc['seal']=tree_sha256(desc);dump(a.out/(arm+'.json'),desc);descriptors.append({'arm':arm,'initializer':path.name,'parameters':params,'targets':budget['loss_targets']})
    pool.close()
    dump(a.out/'summary.json',dict(status='PREPARED_NOT_TRAINED',seed=a.seed,arms=descriptors,unique_initializers=2,elapsed_seconds=time.monotonic()-started,calibration_batches=len(records),calibration_targets=sum(cal['tokens_per_domain']),cpu_version_override=a.allow_cpu_version_change,source_checkpoint_sha256=a.checkpoint_sha256,source_manifest_sha256=a.source_manifest_sha256,preparation_runtime=str(torch.__version__),source_runtime=str(old['torch']),code_sha256={p.name:sha(p) for p in Path(__file__).with_name('week2').glob('*.py')},overnight_launch_enabled=False))
    print(str(a.out/'summary.json'))
if __name__=='__main__':main()
