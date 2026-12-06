"""Prepare one trained transition of the four-stage dense-channel study."""
import argparse,copy,json,os,sys
from pathlib import Path
import torch
from week2.model import LanguageModel
from week2.artifacts import Artifacts,P1536_SHA256
from week2.optim import build_optimizer
from week2.growth_optimizer import audit_optimizer,migrate_optimizer_state,tree_sha256
from week2.growth_reference import state_sha256
from week2.growth_dense_channels import build_dense_channel_upcycle,load_dense_channel_upcycle
from week2.growth_depth import build_depth_growth,load_depth_growth
from week2.growth_experts import build_expert_growth,load_expert_growth
from week2.growth_selection import select_shared_channels
from week2.shard_windows import ShardWindows
from week2.growth_mixture_budget import plan_mixture_budget,checked_mixture_stream
from week2.team7_checkpoints import write_native_checkpoint
from prepare_puzzle_arms import sha,calibration_batches

def dump(p,v):Path(p).write_text(json.dumps(v,indent=2),encoding='utf8')
def main():
 p=argparse.ArgumentParser()
 for k in ['checkpoint','source-manifest','data-root','out','mixture-config','leak-check']:p.add_argument('--'+k,type=Path,required=True)
 for k in ['checkpoint-sha256','source-manifest-sha256']:p.add_argument('--'+k,required=True)
 p.add_argument('--kind',choices=['upcycle','depth','experts'],required=True);p.add_argument('--branch',choices=['fixed','informed'],required=True);p.add_argument('--seed',type=int,required=True)
 p.add_argument('--layer-map',default='[0,1,2,3,4,5,6,7,6,7]');p.add_argument('--continuation-targets',type=int,required=True);p.add_argument('--protection-targets',type=int,required=True);p.add_argument('--qualification',action='store_true');a=p.parse_args()
 assert not a.out.exists(),'Fresh preparation directory required';a.out.mkdir(parents=True)
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 assert sha(a.checkpoint)==a.checkpoint_sha256 and sha(a.source_manifest)==a.source_manifest_sha256
 source=torch.load(a.checkpoint,map_location='cpu',weights_only=False);old=source['growth_native']['identity'];manifest=json.loads(a.source_manifest.read_text());assert manifest['identity_sha256']==source['identity_sha256']
 assert str(torch.__version__)==old['torch']=='2.11.0+cu130' and torch.cuda.is_available()
 cfg=copy.deepcopy(old['config']);cfg['model']['moe']['route_sample_bias']=True
 assert cfg['run']['seed']==a.seed and cfg['run']['dtype']=='fp32'
 artifacts=Artifacts(a.data_root/'artifacts/tokenizer_latest.json',a.data_root/'artifacts/raw_table_P32.npz',expected_tokenizer_sha=P1536_SHA256);assert artifacts.identity()==old['artifacts']
 stream=checked_mixture_stream(a.mixture_config,cfg['run']['batch_size'],2048,a.leak_check,a.data_root/'data/heldout/heldout_v1.jsonl')
 model=LanguageModel(cfg['model'],artifacts.bytes,artifacts.lengths);model.load_state_dict(source['model'],strict=True)
 opt=build_optimizer(model,cfg['optim']);opt.load_state_dict(source['optimizer']);audit_optimizer(model,opt)
 spec=copy.deepcopy(model.spec);cal=None;channel_map=None;prior=source['growth_native'].get('lineage',{})
 if a.kind=='upcycle':
  assert spec['n_layer']==8 and spec['moe']['num_experts']==1
  spec['moe'].update(num_experts=8,top_k=2,num_shared=1,ffn_hidden=160);spec['moe']['shared_ffn_hidden']=256
  train=a.data_root/'data/train/train.shard-windows.json';pool=ShardWindows(train,artifacts,2048,engineering=True)
  domains,records,batches=calibration_batches(pool,train,a.seed,1 if a.qualification else 8,64 if a.qualification else 2048)
  cal_model=copy.deepcopy(model).to('cuda')
  _,cal=select_shared_channels(cal_model,batches(),domains=domains,training_pin=dict(role='training_calibration',heldout_used=False,pool_sha256=sha(train)),selection_width=256)
  dump(a.out/'calibration.json',cal);dump(a.out/'calibration-windows.json',records);pool.close();del cal_model;torch.cuda.empty_cache()
  if a.branch=='informed':channel_map=cal['channel_map']
  builder,loader=build_dense_channel_upcycle,load_dense_channel_upcycle;kwargs=dict(seed=a.seed+200000,channel_map=channel_map)
 elif a.kind=='depth':
  mapping=json.loads(a.layer_map);assert len(mapping)==10 and model.spec['n_layer']==8
  spec.update(n_layer=10,attn_pattern=[spec.get('attn_pattern',['G']*8)[i] for i in mapping]);builder,loader=build_depth_growth,load_depth_growth;kwargs=dict(layer_map=mapping)
 else:
  assert model.spec['n_layer']==10 and model.spec['moe']['num_experts']==8
  spec['moe']['num_experts']=16;builder,loader=build_expert_growth,load_expert_growth;kwargs=dict(seed=a.seed+300000)
 with torch.random.fork_rng(devices=[]):target=LanguageModel(spec,artifacts.bytes,artifacts.lengths)
 w,receipt=builder(model,target,**kwargs);loader(model,target,w,receipt,**kwargs)
 target_opt=build_optimizer(target,cfg['optim']);migration=migrate_optimizer_state(model,target,opt,target_opt,receipt)
 params=target.parameter_count();assert 49000000<=params<=100000000
 if a.kind!='upcycle':stream.load_state_dict(source['stream'])
 budget,initial_stream=plan_mixture_budget(stream,a.continuation_targets,a.protection_targets,eos_id=artifacts.eos_id)
 # plan_mixture_budget restores its starting stream; use that exact pinned initial state.
 assert tree_sha256(stream.state_dict())==tree_sha256(initial_stream)
 mixpin=dict(leak_check_sha256=sha(a.leak_check),config_file_sha256=sha(a.mixture_config),config_sha256=stream.identity(),manifest=stream.state_dict()['manifest'])
 cumulative=prior.get('source_cumulative_tokens',0)+sum(r.get('train/scored_tokens',0) for r in source['rows'])
 payload=dict(schema='g5-puzzle-initializer/1',model=target.state_dict(),optimizer=target_opt.state_dict(),model_spec=target.spec,optimizer_layout=audit_optimizer(target,target_opt)['layout'],optimizer_settings=cfg['optim'],source_step=source['step'],step=0,source_checkpoint_sha256=a.checkpoint_sha256,source_manifest_sha256=a.source_manifest_sha256,train_sha256='mixture:'+str(stream.identity()),source_cumulative_tokens=cumulative,source_runtime=old['torch'],preparation_runtime=str(torch.__version__))
 for key in ['torch_rng','cuda_rng','python_rng','numpy_rng']:payload[key]=copy.deepcopy(source[key])
 payload['stream']=initial_stream;path=a.out/'initializer.pt';write_native_checkpoint(payload,path)
 arms=('AC' if a.branch=='fixed' else 'BD') if a.kind=='experts' else ('A' if a.branch=='fixed' else 'B')
 cal_seal=cal['seal'] if a.kind=='upcycle' and a.branch=='informed' else prior.get('calibration_seal')
 for arm in arms:
  lineage=dict(kind='four_stage_dense_channels',stage_kind=a.kind,stage_conversion=({'layer_map':kwargs['layer_map']} if a.kind=='depth' else {'seed':kwargs['seed']}),arm=arm,source_model_sha256=state_sha256(model.state_dict()),source_checkpoint_sha256=a.checkpoint_sha256,source_manifest_sha256=a.source_manifest_sha256,expert_receipt=receipt,optimizer_migration=migration,parent_map=receipt.get('parent_map',list(range(spec['moe']['num_experts']))),calibration_seal=cal_seal,route_window=[0,budget['protection_updates']],family_distinct=a.kind=='experts' and arm in 'CD',route_sample_bias=True,mixture_pin=mixpin,ancestor_lineage=prior,source_cumulative_tokens=cumulative,scope='Selected trained dense shared channels; trained intermediates; no function preservation claim')
  lineage['conversion_sha256']=tree_sha256(lineage)
  desc=dict(schema='g5-puzzle-arm/1',arm=arm,seed=a.seed,initializer=dict(path=path.name,sha256=sha(path)),lineage=lineage,parameter_count=params,budget=budget,quality_eligible=False,GPU_qualification_required=True,overnight_launch_enabled=False);desc['seal']=tree_sha256(desc);dump(a.out/(arm+'.json'),desc)
 dump(a.out/'summary.json',dict(parameters=params,budget=budget,arms=list(arms),stage=a.kind,branch=a.branch))
if __name__=='__main__':main()
