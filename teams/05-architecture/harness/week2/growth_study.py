"""Frozen growth studies: input/code pins, deterministic budgets and launch gates."""
import copy
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch
import yaml

from .config import load_runtime, validate

V2_SHA = '2826a3b883210c653979103c09ce1c79e40fc4f7034b54027f2836482370d22a'
HELDOUT_SHA = '21c6e4b2df8dae9d69e254f4a00fc934d2a3c70f0675065a03724299d94312bb'
SOURCES_SHA = '95585a25bdccb077130432d49b6427c5ff5f756d5b43b9c7033803326f65e0d6'
SCHEMA = 'g5-growth-study/1'
KINDS = {'dense','continue','upcycle','depth','experts','shared'}

class StudyError(ValueError):
    pass

def sha_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf8')

def seal(value):
    return hashlib.sha256(canonical(value)).hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf8'))

def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    blob=json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(blob,encoding='utf8');temporary.replace(path)

def sampler_hash(state):
    h=hashlib.sha256()
    order=state['order'].numpy() if isinstance(state['order'],torch.Tensor) else np.asarray(state['order'])
    h.update(order.astype('<i8',copy=False).tobytes())
    h.update(str(state['offset']).encode())
    h.update(state['rng'].numpy().tobytes())
    return h.hexdigest()

def initial_sampler(count,seed):
    g=torch.Generator().manual_seed(seed)
    order=torch.randperm(count,generator=g)
    return dict(order=order,offset=0,rng=g.get_state())

def advance_budget(lengths,eos_counts,state,batch_size,minimum):
    """Round up to a complete native batch; pin exact per-seed exposure before training."""
    if type(minimum) is not int or minimum<=0:raise StudyError('Token budgets must be positive integers')
    state=dict(order=state['order'],offset=state['offset'],rng=state['rng'].clone())
    g=torch.Generator().set_state(state['rng']);steps=tokens=eos=0
    while tokens<minimum:
        indices=[]
        while len(indices)<batch_size:
            if state['offset']==len(state['order']):
                state['order']=torch.randperm(len(lengths),generator=g);state['offset']=0
            take=min(batch_size-len(indices),len(state['order'])-state['offset'])
            indices.extend(state['order'][state['offset']:state['offset']+take].tolist())
            state['offset']+=take
        tokens+=int(lengths[indices].sum());eos+=int(eos_counts[indices].sum());steps+=1
    state['rng']=g.get_state()
    return dict(steps=steps,loss_targets=tokens,content_targets=tokens-eos,eos_targets=eos,
                requested_minimum=minimum,rounding_overflow=tokens-minimum,
                final_sampler_sha256=sampler_hash(state)),state

def _pin(path,base):
    p=Path(path)
    if not p.is_absolute():p=base/p
    if p.is_symlink():raise StudyError('Linked input: '+str(p))
    p=p.resolve()
    if not p.is_file():raise StudyError('Missing input: '+str(p))
    return dict(path=str(p),sha256=sha_file(p))

def _code_pins(repo):
    team=repo/'teams/05-architecture'
    paths=[team/'harness/train_week2.py',team/'harness/launch_growth_study.py',
           team/'harness/prepare_growth_stage.py',team/'harness/sizing.py',*sorted((team/'harness/week2').glob('*.py')),
           repo/'teams/07-infrastructure/ckpt/ckpt.py']
    return {p.relative_to(repo).as_posix():sha_file(p) for p in paths}

def _stage_graph(plan):
    stages=plan.get('stages',[]);seen=set()
    if not stages:raise StudyError('Study needs stages')
    for s in stages:
        if set(s)-{'id','kind','parent','model','optim','tokens','conversion','comparison'}:
            raise StudyError('Unknown stage fields')
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',s.get('id','')) or s['id'] in seen:
            raise StudyError('Stage identifiers must be unique and path-safe')
        if s.get('kind') not in KINDS:raise StudyError('Unknown stage kind')
        if s['kind']=='dense':
            if s.get('parent') or s.get('conversion'):raise StudyError('Fresh dense source cannot have a parent')
        elif s.get('parent') not in seen:raise StudyError('Stages must follow their declared parent')
        if s['kind'] in {'upcycle','experts'} and 'seed_offset' not in s.get('conversion',{}):
            raise StudyError('Clone perturbation needs an explicit conversion seed offset')
        if s['kind']=='depth' and 'layer_map' not in s.get('conversion',{}):raise StudyError('Depth needs a layer map')
        seen.add(s['id'])
    return stages

def freeze(plan_path,repo,out):
    plan_path,repo,out=Path(plan_path).resolve(),Path(repo).resolve(),Path(out).resolve()
    if out.exists() and any(out.iterdir()):raise StudyError('Freeze into a fresh study directory')
    plan=read_json(plan_path)
    allowed={'schema','study_id','mode','seeds','inputs','sequence_length','batch_size','micro_batch_size',
             'base_arm','stages','protocol','acceptance','checkpoint_readiness'}
    if set(plan)-allowed or plan.get('schema')!=SCHEMA:raise StudyError('Unknown study schema or fields')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',plan.get('study_id','')):raise StudyError('Invalid study id')
    if plan.get('mode') not in {'engineering','scientific'}:raise StudyError('Explicit study mode required')
    seeds=plan.get('seeds',[])
    if not seeds or len(set(seeds))!=len(seeds) or any(type(x) is not int or x<0 for x in seeds):
        raise StudyError('Distinct nonnegative integer seeds required')
    if plan['mode']=='scientific' and len(seeds)<2:raise StudyError('Scientific comparisons require at least two seeds')
    for key in ['sequence_length','batch_size','micro_batch_size']:
        if type(plan.get(key)) is not int or plan[key]<=0:raise StudyError('Positive '+key+' required')
    if plan['micro_batch_size']>plan['batch_size']:raise StudyError('Micro batch exceeds batch')
    protocol=plan.get('protocol',{})
    screening=protocol.get('screening') is True
    if screening and (plan['mode']!='engineering' or len(seeds)<2 or sum(x['tokens'] for x in plan['stages'])*len(seeds)>8_000_000):raise StudyError('Screening requires engineering mode, two seeds and at most 8M scheduled tokens')
    if protocol.get('boundary_policy')!='bos_then_text_and_eos' or protocol.get('token_unit')!='loss_targets_including_eos':
        raise StudyError('Explicit BOS/EOS and token-count contracts required')
    if protocol.get('rounding')!='complete_batch_ceiling':raise StudyError('Declare complete-batch budget rounding')
    if not plan.get('acceptance'):raise StudyError('Predeclare acceptance checks before freezing')
    stages=_stage_graph(plan)
    required={'train','heldout','tokenizer','byte_table'}
    if not required<=set(plan['inputs']):raise StudyError('Missing required inputs')
    inputs={k:_pin(v,plan_path.parent) for k,v in plan['inputs'].items()}
    declaration=read_json(inputs['train']['path'])
    if declaration.get('seq_len')!=plan['sequence_length']:raise StudyError('Dataset window length differs')
    cache=(Path(inputs['train']['path']).parent/declaration['cache_directory']).resolve()
    if sha_file(cache/'metadata.json')!=declaration['metadata_sha256']:raise StudyError('Dataset metadata changed')
    metadata=read_json(cache/'metadata.json')
    if set(metadata['files'])!={'tokens.bin','windows.bin','document_hashes.bin'}:
        raise StudyError('Unexpected dataset payload names')
    for name,receipt in metadata['files'].items():
        if sha_file(cache/name)!=receipt['sha256']:raise StudyError('Dataset payload checksum mismatch: '+name)
        inputs['train_cache/'+name]=dict(path=str(cache/name),sha256=receipt['sha256'])
    inputs['train_cache/metadata.json']=dict(path=str(cache/'metadata.json'),sha256=declaration['metadata_sha256'])
    for role in ['documents','skiplist']:
        if role in declaration:
            extra=_pin(declaration[role]['path'],Path(inputs['train']['path']).parent)
            if extra['sha256']!=declaration[role]['sha256']:raise StudyError('Selection/dedup receipt changed')
            inputs['train_'+role]=extra
    rows=np.memmap(cache/'windows.bin',mode='r',dtype=[('start','<u8'),('length','<u4'),('previous','<u4'),('slice','u1')])
    tokens=np.memmap(cache/'tokens.bin',mode='r',dtype='<u4')
    lengths=np.asarray(rows['length']).astype(np.int64)
    eos_counts=(tokens[rows['start']+rows['length']-1]==declaration['eos_id']).astype(np.int64)
    rows._mmap.close();tokens._mmap.close()
    blockers=[]
    if plan['mode']=='scientific':
        if declaration.get('purpose')!='scientific_training':blockers.append('Training input is an engineering fixture')
        if inputs['heldout']['sha256']!=HELDOUT_SHA:blockers.append('Full final heldout_v1 is required')
        if inputs.get('heldout_sources',{}).get('sha256')!=SOURCES_SHA:blockers.append('Final heldout source mapping is required')
        for role in ['heldout_checksums','heldout_report','train_clearance']:
            if role not in inputs:blockers.append('Missing '+role)
        if 'train_clearance' in inputs:
            clearance=read_json(inputs['train_clearance']['path'])
            if (clearance.get('set_sha256')!=V2_SHA or clearance.get('scope')!='full'
                    or clearance.get('flagged')!=0 or clearance.get('canary_hits')!=0):
                blockers.append('Training clearance must be full approved v2 with zero flags/canaries')
            if clearance.get('input_sha256')!=inputs['train']['sha256']:
                blockers.append('Training clearance must bind the selected input declaration hash')
            selected={x['source_payload_sha256'] for x in declaration.get('source_documents',[])}
            selected.update(x['payload_sha256'] for x in declaration.get('source_shards',[]))
            cleared={x['payload_sha256'] for x in clearance.get('source_shards',[])}
            if not selected or not selected<=cleared:blockers.append('Training source payloads are not bound to the clearance receipt')
        if plan.get('checkpoint_readiness') is None:
            blockers.append('Missing matching Team7 lazy-state checkpoint readiness proof')
        else:
            inputs['checkpoint_readiness']=_pin(plan['checkpoint_readiness'],plan_path.parent)
            proof=read_json(inputs['checkpoint_readiness']['path'])
            required_checks={'step_zero','lazy_muon','lazy_adamw','missing_populated_state_rejected'}
            if (proof.get('status')!='PASS' or proof.get('torch')!=str(torch.__version__)
                    or proof.get('checkpoint_code_sha256')!=sha_file(repo/'teams/07-infrastructure/ckpt/ckpt.py')
                    or proof.get('optimizer_code_sha256')!=sha_file(repo/'teams/05-architecture/harness/week2/optim.py')
                    or any(proof.get('checks',{}).get(k) is not True for k in required_checks)):
                blockers.append('Team7 readiness proof does not pass for this optimizer/checkpoint revision')
            if proof.get('test_log'):
                log_pin=_pin(proof['test_log']['path'],Path(inputs['checkpoint_readiness']['path']).parent)
                if log_pin['sha256']!=proof['test_log']['sha256']:blockers.append('Checkpoint test log changed')
                inputs['checkpoint_test_log']=log_pin
        if not declaration.get('exact_dedup',{}).get('completed'):
            blockers.append('Selected training pool needs an exact-content dedup receipt')
        if protocol.get('budget_scope') not in {'per_stage','per_lineage'}:blockers.append('Resolve token budget scope')
    out.mkdir(parents=True)
    team=repo/'teams/05-architecture'
    arm_dir=team/'configs/arms'/('study-'+plan['study_id'])
    if arm_dir.exists():raise StudyError('Study arm namespace already exists')
    arm_dir.mkdir()
    runtime=copy.deepcopy(yaml.safe_load((team/'configs/runtime.yaml').read_text(encoding='utf8')))
    runtime['run']['micro_batch_size']=plan['micro_batch_size']
    runtime['run']['eval_every_steps']=int(protocol.get('eval_every_steps',50))
    if runtime['run']['eval_every_steps']<1:raise StudyError('Evaluation cadence must be positive')
    runtime_path=team/'configs'/('runtime-study-'+plan['study_id']+'.yaml')
    if runtime_path.exists():raise StudyError('Study runtime namespace already exists')
    runtime_path.write_text(yaml.safe_dump(runtime,sort_keys=False),encoding='utf8')
    compiled=[];comparisons={}
    for seed in seeds:
        states={};cumulative={};batches={}
        for s in stages:
            parent=states.get(s.get('parent'))
            initial=parent if parent is not None else initial_sampler(len(lengths),seed)
            budget,end=advance_budget(lengths,eos_counts,initial,plan['batch_size'],s['tokens'])
            if plan['mode']=='engineering' and budget['steps']>(2000 if screening else 10):raise StudyError('Engineering stages are limited to ten updates')
            if plan['mode']=='scientific' and protocol.get('budget_scope')=='per_stage' and not 100_000_000<=budget['loss_targets']<=500_000_000:
                blockers.append('Stage token exposure outside 100M-500M: '+s['id'])
            states[s['id']]=end
            cumulative[s['id']]=cumulative.get(s.get('parent'),0)+budget['loss_targets']
            arm=arm_dir/(s['id']+'-s'+str(seed)+'.yaml')
            # Arm inheritance stays in the lab's lead profile tree; only this study gets a new runtime.
            base_arm=plan.get('base_arm','dryrun2.yaml')
            if Path(base_arm).name!=base_arm:raise StudyError('Base arm must name a file in configs/arms')
            body=dict(inherit='../'+base_arm,intended=dict(arm=s['id'],comparison_final=False),
                model=s.get('model',{}),optim=s.get('optim',{}),
                run=dict(seed=seed,steps=budget['steps'],batch_size=plan['batch_size'],max_time_min=100000,
                         tst=False,dtype='fp32' if screening else 'bf16'))
            if 'ffn_hidden' in body['model'].get('moe',{}):body['intended']['instructor_expert_ffn']=body['model']['moe']['ffn_hidden']
            arm.write_text(yaml.safe_dump(body,sort_keys=False),encoding='utf8')
            cfg=load_runtime(arm,runtime_path)
            if plan['mode']=='engineering' and protocol.get('device','cpu')=='cpu':cfg['run']['dtype']='fp32'
            errors=validate(cfg)
            if errors:raise StudyError('; '.join(errors))
            if plan['mode']=='scientific' and cfg['optim']['name']!='muon':
                blockers.append('TSAI Muon/AdamW shape policy required: '+s['id'])
            conversion=copy.deepcopy(s.get('conversion',{}))
            if 'seed_offset' in conversion:conversion['seed']=conversion.pop('seed_offset')+seed
            key=s['id']+'-s'+str(seed)
            record=dict(key=key,id=s['id'],kind=s['kind'],parent=(s['parent']+'-s'+str(seed)) if s.get('parent') else None,
                seed=seed,budget=budget,initial_sampler_sha256=sampler_hash(initial),
                cumulative_loss_targets=cumulative[s['id']],arm=dict(path=str(arm),sha256=sha_file(arm)),
                resolved_config=cfg,conversion=conversion,comparison=s.get('comparison'))
            record['initial_batches']=batches.get(s.get('parent'),0)
            batches[s['id']]=record['initial_batches']+budget['steps']
            from sizing import count,spec
            m=cfg['model'];e=m['moe']
            record['parameter_count']=count(spec(m['n_embd'],m['n_layer'],m['n_head'],m['n_kv_head'],
                e['ffn_hidden'],num_experts=e['num_experts'],num_shared=e['num_shared'],top_k=e['top_k'],
                vocab=m['vocab_size'],head=m['head_mode'],mtp=m['mtp']))['total']
            if plan['mode']=='scientific' and not 49_000_000<=record['parameter_count']<=100_000_000:
                blockers.append('Model outside 49M-100M: '+s['id'])
            compiled.append(record)
            if s.get('comparison'):
                group=(seed,s['comparison'])
                signature=(record['initial_sampler_sha256'],budget['loss_targets'],budget['final_sampler_sha256'])
                if group in comparisons and comparisons[group]!=signature:raise StudyError('Unmatched data exposure in comparison '+s['comparison'])
                comparisons[group]=signature
        if plan['mode']=='scientific' and protocol.get('budget_scope')=='per_lineage':
            leaves=set(states)-{s.get('parent') for s in stages}
            if any(not 100_000_000<=cumulative[s]<=500_000_000 for s in leaves):blockers.append('Lineage exposure outside 100M-500M')
    payload=dict(schema=SCHEMA,study_id=plan['study_id'],mode=plan['mode'],plan_sha256=sha_file(plan_path),
        inputs=inputs,repo=str(repo),runtime=dict(path=str(runtime_path),sha256=sha_file(runtime_path)),
        code_files=_code_pins(repo),torch=str(torch.__version__),seeds=seeds,protocol=protocol,
        acceptance=plan['acceptance'],stages=compiled,launch_blockers=sorted(set(blockers)),
        checkpoint_readiness=plan.get('checkpoint_readiness'),
        total_unique_scheduled_loss_targets=sum(s['budget']['loss_targets'] for s in compiled))
    if plan['mode']=='engineering' and sum(s['budget']['steps'] for s in compiled)>(5000 if screening else 100):
        raise StudyError('An engineering study is limited to 100 scheduled updates')
    stage_order={stage['id']:index for index,stage in enumerate(stages)}
    payload['stages'].sort(key=lambda s:(stage_order[s['id']],seeds.index(s['seed'])))
    manifest=dict(payload=payload,sha256=seal(payload))
    write_json(out/'frozen-study.json',manifest)
    return manifest

def load_frozen(path,*,verify=True):
    manifest=read_json(path);payload=manifest.get('payload',{})
    if manifest.get('sha256')!=seal(payload) or payload.get('schema')!=SCHEMA:raise StudyError('Frozen study seal/schema mismatch')
    if verify:
        pins=[*payload['inputs'].values(),payload['runtime'],*[s['arm'] for s in payload['stages']]]
        for receipt in pins:
            if sha_file(receipt['path'])!=receipt['sha256']:raise StudyError('Pinned study input changed: '+receipt['path'])
        for relative,want in payload['code_files'].items():
            if sha_file(Path(payload['repo'])/relative)!=want:raise StudyError('Pinned study code changed: '+relative)
        if payload['torch']!=str(torch.__version__):raise StudyError('Study PyTorch environment changed')
    return manifest

def stage_record(manifest,key):
    for stage in manifest['payload']['stages']:
        if stage['key']==key:return stage
    raise StudyError('Stage is not in the frozen study')

def expected_sampler(manifest,key,completed=0):
    p=manifest['payload'];s=stage_record(manifest,key)
    declaration=read_json(p['inputs']['train']['path'])
    metadata=read_json(Path(p['inputs']['train']['path']).parent/declaration['cache_directory']/'metadata.json')
    count=metadata['summary']['windows']
    drawn=(s['initial_batches']+completed)*s['resolved_config']['run']['batch_size']
    epoch=(drawn-1)//count if drawn else 0
    g=torch.Generator().manual_seed(s['seed'])
    for _ in range(epoch+1):order=torch.randperm(count,generator=g)
    return dict(order=order,offset=drawn-epoch*count,rng=g.get_state())

def verify_stage_arguments(manifest,key,cfg,args):
    p=manifest['payload'];s=stage_record(manifest,key)
    if cfg!=s['resolved_config']:raise StudyError('Resolved stage configuration differs from frozen study')
    mapping={'train':'train_data','heldout':'heldout_data','tokenizer':'tokenizer','byte_table':'byte_table',
             'heldout_sources':'heldout_sources','heldout_checksums':'heldout_sha256','heldout_report':'heldout_report'}
    for role,argument in mapping.items():
        value=getattr(args,argument,None)
        if role in p['inputs'] and (value is None or Path(value).resolve()!=Path(p['inputs'][role]['path'])):
            raise StudyError('Stage input differs: '+role)
    if args.smoke!=(p['mode']=='engineering'):raise StudyError('Study mode and trainer smoke flag differ')
    if args.device!=p['protocol'].get('device','cuda' if p['mode']=='scientific' else 'cpu'):
        raise StudyError('Study device differs from the frozen protocol')
    if p['mode']=='scientific' and p['launch_blockers']:
        raise StudyError('Scientific launch blocked: '+'; '.join(p['launch_blockers']))
    return s
