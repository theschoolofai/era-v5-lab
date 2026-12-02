"""Verified import of a prepared A-D initializer into a fresh native trainer stage."""
import copy,json
import torch
from .growth_optimizer import tree_sha256,audit_optimizer
from .growth_reference import _schema, tensor_sha256

def validate_arm(d):
    if d.get('schema')!='g5-puzzle-arm/1' or d.get('arm') not in ['A','B','C','D'] or d.get('seal')!=tree_sha256({k:v for k,v in d.items() if k!='seal'}):
        raise ValueError('Puzzle arm descriptor schema/seal differs')
    from .growth_arms import ARMS
    policy=ARMS[d['arm']];lineage=d.get('lineage',{})
    if (lineage.get('arm')!=d['arm'] or type(lineage.get('family_distinct')) is not bool
            or lineage['family_distinct']!=policy['family_distinct'] or lineage.get('route_sample_bias') is not True):
        raise ValueError('Puzzle arm label and routing policy differ')
    seal=lineage.get('calibration_seal')
    if lineage.get('kind')=='dense_full_shared_and_expert_growth':
        if seal is not None or lineage.get('lr_warmup_frac')!=(.10 if d['arm'] in 'BD' else .05):raise ValueError('Dense arm LR policy differs')
    elif policy['informed_shared'] != (isinstance(seal,str) and len(seal)==64):
        raise ValueError('Informed arm must bind its calibration receipt')
    if lineage.get('conversion_sha256')!=tree_sha256({k:v for k,v in lineage.items() if k!='conversion_sha256'}):
        raise ValueError('Puzzle conversion lineage seal differs')
    return d

def read_arm(path):
    return validate_arm(json.loads(path.read_text(encoding='utf8')))

def import_initializer(path,descriptor,model,optimizer,identity,identity_hash,run_id,sha_file):
    validate_arm(descriptor)
    if sha_file(path)!=descriptor['initializer']['sha256']:raise ValueError('Puzzle initializer hash differs')
    state=torch.load(path,map_location='cpu',weights_only=False)
    if state.get('schema')!='g5-puzzle-initializer/1' or state['step']!=0:raise ValueError('Puzzle initializer is not a fresh stage')
    if state['model_spec']!=model.spec or model.parameter_count()!=descriptor['parameter_count']:raise ValueError('Puzzle architecture differs')
    if state['train_sha256']!=identity['train_sha256']:raise ValueError('Puzzle training pool differs')
    if state['preparation_runtime']!=str(torch.__version__):raise ValueError('Initializer preparation runtime differs')
    layout=audit_optimizer(model,optimizer)['layout']
    if layout!=state['optimizer_layout']:raise ValueError('Puzzle optimizer membership differs')
    if descriptor['lineage']['source_checkpoint_sha256']!=state['source_checkpoint_sha256'] or descriptor['lineage']['source_manifest_sha256']!=state['source_manifest_sha256']:raise ValueError('Puzzle source file pins differ')
    for key in ['name','lr','muon_lr','weight_decay','betas','eps']:
        if identity['config']['optim'].get(key)!=state['optimizer_settings'].get(key):raise ValueError('Puzzle optimizer policy or peak rates changed: '+key)
    _schema(state['model'],model.state_dict(),'puzzle initializer')
    # A descriptor cannot relabel a fixed-channel payload as an informed-channel arm.
    receipt=descriptor['lineage']['expert_receipt']
    entries=receipt['entries']
    targets={entry['target_key']:entry['target_sha256'] for entry in entries}
    if len(targets)!=len(entries) or set(targets)!=set(state['model']):
        raise ValueError('Puzzle conversion receipt does not cover the target keyspace')
    if receipt['target_spec']!=state['model_spec'] or any(tensor_sha256(value)!=targets[key] for key,value in state['model'].items()):
        raise ValueError('Puzzle payload weights differ from its arm conversion receipt')
    for key,value in model.named_buffers():
        if not key.startswith('blocks.') and key in state['model'] and not torch.equal(value.detach().cpu(),state['model'][key].cpu()):raise ValueError('Puzzle static buffer differs: '+key)
    optimizer.load_state_dict(state['optimizer'])
    audit_optimizer(model,optimizer)
    lineage=copy.deepcopy(descriptor['lineage']);lineage['source_cumulative_tokens']=state['source_cumulative_tokens']
    result={key:state[key] for key in ['model','optimizer','stream','torch_rng','cuda_rng','python_rng','numpy_rng']}
    result.update(step=0,trace=[],ntp_trace=[],rows=[],wall_seconds=0.,identity_sha256=identity_hash,run_id=run_id,route_window=lineage['route_window'],growth_native=dict(schema_version=1,identity=identity,optimizer_layout=layout,lineage=lineage))
    return result
