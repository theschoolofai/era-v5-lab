"""Audit the review evidence without training or implicit network access."""
import argparse,csv,hashlib,io,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def validate_completion_records(collection,index,rows):
    archived={e['path']:e for e in index['files']}
    assert collection['source_commit']==index['source_commit']
    receipts=collection['receipts'];assert len(receipts)==24
    by_key={e['record']['stage_key']:e for e in receipts};assert len(by_key)==24
    assert len(rows)==24
    parent_hashes={e['sha256'] for e in receipts}
    for row in rows:
        key=f"{row['stage']}-s{row['seed']}";entry=by_key[key];record=entry['record']
        assert record['steps']==row['steps'] and record['loss_targets']==row['targets'],key
        assert archived[entry['path']]['sha256']==entry['sha256'],key
        assert record['parent_receipt_sha256'] is None or record['parent_receipt_sha256'] in parent_hashes,key
    return receipts

def audit(root=ROOT,verify_archive_source=False):
    root=Path(root)
    collected={}
    sources={}
    for name,expected in [('evidence/shared-qualification-v1/recovery-records.json',12),('evidence/trained-state-recovery/recovery-records.json',16),('evidence/lr-reset-v1/records.json',8)]:
        group=json.loads((root/name).read_text(encoding='utf8'))
        assert len(group['records'])==expected
        for path,item in group['records'].items():
            assert path not in collected and hashlib.sha256(item['text'].encode('utf8')).hexdigest()==item['sha256']
            collected[path]=item
            sources[path]=group['source_commit']
    def read(name):
        return json.loads(collected[name]['text']) if name in collected else json.loads((root/name).read_text(encoding='utf8'))
    index=read('ARCHIVE_INDEX.json'); archived={e['path']:e for e in index['files']}
    assert len(archived)==len(index['files'])
    collection=read('evidence/kaggle-screen-v1/results/completion-receipts.json')
    rows=read('evidence/kaggle-screen-v1/results/audit.json')['rows']
    receipts=validate_completion_records(collection,index,rows)
    trained=read('evidence/trained-state-recovery/verification.json');assert trained['status']=='PASS' and not trained['issues']
    assert len(trained['comparisons'])==8
    for row in trained['comparisons']:
        q=read('evidence/trained-state-recovery/'+row['comparison']);assert q['pass_all'] and all(v is True for v in q['checks'].values())
        assert q['hashes']['full']==q['hashes']['resumed']
        kill=read('evidence/trained-state-recovery/'+row['proof']);assert kill['returncode']==-9 and kill['signal']=='SIGKILL'
    transition=[name for name in collected if name.startswith('evidence/shared-qualification-v1/')];assert len(transition)==12
    for path in transition:
        q=read(path);assert all(v is True for v in q['checks'].values())
    gpu=read('evidence/current-runtime-gpu/verification.json');assert gpu['status']=='PASS' and gpu['stage_seed_cases']==8 and gpu['reported_checks_verified']==132
    for seed in gpu['records'].values():
        assert seed['summary']['pass_all'] and len(seed['summary']['stages'])==4
        for stage in seed['summary']['stages']:assert stage['pass_all'] and all(v is True for v in stage['checks'].values())
        for stage in seed['stages'].values():assert stage['kill']['returncode']==-9 and stage['baseline']['final_model_sha256']==stage['resumed']['final_model_sha256']
    run2=read('evidence/run2-study/audit.json');assert not run2['failed'] and run2['continuations']==20 and run2['checks']==345
    lr=read('evidence/lr-length-v1/audit.json');assert lr['status']=='PASS' and not lr['failed'] and lr['checks']==12400
    verified=0
    if verify_archive_source:
        repo=ROOT.parents[3];specs=[index['source_commit']+':'+index['source_root']+'/'+e['path'] for e in index['files']]
        process=subprocess.run(['git','cat-file','--batch'],input=('\n'.join(specs)+'\n').encode(),capture_output=True,cwd=repo,check=True)
        stream=io.BytesIO(process.stdout)
        for entry in index['files']:
            header=stream.readline().decode().split();assert len(header)==3 and header[1]=='blob', 'Fetch the source commit named in ARCHIVE_INDEX.md'
            raw=stream.read(int(header[2]));assert stream.read(1)==b'\n'
            assert len(raw)==entry['bytes'] and hashlib.sha256(raw).hexdigest()==entry['sha256'],entry['path']
            if entry['path'].endswith('/completed.json'):
                item=next(e for e in receipts if e['path']==entry['path']);assert json.loads(raw)==item['record'],entry['path']
            verified+=1
        for path,item in collected.items():
            source=subprocess.run(['git','show',sources[path]+':teams/05-architecture/lab5/growth/'+path],cwd=repo,capture_output=True,check=True).stdout
            assert source==item['text'].encode('utf8'),path
    return {'status':'PASS','completion_records':24,'trained_comparisons_and_kill_proofs':8,'transition_check_records':12,'synthetic_gpu_stage_seed_cases':8,'synthetic_gpu_reported_checks':132,'run2_recorded_checks':345,'run3_recorded_checks':12400,'archived_payloads_verified':verified,'collected_record_hashes_checked':len(collected),'collected_source_bytes_verified':len(collected) if verify_archive_source else 0,'scope':'Checks committed records and optional exact archived bytes; does not rerun training or recompute excluded checkpoint tensors'}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--verify-archive-source',action='store_true');args=p.parse_args();print(json.dumps(audit(verify_archive_source=args.verify_archive_source),indent=2))
if __name__=='__main__':main()
