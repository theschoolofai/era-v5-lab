"""Prepare a resumable whole-document subset of verified sample-v0 shards.

Keeps existing token IDs/EOS, removes exact normalized-content duplicates and
inherits matching approved v2 clearance. No cleaning, re-tokenization or training.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import struct
import time
import zipfile

import numpy as np
import pyarrow.parquet as pq

WINDOW_DTYPE=np.dtype([('start','<u8'),('length','<u4'),('previous','<u4'),('slice','u1')])
V2='2826a3b883210c653979103c09ce1c79e40fc4f7034b54027f2836482370d22a'

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()

def write_json(path,value):
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf8');temporary.replace(path)

def receipts(directory,names):
    return {name:dict(sha256=digest(directory/name),bytes=(directory/name).stat().st_size) for name in names}

def content_hash(ids,rows,lengths):
    h=hashlib.sha256();count=0
    for start in range(0,len(ids),4096):
        chunk=ids[start:start+4096];lens=lengths[chunk]
        data=rows[chunk][np.arange(rows.shape[1])[None,:]<lens[:,None]].tobytes()
        h.update(data);count+=len(data)
    return h.digest(),count

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['archive','audit','clearance','artifact-receipt','byte-table','out']:
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--content-tokens',type=int,default=128_000_000)
    parser.add_argument('--seq-len',type=int,default=2048)
    parser.add_argument('--selection-seed',type=int,default=20261128)
    parser.add_argument('--max-document-tokens',type=int,default=65536)
    args=parser.parse_args()
    args.out=args.out.resolve()
    if args.out.exists():parser.error('Prepared pools are immutable; choose a fresh output directory')
    if args.content_tokens<1 or args.seq_len<1:parser.error('Positive pool and sequence sizes required')
    audit=json.loads(args.audit.read_text(encoding='utf8'));clearance=json.loads(args.clearance.read_text(encoding='utf8'))
    if audit['status']!='PASS' or clearance.get('set_sha256')!=V2 or clearance.get('flagged')!=0:
        raise ValueError('Verified input audit and approved v2 clearance required')
    if not all(x['match'] for x in clearance['checks']):raise ValueError('Source clearance contains unmatched payloads')
    artifact=json.loads(args.artifact_receipt.read_text(encoding='utf8'))['identity']
    if digest(args.byte_table)!=artifact['table_file_sha256']:raise ValueError('Byte table changed')
    with np.load(args.byte_table,allow_pickle=False) as table:raw_rows=table['bytes'];raw_lengths=table['lengths']
    sources=sorted(audit['results'],key=lambda x:x['shard_id'])
    total=sum(x['content_tokens'] for x in sources)
    plan=dict(schema='g5-growth-pool/1',parent_audit_sha256=digest(args.audit),clearance_sha256=digest(args.clearance),
        artifact=artifact,selection_seed=args.selection_seed,content_tokens=args.content_tokens,seq_len=args.seq_len,
        max_document_tokens=args.max_document_tokens,source_payloads={x['shard_id']:x['payload_sha256'] for x in sources},
        mixture='Proportional to sample-v0 shard content-token counts; whole eligible documents; no production-mixture claim')
    building=args.out.with_name(args.out.name+'.building');building.mkdir(parents=True,exist_ok=True)
    plan_path=building/'prepare-plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text(encoding='utf8'))!=plan:raise ValueError('Preparation inputs changed; do not reuse old parts')
    if not plan_path.exists():write_json(plan_path,plan)
    parts=building/'parts';parts.mkdir(exist_ok=True)
    seen=set();prefix='root';results=[];started=time.perf_counter()
    filenames=['tokens.bin','windows.bin','document_hashes.bin','documents.jsonl','skiplist.jsonl']
    with zipfile.ZipFile(args.archive) as archive:
        names={Path(i.filename).name:i for i in archive.infolist() if not i.is_dir()}
        for source in sources:
            sid=source['shard_id'];part=parts/sid;part.mkdir(exist_ok=True)
            ready=part/'complete.json'
            if ready.exists():
                receipt=json.loads(ready.read_text(encoding='utf8'))
                if receipt['prior_prefix']!=prefix or receipt['payload_sha256']!=source['payload_sha256']:raise ValueError('Part prefix/source changed')
                for name,r in receipt['files'].items():
                    if digest(part/name)!=r['sha256']:raise ValueError('Completed part corrupted: '+sid+'/'+name)
                hashes=(part/'document_hashes.bin').read_bytes();seen.update(hashes[i:i+32] for i in range(0,len(hashes),32))
                prefix=digest(ready);results.append(receipt)
                print(json.dumps({'shard':sid,'action':'verified_skip'}),flush=True);continue
            manifest=json.loads(archive.read(names[sid+'.json']))
            index_blob=archive.read(names[sid+'.idx.npy']);docs_blob=archive.read(names[sid+'.docs.parquet'])
            if (hashlib.sha256(index_blob).hexdigest()!=manifest['index_sha256']
                    or hashlib.sha256(docs_blob).hexdigest()!=manifest['sample_metadata_sha256']):raise ValueError('Source sidecar changed')
            index=np.load(io.BytesIO(index_blob),allow_pickle=False)
            doc_ids=pq.read_table(io.BytesIO(docs_blob),columns=['doc_id']).column('doc_id').to_pylist()
            info=names[sid+'.bin']
            if info.compress_type!=zipfile.ZIP_STORED or info.flag_bits&1:raise ValueError('Expected stored unencrypted token members')
            with args.archive.open('rb') as raw:
                raw.seek(info.header_offset);header=raw.read(30)
                name_size,extra_size=struct.unpack_from('<HH',header,26)
                offset=info.header_offset+30+name_size+extra_size
            mapped=np.memmap(args.archive,mode='r',dtype='u1',offset=offset,shape=(info.file_size,))
            if hashlib.sha256(mapped).hexdigest()!=source['payload_sha256']:raise ValueError('Source payload changed: '+sid)
            ids_all=mapped[1024:].view('<u4')
            seed=args.selection_seed+int.from_bytes(hashlib.sha256(sid.encode()).digest()[:8],'little')
            order=np.random.default_rng(seed).permutation(len(index)-1)
            quota=max(1,int(np.ceil(args.content_tokens*source['content_tokens']/total)))
            content=bytes_count=docs=duplicates=target_offset=windows=0;buffer=[]
            handles={name:(part/name).open('wb') for name in filenames}
            try:
                for doc_index in order.tolist():
                    ids=ids_all[int(index[doc_index]):int(index[doc_index+1])]
                    if len(ids)<2 or len(ids)-1>args.max_document_tokens:continue
                    if int(ids[-1])!=130822:raise ValueError('Document lacks EOS')
                    hashed,nbytes=content_hash(ids[:-1],raw_rows,raw_lengths)
                    if hashed in seen:
                        duplicates+=1
                        handles['skiplist.jsonl'].write((json.dumps(dict(shard_id=sid,doc_id=str(doc_ids[doc_index]),reason='exact_normalized_content_duplicate',sha256=hashed.hex()))+'\n').encode())
                        continue
                    seen.add(hashed);ids.tofile(handles['tokens.bin']);handles['document_hashes.bin'].write(hashed)
                    for start in range(0,len(ids),args.seq_len):
                        buffer.append((target_offset+start,min(args.seq_len,len(ids)-start),artifact['bos_id'] if start==0 else int(ids[start-1]),0));windows+=1
                    if len(buffer)>=50000:
                        np.asarray(buffer,dtype=WINDOW_DTYPE).tofile(handles['windows.bin']);buffer=[]
                    handles['documents.jsonl'].write((json.dumps(dict(shard_id=sid,source_document_index=doc_index,
                        doc_id=str(doc_ids[doc_index]),sha256=hashed.hex(),content_tokens=len(ids)-1,normalized_utf8_bytes=nbytes))+'\n').encode())
                    docs+=1;content+=len(ids)-1;bytes_count+=nbytes;target_offset+=len(ids)
                    if content>=quota:break
                if buffer:np.asarray(buffer,dtype=WINDOW_DTYPE).tofile(handles['windows.bin'])
            finally:
                for handle in handles.values():handle.close()
                del ids,ids_all;mapped._mmap.close()
            receipt=dict(shard_id=sid,payload_sha256=source['payload_sha256'],domain=source['domain'],prior_prefix=prefix,
                quota_content_tokens=quota,content_tokens=content,eos_targets=docs,documents=docs,windows=windows,
                targets=target_offset,normalized_utf8_bytes=bytes_count,duplicates_dropped=duplicates,files=receipts(part,filenames))
            write_json(ready,receipt);prefix=digest(ready);results.append(receipt)
            print(json.dumps({'shard':sid,'action':'prepared','content_tokens':content,'duplicates_dropped':duplicates}),flush=True)
    final=building/'assembled';final.mkdir(exist_ok=True);cache=final/'windows';cache.mkdir(exist_ok=True)
    output={name:(cache/name if name.endswith('.bin') else final/name).open('wb') for name in filenames}
    offset=0
    try:
        for r in results:
            part=parts/r['shard_id']
            for name in filenames:
                if name=='windows.bin':
                    rows=np.fromfile(part/name,dtype=WINDOW_DTYPE);rows['start']+=offset;rows.tofile(output[name])
                else:
                    with (part/name).open('rb') as stream:
                        for chunk in iter(lambda:stream.read(4*1024*1024),b''):output[name].write(chunk)
            offset+=r['targets']
    finally:
        for handle in output.values():handle.close()
    summary=dict(tokens=offset,windows=sum(r['windows'] for r in results),raw_bytes=sum(r['normalized_utf8_bytes'] for r in results),
        document_count=sum(r['documents'] for r in results),slice_raw_bytes={})
    metadata=dict(identity=dict(format=1,artifacts=artifact,seq_len=args.seq_len,input_sha256=digest(plan_path),boundary_policy='bos_then_text_and_eos'),
        summary=summary,files=receipts(cache,['tokens.bin','windows.bin','document_hashes.bin']),slice_names=[None])
    write_json(cache/'metadata.json',metadata)
    declaration=dict(schema='g5-shard-windows/1',purpose='scientific_training',boundary_policy='bos_then_text_and_eos',
        eos_id=130822,seq_len=args.seq_len,cache_directory='windows',metadata_sha256=digest(cache/'metadata.json'),
        source_shards=[{k:r[k] for k in ['shard_id','payload_sha256','domain','content_tokens','documents']} for r in results],
        exact_dedup=dict(completed=True,method='sha256 normalized UTF-8 content, EOS excluded',duplicates_dropped=sum(r['duplicates_dropped'] for r in results)),
        selection=plan,documents=dict(path='documents.jsonl',sha256=digest(final/'documents.jsonl')),
        skiplist=dict(path='skiplist.jsonl',sha256=digest(final/'skiplist.jsonl')))
    write_json(final/'train.shard-windows.json',declaration)
    inherited=dict(status='PASS_INHERITED_UNCHANGED_SUBSET',input_sha256=digest(final/'train.shard-windows.json'),
        fingerprint_version='v2',set_sha256=V2,scope='full',flagged=0,canary_hits=0,
        source_shards=declaration['source_shards'],parent_clearance_sha256=digest(args.clearance),
        note='Unmodified documents selected from exact payloads covered by the matching G9 full-set v2 receipts; no new scan claimed.')
    write_json(final/'train-v2-clearance.json',inherited)
    report=dict(status='PREPARED',content_tokens=sum(r['content_tokens'] for r in results),eos_targets=summary['document_count'],
        total_loss_targets=summary['tokens'],documents=summary['document_count'],windows=summary['windows'],
        duplicates_dropped=declaration['exact_dedup']['duplicates_dropped'],seq_len=args.seq_len,
        elapsed_seconds=time.perf_counter()-started,selection=plan['mixture'],
        tokenization='Original shard IDs reused; no re-tokenization',fingerprints='approved v2, inherited matching full-set receipts')
    write_json(final/'preparation.json',report)
    if final.parent!=building or args.out.parent!=building.parent:raise ValueError('Unexpected publication path')
    final.rename(args.out)
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
