"""Make a small, hash-bound engineering fixture from the verified sample-v0 ZIP.

Reads stored ZIP token members by memory map; retains original token IDs and EOS.
Not the scientific data mix, a decontamination certificate, or a training launch.
Requires numpy, pyarrow and tokenizers==0.23.3 (the version the lab's images pin; 1.0 removes
Tokenizer.encode, #2242); does not require torch.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import struct
import zipfile

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

WINDOW_DTYPE = np.dtype([('start','<u8'),('length','<u4'),('previous','<u4'),('slice','u1')])

def sha(blob):
    return hashlib.sha256(blob).hexdigest()

def write_json(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf8')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ['archive','audit','artifact-receipt','tokenizer','byte-table','heldout','out']:
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--seq-len',type=int,default=64)
    args=parser.parse_args()
    if args.seq_len<=0:parser.error('Sequence length must be positive')
    if args.out.exists() and any(args.out.iterdir()):parser.error('Use a fresh output directory')
    args.out.mkdir(parents=True,exist_ok=True)
    cache=args.out/'windows';cache.mkdir()
    audit=json.loads(args.audit.read_text(encoding='utf8'))
    if audit['status']!='PASS':raise ValueError('Parent payload audit did not pass')
    artifact=json.loads(args.artifact_receipt.read_text(encoding='utf8'))['identity']
    if sha(args.tokenizer.read_bytes())!=artifact['tokenizer_sha256']:raise ValueError('Tokenizer changed')
    if sha(args.byte_table.read_bytes())!=artifact['table_file_sha256']:raise ValueError('Byte table changed')
    tokenizer=Tokenizer.from_file(str(args.tokenizer));tokenizer.no_padding();tokenizer.no_truncation()
    eos=tokenizer.token_to_id('<|endoftext|>');bos=artifact['bos_id']
    with np.load(args.byte_table,allow_pickle=False) as table:
        raw_rows=table['bytes'];raw_lengths=table['lengths']
    token_parts=[];window_rows=[];hashes=[];documents=[];offset=0;total_bytes=0
    audit_by_id={r['shard_id']:r for r in audit['results']}
    with zipfile.ZipFile(args.archive) as archive:
        names={Path(i.filename).name:i for i in archive.infolist() if not i.is_dir()}
        for sid,previous in sorted(audit_by_id.items()):
            # A coverage fixture, deliberately not a proposed mixture. Defer math-pool selection
            # until the MATH-enabled clearance is pinned; this makes no clearance claim for others.
            if previous['domain']=='math':continue
            manifest=json.loads(archive.read(names[sid+'.json']))
            if manifest['payload_sha256']!=previous['payload_sha256'] or manifest['tokenizer_sha256']!=artifact['tokenizer_sha256']:
                raise ValueError('Parent provenance differs')
            index_blob=archive.read(names[sid+'.idx.npy'])
            if sha(index_blob)!=manifest['index_sha256']:raise ValueError('Index changed')
            index=np.load(io.BytesIO(index_blob),allow_pickle=False)
            docs_blob=archive.read(names[sid+'.docs.parquet'])
            if sha(docs_blob)!=manifest['sample_metadata_sha256']:raise ValueError('Document metadata changed')
            doc_ids=pq.read_table(io.BytesIO(docs_blob),columns=['doc_id']).column('doc_id').to_pylist()
            info=names[sid+'.bin']
            if info.compress_type!=zipfile.ZIP_STORED or info.flag_bits&1:raise ValueError('Only unencrypted stored token members supported')
            with args.archive.open('rb') as raw:
                raw.seek(info.header_offset)
                header=raw.read(30)
                if header[:4]!=b'PK\x03\x04':raise ValueError('Invalid ZIP local header')
                name_bytes,extra_bytes=struct.unpack_from('<HH',header,26)
                payload_offset=info.header_offset+30+name_bytes+extra_bytes
                raw.seek(payload_offset)
                magic,version,count=struct.unpack('<iii',raw.read(12))
                if (magic,version,count)!=(20261025,2,manifest['token_count']):raise ValueError('Shard header mismatch')
            tokens=np.memmap(args.archive,mode='r',dtype='<u4',offset=payload_offset+1024,shape=(count,))
            sizes=np.diff(index)
            candidates=np.flatnonzero((sizes>=17)&(sizes<=4097))[:2]
            if len(candidates)!=2:raise ValueError('Need two bounded whole documents per fixture shard')
            for doc_index in candidates.tolist():
                ids=np.asarray(tokens[int(index[doc_index]):int(index[doc_index+1])]).copy()
                if int(ids[-1])!=eos or np.any(ids[:-1]>=130725):raise ValueError('Invalid document boundary')
                content=ids[:-1]
                text_bytes=b''.join(raw_rows[int(i),:int(raw_lengths[int(i)])].tobytes() for i in content)
                text=text_bytes.decode('utf8',errors='strict')
                # Small-fixture equivalence check only; the data path consumes the original IDs.
                if tokenizer.encode(text,add_special_tokens=False).ids!=content.tolist():
                    raise ValueError('Shard IDs differ from native encoding of the decoded source')
                digest=hashlib.sha256(text_bytes).digest();hashes.append(digest)
                documents.append(dict(shard_id=sid,source_document_index=doc_index,doc_id=str(doc_ids[doc_index]),
                    source_payload_sha256=manifest['payload_sha256'],content_sha256=digest.hex(),
                    content_tokens=len(content),targets_including_eos=len(ids),normalized_utf8_bytes=len(text_bytes)))
                for start in range(0,len(ids),args.seq_len):
                    window_rows.append((offset+start,min(args.seq_len,len(ids)-start),bos if start==0 else int(ids[start-1]),0))
                token_parts.append(ids);offset+=len(ids);total_bytes+=len(text_bytes)
            del tokens
    tokens=np.concatenate(token_parts).astype('<u4',copy=False)
    tokens.tofile(cache/'tokens.bin')
    np.asarray(window_rows,dtype=WINDOW_DTYPE).tofile(cache/'windows.bin')
    (cache/'document_hashes.bin').write_bytes(b''.join(hashes))
    identity=dict(format=1,artifacts=artifact,seq_len=args.seq_len,
        input_sha256=sha(json.dumps(documents,sort_keys=True).encode()),boundary_policy='bos_then_text_and_eos')
    summary=dict(tokens=len(tokens),windows=len(window_rows),raw_bytes=total_bytes,document_count=len(documents),slice_raw_bytes={})
    files={name:dict(sha256=sha((cache/name).read_bytes()),bytes=(cache/name).stat().st_size)
        for name in ['tokens.bin','windows.bin','document_hashes.bin']}
    metadata=dict(identity=identity,summary=summary,files=files,slice_names=[None])
    write_json(cache/'metadata.json',metadata)
    declaration=dict(schema='g5-shard-windows/1',purpose='engineering_preflight_only',
        boundary_policy=identity['boundary_policy'],eos_id=eos,seq_len=args.seq_len,
        cache_directory='windows',metadata_sha256=sha((cache/'metadata.json').read_bytes()),
        training_byte_policy='normalized content bytes; EOS has zero bytes but is a loss target',
        selection='First two whole 16-4096-content-token documents per non-math shard; not a representative or final mixture',
        parent_audit_sha256=sha(args.audit.read_bytes()),source_documents=documents,
        tokenization_check='All selected content IDs equal native encoding; EOS retained unchanged')
    write_json(args.out/'train.shard-windows.json',declaration)
    selected={}
    heldout_rows=[json.loads(line) for line in args.heldout.read_text(encoding='utf8').splitlines()]
    for row in sorted(heldout_rows,key=lambda r:len(r['text'].encode('utf8'))):
        parts=row['id'].split('-')
        prefix='-'.join(parts[:2]) if parts[0] in {'fw2','vault'} else parts[0]
        if 0<len(row['text'])<=4096 and prefix not in selected:selected[prefix]=row
        if len(selected)==6:break
    if len(selected)<3:raise ValueError('Not enough short heldout fixture documents')
    (args.out/'validation.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected.values()),encoding='utf8')
    report=dict(status='PREPARED_NOT_CLEARED_FOR_SCIENTIFIC_TRAINING',boundary_policy=identity['boundary_policy'],
        shards=len({r['shard_id'] for r in documents}),documents=len(documents),content_tokens=len(tokens)-len(documents),
        eos_targets=len(documents),total_loss_targets=len(tokens),normalized_content_bytes=total_bytes,
        validation_documents=len(selected),validation_sha256=sha((args.out/'validation.jsonl').read_bytes()),
        official_heldout_source_sha256=sha(args.heldout.read_bytes()),
        note='Validation is a short whole-document subset for engineering only; full official BPB remains pending.')
    write_json(args.out/'preparation.json',report)
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
