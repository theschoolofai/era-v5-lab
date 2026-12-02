import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np
from tokenizers import Tokenizer

class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.ln1 = nn.RMSNorm(width)
        self.attention = nn.MultiHeadAttention(width, 4, bias=False)
        self.ln2 = nn.RMSNorm(width)
        self.up = nn.Linear(width, 4 * width)
        self.down = nn.Linear(4 * width, width)

    def __call__(self, x, mask):
        z = self.ln1(x)
        x = x + self.attention(z, z, z, mask=mask)
        return x + self.down(nn.gelu(self.up(self.ln2(x))))

class Model(nn.Module):
    def __init__(self, vocab, width, context):
        super().__init__()
        self.embedding = nn.Embedding(vocab, width)
        self.position = nn.Embedding(context, width)
        self.blocks = [Block(width), Block(width)]
        self.norm = nn.RMSNorm(width)

    def __call__(self, ids):
        length = ids.shape[-1]
        x = self.embedding(ids) + self.position(mx.arange(length))
        mask = nn.MultiHeadAttention.create_additive_causal_mask(length).astype(x.dtype)
        for block in self.blocks:
            x = block(x, mask)
        return self.embedding.as_linear(self.norm(x))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('tokenizer', type=Path)
    parser.add_argument('--test', type=Path, required=True)
    parser.add_argument('seed', type=int)
    parser.add_argument('--train-docs', type=int, default=64)
    parser.add_argument('--steps', type=int)
    
    parser.add_argument('--context', type=int, default=96)
    parser.add_argument('--test-docs', type=int, default=12)
    parser.add_argument('--width', type=int, default=64)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    mx.random.seed(args.seed)
    root = Path(__file__).resolve().parent.parent
    data_bytes = (root / 'inputs.json').read_bytes()
    data = json.loads(data_bytes)
    fresh_path = args.test
    test = [r['text'] for r in json.loads(fresh_path.read_bytes())[:args.test_docs]]
    assert len(test) == args.test_docs
    test_hash = hashlib.sha256(json.dumps(test, ensure_ascii=False).encode()).hexdigest()
    test_bytes = sum(len(doc.encode()) for doc in test)
    train_all = [r['text'] for r in data['train'][:700]]
    import unicodedata
    key = lambda t: unicodedata.normalize('NFC',t)
    assert len(set(map(key,test)))==len(test)
    assert not set(map(key,test)).intersection(map(key,train_all))
    order = np.random.default_rng(args.seed).permutation(len(train_all))
    train = [train_all[i] for i in order[:args.train_docs]]
    frozen_path=root/'tokenizer.json'
    assert hashlib.sha256(frozen_path.read_bytes()).hexdigest()=='e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b'
    path = args.tokenizer
    reference = Tokenizer.from_file(str(frozen_path))
    tok = Tokenizer.from_file(str(path))
    vocab, bos = tok.get_vocab_size(), 130725
    assert vocab == 131072

    def encode(docs):
        return [e.ids for e in tok.encode_batch(docs, add_special_tokens=False)]

    def decode(ids):
        return tok.decode_batch(ids, skip_special_tokens=False)

    def pieces(text):
        if len(reference.encode(text,add_special_tokens=False).ids)<=args.context-16:
            return [text]
        center = len(text)//2
        split = text.rfind(' ',max(1,center-25),center+1)
        split = split+1 if split>=1 else center
        return pieces(text[:split])+pieces(text[split:])
    segments_by_doc = [pieces(doc) for doc in test]
    segments = [part for group in segments_by_doc for part in group]
    segment_docs = np.repeat(np.arange(len(test)), [len(group) for group in segments_by_doc])
    assert sum(len(part.encode()) for part in segments) == test_bytes
    segment_hash = hashlib.sha256(json.dumps(segments,ensure_ascii=False).encode()).hexdigest()
    test_encoded = encode(segments)
    assert max(map(len,test_encoded)) <= args.context
    assert decode(test_encoded) == segments
    train_encoded = encode(train)
    stream = np.concatenate([np.asarray([bos, *ids], dtype=np.int32) for ids in train_encoded])
    context, batch = args.context, 2
    per_step = context * batch
    if args.steps is None:
        targets = len(stream)-1
        steps = math.ceil(targets/per_step)
        padded = np.pad(stream,(0,steps*per_step-targets),constant_values=bos)
    else:
        steps = args.steps
        targets = steps*per_step
        assert len(stream)>targets
        padded = stream[:targets+1]
    eval_tokens=np.concatenate(test_encoded)
    packed = []
    for ids in test_encoded:
        previous = [bos, *ids[:-1]]
        for offset in range(0, len(ids), context):
            x, y = previous[offset:offset+context], ids[offset:offset+context]
            n = len(y)
            packed.append((x+[bos]*(context-n), y+[bos]*(context-n), [1]*n+[0]*(context-n)))
    ex, ey, em = map(np.asarray, zip(*packed))
    assert int(em.sum()) == sum(map(len,test_encoded))
    model = Model(vocab, args.width, context)
    param_count = sum(p.size for _,p in tree_flatten(model.parameters()))
    optimizer = optim.AdamW(learning_rate=0.001, weight_decay=0.01)
    def loss(model, x, y, mask):
        nll = nn.losses.cross_entropy(model(x),y,reduction='none')
        return mx.sum(nll*mask)/mx.sum(mask)
    gradient = nn.value_and_grad(model,loss)
    def score():
        segment_losses = []
        mx.reset_peak_memory()
        for i in range(0,len(ex),batch):
            end=i+batch
            losses=nn.losses.cross_entropy(model(mx.array(ex[i:end])),mx.array(ey[i:end]),reduction='none')
            segment_losses.extend(mx.sum(losses*mx.array(em[i:end]),axis=1).tolist())
        doc_bits = np.bincount(segment_docs,weights=segment_losses,minlength=len(test))/math.log(2)
        return float(doc_bits.sum()/test_bytes), doc_bits.tolist()

    checkpoints = {steps}
    result = dict(tokenizer=str(args.tokenizer), seed=args.seed, parameters=param_count, vocab=vocab,
                  context=context, train_doc_ids=[data['train'][i]['index'] for i in order[:args.train_docs]],
                  train_docs=len(train), train_bytes=sum(len(doc.encode()) for doc in train), test_docs=len(test), test_bytes=test_bytes, test_sha256=test_hash,
                  test_doc_bytes=[len(doc.encode()) for doc in test],test_tokens=int(em.sum()),test_segments=len(segments),segment_sha256=segment_hash,input_sha256=hashlib.sha256(data_bytes).hexdigest(),
                  tokenizer_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  checkpoints=[])
    args.output.parent.mkdir(exist_ok=True,parents=True)
    elapsed = 0
    max_train_memory = 0
    for step in range(1,steps+1):
        offset = (step-1)*per_step
        start = perf_counter()
        x=mx.array(padded[offset:offset+per_step].reshape(batch,context))
        y=mx.array(padded[offset+1:offset+per_step+1].reshape(batch,context))
        mask=mx.array((np.arange(offset,offset+per_step)<targets).reshape(batch,context))
        value, grads = gradient(model,x,y,mask)
        optimizer.update(model,grads)
        mx.eval(value,model.parameters(),optimizer.state)
        elapsed += perf_counter()-start
        max_train_memory=max(max_train_memory,mx.get_peak_memory())
        if step in checkpoints:
            consumed = min(step*per_step,targets)
            doc_boundaries = np.cumsum([len(ids)+1 for ids in train_encoded])
            complete = int(np.searchsorted(doc_boundaries,consumed+1,side='right'))
            observed = stream[1:consumed+1]
            counts = np.bincount(observed[observed!=bos],minlength=vocab)
            frequency_bpb = -np.log2((counts[eval_tokens]+0.1)/(counts.sum()+0.1*vocab)).sum()/test_bytes
            bpb, doc_bits = score()
            point = dict(step=step, train_targets=consumed,
                         train_complete_docs=complete,
                         train_complete_doc_bytes=sum(len(doc.encode()) for doc in train[:complete]),
                         frequency_baseline_bpb=float(frequency_bpb),
                         bpb=bpb, test_doc_bits=doc_bits,
                         train_targets_per_second=consumed/elapsed,
                         peak_train_bytes=max_train_memory, train_loss=value.item())
            result['checkpoints'].append(point)
            print(args.tokenizer,args.seed,{k:v for k,v in point.items() if k!='test_doc_bits'},flush=True)
            args.output.write_text(json.dumps(result,indent=2)+'\n')
            mx.reset_peak_memory()

if __name__ == '__main__':
    main()
