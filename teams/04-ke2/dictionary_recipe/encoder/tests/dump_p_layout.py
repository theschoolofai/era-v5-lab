"""Write inv.u32 (tokenizer id -> row of the length-sorted p1536 layout) and units_bytes.pkl, exactly as encode_mixed_p1536.py does. usage: dump_p_layout.py OUTDIR"""
import sys, os, pickle, numpy as np
sys.path.insert(0, os.environ["V5_SRC"])
from v5.data.tokenizer_p1536 import token_bytes as _tb
TOKP = os.environ["TOKENIZER_P1536"]; OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
TBP = [bytes(b) if b else b"\x00" for b in _tb(TOKP)]
L = np.array([len(b) for b in TBP]); order = np.argsort(L, kind="stable"); inv = np.empty(len(TBP), np.int64); inv[order] = np.arange(len(TBP))
inv.astype(np.uint32).tofile(OUT + "/inv.u32"); pickle.dump([TBP[i] for i in order], open(OUT + "/units_bytes.pkl", "wb"))
print("p1536 layout: rows", len(TBP))
