"""Golden test for the p1536 LAYOUT: the Rust p1536 mode with inv.u32 must equal inv[tokenizer ids] (the encode_mixed_p1536.py rule), and the bytes of the
rows, summed through units_bytes.pkl, must equal the text bytes for ASCII text (this is the check that fails if a raw file is paired with the sorted table).
usage: golden_p1536_layout.py TEXT [TEXT...]   (run from rust_enc; builds nothing)"""
import sys, os, subprocess, pickle, numpy as np
from tokenizers import Tokenizer
TOKP = os.environ["TOKENIZER_P1536"]; T = Tokenizer.from_file(TOKP); NORM = T.normalizer
R = os.environ["SUPERTOK_ENC"]; W = '/tmp/p_layout'; os.makedirs(W, exist_ok=True)
subprocess.check_call([sys.executable, os.path.join(os.environ["ENC_DIR"], "tests/dump_p_layout.py"), W])
inv = np.fromfile(W + '/inv.u32', dtype=np.uint32); tb = pickle.load(open(W + '/units_bytes.pkl', 'rb')); ln = np.array([len(b) for b in tb])
bad = 0
for f in sys.argv[1:]:
    txt = open(f, encoding='utf8', newline='').read()
    out = W + '/o.bin'
    subprocess.check_call([R, 'p1536', TOKP, f, out, '1', '2000000', W + '/inv.u32'], stderr=subprocess.DEVNULL)
    rs = np.fromfile(out, dtype=np.uint32)
    ref = inv[np.array(T.encode(txt).ids, dtype=np.int64)].astype(np.uint32)
    ok1 = np.array_equal(rs, ref)
    nb = len(NORM.normalize_str(txt).encode())
    ok2 = (not txt.isascii()) or int(ln[rs].sum()) == nb          # ASCII: every token's bytes are its text, so the sum is the text length
    raw = subprocess.run([R, 'p1536', TOKP, f, W + '/raw.bin', '1', '2000000', 'raw'], stderr=subprocess.DEVNULL).returncode == 0
    rw = np.fromfile(W + '/raw.bin', dtype=np.uint32)
    ok3 = raw and (len(rw) == len(rs)) and (len(rs) < 3 or not np.array_equal(rw, rs))       # raw differs from sorted (the wrong pairing is detectable)
    print(os.path.basename(f), 'ids==python' if ok1 else 'IDS DIFFER', 'bytes-sum ok' if ok2 else 'BYTES-SUM WRONG', 'raw!=sorted ok' if ok3 else 'RAW==SORTED?')
    bad += (not ok1) + (not ok2) + (not ok3)
try:
    subprocess.check_call([R, 'p1536', TOKP, sys.argv[1], W + '/x.bin', '1', '2000000'], stderr=subprocess.DEVNULL); print('NO-LAYOUT CALL ACCEPTED (BAD)'); bad += 1
except subprocess.CalledProcessError: print('call without layout argument is refused: ok')
print('P1536_LAYOUT_GOLDEN', 'PASS' if not bad else f'FAIL {bad}')
sys.exit(1 if bad else 0)
