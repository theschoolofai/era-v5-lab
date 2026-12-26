"""The compiled signer of section 3, reproducible from main: main's PartSigner with the 5-gram hashing and MinHash sent
to sigkernel (this folder's sigkernel/ and sig_kernel.py). Evidence only: no pipeline file imports it.

    from kernel_signer import KernelPartSigner
    signer = KernelPartSigner(settings, spool_dir=..., binary="<built sigkernel>")   # then add() / write() as PartSigner
    signer = KernelPartSigner(..., tokens=fast_code_tokens.code_tokens_fast)         # code tokens by the fast tokeniser

What stays in Python, as in main's PartSigner: the H1 key, its sha256, the number digest and Pygments code tokenising.
What moves to the kernel: jaccard_matrix.gram_hashes (the pandas SipHash of each word or token, then the 5-gram
combination) and minhash_overlap.signature, for word keys and code tokens, in batches of `batch` documents.
Every file write() makes is byte for byte what main's PartSigner writes (test_kernel_signer.py), so the record, the
settings and the fingerprint are unchanged.

code_tokens() repeats the token loop of overlap_rules.code_shingles without its last step (gram_hashes); the test checks
that gram_hashes(code_tokens(...)) equals code_shingles(...) on every code pack's lexer. `tokens` replaces it, for
example with fast_code_tokens.code_tokens_fast (a method change: the code files then match a Python signer that uses
code_shingles_fast, not main's).
"""
import hashlib
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEDUP = HERE.parents[2] / "dedup"
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(DEDUP))
import part_signature as ps  # noqa: E402
from h1_sha256 import h1_key  # noqa: E402
from overlap_rules import domain, lexer  # noqa: E402
from sig_kernel import SigKernel  # noqa: E402

BATCH = 512


def code_tokens(text, pack):
    """overlap_rules.code_shingles' tokens and nonblank-line count, before gram_hashes."""
    from pygments import lex
    from pygments.token import Comment, String
    tokens, lines = [], []
    for kind, value in lex(text, lexer(pack)):
        comment = kind in Comment and kind not in Comment.Preproc and kind not in Comment.PreprocFile
        licence_docstring = (not tokens and kind in String.Doc
                             and re.search(r"copyright|licen[cs]e|SPDX", value, re.I))
        if comment or licence_docstring:
            lines.append("\n" * value.count("\n"))
            continue
        lines.append(value)
        if value.strip():
            tokens.append(value)
    return tokens, sum(bool(line.strip()) for line in "".join(lines).splitlines())


class KernelPartSigner(ps.PartSigner):
    def __init__(self, settings=None, spool_dir=None, sig_block=ps.SIG_BLOCK, binary=None, batch=BATCH, tokens=None):
        if not binary:
            raise ValueError("binary: a built sigkernel (cargo build --release in sigkernel/)")
        super().__init__(settings, spool_dir, sig_block)
        self.batch, self.pending = batch, []
        self.tokens = tokens or code_tokens
        self.kernel = SigKernel(binary, self.a, self.b, self.settings["k"])

    def add(self, row, pack, doc_id, text, url=None):
        """PartSigner.add with the hashing left to the kernel: everything else now, in add()'s order; the 5-gram hashes
        and signatures when the batch is full (or at write), in the same document order, so every file is the same."""
        if self.rows and row <= self.rows[-1]:
            raise ValueError("rows must be added in increasing order")
        key = h1_key(text or "")
        self.rows.append(row); self.doc_ids.append(doc_id); self.packs.append(pack)
        self.shas += hashlib.sha256(key.encode("utf-8")).digest()
        self.numd += ps.numbers_digest(key)
        self.urls.append(1 if url else 0)
        code = None
        if domain(pack) == "code":
            tokens, lines = self.tokens(text or "", pack)
            code = (len(self.rows) - 1, lines, tokens)
        self.pending.append((key, code))
        if len(self.pending) >= self.batch:
            self._flush_kernel()

    def _flush_kernel(self):
        if not self.pending:
            return
        docs = []
        for key, code in self.pending:
            docs.append(("w", key))
            if code is not None:
                docs.append(("c", code[2]))
        out = iter(self.kernel.run(docs))
        for key, code in self.pending:
            n_words, grams, sig = next(out)
            self.words.append(n_words); self.nsh.append(len(grams) // 8)
            self.sig_spools["sig"].add(sig); self._spool("wsh", grams)
            if code is not None:
                _, cgrams, csig = next(out)
                index, lines, _ = code
                self.code_rows.append(index); self.code_lines.append(lines); self.code_sizes.append(len(cgrams) // 8)
                self.sig_spools["csig"].add(csig)
                self._spool("code", cgrams)
        self.pending = []

    def write(self, root, relative, split, pack_id, cleaned_sha256, url_column=False):
        self._flush_kernel()
        return super().write(root, relative, split, pack_id, cleaned_sha256, url_column)

    def close(self):
        super().close()
        if self.kernel is not None:
            self.kernel.close()
            self.kernel = None
