"""Score a GGUF of a dictionary-size lab model from the production encoder's ids, not from llama.cpp's text tokenizer.

Why this exists: above p1536's 131,072 ids, llama.cpp's text tokenizer gives ids the model never trained on (#2059), so
LlamaCppLM refuses such a model (#2098) and quantize_eval.py does too (#2066). The final dictionary (indic3, 1,287,967 rows,
head padded to 1,288,064) is far above that. Here every text is encoded by KE2's unit encoder, the one the shard writer
uses (UnitTokenizer, teams/01-data-a/pipeline/tokenize_stage.py), and llama.cpp only runs the model on those ids, which
works at any vocabulary size. Scoring itself is LlamaCppLM's: the same split of context and continuation, the same
boundary rule (#2190), the same prefix cache and the same row i-1 -> token i read-out.

Generated text is decoded from the ids with the dictionary's own rows (UnitTokenizer.decode), never with llama.cpp's
detokenizer: a dictionary GGUF holds "[PAD<i>]" for every duplicate row, which llama.cpp decodes to no bytes
(tokenizer/gguf_vocab_rows.py).

Use:
    from dictionary_lm import open_dictionary, with_dictionary
    encoder, identity = open_dictionary(package, expect_sha256, binary=<supertok_enc>)
    lm = with_dictionary(LlamaCppLM)(gguf, encoder=encoder, vocab_size=identity["vocab_size"],
                                     eos_id=identity["eos_id"], n_ctx=2048)

Before scoring it stops when the GGUF has fewer ids than the dictionary (padding above vocab_size is allowed: those ids
are never written by the encoder and never generated), when the GGUF's EOS is not the dictionary's, and when the encoder
writes an id outside the dictionary. The encoder's own golden-id check runs when it starts (UnitTokenizer.selfcheck).
"""
from __future__ import annotations

import atexit
import hashlib
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# tokenize_stage.py and supertok_serve.py (KE2's encoder client). In a notebook every file sits in one folder: put the two beside
# this one, or pass pipeline= to open_dictionary.
PIPELINE = HERE.parents[1] / "01-data-a" / "pipeline" if len(HERE.parents) > 1 else HERE


class DictionaryMismatch(SystemExit):
    """The GGUF and the dictionary do not belong together, or the encoder wrote an id the dictionary does not have."""


def _file_sha256(path: str | os.PathLike | None) -> str | None:
    if path is None or not Path(path).is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _close_quietly(encoder) -> None:
    try:
        encoder.close()
    except Exception:   # already closed, or the worker is gone: nothing left to stop at exit
        pass


def first_ids_of(rows) -> np.ndarray | None:
    """[V] int64: for every id, the first id whose row has the same bytes (#2055, TSAI's ruling of 17 Dec: a repeated id
    counts as its first id); None when no row repeats an earlier one. The rule of Team 5's week2/repeated_ids.first_ids,
    computed here from the dictionary's own rows so the scorer needs no other file."""
    seen: dict[bytes, int] = {}
    first = np.fromiter((seen.setdefault(bytes(row), i) for i, row in enumerate(rows)), dtype=np.int64, count=len(rows))
    return None if np.array_equal(first, np.arange(len(first))) else first


def open_dictionary(package, expect_sha256: str, binary=None, threads: int = 4, pipeline=None):
    """KE2's unit encoder on the dictionary package (MANIFEST.json checked against expect_sha256, every file hashed, the
    golden-id check run), started without EOS. Returns (encoder, identity), identity being what a result file records."""
    folder = str(pipeline or PIPELINE)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    import tokenize_stage as ts

    d = ts.Dictionary(package, expect_sha=expect_sha256)
    encoder = ts.UnitTokenizer(d, threads=threads, binary=binary, eos=False)
    atexit.register(_close_quietly, encoder)
    identity = {"dictionary_sha256": d.sha, "dictionary_version": d.version, "vocab_size": d.vocab_size,
                "eos_id": d.eos_id, "encoder": Path(encoder.binary).name, "encoder_sha256": _file_sha256(encoder.binary)}
    # the encoder writes a repeated id as itself (week2/repeated_ids.py), so the scorer maps it to its first id
    encoder.first_ids = first_ids_of(d.rows)
    identity["repeated_ids"] = 0 if encoder.first_ids is None else int((encoder.first_ids != np.arange(d.vocab_size)).sum())
    return encoder, identity


class DictionaryIds:
    """Mixin over LlamaCppLM (or a subclass of it): ids come from `encoder`, not from llm.tokenize.

    encoder: anything with encode_batch(texts) -> items with .ids, and decode(ids) -> bytes (UnitTokenizer, or a stand-in
    in the tests). It must be started without EOS."""

    TEXT_TOKENIZER = False   # LlamaCppLM's p1536 refusal is for text that llama.cpp tokenizes; these ids are the encoder's

    def __init__(self, model_path: str, *args, encoder, vocab_size: int, eos_id: int, first_ids=None, **kwargs):
        super().__init__(model_path, *args, **kwargs)
        self.encoder, self.vocab_size, self.eos_id = encoder, int(vocab_size), int(eos_id)
        n_vocab = self.llm.n_vocab()
        if n_vocab < self.vocab_size:
            raise DictionaryMismatch(f"refusing: {model_path} has {n_vocab:,} ids, the dictionary {self.vocab_size:,}: "
                                     "not a GGUF of this dictionary")
        if self.llm.token_eos() != self.eos_id:
            raise DictionaryMismatch(f"refusing: {model_path} has EOS {self.llm.token_eos()}, the dictionary "
                                     f"{self.eos_id}: not a GGUF of this dictionary")
        self.padding_ids = n_vocab - self.vocab_size   # head rows above the dictionary (indic3: 97); never encoded
        # A repeated id counts as its first id (#2055): ids are mapped before scoring, and repeated ids get no probability
        # (the trained head gives them -inf after #2285; a GGUF may still hold a finite logit there). The GGUF's padding
        # rows above the dictionary (the trained head has none) are left out too: nothing ever writes them.
        first = getattr(encoder, "first_ids", None) if first_ids is None else first_ids
        if first is not None and len(first) != self.vocab_size:
            raise DictionaryMismatch(f"first_ids has {len(first):,} entries, the dictionary {self.vocab_size:,}")
        self.first_ids = None if first is None else np.asarray(first, dtype=np.int64)
        repeated = [] if self.first_ids is None else np.flatnonzero(self.first_ids != np.arange(self.vocab_size))
        self._masked = np.concatenate([np.asarray(repeated, dtype=np.int64), np.arange(self.vocab_size, n_vocab)])
        self._ids: dict[str, list[int]] = {}           # text -> encoder ids, filled one batch per lm_eval call
        self.encode_calls = 0

    # ------------------------------------------------------------------ encoding
    def _encode(self, texts) -> None:
        todo = [t for t in dict.fromkeys(texts) if t and t not in self._ids]
        if not todo:
            return
        self.encode_calls += 1
        docs = self.encoder.encode_batch(todo)
        if len(docs) != len(todo):
            raise DictionaryMismatch(f"the encoder gave {len(docs)} results for {len(todo)} texts")
        for text, doc in zip(todo, docs):
            ids = [int(i) for i in np.asarray(doc.ids).ravel()]
            bad = [i for i in ids if not 0 <= i < self.vocab_size]
            if bad:
                raise DictionaryMismatch(f"the encoder wrote id {bad[0]}, outside the dictionary's {self.vocab_size:,} rows")
            if self.first_ids is not None:
                ids = self.first_ids[ids].tolist()   # a repeated id is scored as its first id (#2055)
            self._ids[text] = ids

    def _tok(self, text: str, bos: bool) -> list[int]:
        if text not in self._ids:
            self._encode([text])
        ids = list(self._ids.get(text, []))   # "" encodes to nothing
        bos_id = self.llm.token_bos()
        return ([bos_id] + ids) if bos and bos_id >= 0 else ids

    @staticmethod
    def _texts_of_pair(context: str, continuation: str) -> list[str]:
        """The strings LlamaCppLM._encode_pair tokenizes for one request (its trailing-space move included)."""
        n_spaces = len(context) - len(context.rstrip())
        if n_spaces:
            continuation, context = context[-n_spaces:] + continuation, context[:-n_spaces]
        return [continuation] if not context else [context, context + continuation, continuation]

    def _logit_rows(self, start: int, stop: int) -> np.ndarray:
        """LlamaCppLM's rows with the repeated ids left out of the log-softmax, as the trained head has them (#2285): a
        finite logit there in a quantized file would take probability from the first id. The GGUF's padding rows are left
        out too (the trained head has none). A hook, not a _score override, so a subclass's own _score
        (run_wide_gguf.py's CountingLM) still runs."""
        rows = super()._logit_rows(start, stop)
        if len(self._masked):
            rows[:, self._masked] = -np.inf
        return rows

    # ------------------------------------------------------------------ lm_eval interface
    def loglikelihood(self, requests, disable_tqdm: bool = False):
        self._encode([t for req in requests for t in self._texts_of_pair(*req.args)])   # one encoder batch
        return super().loglikelihood(requests, disable_tqdm=disable_tqdm)

    def generate_until(self, requests, disable_tqdm: bool = False):
        """Greedy decoding on ids. The answer is the dictionary rows' bytes of the generated ids, cut at the first stop
        string; generation stops at EOS, at a stop string or after max_gen_toks. Padding ids are never chosen."""
        self._encode([req.args[0] for req in requests])
        out = []
        for req in requests:
            context, gen_kwargs = req.args
            gen_kwargs = dict(gen_kwargs)
            until = gen_kwargs.pop("until", None) or []
            until = [until] if isinstance(until, str) else list(until)
            max_new = int(gen_kwargs.pop("max_gen_toks", self.max_gen_toks))
            if gen_kwargs.get("do_sample") or float(gen_kwargs.get("temperature", 0.0) or 0.0) > 0:
                raise ValueError(f"only greedy generation is supported, got {gen_kwargs}")
            if max_new >= self.n_ctx:
                raise ValueError(f"max_gen_toks {max_new} leaves no room for the prompt in n_ctx {self.n_ctx}: raise --n-ctx")
            tokens = self._tok(context, bos=self.add_bos)[-(self.n_ctx - max_new):]
            stops = [s.encode("utf-8") for s in until]
            longest = max(map(len, stops), default=0)
            data = b""
            for _ in range(max_new):
                self._eval_reuse_prefix(tokens)
                row = np.asarray(self.llm.scores[len(tokens) - 1][: self.vocab_size], dtype=np.float64)
                row[self._masked[self._masked < self.vocab_size]] = -np.inf   # never a repeated id (#2055)
                nxt = int(row.argmax())
                if nxt == self.eos_id:
                    break
                tokens.append(nxt)
                seen = max(0, len(data) - longest + 1)   # a stop string that ends in the new row starts here or later
                data += self.encoder.decode([nxt])   # a row's own bytes: the answer is the rows' bytes joined
                if any(data.find(s, seen) >= 0 for s in stops):
                    break
            text = data.decode("utf-8", errors="replace")
            cut = min((text.find(s) for s in until if s in text), default=-1)
            out.append(text[:cut] if cut >= 0 else text)
        self.llm.reset()
        return out


def with_dictionary(cls):
    """cls (LlamaCppLM or a subclass, e.g. run_wide_gguf.py's CountingLM) with its ids from the production encoder."""
    return type(f"Dictionary{cls.__name__}", (DictionaryIds, cls), {})


# ---------------------------------------------------------------------- the runners' options (run_mini_gguf.py, run_wide_gguf.py)
def add_dictionary_args(ap) -> None:
    g = ap.add_argument_group("dictionary model (ids from the production encoder; needed above p1536)")
    g.add_argument("--dictionary", type=Path, help="the dictionary package (MANIFEST.json, tokenizer_p1536.json, tables/)")
    g.add_argument("--dictionary-sha256", help="its pinned dictionary_sha256 (required with --dictionary)")
    g.add_argument("--encoder", help="the supertok_enc binary (default: $SUPERTOK_ENC, then supertok_enc on PATH)")
    g.add_argument("--encoder-threads", type=int, default=4)


def machine_ram() -> int | None:
    """Bytes of physical memory, or None where the system does not say (Windows)."""
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError):
        return None


def check_logits_memory(n_ctx: int, vocab_size: int) -> int:
    """Print the size of llama-cpp-python's logits (one float32 row per position: LlamaCppLM sets logits_all) and refuse
    when it is more than the machine's RAM. Returns the size in bytes."""
    need, ram = n_ctx * vocab_size * 4, machine_ram()
    print(f"logits at n_ctx {n_ctx:,} x {vocab_size:,} ids: {need / 1e9:.1f} GB of RAM"
          + (f" (this machine has {ram / 1e9:.1f} GB)" if ram else ""), flush=True)
    if ram and need > ram:
        raise SystemExit(f"refusing: the logits need {need / 1e9:.1f} GB and this machine has {ram / 1e9:.1f} GB of RAM. "
                         f"Use --n-ctx {ram // (vocab_size * 4)} or less; leave room for the model too")
    return need


def make_lm(cls, gguf, args, **kwargs):
    """(lm, identity): cls as it is when --dictionary is not given (identity None), else cls on the encoder's ids."""
    if args.dictionary is None:
        return cls(str(gguf), **kwargs), None
    if not args.dictionary_sha256:
        raise SystemExit("--dictionary needs --dictionary-sha256 (the pinned dictionary_sha256)")
    encoder, identity = open_dictionary(args.dictionary, args.dictionary_sha256, binary=args.encoder,
                                        threads=args.encoder_threads)
    identity["logits_bytes"] = check_logits_memory(kwargs.get("n_ctx", 2048), identity["vocab_size"])   # before the model loads
    lm = with_dictionary(cls)(str(gguf), encoder=encoder, vocab_size=identity["vocab_size"], eos_id=identity["eos_id"], **kwargs)
    identity["padding_ids"] = lm.padding_ids
    return lm, identity
