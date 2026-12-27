"""Python side of sigkernel (sigkernel/ in this folder; evidence for #1803): batches of word keys or code tokens in, each document's
distinct 5-gram hashes and MinHash signature out, byte for byte what jaccard_matrix.shingles / gram_hashes and
minhash_overlap.signature give.

    kernel = SigKernel(binary, a, b, k=5)     # a, b: minhash_overlap.hash_params(hashes, seed)
    out = kernel.run([("w", key), ("c", tokens), ...])   # [(n_words, gram bytes, signature uint64 array), ...]
    kernel.close()

The binary is built from sigkernel/ (next to this file) with `cargo build --release` (standard library only).
The kernel does no text work: the H1 key, the number digest and code tokenising stay in Python.
"""
import struct
import subprocess
import threading

MAGIC = b"SIGK1"
END = 0xFFFFFFFF


class SigKernel:
    def __init__(self, binary, a, b, k=5):
        import numpy as np
        self.np = np
        self.hashes = len(a)
        self.proc = subprocess.Popen([str(binary), "serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     bufsize=1 << 20)
        head = MAGIC + struct.pack("<II", self.hashes, k)
        head += np.asarray(a, dtype="<u8").tobytes() + np.asarray(b, dtype="<u8").tobytes()
        self.proc.stdin.write(head)

    def run(self, docs):
        """docs: [("w", key str) | ("c", [token str, ...])]; returns [(n_words, grams bytes, signature), ...]."""
        np = self.np
        parts = [struct.pack("<I", len(docs))]
        for kind, value in docs:
            if kind == "w":
                data = value.encode("utf-8")
                parts.append(b"\x00" + struct.pack("<I", len(data)) + data)
            else:
                enc = [t.encode("utf-8") for t in value]
                parts.append(b"\x01" + struct.pack("<I", len(enc)))
                parts.extend(struct.pack("<I", len(t)) + t for t in enc)
        request = b"".join(parts)
        # The replies are larger than the request: send from a thread while this one reads, or both pipes fill up.
        sender = threading.Thread(target=self._send, args=(request,), daemon=True)
        sender.start()
        out, read = [], self.proc.stdout.read
        sig_bytes = 8 * self.hashes
        for _ in docs:
            head = read(8)
            if len(head) < 8:
                raise RuntimeError(f"sigkernel stopped (exit {self.proc.poll()})")
            n_words, n_grams = struct.unpack("<II", head)
            grams = read(8 * n_grams)
            sig = np.frombuffer(read(sig_bytes), dtype="<u8").astype(np.uint64)
            out.append((n_words, grams, sig))
        sender.join()
        if self._error:
            raise self._error
        return out

    def _send(self, request):
        self._error = None
        try:
            self.proc.stdin.write(request)
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as e:
            self._error = RuntimeError(f"sigkernel stopped while reading the request: {e}")

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write(struct.pack("<I", END))
                self.proc.stdin.close()
            except (BrokenPipeError, ValueError):
                pass
            self.proc.wait(timeout=30)
