# Decontamination speed at scale: explicit v3.2 run

Run on 17 Dec 2026 for PR #2001, using the branch rebased on `main` at `962d5bbc5af4f9b4355a78a6c9f54c87c8b25817`.

## Workload and environment

- Modal container: 8 allocated CPUs, 32 GiB memory; Python 3.12.6.
- Synthetic JSONL generated inside the container: 1,009,388 documents, 1,009,387,985 whitespace-delimited terms, 8,110,330,738 bytes.
- The input uses 100,000 deterministic, randomly generated 1,000-term texts, repeated with unique document IDs to reach the workload size. No real corpus text was used or exported.
- This tests the complete JSONL check path, including splitting, fingerprint matching, and canary scanning. It does not measure shard decoding or tokenizer throughput.

## Command and result

```bash
python /opt/decontam/check_jsonl.py /tmp/g9_scale_synthetic.jsonl \
  --work /tmp/g9_scale_work \
  --fingerprints /opt/fingerprints/v32 \
  --expect-set-sha256 6d579bdf67a5348210d0c20439b75df27d71c22e3828445b2466171b8243ea5c \
  --jobs 8
```

- Fingerprint set: v32, full set; `set_sha256` `6d579bdf67a5348210d0c20439b75df27d71c22e3828445b2466171b8243ea5c`.
- Exit code: 0.
- Documents checked: 1,009,388; flagged: 0; canary hits: 0.
- Parts: 127.
- Checker wall time: 1,932.4 s (32 min 12.4 s), about 521,934 whitespace terms/s.
- Peak aggregate RSS of checker child processes: 10,772,762,624 bytes (about 10.0 GiB).
- Synthetic input generation took 103.76 s for the text templates and 3.70 s to write the JSONL; those times are excluded from checker wall time.

[Modal run details](https://modal.com/apps/chennuruvarshit/main/ap-TFPnZw9314LRbyPWY1MZGW).
