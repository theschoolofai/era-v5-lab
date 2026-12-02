# Unit-list screen: p1536 (A0) against 262k (A1)

Training text train_public.jsonl (sha256 de461e3f1166…, 250,233,178 bytes): p1536 needs 1.272 times the 262k list's tokens. Both arms train on the same text bytes; A0 reads it 0.82 times.

| Arm | Steps | bpb at 10M | bpb at 20M | bpb at 30M | tokens/s | bytes/s | peak GB |
|---|---:|---:|---:|---:|---:|---:|---:|
| A0 | 3,044 / 3,663 | 1.4984 | 1.4033 | - | 2,914 | 12,648 | 4.02 |
| A1 | 1,921 / 2,880 | 1.5125 | 1.4458 | - | 1,883 | 9,029 | 6.24 |

A1 - A0 at 20M: 0.0424 bpb. Kill rule: stop if A1 bpb - A0 bpb > 0.004 at the 20M point. **Stopped: negative result.**

| KAS head | ids | ms (fwd + CE + bwd) | extra peak MB |
|---|---:|---:|---:|
| p1536 | 131,072 | 273.0 | 2,134 |
| 262k | 262,144 | 603.5 | 4,238 |

Head at 1,024 positions on Tesla T4: 262k/p1536 = 2.21x time per position.

Wall time 2.64 h; arms in parallel.

Inputs and outputs (sha256, first 16 hex):

- repository commit: 38199b6e98e32fed6b5e52c4ab107ea87f8ec4f9
- config: u49m_screen.yaml 36c91728afb13620
- config_base: u49m.yaml 069fdafe55808a98
- train_data: train_public.jsonl de461e3f1166f175
- heldout_data: heldout_v1.jsonl 21c6e4b2df8dae9d
- heldout_sources: heldout_v1_sources.jsonl 95585a25bdccb077
- A0: tokenizer tokenizer.json e6b93a93a60520d7; byte_table p1536_P32.npz e19a6cae8a6e9e5f; counts counts_p1536.json b970b6b24b669e0c; runtime ke2_screen_runtime_A0.yaml 69fc7e30fb9f1b5c
- A1: tokenizer superbpe262k_cap32_stage2.tokenizer.json db9592eedaeff24a; byte_table u262k_P32.npz b92fb1954a6877e4; counts counts_262k.json b0904a8ab9c395d0; runtime ke2_screen_runtime_A1.yaml 81e5fb17e2ab8a7e

Commands:

- A0: `/usr/bin/python3 /kaggle/working/era-v5-lab/teams/04-ke2/src/units/run_units.py --units-tokenizer /kaggle/input/datasets/mukund23/ke2-units-screen/tokenizer.json --base-tokenizer /kaggle/input/datasets/mukund23/ke2-units-screen/tokenizer.json --counts /kaggle/working/screen/counts_p1536.json --method plain --memory-out /kaggle/working/screen/A0/peak_memory.json -- --config /kaggle/working/era-v5-lab/teams/05-architecture/configs/arms/ke2_units/u49m_screen.yaml --runtime /kaggle/working/era-v5-lab/teams/05-architecture/configs/ke2_screen_runtime_A0.yaml --tokenizer /kaggle/input/datasets/mukund23/ke2-units-screen/tokenizer.json --byte-table /kaggle/working/screen/p1536_P32.npz --train-data /kaggle/working/train_public.jsonl --heldout-data teams/05-architecture/heldout_v1/data/heldout_v1.jsonl --heldout-sources teams/05-architecture/heldout_v1/data/heldout_v1_sources.jsonl --device cuda --seed 1234 --smoke --smoke-steps 3663 --out /kaggle/working/screen/A0`
- A1: `/usr/bin/python3 /kaggle/working/era-v5-lab/teams/04-ke2/src/units/run_units.py --units-tokenizer /kaggle/input/datasets/mukund23/ke2-units-screen/superbpe262k_cap32_stage2.tokenizer.json --base-tokenizer /kaggle/input/datasets/mukund23/ke2-units-screen/tokenizer.json --counts /kaggle/working/screen/counts_262k.json --method plain --memory-out /kaggle/working/screen/A1/peak_memory.json -- --config /kaggle/working/era-v5-lab/teams/05-architecture/configs/arms/ke2_units/u49m_screen.yaml --runtime /kaggle/working/era-v5-lab/teams/05-architecture/configs/ke2_screen_runtime_A1.yaml --tokenizer /kaggle/input/datasets/mukund23/ke2-units-screen/superbpe262k_cap32_stage2.tokenizer.json --byte-table /kaggle/working/screen/u262k_P32.npz --train-data /kaggle/working/train_public.jsonl --heldout-data teams/05-architecture/heldout_v1/data/heldout_v1.jsonl --heldout-sources teams/05-architecture/heldout_v1/data/heldout_v1_sources.jsonl --device cuda --seed 1234 --smoke --smoke-steps 2880 --out /kaggle/working/screen/A1`
