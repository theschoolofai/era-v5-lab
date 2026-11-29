# Model-size proposal

Name: Shivanshu Thapliyal
GitHub: shivman
Team: 05 Architecture
Date: 30 Nov 2026

This files one shape inside 30B–120B. TSAI picks the size. `configs/config_v1.yaml` is unchanged. `data.seq_len` stays empty. The production scale is the one TSAI sets.

## The count

TSAI, in Data A, 30 Nov 2026, 2:20 AM IST:

103 shards (70 train, 33 validation), 3.65B tokens (3.61B train, 37.4M validation). Reconcile: 4,062,134 documents in the shards. The download path was not posted with the count.

The figure passed to the script is the posted train figure, 3.61B, written as `3.61e9`.

## The shape

Command, from the working already on main (#821):

```
python3 teams/05-architecture/harness/sizing.py --corpus-tokens 3.61e9
```

The script's reference is 20 tokens per active parameter. On this grid that reference is 129.4B to 478.9B tokens. 3.61B train tokens is below that reference on every row.

The shape filed here is the smallest row of that grid.

| Field | Value |
|---|---|
| d_model | 4096 |
| Layers | 24 |
| Heads | 32 |
| Expert FFN | 6144 |
| Total parameters | 31,836,934,177 |
| Active parameters | 6,469,783,585 |
| Active / total | 0.203 |
| Tokens per active parameter, one pass over 3.61B | 0.6 |
| Two passes | 1.1 |
| Four passes | 2.2 |

The row is the Gate 2 mixture used by the working: 16 routed experts, 1 shared expert, top-2, KAS head, expert FFN 1.5 times d_model. Active share on this row is 0.203. The script prints the same row as 31.8B total and 6.5B active.

The 20-tokens-per-active line for this row is 129.4B tokens.
