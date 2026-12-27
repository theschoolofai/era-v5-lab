# Token-id shingles, k = 8: 289,968 documents, 8 parts, 3 workers

(Only the cost section of this run is kept: its recall tables came from the earlier version of token_lsh.py, without v1's guards or the code-adjacent lane.)

## Cost (CPU seconds, summed over workers)

| Lane | documents | text MB | encode s (not a cost: the shards hold the ids) | shingle s | signature s | shingle+signature s per MB |
|---|---:|---:|---:|---:|---:|---:|
| all | 289,968 | 737.5 | 375.8 | 37.6 | 161.2 | 0.27 |
| code | 117,297 | 317.5 | 158.8 | 16.0 | 68.9 | 0.27 |
| english | 60,820 | 336.4 | 183.3 | 16.3 | 80.4 | 0.29 |
| indic | 111,851 | 83.6 | 33.6 | 5.3 | 11.9 | 0.21 |

LSH: 5,028 candidates (1.4 s). Sign wall 205.5 s, total wall 215.6 s.
