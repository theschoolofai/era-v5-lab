# What the 512-token check covers

All seven models (base plus six fitted arms) used the first 32 rows of the same development file. There are **nine distinct token prefixes covering six user statements** in those rows. Greedy repetitions of identical prompts add no independent problems.

| Scope | Rows | Distinct prefixes | Distinct statements | Reference closes by 512 | Earliest reference close |
| --- | ---: | ---: | ---: | ---: | ---: |
| Behaviour check | 32 | 9 | 6 | 0 | 910 |
| All development rows | 147 | 45 | 33 | 4 | 273 |

The [slice builder](https://github.com/theschoolofai/era-v5-lab/blob/724dbd8d862091c0874e9c4d68a8a149b83fe85c/teams/10-post-training/capstone/sft_slice_v1.py) groups completions by user statement and sorts development rows by that digest. The training arm used A4 (reasoning removed), while development kept A2 (reasoning included). A shorter valid answer could still close. The budget explains why the check cannot establish reference-length completion. It does not explain why the models failed to emit an earlier closing marker.

The original 32-row outcome and decision rule stand. For a future behavioural comparison, preselect distinct user statements, control the requested format and effort, report closure against the budget and evaluate the actual task separately. Development uncertainty should be clustered by statement. This limitation does not affect the independent 1,059-document bootstrap.

## Reproduce the counts

Use the original authorised development file and the public p1536 tokenizer. From the lab root, with `DEV` set to that file, run

```bash
python - "$DEV" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

from tokenizers import Tokenizer

raw = Path(sys.argv[1]).read_bytes()
assert hashlib.sha256(raw).hexdigest() == "29f69de4c467c27a80126b373c9820c6d7d40210225efe932a0406f7c7888538"
vocab = Path("teams/03-tokenizer/release/tokenizer.json").read_bytes()
assert hashlib.sha256(vocab).hexdigest() == "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b"
tok = Tokenizer.from_str(vocab.decode())
end = tok.token_to_id("<|im_end|>")
header = "<|im_start|>user\n"
prefixes, statements, distances = set(), set(), []
for line in raw.splitlines():
    row = json.loads(line)
    ids, mask, p = row["input_ids"], row["loss_mask"], row["prompt_len"]
    assert row["split"] == "eval" and p == mask.index(1)
    prefixes.add(tuple(ids[:p]))
    text = tok.decode(ids[:p], skip_special_tokens=False)
    user = text.split(header, 1)[1].split("<|im_end|>", 1)[0]
    statements.add(user)
    close, = (i for i, t in enumerate(ids) if mask[i] and t == end)
    distances.append(close - p + 1)
    if len(distances) in (32, 147):
        print(len(distances), len(prefixes), len(statements), sum(d <= 512 for d in distances), min(distances))
PY
```

Expected output in table order:

```text
32 9 6 0 910
147 45 33 4 273
```
