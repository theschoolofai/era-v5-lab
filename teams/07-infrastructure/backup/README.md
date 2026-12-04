# T07 R5: Backup and retention policy (shards, manifests, checkpoints in S3)

> **In simple words.** Training data and checkpoints cost weeks of work and real money to make again. This policy
> says what we keep, for how long, how a wrong delete is undone, and who may delete at all. The rules are code
> (`s3_backup_policy.py`), so they sit on the bucket and hold even when nobody is watching, and a daily `check`
> says when the bucket has drifted from them.

Policy version: `v5-backup/1`. Owner: pratik-2025 (Team 07). It puts into code what ADR 0001 §5 already promised
(versioning, aborting half-finished uploads, the `v5:protected` tag, a copy in a second region); none of that
existed in code before this PR.

## 1. What we keep, and for how long

| Data | Live copies we keep | Deleted or overwritten versions kept | Second copy | Who may delete |
|---|---|---|---|---|
| **Shards** (tokenized training data) | all, for the life of the project | 30 days | no (open question 1) | a person (TSAI), never a rule |
| **Shard manifests**, `SHA256SUMS` | all | 30 days | no (open question 1) | a person (TSAI) |
| **Checkpoints, big files** (model and optimizer shards, > 1 MiB) | the newest **9** commits + every **protected** one | **1 day** | protected ones, in a second region | only the retention job |
| **Checkpoints, small files** (`MANIFEST.json`, `latest.json`, `commits.jsonl`, `pins.json`, `attempts/`) | as their checkpoint or run | 30 days | with their protected checkpoint | only the retention job |
| Half-finished uploads (a crash during a save) | – | parts aborted after **1 day** | – | the lifecycle rule |
| Orphan step folders (upload without a manifest) | – | deleted after 1 hour | – | the retention job (unchanged) |

**Protected** checkpoint = every 10th commit, the final one, any pinned step, and the one `latest.json` points to.
That is exactly the set `ckpt.py retention --keep 9 --protect-every 10` never deletes; a test checks the two
against each other, so they cannot drift apart. Protected checkpoints carry the S3 tag `v5:protected=true` and
move to Glacier Instant Retrieval after **30 days** (about 5x cheaper per GB; reads still take milliseconds, so restore
code does not change).

No lifecycle rule ever deletes a **current** object. Only people and the retention job delete, because only they
know what is protected.

## 2. Why these numbers

- **Versioning on.** Without it, a wrong delete or overwrite is final. With it, the old version stays for the
  window above and `undelete` brings it back.
- **1 day for big checkpoint files, not 30.** Checkpoints are large and frequent. Every checkpoint the retention
  job deletes stays billed for the window. Extra storage is about
  `(checkpoints deleted per day) x (checkpoint size) x 2` (S3 runs lifecycle once a day, so an old version can stay
  up to a day longer). At one save every 30 minutes that is up to ~96 deleted checkpoints held at once with a
  1-day window; with 30 days it would be ~1,440. One day is enough to undo a bad retention run: retention runs
  daily, and a missing protected checkpoint raises CK-15 (HIGH) at the next `tag-protected`. **TSAI decides**
  (open question 2).
- **30 days for small files and data.** They are tiny (pointers, manifests) or rarely changed (shards), so a long
  undo window costs almost nothing and helps any investigation.
- **1 day for half-finished uploads.** Their parts are billed like data, and no save takes a day.
- **Glacier Instant Retrieval after 30 days** for protected checkpoints: they are kept for evaluation and
  rollback, read rarely, and still readable at once. Its minimum billing period is 90 days; protected checkpoints
  are kept longer than that anyway.

## 3. What each layer protects against

| What goes wrong | What saves us | How fast |
|---|---|---|
| Spot node lost mid-run | latest committed checkpoint (R1, R2) | restart, minutes |
| The newest checkpoint is corrupt | restore checks fall back to the previous commit (ADR 0001 §3) | automatic |
| Retention or a person deletes the wrong checkpoint | versioning + `undelete` (inside the window) | minutes |
| A protected checkpoint is deleted after the window | its copy in the second region | hours (copy back) |
| A region or the whole bucket is lost | protected checkpoints in the second region; shards rebuilt from their manifests and sources | hours (ckpt), days (shards) |
| Someone deletes on purpose with full rights | deletes are **not** replicated, so the second-region copy stays | hours |

## 4. Who may do what (cloud roles)

| Role | May | May not |
|---|---|---|
| Training job (Spot node) | read and write its run's prefix | delete anything |
| Retention job | delete unprotected checkpoint folders (`ckpt.py retention`) | change bucket settings |
| Policy job (this script) | set versioning, lifecycle, replication; read and write object tags; remove a delete marker (`undelete`) | delete a current object |
| TSAI (person) | everything, including deleting shards | – |

`undelete` removes a *delete marker* (the S3 permission is `s3:DeleteObjectVersion`); it never removes data.

## 5. The daily job (after the main run starts)

```bash
python backup/s3_backup_policy.py tag-protected --run s3://<bucket>/<prefix>/<run_id> --keep 9 --protect-every 10
python ckpt/ckpt.py retention --run s3://<bucket>/<prefix>/<run_id> --keep 9 --protect-every 10
python backup/s3_backup_policy.py check --bucket <bucket> --ckpt-prefix <prefix> --data-prefix <shards prefix> ...
```

Tag first, then delete: a checkpoint that just became protected is tagged before retention runs (retention would
skip it anyway). Exit 78 from `tag-protected` (a protected checkpoint is missing) or `check` (the bucket has
drifted) is for a person: read the JSON it prints.

## 6. Recovery

```bash
# a checkpoint deleted by mistake, inside the window: see what would come back, then bring it back
python backup/s3_backup_policy.py undelete --bucket <bucket> --prefix <prefix>/<run_id>/main/step_1200-e3/ --dry-run
python backup/s3_backup_policy.py undelete --bucket <bucket> --prefix <prefix>/<run_id>/main/step_1200-e3/
python ckpt/ckpt.py verify --run s3://<bucket>/<prefix>/<run_id> --step 1200      # every file against its manifest
```

After the window, copy the folder back from the second-region bucket, then `ckpt.py verify`. A backup counts
only after a restore of it has worked: open question 3.

## 7. How to run it

**Reviewer, CPU, no AWS account** (from `teams/07-infrastructure/`, Python 3.12 or 3.13):

```bash
pip install "boto3==1.35.99" "moto[s3]==5.0.28" "pytest==8.3.4"
python -m pytest -q backup/test_s3_backup_policy.py
python backup/s3_backup_policy.py plan --bucket <bucket> --ckpt-prefix ckpt --data-prefix shards --data-prefix manifests
```

20 tests, S3 is the moto emulator. Two of them also import `ckpt/ckpt.py`, which needs torch; without torch
they are skipped and say so.

**On the account (TSAI):**

```bash
python backup/s3_backup_policy.py apply --bucket <bucket> --ckpt-prefix <prefix> --data-prefix <shards> --dry-run
python backup/s3_backup_policy.py apply --bucket <bucket> --ckpt-prefix <prefix> --data-prefix <shards>
python backup/s3_backup_policy.py check --bucket <bucket> --ckpt-prefix <prefix> --data-prefix <shards>
# second region, when the replica bucket (versioning on) and the replication role exist:
python backup/s3_backup_policy.py apply --bucket <bucket> --ckpt-prefix <prefix> --data-prefix <shards> \
    --replication-role <role ARN> --replica-bucket <bucket in a second region> --dry-run
```

`apply` keeps any lifecycle rule whose ID does not start with `v5-` (another team's), and changes nothing when the
bucket already follows the policy.

## 8. Limits and open questions for TSAI

1. **Shards and manifests have no second copy.** They can be rebuilt from their sources and manifests, but that
   takes days of CPU (#1050: ~41,000 core-hours without MinHash). A second-region copy of the manifests is cheap;
   of all shards it is a second ~28 TB. Copy manifests only, both, or neither?
2. **Undo window for big checkpoint files: 1 day** (cost in §2). Keep 1 day, or no undo for big files (rely on
   protected copies only)?
3. **Restore drill.** Not automated here: once a week during training, copy one protected checkpoint back from the
   second region into a scratch prefix and run `ckpt.py verify` on it. Who owns it?
4. **Object Lock** (a delete that even an admin cannot do for N days) is not used: it can only be turned on for a
   bucket at creation and would block the retention job. Not needed if the second-region copy stays.
5. **The emulator does not store size filters.** moto 5.0.28 drops `ObjectSizeGreaterThan` / `ObjectSizeLessThan`
   from lifecycle rules, so two tests compare rules without them (marked in the test). AWS stores them: please
   run `check` after `apply` on the account; exit 0 confirms it.
6. Not run on a real account: the tests use moto. Bucket and prefix names here are placeholders.
