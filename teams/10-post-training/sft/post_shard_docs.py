"""The document-level conditions a post-training shard must hold for the SFT trainer, in one place (G10; Data A's review of #2333).

`capstone/sft_g5.py` reads a folder of shards on its native route and refuses a document that is not of the `sft` role, has no supervised target, has no
`content_sha256` (the training/evaluation overlap check reads it, so a document without one would skip the check) or whose id is already seen. The plan's
`shard` stage (`post_validate.shard_release`) used to check the manifests and the binary files only, so a cut whose `.docs.parquet` was edited and re-hashed was
COMPLETE though the trainer would refuse it. Both now call `row_problem`, and the stage also streams every shard once (`shard_problem`) for the two
conditions that need the mask: the `.docs.parquet` must agree with the loss mask (`n_trained`), and its rows must be the documents of the index.

Pure functions over what `post_shard.open_shard` and `.docs.parquet` give; nothing is written. Needs numpy and pyarrow only through the caller."""
from __future__ import annotations

SFT_ROLE = "sft"
# every column `post_shard.read_rows` reads from `.docs.parquet` (the trainer takes a KeyError on a missing one, so a cut without one is not complete)
DOC_COLUMNS = ("record_id", "set_id", "role", "pair_id", "n_trained", "content_sha256", "effort")


def _is_count(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def row_problem(row: dict, seen: set) -> str | None:
    """The first reason the SFT trainer refuses this document, or None. `row` has `id`, `role`, `n_trained` and `content_sha256`, and may have `set`, `pair_id`, `effort`,
    `first_bit` (the mask bit of the first token) or `loss_mask` (the bits); `seen` holds the ids of the documents before it in the folder and is updated. The words are the
    trainer's own (its tests match them). The type of every field is checked first: a list or a number where text is expected used to raise TypeError in the reader that hashed it
    (Data A's re-review of #2381); the trainer and the plan's stage both call this, so they refuse the same documents."""
    doc = row["id"]
    if not isinstance(doc, str) or not doc:
        return f"a document has an id that is not text ({doc!r})"
    if row["role"] != SFT_ROLE:
        return f"document {doc} is of role {row['role']!r}; SFT trains on the `sft` role only"
    if not _is_count(row["n_trained"]):
        return f"document {doc} has an n_trained that is not a count ({row['n_trained']!r})"
    if row["n_trained"] == 0:
        return f"document {doc} has no supervised target"
    first = row.get("first_bit")
    if first is None and row.get("loss_mask"):
        first = row["loss_mask"][0]
    if first not in (None, 0):      # the writer clears bit 0 (nothing precedes the first token): a target there is not one, and a document whose only bit is there trains on nothing after the causal shift
        return f"document {doc} has supervision on its first token, which the writer always clears (nothing precedes it)"
    sha = row.get("content_sha256")
    if sha is not None and not isinstance(sha, str):
        return f"document {doc} has a content_sha256 that is not text ({sha!r})"
    if not sha:
        return f"document {doc} has no content_sha256, so it cannot be checked against the other split"
    for key in ("set", "pair_id", "effort"):
        if key in row and row[key] is not None and not isinstance(row[key], str):
            return f"document {doc} has a {key} that is not text ({row[key]!r})"
    if "set" in row and not row["set"]:
        return f"document {doc} names no set"
    if doc in seen:
        return f"document id {doc!r} appears twice"
    seen.add(doc)
    return None


def shard_problem(shard, table: dict, shard_id: str, seen: set) -> str | None:
    """The first document-level problem of an opened shard (`post_shard.Shard`) and its `.docs.parquet` read as a dict of columns, or None.
    Streams the documents one at a time: the mask of each is summed, never the whole shard held as lists."""
    n = len(shard)
    for key in DOC_COLUMNS:
        if key not in table:
            return f"{shard_id}: .docs.parquet has no column {key!r}"
    if len(table["record_id"]) != n:
        return f"{shard_id}: {len(table['record_id'])} rows in .docs.parquet but {n} documents in the index"
    for key in DOC_COLUMNS:
        if len(table[key]) != n:
            return f"{shard_id}: .docs.parquet column {key!r} has {len(table[key])} values for {n} documents"
    for i in range(n):
        if not isinstance(table["record_id"][i], str):          # a list or a number is not an id (hashing it into `seen` raised TypeError)
            return f"{shard_id}: document {i} has a record_id that is not text ({table['record_id'][i]!r})"
        _, bits = shard.doc(i)
        if not _is_count(table["n_trained"][i]) or int(bits.sum()) != table["n_trained"][i]:
            return f"{shard_id}: document {table['record_id'][i]} has {int(bits.sum())} mask bits set, .docs.parquet says {table['n_trained'][i]}"
        why = row_problem({"id": table["record_id"][i], "role": table["role"][i], "n_trained": table["n_trained"][i], "content_sha256": table["content_sha256"][i],
                           "set": table["set_id"][i], "pair_id": table["pair_id"][i], "effort": table["effort"][i], "first_bit": int(bits[0])}, seen)
        if why:
            return f"{shard_id}: {why}"
    return None
