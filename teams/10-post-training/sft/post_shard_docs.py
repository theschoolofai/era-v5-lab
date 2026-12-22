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


def row_problem(row: dict, seen: set) -> str | None:
    """The first reason the SFT trainer refuses this document, or None. `row` has `id`, `role`, `n_trained` and `content_sha256`; `seen` holds the ids
    of the documents before it in the folder and is updated. The words are the trainer's own (its tests match them)."""
    doc = row["id"]
    if row["role"] != SFT_ROLE:
        return f"document {doc} is of role {row['role']!r}; SFT trains on the `sft` role only"
    if row["n_trained"] == 0:
        return f"document {doc} has no supervised target"
    if not row.get("content_sha256"):
        return f"document {doc} has no content_sha256, so it cannot be checked against the other split"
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
        if int(bits.sum()) != table["n_trained"][i]:
            return f"{shard_id}: document {table['record_id'][i]} has {int(bits.sum())} mask bits set, .docs.parquet says {table['n_trained'][i]}"
        why = row_problem({"id": table["record_id"][i], "role": table["role"][i], "n_trained": table["n_trained"][i],
                           "content_sha256": table["content_sha256"][i]}, seen)
        if why:
            return f"{shard_id}: {why}"
    return None
